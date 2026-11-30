// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The paired E2 products of an SCF reference (TDHF/RPA; A. D. McLachlan, M. A. Ball, Rev. Mod. Phys. 36, 844 (1964)),
// in canonical orbitals, for spin-conserving excitations. The parameters are the occupied-virtual rotations `b_ai`,
// held per spin as an `n_vir x n_occ` column-major block (`a + n_vir i`), alpha then beta for an unrestricted
// reference. With `M = C_vir b C_occ^T` and `D(h) = M + h M^T`:
//
//   sigma(h)_ai = (eps_a - eps_i) b_ai + [C_vir^T G(h) C_occ]_ai,
//   restricted (singlet):  G(+) = 2 J[D+] - K_x[D+],             G(-) = -K_x[D-],
//   unrestricted, spin s:  G(+) = J[D_alpha+ + D_beta+] - K_x[D_s+],  G(-) = -K_x[D_s-],
//
// `J[D]_mn = sum (mn|ls) D_ls`, `K[D]_ml = sum (mn|ls) D_ns`, and `K_x` the exact exchange (a fraction of K, or its
// long- and short-range pair). Restricted, these are `(A + B) b+` and `(A - B) b-` with `A_ai,bj = delta (eps_a -
// eps_i) + 2 (ai|bj) - c_x (ab|ij)`, `B_ai,bj = 2 (ai|bj) - c_x (aj|ib)`; unrestricted, the spin-orbital `A` and `B`.
//
// Both products come from one Fock build per spin of a density of no symmetry, `D' = (D+ + D-) / 2` (B. Helmich-Paris,
// J. Chem. Phys. 150, 174121 (2019), eqs. 43-45): J sees only the symmetric part and `K[D]^T = K[D^T]`, so with
// `G' = c_J J[D'] - K_x[D']`, `G' + G'^T = G(+)` and `G' - G'^T = G(-)`. Hence
// `sigma(+) = eps b+ + X + Y`, `sigma(-) = eps b- + X - Y` with `X = C_vir^T G' C_occ`, `Y = C_vir^T G'^T C_occ`.
//
// A Kohn-Sham reference adds the exchange-correlation kernel to G(+) (`xc::XcKernel`: K[D1] = d/dh Vxc[P + h D1] at
// the ground state). Restricted, the total density changes by 2 D+ along b+, so G(+) gains K[2 D+] = 2 K[D+];
// unrestricted, each spin's by D_s+, so G_s(+) gains K_s[D_alpha+, D_beta+]. Only D+ carries density: the kernel's
// operator, symmetric, joins G' at half that (`G' + G'^T = G(+)`), from D+ = D' + D'^T.
//
// Polarizable embedding adds the induced dipoles' response to G(+) (E. D. Hedegård et al., J. Chem. Phys. 142, 114113
// (2015), eq. (41), second term; the first, the ground state's induction operator, is in the SCF's Fock matrix and so
// in its orbital energies): `V1[D1] = -mu1 . t`, `mu1` the dipoles the field of D1 induces, linear in D1. It sees the
// total density, which changes by `coeff_J sum_s D_s+` (2 D+ restricted), and acts alike on both spins; it joins G' at
// half that.
//
// Memory: `ScfProducts::bytes`, held from `new` on: per spin the occupied and virtual orbitals (n m), three n x n
// matrices (D', J, K), two n x n_occ and four n_vir x n_occ; the diagonals; one n x n range scratch; with a kernel,
// two more n x n per spin (D+ and the kernel's operator) and the kernel's own (`XcKernel::bytes`); with polarizable
// sites, D+ per spin if the kernel has not made them, and two n x n (the total D+ and the induction's operator). The
// products allocate nothing in this module.

use aedelsten::arrays::matrix::{ColumnFactor, Factor, Matrix, MatrixMath, MatrixMathMut, MatrixTrait, MatrixTraitMut, MatrixView, MatrixViewMut};
use aedelsten::arrays::vector_math;
use aedelsten::AedelstenContext;
use integrals::EriBackend;

use crate::solver::{PairedProducts, Walks};

/// One spin's orbitals of a converged SCF: AO coefficients (n x m), canonical, the occupied first; their energies; the
/// number occupied.
pub struct SpinReference<'r> {
    /// AO coefficients, n x m, canonical, the occupied first.
    pub orbitals: &'r Matrix<f64>,
    /// The orbital energies.
    pub energies: &'r [f64],
    /// The occupied orbitals.
    pub n_occupied: usize,
}

/// The exact exchange in the products, as the SCF's: `coeff` times the long-range K and `coeff_short` times the
/// short-range K when the ERIs are range-split, `coeff` times K when they are not. Full-range exchange is both at one
/// coefficient (Hartree-Fock: 1 and 1), so that it is right whichever way the ERIs are held.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Exchange {
    /// The long-range (or the only) K's coefficient.
    pub coeff: f64,
    /// The short-range K's coefficient.
    pub coeff_short: f64,
}

impl Exchange {
    /// Hartree-Fock's: all of K.
    pub const HARTREE_FOCK: Exchange = Exchange { coeff: 1.0, coeff_short: 1.0 };
}

/// One spin's orbitals and its persistent scratch.
struct Block {
    c_occ: Matrix<f64>,
    c_vir: Matrix<f64>,
    /// Where this spin's parameters start in a trial vector.
    offset: usize,
    /// D', then G'.
    density: Matrix<f64>,
    coulomb: Matrix<f64>,
    /// K_x[D'], then G'.
    fock: Matrix<f64>,
    /// n x n_occ: C_vir (b+ + b-), then G' C_occ; C_vir (b+ - b-), then G'^T C_occ.
    half_sum: Matrix<f64>,
    half_difference: Matrix<f64>,
    /// n_vir x n_occ: b+ + b-, b+ - b-, X, Y.
    sum: Vec<f64>,
    difference: Vec<f64>,
    x: Matrix<f64>,
    y: Matrix<f64>,
}

impl Block {
    fn len(&self) -> usize {
        self.c_occ.cols() * self.c_vir.cols()
    }
}

/// The induced dipoles' response: the context with the polarizable sites, the total D+ and its operator.
struct Induction<'a> {
    ctx: &'a AedelstenContext,
    total: Matrix<f64>,
    operator: Matrix<f64>,
}

/// The E2 products of an SCF reference (this module's comment), with their ERI backend.
pub struct ScfProducts<'a> {
    blocks: Vec<Block>,
    /// D+ of each spin, when a density term needs it (the kernel, the induction).
    plus: Vec<Matrix<f64>>,
    /// The exchange-correlation kernel of a Kohn-Sham reference, with its operator per spin.
    kernel: Option<(xc::XcKernel<'a>, Vec<Matrix<f64>>)>,
    induction: Option<Induction<'a>>,
    diagonal: Vec<f64>,
    /// The metric's diagonal: S = 1 for an SCF reference.
    ones: Vec<f64>,
    eris: EriBackend<'a>,
    exchange: Exchange,
    range_scratch: Matrix<f64>,
    walks: Walks,
}

impl<'a> ScfProducts<'a> {
    /// The bytes `new` holds for `n` basis functions and, per spin, `m` orbitals of which `n_occupied` occupied.
    pub fn bytes(n: usize, spins: &[(usize, usize)]) -> usize {
        let per_spin: usize = spins.iter().map(|&(m, n_occ)| n * m + 3 * n * n + 2 * n * n_occ + 5 * (m - n_occ) * n_occ).sum();
        8 * (per_spin + n * n + 2 * spins.iter().map(|&(m, n_occ)| (m - n_occ) * n_occ).sum::<usize>())
    }

    /// The bytes the density terms add beyond the kernel's own: D+ per spin with either, the kernel's operator per
    /// spin, the induction's total D+ and operator.
    pub fn density_term_bytes(n: usize, spins: usize, kernel: bool, induction: bool) -> usize {
        let matrices = if kernel || induction { spins } else { 0 } + if kernel { spins } else { 0 } + if induction { 2 } else { 0 };
        8 * matrices * n * n
    }

    /// One spin for a restricted reference (singlet excitations), two (alpha, beta) for an unrestricted one; `kernel`
    /// the exchange-correlation kernel of a Kohn-Sham reference, made at its ground-state density (the total one
    /// restricted, each spin's unrestricted); `induction` the context of a polarizable SCF (its polarization set with
    /// a `response_batch` of at least 1).
    pub fn new(
        spins: &[SpinReference<'_>],
        eris: EriBackend<'a>,
        exchange: Exchange,
        kernel: Option<xc::XcKernel<'a>>,
        induction: Option<&'a AedelstenContext>,
    ) -> Result<ScfProducts<'a>, String> {
        if spins.is_empty() || spins.len() > 2 {
            return Err(format!("the SCF response takes one spin (restricted) or two (unrestricted), not {}", spins.len()));
        }
        let n = spins[0].orbitals.rows();
        let mut blocks = Vec::with_capacity(spins.len());
        let mut diagonal = Vec::new();
        for spin in spins {
            let (rows, m, n_occ) = (spin.orbitals.rows(), spin.orbitals.cols(), spin.n_occupied);
            if rows != n || spin.energies.len() != m || n_occ == 0 || n_occ >= m {
                return Err(format!("an SCF reference of {rows} x {m} orbitals, {} energies, {n_occ} occupied has no rotations", spin.energies.len()));
            }
            let n_vir = m - n_occ;
            let offset = diagonal.len();
            for &e_i in &spin.energies[..n_occ] {
                diagonal.extend(spin.energies[n_occ..].iter().map(|e_a| e_a - e_i));
            }
            let columns = |range: std::ops::Range<usize>| Matrix::<f64>::new_from_vec(n, range.len(), spin.orbitals.view_columns(range).get_data().to_vec().into_boxed_slice());
            blocks.push(Block {
                c_occ: columns(0..n_occ),
                c_vir: columns(n_occ..m),
                offset,
                density: Matrix::new(n, n),
                coulomb: Matrix::new(n, n),
                fock: Matrix::new(n, n),
                half_sum: Matrix::new(n, n_occ),
                half_difference: Matrix::new(n, n_occ),
                sum: vec![0.0; n_vir * n_occ],
                difference: vec![0.0; n_vir * n_occ],
                x: Matrix::new(n_vir, n_occ),
                y: Matrix::new(n_vir, n_occ),
            });
        }
        let ones = vec![1.0; diagonal.len()];
        let per_spin = || (0..spins.len()).map(|_| Matrix::new(n, n)).collect::<Vec<_>>();
        let plus = if kernel.is_some() || induction.is_some() { per_spin() } else { Vec::new() };
        let kernel = kernel.map(|kernel| (kernel, per_spin()));
        let induction = induction.map(|ctx| Induction { ctx, total: Matrix::new(n, n), operator: Matrix::new(n, n) });
        Ok(ScfProducts { blocks, plus, kernel, induction, diagonal, ones, eris, exchange, range_scratch: Matrix::new(n, n), walks: Walks::default() })
    }

    /// The number of parameters of a trial vector (each of b+ and b-).
    pub fn len(&self) -> usize {
        self.diagonal.len()
    }

    /// Whether there are no parameters.
    pub fn is_empty(&self) -> bool {
        self.diagonal.is_empty()
    }

    /// The orbital-energy differences `eps_a - eps_i` in the parameters' order: the diagonal of E+ and E- without the
    /// two-electron terms.
    pub fn diagonal(&self) -> &[f64] {
        &self.diagonal
    }

    /// The factor c of a transition moment `<0|A|n> = c V . X(h)`: sqrt(2) restricted (singlet excitations of a closed
    /// shell, `E_pq` spin-summed), 1 unrestricted (each spin's parameters its own).
    pub fn moment_factor(&self) -> f64 {
        if self.blocks.len() == 1 { std::f64::consts::SQRT_2 } else { 1.0 }
    }

    /// The property gradient of an operator component with AO matrix `a` (real symmetric, or the real antisymmetric A
    /// of `-i A`): `V_ai = (C_vir^T a C_occ)_ai` of each spin, into `out` (`len()` long, overwritten).
    pub fn gradient(&mut self, a: &Matrix<f64>, out: &mut [f64]) {
        assert_eq!(out.len(), self.len(), "a property gradient of {} parameters", self.len());
        for block in &mut self.blocks {
            let (n_occ, n_vir) = (block.c_occ.cols(), block.c_vir.cols());
            let range = block.offset..block.offset + block.len();
            a.matmul_prealloc(&block.c_occ, &mut block.half_sum);
            block.c_vir.view_transposed().matmul_prealloc(&block.half_sum, &mut MatrixViewMut::new(n_vir, n_occ, &mut out[range]));
        }
    }

    /// The AO transition density `D = C gamma C^T`, `gamma_pq = <0|E_pq|n>`, of a root with `x_plus`, `x_minus` (X+ and
    /// X-, normalized to `X+ . X- = 1`), into `out` (n x n, overwritten): `c sum_s (C_occ Z^T C_vir^T + C_vir Y
    /// C_occ^T)` with `Z = (X+ + X-)/2`, `Y = (X+ - X-)/2` and c the `moment_factor`. Its moments with a real operator
    /// are `c V . X+`, with an imaginary one `-c V . X-`.
    pub fn transition_density(&mut self, x_plus: &[f64], x_minus: &[f64], out: &mut Matrix<f64>) {
        let c = self.moment_factor();
        for (k, block) in self.blocks.iter_mut().enumerate() {
            let (n_occ, n_vir) = (block.c_occ.cols(), block.c_vir.cols());
            let range = block.offset..block.offset + block.len();
            block.sum.copy_from_slice(&x_plus[range.clone()]);
            vector_math::add_scaled_in_place(&mut block.sum, &x_minus[range.clone()], 1.0);
            block.difference.copy_from_slice(&x_plus[range.clone()]);
            vector_math::add_scaled_in_place(&mut block.difference, &x_minus[range], -1.0);
            block.c_vir.matmul_prealloc(&MatrixView::new(n_vir, n_occ, &block.sum), &mut block.half_sum);
            block.c_vir.matmul_prealloc(&MatrixView::new(n_vir, n_occ, &block.difference), &mut block.half_difference);
            let first = if k == 0 { 0.0 } else { 1.0 };
            block.c_occ.matmul_scaled_prealloc(&block.half_sum.view_transposed(), out, 0.5 * c, first);
            block.half_difference.matmul_scaled_prealloc(&block.c_occ.view_transposed(), out, 0.5 * c, 1.0);
        }
    }

    /// `sigma_plus = E+ plus` and `sigma_minus = E- minus` (every slice `len()` long, the outputs overwritten), from
    /// one Fock build per spin. Collective under MPI with direct ERIs.
    pub fn products(&mut self, plus: &[f64], minus: &[f64], sigma_plus: &mut [f64], sigma_minus: &mut [f64]) {
        let len = self.len();
        assert!(plus.len() == len && minus.len() == len && sigma_plus.len() == len && sigma_minus.len() == len, "E2 products: vectors of {len} parameters");
        let _span = instrumentation::span(crate::phases::SCF_PRODUCTS);
        let restricted = self.blocks.len() == 1;
        let coeff_j = if restricted { 2.0 } else { 1.0 };
        let Exchange { coeff, coeff_short } = self.exchange;
        for block in &mut self.blocks {
            let (n_occ, n_vir) = (block.c_occ.cols(), block.c_vir.cols());
            let range = block.offset..block.offset + block.len();
            // D' = 1/2 C_vir (b+ + b-) C_occ^T + 1/2 C_occ (b+ - b-)^T C_vir^T.
            block.sum.copy_from_slice(&plus[range.clone()]);
            vector_math::add_scaled_in_place(&mut block.sum, &minus[range.clone()], 1.0);
            block.difference.copy_from_slice(&plus[range.clone()]);
            vector_math::add_scaled_in_place(&mut block.difference, &minus[range], -1.0);
            block.c_vir.matmul_prealloc(&MatrixView::new(n_vir, n_occ, &block.sum), &mut block.half_sum);
            block.c_vir.matmul_prealloc(&MatrixView::new(n_vir, n_occ, &block.difference), &mut block.half_difference);
            block.half_sum.matmul_scaled_prealloc(&block.c_occ.view_transposed(), &mut block.density, 0.5, 0.0);
            block.c_occ.matmul_scaled_prealloc(&block.half_difference.view_transposed(), &mut block.density, 0.5, 1.0);
            self.eris.build_j_and_k_general(&block.density, &mut block.coulomb, &mut block.fock, &mut self.range_scratch, coeff_j, -coeff, -coeff_short);
            self.walks.walks += 1;
            self.walks.densities += 1;
        }
        // G' of each spin: its own K_x, and J of the total density.
        if let [alpha, beta] = self.blocks.as_mut_slice() {
            alpha.coulomb.add_in_place(&beta.coulomb);
            beta.coulomb.get_data_mut().copy_from_slice(alpha.coulomb.get_data());
        }
        // The density terms' operators of D+ = D' + D'^T, at half the Coulomb coefficient (this module's comment).
        for (block, d_plus) in self.blocks.iter().zip(self.plus.iter_mut()) {
            block.density.symmetrize_prealloc(d_plus, 1.0);
        }
        if let Some((kernel, operators)) = self.kernel.as_mut() {
            let densities: [&Matrix<f64>; 2] = [&self.plus[0], self.plus.last().expect("a spin")];
            kernel.apply(&densities[..self.plus.len()], operators);
            for (block, operator) in self.blocks.iter_mut().zip(operators.iter()) {
                block.fock.add_scaled_in_place(operator, 0.5 * coeff_j);
            }
        }
        if let Some(induction) = self.induction.as_mut() {
            induction.total.get_data_mut().copy_from_slice(self.plus[0].get_data());
            for d_plus in &self.plus[1..] {
                induction.total.add_in_place(d_plus);
            }
            induction
                .ctx
                .compute_induction_response(induction.total.get_data(), 1, induction.operator.get_data_mut())
                .expect("the induced dipoles' response");
            for block in &mut self.blocks {
                block.fock.add_scaled_in_place(&induction.operator, 0.5 * coeff_j);
            }
        }
        for block in &mut self.blocks {
            block.fock.add_in_place(&block.coulomb);
            block.fock.matmul_prealloc(&block.c_occ, &mut block.half_sum);
            block.c_vir.view_transposed().matmul_prealloc(&block.half_sum, &mut block.x);
            block.fock.view_transposed().matmul_prealloc(&block.c_occ, &mut block.half_difference);
            block.c_vir.view_transposed().matmul_prealloc(&block.half_difference, &mut block.y);
            let range = block.offset..block.offset + block.len();
            let (b_plus, b_minus, eps) = (&plus[range.clone()], &minus[range.clone()], &self.diagonal[range.clone()]);
            let outputs = sigma_plus[range.clone()].iter_mut().zip(sigma_minus[range].iter_mut());
            let inputs = b_plus.iter().zip(b_minus).zip(eps).zip(block.x.get_data().iter().zip(block.y.get_data()));
            for ((s_plus, s_minus), (((p, m), e), (x, y))) in outputs.zip(inputs) {
                *s_plus = e * p + x + y;
                *s_minus = e * m + x - y;
            }
        }
    }
}

/// An SCF reference's metric is the identity; its vectors are replicated on every rank, so only the reduced solutions
/// are made rank 0's.
impl PairedProducts for ScfProducts<'_> {
    fn len(&self) -> usize {
        self.diagonal.len()
    }

    fn products(&mut self, plus: &[f64], minus: &[f64], sigma_plus: &mut [f64], sigma_minus: &mut [f64]) {
        ScfProducts::products(self, plus, minus, sigma_plus, sigma_minus);
    }

    fn metric(&self, minus: &[f64], out: &mut [f64]) {
        out.copy_from_slice(minus);
    }

    fn metric_transposed(&self, plus: &[f64], out: &mut [f64]) {
        out.copy_from_slice(plus);
    }

    fn diagonal(&self) -> &[f64] {
        &self.diagonal
    }

    fn metric_diagonal(&self) -> &[f64] {
        &self.ones
    }

    fn walks(&self) -> Walks {
        self.walks
    }

    fn agree(&self, values: &mut [f64]) {
        runtime::communicator::world().broadcast(values, 0).expect("the response's reduced solutions from rank 0");
    }
}

#[cfg(test)]
pub(crate) mod tests;
