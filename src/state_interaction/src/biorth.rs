// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Biorthonormalization of two runs' orbitals and the counter-transformation of their CI vectors (after P.-Å. Malmqvist,
// Int. J. Quantum Chem. 30, 479 (1986)). States of two CASSCF runs live in different orbitals; to take matrix elements
// between them, both orbital sets are transformed so that `C_A'^T S C_B' = 1`, each by a block upper-triangular matrix
// over the ordered spaces (doubly occupied | active): an active orbital may take doubly occupied admixture, which a CAS
// with those orbitals doubly occupied does not see, but not the reverse. Each run's CI vector is then transformed so
// its wave function is unchanged, and the matrix elements between the runs are those between orthonormal orbitals,
// times the factor the doubly occupied orbitals' transformation multiplies each wave function by.
//
// The factorization: the occupied overlap `M = C_A^T S C_B`, `P M = L U` with L unit lower, U upper, and the rows
// (run A's orbitals) pivoted within their space only: two runs need not list a space's orbitals in the same order, and
// with implicit symmetry (no symmetry blocks) a leading pivot is exactly zero whenever they list an irrep's orbitals
// differently. Then `C_A' = C_A P^T L^-T`, `C_B' = C_B U^-1`, and as old in terms of new: `W_A = L^T P`, `W_B = U`.
//
// The CI: a CAS is closed under transformations of its active orbitals; the active block W of `old = new W` is split
// into one-orbital substitutions (`old_m = sum_j new_j u_jm`), applied to the vector one at a time:
// `c <- (1 + X + X^2/2) u_mm^{n_m} c`, `X = sum_{j != m} (u_jm / u_mm) E_jm` (exact: each occupied spin orbital of m
// becomes `u_mm (m + sum_j u'_j j)`, and X^3 = 0 with at most two electrons in m). A zero pivot is moved away by a
// plane rotation written as three shears, each a one-orbital substitution with pivot 1. X is applied as the sigma
// step of a one-electron Hamiltonian, so the counter-transformation works in either engine and keeps CSF vectors in
// their spin.

use aedelsten::arrays::array4d::Array4D;
use aedelsten::arrays::matrix::{ColumnFactor, Factor, Matrix, MatrixMath, MatrixTrait, MatrixTraitMut, MatrixView};
use ci::{ActiveHamiltonian, CiBasis, CiEngine, CiHamiltonian, CiVectors};

/// Two orbital sets made biorthonormal (`biorthonormalize`): the new occupied orbitals of each (n x n_occ, doubly
/// occupied then active), the active blocks of `old = new W` for each run's CI (`counter_transform`), and the factor
/// `<A|B>` picks up from the doubly occupied orbitals (the product of the squared diagonal of their block in `W_A
/// W_B`).
pub struct Biorthonormal {
    /// The bra run's (A's) new occupied orbitals, n x n_occ.
    pub bra_orbitals: Matrix<f64>,
    /// The ket run's (B's) new occupied orbitals, n x n_occ.
    pub ket_orbitals: Matrix<f64>,
    /// The active block of A's `old = new W`, for its CI.
    pub bra_active: Matrix<f64>,
    /// The active block of B's `old = new W`, for its CI.
    pub ket_active: Matrix<f64>,
    /// The factor `<A|B>` picks up from the doubly occupied orbitals.
    pub doubly_factor: f64,
}

/// Overlap pivots below this (relative to the largest element of the overlap) mean the two runs' spaces do not
/// overlap enough to be biorthonormalized.
const SMALLEST_PIVOT: f64 = 1e-10;

/// Biorthonormalizes the occupied orbitals `c_a`, `c_b` (n x n_occ each, `n_doubly` doubly occupied then the active
/// ones) of two runs in the metric `s` (the AO overlap). One-shot.
pub fn biorthonormalize(c_a: &MatrixView<'_, f64>, c_b: &MatrixView<'_, f64>, s: &Matrix<f64>, n_doubly: usize) -> Result<Biorthonormal, String> {
    let n_occ = c_a.cols();
    if c_b.cols() != n_occ || c_a.rows() != c_b.rows() || n_doubly > n_occ {
        return Err(format!("biorthonormalization: orbital sets of {} and {} columns ({n_doubly} doubly occupied)", c_a.cols(), c_b.cols()));
    }
    let mut lu = c_a.view_transposed().matmul(&s.matmul(c_b));
    let scale = lu.get_data().iter().fold(0.0f64, |m, x| m.max(x.abs()));
    // Doolittle with row pivoting inside the space of the column: rows are run A's orbitals.
    let mut perm: Vec<usize> = (0..n_occ).collect();
    for k in 0..n_occ {
        let end = if k < n_doubly { n_doubly } else { n_occ };
        let pivot = (k..end).max_by(|&a, &b| lu[(a, k)].abs().total_cmp(&lu[(b, k)].abs())).expect("a row");
        if lu[(pivot, k)].abs() < SMALLEST_PIVOT * scale {
            let space = if k < n_doubly { "doubly occupied" } else { "active" };
            return Err(format!("biorthonormalization: the two runs' {space} spaces do not overlap (pivot {:.1e} at orbital {})", lu[(pivot, k)], k + 1));
        }
        if pivot != k {
            perm.swap(k, pivot);
            for j in 0..n_occ {
                let (a, b) = (lu[(k, j)], lu[(pivot, j)]);
                lu[(k, j)] = b;
                lu[(pivot, j)] = a;
            }
        }
        let d = lu[(k, k)];
        for i in k + 1..n_occ {
            let l = lu[(i, k)] / d;
            lu[(i, k)] = l;
            for j in k + 1..n_occ {
                lu[(i, j)] -= l * lu[(k, j)];
            }
        }
    }
    let (mut l, mut u) = (Matrix::<f64>::new(n_occ, n_occ), Matrix::<f64>::new(n_occ, n_occ));
    for j in 0..n_occ {
        for i in 0..n_occ {
            if i > j {
                l[(i, j)] = lu[(i, j)];
            } else {
                u[(i, j)] = lu[(i, j)];
                if i == j {
                    l[(i, j)] = 1.0;
                }
            }
        }
    }
    // C_A P^T: column k is A's orbital perm[k].
    let mut c_a_perm = Matrix::<f64>::new(c_a.rows(), n_occ);
    for (column, &from) in c_a_perm.iter_mut().zip(&perm) {
        column.copy_from_slice(c_a.get_col(from));
    }
    let bra_orbitals = c_a_perm.matmul(&l.invert().view_transposed());
    let ket_orbitals = c_b.matmul(&u.invert());
    // W_A = L^T P (old A orbital perm[k] is new column... : W_A[:, perm[k]] = L^T[:, k]), W_B = U; their active blocks.
    let n_active = n_occ - n_doubly;
    let (mut bra_active, mut ket_active) = (Matrix::<f64>::new(n_active, n_active), Matrix::<f64>::new(n_active, n_active));
    for k in n_doubly..n_occ {
        let old = perm[k] - n_doubly;
        for i in n_doubly..n_occ {
            bra_active[(i - n_doubly, old)] = l[(k, i)];
            ket_active[(i - n_doubly, k - n_doubly)] = u[(i, k)];
        }
    }
    let doubly_factor = (0..n_doubly).map(|i| u[(i, i)] * u[(i, i)]).product();
    crate::citations::biorthonormalization();
    Ok(Biorthonormal { bra_orbitals, ket_orbitals, bra_active, ket_active, doubly_factor })
}

/// One substitution of orbital `orbital` (`old_m = sum_j new_j u_j`).
struct Substitution {
    orbital: usize,
    column: Vec<f64>,
}

/// `w` (`old = new w`, non-singular) as one-orbital substitutions `w = E_1 E_2 ... E_n`, in that order (so the CI
/// applies the last first): column by column, `E_k` the current column k, the rest divided by it; a zero pivot
/// swapped up first by a plane rotation (`Q e_k = e_l`, `Q e_l = -e_k`), three shears with pivot 1.
fn substitutions(w: &Matrix<f64>) -> Result<Vec<Substitution>, String> {
    let n = w.rows();
    let mut r = w.clone();
    let scale = w.get_data().iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let mut out = Vec::new();
    let shear = |m: usize, p: usize, a: f64| -> Substitution {
        let mut column = vec![0.0; n];
        column[m] = 1.0;
        column[p] = a;
        Substitution { orbital: m, column }
    };
    for k in 0..n {
        if r[(k, k)].abs() < 1e-8 * scale {
            let l = (k + 1..n).max_by(|&a, &b| r[(a, k)].abs().total_cmp(&r[(b, k)].abs())).ok_or("orbital transformation: singular")?;
            if r[(l, k)].abs() < 1e-8 * scale {
                return Err("orbital transformation: singular".to_string());
            }
            // Q = Sh_l(-e_k) Sh_k(+e_l) Sh_l(-e_k); R <- Q^T R: row k <- row l, row l <- -row k.
            out.extend([shear(l, k, -1.0), shear(k, l, 1.0), shear(l, k, -1.0)]);
            for j in 0..n {
                let (a, b) = (r[(k, j)], r[(l, j)]);
                r[(k, j)] = b;
                r[(l, j)] = -a;
            }
        }
        // E_k = 1 + (u - e_k) e_k^T, u the column; R <- E_k^-1 R = R - (u - e_k) R[k, :] / u_k.
        let column: Vec<f64> = r.get_col(k).to_vec();
        let pivot = column[k];
        for j in 0..n {
            let factor = r[(k, j)] / pivot;
            for i in 0..n {
                let delta = if i == k { column[i] - 1.0 } else { column[i] };
                r[(i, j)] -= delta * factor;
            }
        }
        out.push(Substitution { orbital: k, column });
    }
    Ok(out)
}

/// Counter-transforms the CI vectors `vectors` (all of a run's states, this rank's parts, in `engine`'s basis) for the
/// change of active orbitals `old = new w` (`Biorthonormal::bra_active` / `ket_active`), so the wave functions are
/// unchanged. One-shot: an engine bound per substitution to its one-electron operator. Collective.
pub fn counter_transform<E: CiEngine>(engine: &mut E, w: &Matrix<f64>, vectors: &mut CiVectors) -> Result<(), String> {
    let n = w.rows();
    let count = vectors.len();
    let local = vectors.local_len();
    let eri = Array4D::<f64>::new(n, n, n, n);
    // Each function's occupation of every orbital, from its keys.
    let (keys, basis) = {
        let zero = Matrix::<f64>::new(n, n);
        let hamiltonian = ActiveHamiltonian::new(0.0, &zero, &eri);
        let bound = engine.bind(&hamiltonian)?;
        let mut keys = vec![0u64; 3 * bound.local_dimension()];
        bound.basis_keys(&mut keys)?;
        (keys, bound.basis())
    };
    let occupation = |key: &[u64], m: usize| -> i32 {
        match basis {
            CiBasis::Csfs => 2 * (key[0] >> m & 1) as i32 + (key[1] >> m & 1) as i32,
            CiBasis::Determinants => (key[0] >> m & 1) as i32 + (key[1] >> m & 1) as i32,
        }
    };
    let (mut first, mut second) = (CiVectors::zeros(local, count), CiVectors::zeros(local, count));
    for step in substitutions(w)?.iter().rev() {
        let m = step.orbital;
        let pivot = step.column[m];
        // u_mm^{n_m}.
        for k in 0..count {
            for (x, key) in vectors.col_mut(k).iter_mut().zip(keys.chunks_exact(3)) {
                *x *= pivot.powi(occupation(key, m));
            }
        }
        // X = sum_{j != m} (u_jm / u_mm) E_jm as a one-electron Hamiltonian: h[(j, m)].
        let mut h = Matrix::<f64>::new(n, n);
        let mut any = false;
        for (j, &u) in step.column.iter().enumerate().filter(|&(j, _)| j != m) {
            h[(j, m)] = u / pivot;
            any |= u != 0.0;
        }
        if !any {
            continue;
        }
        let hamiltonian = ActiveHamiltonian::new(0.0, &h, &eri);
        let bound = engine.bind(&hamiltonian)?;
        bound.sigma(vectors, 0..count, &mut first)?;
        bound.sigma(&first, 0..count, &mut second)?;
        for k in 0..count {
            for ((x, a), b) in vectors.col_mut(k).iter_mut().zip(first.col(k)).zip(second.col(k)) {
                *x += a + 0.5 * b;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use aedelsten::arrays::matrix::MatrixMathMut;
    use ci::csf::CsfEngine;
    use ci::determinant::DeterminantEngine;
    use ci::CiSpace;
    use runtime::communicator::Communicator;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        }
        fn matrix(&mut self, rows: usize, cols: usize) -> Matrix<f64> {
            let mut m = Matrix::<f64>::new(rows, cols);
            m.get_data_mut().iter_mut().for_each(|x| *x = self.next());
            m
        }
    }

    /// `x (x^T s x)^-1/2`: orthonormal in the metric s.
    fn orthonormal(x: &Matrix<f64>, s: &Matrix<f64>) -> Matrix<f64> {
        let g = x.view_transposed().matmul(&s.matmul(x));
        let (values, vectors) = g.eigenvectors();
        let mut scaled = vectors.clone();
        for (column, &v) in scaled.iter_mut().zip(values.iter()) {
            column.iter_mut().for_each(|e| *e /= v.sqrt());
        }
        x.matmul(&scaled.matmul(&vectors.view_transposed()))
    }

    fn det(m: &Matrix<f64>) -> f64 {
        // Small: Laplace along the first column.
        let n = m.rows();
        if n == 0 {
            return 1.0;
        }
        (0..n)
            .map(|i| {
                let mut minor = Matrix::<f64>::new(n - 1, n - 1);
                for c in 1..n {
                    for (r_out, r) in (0..n).filter(|&r| r != i).enumerate() {
                        minor[(r_out, c - 1)] = m[(r, c)];
                    }
                }
                if i % 2 == 0 { m[(i, 0)] * det(&minor) } else { -m[(i, 0)] * det(&minor) }
            })
            .sum()
    }

    /// `<A|B>` and `<A| o |B>` (o spin-free, AO) by Loewdin's rules over every pair of determinants: each run a list of
    /// (coefficient, alpha string, beta string) over its active orbitals, the doubly occupied orbitals occupied in
    /// every determinant, the orbitals of each run `c` (n x n_occ).
    fn loewdin(a: &[(f64, u64, u64)], c_a: &Matrix<f64>, b: &[(f64, u64, u64)], c_b: &Matrix<f64>, s: &Matrix<f64>, o: &Matrix<f64>, n_doubly: usize) -> (f64, f64) {
        let occupied = |string: u64| -> Vec<usize> { (0..n_doubly).chain((0..64).filter(|&t| string >> t & 1 == 1).map(|t| t + n_doubly)).collect() };
        let block = |m: &Matrix<f64>, rows: &[usize], cols: &[usize], x: &Matrix<f64>, y: &Matrix<f64>| -> Matrix<f64> {
            let full = x.view_transposed().matmul(&m.matmul(y));
            let mut out = Matrix::<f64>::new(rows.len(), cols.len());
            for (j, &cj) in cols.iter().enumerate() {
                for (i, &ri) in rows.iter().enumerate() {
                    out[(i, j)] = full[(ri, cj)];
                }
            }
            out
        };
        let (mut overlap, mut one) = (0.0, 0.0);
        for &(ca, aa, ab) in a {
            for &(cb, ba, bb) in b {
                let (oa_a, oa_b, ob_a, ob_b) = (occupied(aa), occupied(ab), occupied(ba), occupied(bb));
                let (sa, sb) = (block(s, &oa_a, &ob_a, c_a, c_b), block(s, &oa_b, &ob_b, c_a, c_b));
                let (da, db) = (det(&sa), det(&sb));
                overlap += ca * cb * da * db;
                // Sum_ij o_ij cof(S)_ij = det(S) tr(S^-1 o) per spin.
                let spin_term = |sm: &Matrix<f64>, d: f64, rows: &[usize], cols: &[usize]| -> f64 {
                    let om = block(o, rows, cols, c_a, c_b);
                    d * sm.invert().matmul(&om).get_data().iter().step_by(rows.len() + 1).sum::<f64>()
                };
                one += ca * cb * (spin_term(&sa, da, &oa_a, &ob_a) * db + spin_term(&sb, db, &oa_b, &ob_b) * da);
            }
        }
        (overlap, one)
    }

    /// The biorthonormal route against Loewdin's rules, in both engines: two random runs' orbitals (one doubly occupied
    /// and three active, non-orthogonal to each other), random CI vectors of CAS(2,3), and the overlap and a random
    /// one-electron operator between them. A second case lists B's active orbitals as A's, permuted (and B's doubly
    /// occupied one as A's): the overlap's leading active pivot is exactly zero, which the pivoting has to handle.
    #[test]
    fn biorthonormal_matrix_elements_equal_loewdins_rules() {
        let (n, n_doubly, n_active) = (6, 1, 3);
        let mut rng = Rng(3);
        let a = rng.matrix(n, n);
        let mut s = a.view_transposed().matmul(&a);
        for (j, column) in s.iter_mut().enumerate() {
            column[j] += 1.0;
        }
        let mut o = rng.matrix(n, n);
        let ot = o.transpose();
        o.add_in_place(&ot);
        let c_a = orthonormal(&rng.matrix(n, n_doubly + n_active), &s);
        let noise = rng.matrix(n, n_doubly + n_active);
        let mut near = c_a.clone();
        near.add_scaled_in_place(&noise, 0.3);
        let c_b_random = orthonormal(&near, &s);
        let mut c_b_permuted = c_a.clone();
        for (to, from) in [(1, 3), (2, 1), (3, 2)] {
            c_b_permuted.get_col_mut(to).copy_from_slice(c_a.get_col(from));
        }
        let space = CiSpace::cas(2, n_active, 1).unwrap();
        let (h, eri) = (Matrix::<f64>::new(n_active, n_active), Array4D::<f64>::new(n_active, n_active, n_active, n_active));
        let zero = ActiveHamiltonian::new(0.0, &h, &eri);

        for (label, c_b) in [("random", &c_b_random), ("permuted", &c_b_permuted)] {
            for csfs in [false, true] {
                let mut e: Box<dyn CiEngineDyn> = if csfs {
                    Box::new(DynEngine(CsfEngine::new(&space, &Communicator::single()).unwrap()))
                } else {
                    Box::new(DynEngine(DeterminantEngine::new(&space, CiBasis::Determinants, &Communicator::single()).unwrap()))
                };
                let d = e.local(&zero);
                let random_vector = |rng: &mut Rng| -> Vec<f64> {
                    let v: Vec<f64> = (0..d).map(|_| rng.next()).collect();
                    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                    v.iter().map(|x| x / norm).collect()
                };
                let (va, vb) = (random_vector(&mut rng), random_vector(&mut rng));
                let (dets_a, dets_b) = (e.determinants(&zero, &va), e.determinants(&zero, &vb));
                let (overlap, one) = loewdin(&dets_a, &c_a, &dets_b, c_b, &s, &o, n_doubly);

                let bi = biorthonormalize(&c_a.view(), &c_b.view(), &s, n_doubly).unwrap();
                let (mut ta, mut tb) = (CiVectors::with_capacity(d, 1), CiVectors::with_capacity(d, 1));
                ta.push(&va);
                tb.push(&vb);
                e.counter_transform(&bi.bra_active, &mut ta);
                e.counter_transform(&bi.ket_active, &mut tb);
                let dot: f64 = ta.col(0).iter().zip(tb.col(0)).map(|(x, y)| x * y).sum();
                let gamma = e.rdm1(&zero, ta.col(0), tb.col(0));
                let o_mo = bi.bra_orbitals.view_transposed().matmul(&o.matmul(&bi.ket_orbitals));
                let mut active = 0.0;
                for u in 0..n_active {
                    for t in 0..n_active {
                        active += o_mo[(n_doubly + t, n_doubly + u)] * gamma[(t, u)];
                    }
                }
                let doubly: f64 = (0..n_doubly).map(|i| 2.0 * o_mo[(i, i)]).sum();
                let (got_overlap, got_one) = (bi.doubly_factor * dot, bi.doubly_factor * (active + doubly * dot));
                let basis = if csfs { "CSFs" } else { "determinants" };
                assert!((got_overlap - overlap).abs() < 1e-10, "{label}, {basis}: <A|B> {got_overlap} vs Loewdin {overlap}");
                assert!((got_one - one).abs() < 1e-10, "{label}, {basis}: <A|o|B> {got_one} vs Loewdin {one}");
                assert!(overlap.abs() > 1e-3 && one.abs() > 1e-3, "{label}: a non-trivial case ({overlap}, {one})");
            }
        }
    }

    /// The test's view of an engine: its vectors' determinant expansion, the counter-transformation, the 1-RDM.
    trait CiEngineDyn {
        fn local(&mut self, hamiltonian: &ActiveHamiltonian<'_>) -> usize;
        fn determinants(&mut self, hamiltonian: &ActiveHamiltonian<'_>, v: &[f64]) -> Vec<(f64, u64, u64)>;
        fn counter_transform(&mut self, w: &Matrix<f64>, v: &mut CiVectors);
        fn rdm1(&mut self, hamiltonian: &ActiveHamiltonian<'_>, bra: &[f64], ket: &[f64]) -> Matrix<f64>;
    }
    struct DynEngine<E>(E);
    impl CiEngineDyn for DynEngine<DeterminantEngine> {
        fn local(&mut self, hamiltonian: &ActiveHamiltonian<'_>) -> usize {
            self.0.bind(hamiltonian).unwrap().local_dimension()
        }
        fn determinants(&mut self, hamiltonian: &ActiveHamiltonian<'_>, v: &[f64]) -> Vec<(f64, u64, u64)> {
            let bound = self.0.bind(hamiltonian).unwrap();
            let mut keys = vec![0u64; 3 * v.len()];
            bound.basis_keys(&mut keys).unwrap();
            v.iter().zip(keys.chunks_exact(3)).map(|(&c, k)| (c, k[0], k[1])).collect()
        }
        fn counter_transform(&mut self, w: &Matrix<f64>, v: &mut CiVectors) {
            counter_transform(&mut self.0, w, v).unwrap();
        }
        fn rdm1(&mut self, hamiltonian: &ActiveHamiltonian<'_>, bra: &[f64], ket: &[f64]) -> Matrix<f64> {
            let n = self.0.space().n_orbitals();
            let mut g = Matrix::<f64>::new(n, n);
            self.0.bind(hamiltonian).unwrap().rdm12(bra, ket, &mut g.view_mut(), None).unwrap();
            g
        }
    }
    impl CiEngineDyn for DynEngine<CsfEngine> {
        fn local(&mut self, hamiltonian: &ActiveHamiltonian<'_>) -> usize {
            self.0.bind(hamiltonian).unwrap().local_dimension()
        }
        fn determinants(&mut self, hamiltonian: &ActiveHamiltonian<'_>, v: &[f64]) -> Vec<(f64, u64, u64)> {
            let bound = self.0.bind(hamiltonian).unwrap();
            let dets = bound.determinants();
            let mut expanded = vec![0.0; dets.local_dimension()];
            bound.expand(v, &mut expanded).unwrap();
            let mut keys = vec![0u64; 3 * expanded.len()];
            dets.basis_keys(&mut keys).unwrap();
            expanded.iter().zip(keys.chunks_exact(3)).map(|(&c, k)| (c, k[0], k[1])).collect()
        }
        fn counter_transform(&mut self, w: &Matrix<f64>, v: &mut CiVectors) {
            counter_transform(&mut self.0, w, v).unwrap();
        }
        fn rdm1(&mut self, hamiltonian: &ActiveHamiltonian<'_>, bra: &[f64], ket: &[f64]) -> Matrix<f64> {
            let n = self.0.space().n_orbitals();
            let mut g = Matrix::<f64>::new(n, n);
            self.0.bind(hamiltonian).unwrap().rdm12(bra, ket, &mut g.view_mut(), None).unwrap();
            g
        }
    }
}
