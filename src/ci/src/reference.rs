// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Brute-force full CI for tests: determinants as spin-orbital bit strings (alpha orbital p is bit
// p, beta orbital p is bit n + p), every operator applied literally as creation and annihilation
// operators with their signs. Nothing is clever and nothing is shared with any engine, which is
// the point: it is the reference the engines are checked against. Only for a handful of orbitals.

use std::collections::HashMap;

use std::ops::Range;

use aedelsten::arrays::array4d::{Array4D, Array4DTrait, Array4DTraitMut, Array4DView, Array4DViewMut};
use aedelsten::arrays::array6d::{Array6D, Array6DTrait, Array6DTraitMut, Array6DViewMut};
use aedelsten::arrays::matrix::MatrixView;
use aedelsten::arrays::scratch::Arena;
use aedelsten::arrays::matrix::{Matrix, MatrixMath, MatrixTrait, MatrixTraitMut, MatrixViewMut};

use super::{ActiveHamiltonian, CiBasis, CiEngine, CiHamiltonian, CiSpace, CiVectors, ExplicitSubspace, GasSpace};

/// One second-quantized operator: create or annihilate a spin orbital.
#[derive(Clone, Copy)]
enum Op {
    Create(usize),
    Annihilate(usize),
}

/// `ops` (written left to right, so applied right to left) acting on `det`: the resulting
/// determinant and its sign, or `None` if it vanishes.
fn apply(det: u64, ops: &[Op]) -> Option<(u64, f64)> {
    let mut det = det;
    let mut sign = 1.0;
    for &op in ops.iter().rev() {
        let (k, create) = match op {
            Op::Create(k) => (k, true),
            Op::Annihilate(k) => (k, false),
        };
        let bit = 1u64 << k;
        if (det & bit != 0) == create {
            return None;
        }
        if (det & (bit - 1)).count_ones() % 2 == 1 {
            sign = -sign;
        }
        det ^= bit;
    }
    Some((det, sign))
}

/// The determinants of a space as spin-orbital strings, and the literal operators on them.
pub struct Fci {
    n: usize,
    dets: Vec<u64>,
    index: HashMap<u64, usize>,
}

impl Fci {
    /// The number of orbitals.
    pub fn n_orbitals(&self) -> usize {
        self.n
    }

    /// All determinants of `n_alpha` and `n_beta` electrons in `n` orbitals that the GAS
    /// limits allow (cumulative electrons up to each space's end within its min and max).
    pub fn new(n: usize, n_alpha: usize, n_beta: usize, spaces: &[GasSpace]) -> Fci {
        let mut dets = Vec::new();
        for a in 0u64..1 << n {
            for b in 0u64..1 << n {
                if a.count_ones() as usize != n_alpha || b.count_ones() as usize != n_beta {
                    continue;
                }
                let allowed = spaces.iter().all(|s| {
                    let mask = (1u64 << s.cumulative_orbitals) - 1;
                    let e = ((a & mask).count_ones() + (b & mask).count_ones()) as usize;
                    (s.min_electrons..=s.max_electrons).contains(&e)
                });
                if allowed {
                    dets.push(a | (b << n));
                }
            }
        }
        let index = dets.iter().enumerate().map(|(i, &d)| (d, i)).collect();
        Fci { n, dets, index }
    }

    /// The number of determinants.
    pub fn len(&self) -> usize {
        self.dets.len()
    }

    /// Where determinant `det` (a spin-orbital string) is in this space, if it is.
    pub fn position(&self, det: u64) -> Option<usize> {
        self.index.get(&det).copied()
    }

    /// The spin-summed `E_pq x`, literally; what leaves the space is dropped.
    pub fn excite(&self, p: usize, q: usize, x: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.len()];
        for (j, &dj) in self.dets.iter().enumerate() {
            if x[j] == 0.0 {
                continue;
            }
            for s in 0..2 {
                if let Some((di, sign)) = apply(dj, &[Op::Create(self.spin_orbitals(p)[s]), Op::Annihilate(self.spin_orbitals(q)[s])]) {
                    if let Some(&i) = self.index.get(&di) {
                        out[i] += sign * x[j];
                    }
                }
            }
        }
        out
    }

    /// `<I| ops |J>` summed into `out` (`out[(I, J)] += coeff * sign`) for every determinant J.
    fn add_operator(&self, ops: &[Op], coeff: f64, out: &mut Matrix<f64>) {
        for (j, &dj) in self.dets.iter().enumerate() {
            if let Some((di, sign)) = apply(dj, ops) {
                if let Some(&i) = self.index.get(&di) {
                    out[(i, j)] += coeff * sign;
                }
            }
        }
    }

    fn spin_orbitals(&self, p: usize) -> [usize; 2] {
        [p, self.n + p]
    }

    /// The Hamiltonian matrix, `core + sum h_pq a+_ps a_qs + 1/2 sum (pq|rs) a+_ps a+_rt a_st a_qs`,
    /// with `eri[(p, q, r, s)] = (pq|rs)`.
    pub fn hamiltonian(&self, core: f64, h: &impl MatrixTrait<f64>, eri: &Array4DView<'_, f64>) -> Matrix<f64> {
        let n = self.n;
        let mut hm = Matrix::<f64>::new(self.len(), self.len());
        for i in 0..self.len() {
            hm[(i, i)] = core;
        }
        for p in 0..n {
            for q in 0..n {
                for s in 0..2 {
                    let (ps, qs) = (self.spin_orbitals(p)[s], self.spin_orbitals(q)[s]);
                    self.add_operator(&[Op::Create(ps), Op::Annihilate(qs)], h[(p, q)], &mut hm);
                }
            }
        }
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        let g = eri[(p, q, r, s)];
                        if g == 0.0 {
                            continue;
                        }
                        for sig in 0..2 {
                            for tau in 0..2 {
                                let ops = [
                                    Op::Create(self.spin_orbitals(p)[sig]),
                                    Op::Create(self.spin_orbitals(r)[tau]),
                                    Op::Annihilate(self.spin_orbitals(s)[tau]),
                                    Op::Annihilate(self.spin_orbitals(q)[sig]),
                                ];
                                self.add_operator(&ops, 0.5 * g, &mut hm);
                            }
                        }
                    }
                }
            }
        }
        hm
    }

    /// `<bra| ops |ket>` for vectors over this space's determinants.
    fn element(&self, bra: &[f64], ket: &[f64], ops: &[Op]) -> f64 {
        let mut sum = 0.0;
        for (j, &dj) in self.dets.iter().enumerate() {
            if let Some((di, sign)) = apply(dj, ops) {
                if let Some(&i) = self.index.get(&di) {
                    sum += bra[i] * sign * ket[j];
                }
            }
        }
        sum
    }

    /// `<bra| E^alpha_pq - E^beta_pq |ket>`, literally.
    pub fn spin_rdm1(&self, bra: &[f64], ket: &[f64]) -> Matrix<f64> {
        let n = self.n;
        let mut g = Matrix::<f64>::new(n, n);
        for p in 0..n {
            for q in 0..n {
                let part = |s: usize| self.element(bra, ket, &[Op::Create(self.spin_orbitals(p)[s]), Op::Annihilate(self.spin_orbitals(q)[s])]);
                g[(p, q)] = part(0) - part(1);
            }
        }
        g
    }

    /// `S+ x` (`raise`, `S+ = sum_p a+_pa a_pb`) or `S- x` (`S- = sum_p a+_pb a_pa`), literally, over the determinants
    /// of `target` (the sector with one alpha electron more or fewer); what leaves it is dropped.
    pub fn spin_ladder(&self, x: &[f64], raise: bool, target: &Fci) -> Vec<f64> {
        let n = self.n;
        let mut out = vec![0.0; target.len()];
        for (j, &dj) in self.dets.iter().enumerate() {
            for p in 0..n {
                let ops = if raise { [Op::Create(p), Op::Annihilate(n + p)] } else { [Op::Create(n + p), Op::Annihilate(p)] };
                if let Some((di, sign)) = apply(dj, &ops) {
                    if let Some(i) = target.position(di) {
                        out[i] += sign * x[j];
                    }
                }
            }
        }
        out
    }

    /// The determinants, as spin-orbital strings (alpha orbital p is bit p, beta orbital p bit n + p).
    pub fn determinants(&self) -> &[u64] {
        &self.dets
    }

    /// Spin-summed `gamma_pq = <bra| E_pq |ket>`.
    pub fn rdm1(&self, bra: &[f64], ket: &[f64]) -> Matrix<f64> {
        let n = self.n;
        let mut g = Matrix::<f64>::new(n, n);
        for p in 0..n {
            for q in 0..n {
                g[(p, q)] = (0..2)
                    .map(|s| self.element(bra, ket, &[Op::Create(self.spin_orbitals(p)[s]), Op::Annihilate(self.spin_orbitals(q)[s])]))
                    .sum();
            }
        }
        g
    }

    /// Spin-summed `Gamma[(p, q, r, s)] = <bra| E_pq E_rs - delta_qr E_ps |ket>`.
    pub fn rdm2(&self, bra: &[f64], ket: &[f64]) -> Array4D<f64> {
        let n = self.n;
        let mut g = Array4D::<f64>::new(n, n, n, n);
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        let mut sum = 0.0;
                        for sig in 0..2 {
                            for tau in 0..2 {
                                let ops = [
                                    Op::Create(self.spin_orbitals(p)[sig]),
                                    Op::Create(self.spin_orbitals(r)[tau]),
                                    Op::Annihilate(self.spin_orbitals(s)[tau]),
                                    Op::Annihilate(self.spin_orbitals(q)[sig]),
                                ];
                                sum += self.element(bra, ket, &ops);
                            }
                        }
                        g[(p, q, r, s)] = sum;
                    }
                }
            }
        }
        g
    }

    /// `a_z a_y a_x |c>` for every ordered triple of spin orbitals, as maps over the (N-3)-electron determinants, at
    /// `x + m (y + m z)` (m = 2n spin orbitals).
    fn annihilated3(&self, c: &[f64]) -> Vec<HashMap<u64, f64>> {
        let m = 2 * self.n;
        let mut out = vec![HashMap::new(); m * m * m];
        for z in 0..m {
            for y in 0..m {
                for x in 0..m {
                    let map = &mut out[x + m * (y + m * z)];
                    for (j, &dj) in self.dets.iter().enumerate() {
                        if let Some((d, sign)) = apply(dj, &[Op::Annihilate(z), Op::Annihilate(y), Op::Annihilate(x)]) {
                            *map.entry(d).or_insert(0.0) += sign * c[j];
                        }
                    }
                }
            }
        }
        out
    }

    /// `sum_vw f[(v, w)] sum_sigma a+_{v sigma} a_{w sigma}` on a map over determinants.
    fn one_body_on(&self, f: &impl MatrixTrait<f64>, map: &HashMap<u64, f64>) -> HashMap<u64, f64> {
        let mut out = HashMap::new();
        for (&d, &x) in map {
            for w in 0..self.n {
                for v in 0..self.n {
                    for s in 0..2 {
                        if let Some((target, sign)) = apply(d, &[Op::Create(self.spin_orbitals(v)[s]), Op::Annihilate(self.spin_orbitals(w)[s])]) {
                            *out.entry(target).or_insert(0.0) += f[(v, w)] * sign * x;
                        }
                    }
                }
            }
        }
        out
    }

    /// Spin-summed `<bra| a+_p a+_r a+_t O a_u a_s a_q |ket>` at `(p, q, r, s, t, u)`, as the overlap of `a_t a_r
    /// a_p |bra>` with `O a_u a_s a_q |ket>`: O = 1 gives the normal-ordered 3-RDM, O = sum_vw f_vw E_vw the
    /// Fock-contracted 4-RDM (`CiHamiltonian::rdm3`).
    pub fn rdm3(&self, bra: &[f64], ket: &[f64], f: Option<&impl MatrixTrait<f64>>) -> Array6D<f64> {
        let (n, m) = (self.n, 2 * self.n);
        let left = self.annihilated3(bra);
        let mut right = self.annihilated3(ket);
        if let Some(f) = f {
            right = right.iter().map(|map| self.one_body_on(f, map)).collect();
        }
        let dot = |a: &HashMap<u64, f64>, b: &HashMap<u64, f64>| a.iter().map(|(d, x)| x * b.get(d).unwrap_or(&0.0)).sum::<f64>();
        let mut g = Array6D::<f64>::new(n, n, n, n, n, n);
        for u in 0..n {
            for t in 0..n {
                for s in 0..n {
                    for r in 0..n {
                        for q in 0..n {
                            for p in 0..n {
                                let mut sum = 0.0;
                                for [a, b, c] in (0..8).map(|k| [k & 1, (k >> 1) & 1, k >> 2]) {
                                    let at = |x: usize, y: usize, z: usize| self.spin_orbitals(x)[a] + m * (self.spin_orbitals(y)[b] + m * self.spin_orbitals(z)[c]);
                                    sum += dot(&left[at(p, r, t)], &right[at(q, s, u)]);
                                }
                                g[(p, q, r, s, t, u)] = sum;
                            }
                        }
                    }
                }
            }
        }
        g
    }

    /// `<c| S^2 |c> = |S+ c|^2 + S_z (S_z + 1)`, with `S+ = sum_p a+_pa a_pb` (its image leaves
    /// this M_s sector, hence the map instead of the determinant index).
    pub fn s2(&self, c: &[f64]) -> f64 {
        let n = self.n;
        let mut raised: HashMap<u64, f64> = HashMap::new();
        for (j, &dj) in self.dets.iter().enumerate() {
            for p in 0..n {
                if let Some((di, sign)) = apply(dj, &[Op::Create(p), Op::Annihilate(n + p)]) {
                    *raised.entry(di).or_insert(0.0) += sign * c[j];
                }
            }
        }
        let alpha_mask = (1u64 << n) - 1;
        let d0 = self.dets[0];
        let sz = 0.5 * ((d0 & alpha_mask).count_ones() as f64 - (d0 >> n).count_ones() as f64);
        raised.values().map(|v| v * v).sum::<f64>() + sz * (sz + 1.0)
    }
}

/// The brute-force FCI as a `CiEngine`: a dense Hamiltonian over the determinants, everything on
/// this one process. The oracle the conformance suite checks other engines against, and a
/// stand-in engine for testing drivers (Davidson) without MPI. Tests only, so it allocates
/// freely.
pub struct ReferenceEngine {
    space: CiSpace,
    fci: Fci,
    hamiltonian: Matrix<f64>,
}

impl ReferenceEngine {
    /// The engine for `space`, not yet bound to a Hamiltonian.
    pub fn new(space: &CiSpace) -> ReferenceEngine {
        let fci = Fci::new(space.n_orbitals(), space.n_alpha, space.n_beta, &space.spaces);
        ReferenceEngine { space: space.clone(), fci, hamiltonian: Matrix::new(0, 0) }
    }
}

impl CiEngine for ReferenceEngine {
    type Bound<'s> = ReferenceHamiltonian<'s>;

    fn space(&self) -> &CiSpace {
        &self.space
    }

    fn basis(&self) -> CiBasis {
        CiBasis::Determinants
    }

    fn bind<'s>(&'s mut self, hamiltonian: &'s ActiveHamiltonian<'s>) -> Result<ReferenceHamiltonian<'s>, String> {
        hamiltonian.check(self.space.n_orbitals())?;
        self.hamiltonian = self.fci.hamiltonian(hamiltonian.core, &hamiltonian.h, &hamiltonian.eri);
        Ok(ReferenceHamiltonian { engine: self })
    }
}

/// The reference engine bound to a Hamiltonian (its dense matrix).
pub struct ReferenceHamiltonian<'s> {
    engine: &'s ReferenceEngine,
}

impl ReferenceHamiltonian<'_> {
    /// All eigenvalues (ascending) and eigenvectors (columns) of the Hamiltonian.
    pub fn exact(&self) -> (Vec<f64>, Matrix<f64>) {
        let (values, vectors) = self.engine.hamiltonian.eigenvectors();
        (values.to_vec(), vectors)
    }
}

impl CiHamiltonian for ReferenceHamiltonian<'_> {
    fn space(&self) -> &CiSpace {
        &self.engine.space
    }

    fn basis(&self) -> CiBasis {
        CiBasis::Determinants
    }

    fn dimension(&self) -> usize {
        self.engine.fci.len()
    }

    fn local_dimension(&self) -> usize {
        self.engine.fci.len()
    }

    fn diagonal(&self, out: &mut [f64]) -> Result<(), String> {
        let h = &self.engine.hamiltonian;
        for (i, o) in out.iter_mut().enumerate() {
            *o = h[(i, i)];
        }
        Ok(())
    }

    /// The `size` determinants of lowest diagonal (ties by position), from the dense H.
    fn explicit_subspace(&self, size: usize) -> Result<Option<ExplicitSubspace>, String> {
        let full = &self.engine.hamiltonian;
        let mut order: Vec<usize> = (0..self.engine.fci.len()).collect();
        order.sort_by(|&a, &b| full[(a, a)].total_cmp(&full[(b, b)]).then(a.cmp(&b)));
        order.truncate(size);
        let mut h = Matrix::<f64>::new(order.len(), order.len());
        for (column, &j) in h.iter_col_mut().zip(&order) {
            for (x, &i) in column.iter_mut().zip(&order) {
                *x = full[(i, j)];
            }
        }
        Ok(Some(ExplicitSubspace { h, local: order.into_iter().enumerate().collect() }))
    }

    fn sigma(&self, c: &CiVectors, columns: Range<usize>, out: &mut CiVectors) -> Result<(), String> {
        let h = &self.engine.hamiltonian;
        let d = h.rows();
        for k in columns {
            let s: Vec<f64> = (0..d).map(|i| (0..d).map(|j| h[(i, j)] * c.col(k)[j]).sum()).collect();
            out.col_mut(k).copy_from_slice(&s);
        }
        Ok(())
    }

    fn rdm12(&self, bra: &[f64], ket: &[f64], gamma: &mut MatrixViewMut<'_, f64>, big_gamma: Option<&mut Array4DViewMut<'_, f64>>) -> Result<(), String> {
        gamma.get_data_mut().copy_from_slice(self.engine.fci.rdm1(bra, ket).get_data());
        if let Some(g) = big_gamma {
            g.get_data_mut().copy_from_slice(self.engine.fci.rdm2(bra, ket).get_data());
        }
        Ok(())
    }

    fn s2(&self, c: &[f64]) -> Result<f64, String> {
        Ok(self.engine.fci.s2(c))
    }

    /// Literally (`Fci::rdm3`), for any GAS space: what the engines' CAS-only algorithm is checked against.
    fn rdm3(
        &self,
        bra: &[f64],
        ket: &[f64],
        _arena: &Arena<'_>,
        gamma3: &mut Array6DViewMut<'_, f64>,
        fock: Option<(&MatrixView<'_, f64>, &mut Array6DViewMut<'_, f64>)>,
    ) -> Result<(), String> {
        let fci = &self.engine.fci;
        gamma3.get_data_mut().copy_from_slice(fci.rdm3(bra, ket, None::<&Matrix<f64>>).get_data());
        if let Some((f, out)) = fock {
            out.get_data_mut().copy_from_slice(fci.rdm3(bra, ket, Some(f)).get_data());
        }
        Ok(())
    }

    /// The literal E_pq (`Fci::excite`): GAS spaces too (`excite` drops what leaves the space).
    fn singles(&self, x: &[f64], _arena: &Arena<'_>, out: &mut [f64]) -> Result<(), String> {
        let (n, d) = (self.engine.space.n_orbitals(), self.engine.fci.len());
        if x.len() != d || out.len() != n * n * d {
            return Err(format!("singles: a vector of {d} and room for {}, {} and {} given", n * n * d, x.len(), out.len()));
        }
        for q in 0..n {
            for p in 0..n {
                out[(p + n * q) * d..(p + n * q + 1) * d].copy_from_slice(&self.engine.fci.excite(p, q, x));
            }
        }
        Ok(())
    }

    fn singles_scratch_bytes(&self) -> usize {
        0
    }

    fn singles_of(&self, x: &[f64], pairs: &[usize], _arena: &Arena<'_>, out: &mut [f64]) -> Result<(), String> {
        let (n, d) = (self.engine.space.n_orbitals(), self.engine.fci.len());
        if x.len() != d || out.len() != pairs.len() * d {
            return Err(format!("singles: a vector of {d} and room for {}, {} and {} given", pairs.len() * d, x.len(), out.len()));
        }
        for (column, &pq) in out.chunks_exact_mut(d.max(1)).zip(pairs) {
            column.copy_from_slice(&self.engine.fci.excite(pq % n, pq / n, x));
        }
        Ok(())
    }

    fn singles_of_scratch_bytes(&self, _count: usize) -> usize {
        0
    }

    fn rdm3_scratch_bytes(&self, _transition: bool, _fock: bool, _batch: usize) -> usize {
        0
    }

    fn spin_density(&self, bra: &[f64], ket: &[f64], out: &mut MatrixViewMut<'_, f64>) -> Result<(), String> {
        out.get_data_mut().copy_from_slice(self.engine.fci.spin_rdm1(bra, ket).get_data());
        Ok(())
    }

    fn basis_keys(&self, out: &mut [u64]) -> Result<(), String> {
        let n = self.engine.fci.n;
        let mask = (1u64 << n) - 1;
        for (slot, &det) in out.chunks_exact_mut(3).zip(self.engine.fci.determinants()) {
            slot.copy_from_slice(&[det & mask, det >> n, 0]);
        }
        Ok(())
    }

    fn leading(&self, c: &[f64], count: usize) -> Result<Vec<crate::Contribution>, String> {
        let n = self.engine.fci.n;
        let mask = (1u64 << n) - 1;
        let mut largest = crate::leading::Largest::new(count);
        for (&coefficient, &det) in c.iter().zip(self.engine.fci.determinants()) {
            largest.offer(crate::leading::Entry { coefficient, id: [det & mask, det >> n, 0] });
        }
        largest.over_ranks(self, |id| crate::leading::determinant_label(n, id[0], id[1]))
    }

    fn rank(&self) -> usize {
        0
    }

    fn ranks(&self) -> usize {
        1
    }

    fn sum_over_ranks(&self, _values: &mut [f64]) -> Result<(), String> {
        Ok(())
    }

    fn gather_from_ranks(&self, local: &[f64], out: &mut [f64]) -> Result<(), String> {
        out[..local.len()].copy_from_slice(local);
        Ok(())
    }
}
