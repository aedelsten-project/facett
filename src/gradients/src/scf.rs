// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The nuclear gradient of a converged Hartree-Fock or Kohn-Sham reference, restricted or unrestricted, with the QM
// region in a fixed environment (P. Pulay, Mol. Phys. 17, 197 (1969)):
//
//   dE/dX = E_nn^X + E_n,env^X + tr(D h^X) + 1/2 sum_terms (ERI)^X - tr(W S^X) + E_ind^X + E_xc^X
//
// D the total density, W = sum_i n_i eps_i c_i c_i^T the energy-weighted density of the canonical orbitals (their
// energies those of the converged Fock matrix, the induction operator included), h^X the derivatives of every
// one-electron operator the energy has (kinetic, nuclear attraction, core AIMPs, embedding AIMPs, the environment's
// multipoles), E_n,env the QM nuclei in the embedding AIMPs and multipoles. The environment does not move: its
// operators are differentiated with respect to the basis centres only. The induction energy is variational in the
// dipoles, so its derivative is taken at the converged dipoles. Kohn-Sham: the exact exchange scaled as the SCF scales
// it (a range-separated functional's as c_short times the full-range operator plus c_long - c_short times the
// long-range one), and E_xc^X on the SCF's grid (the xc crate). X2C: the one-electron Hamiltonian's derivative with the
// decoupling held at the current geometry (U_L, U_S fixed, the primitive T, V and p.Vp differentiated), which leaves
// out only the decoupling's own response (L. Cheng, J. Gauss, J. Chem. Phys. 135, 084114 (2011)); the overlap of the
// Pulay term is the contracted one, as without X2C. Each term fills a (3, n_centres) matrix; frozen centres
// are skipped by the library's terms and zeroed in the exchange-correlation one, frozen components zeroed by the
// caller.

use aedelsten::arrays::matrix::{Matrix, MatrixMathMut, MatrixTrait, MatrixTraitMut};
use aedelsten::{AedelstenContext, AedelstenError, ERIRangeOperator, OneElectronOperator, TwoElectronTerm, TwoElectronTermKind};
use orbitals::SpinOrbitals;

use xc::{ExchangeMixing, GridSpec, XcDensities, XcSelection};

use crate::frozen::FrozenCoordinates;

/// What the X2C Hamiltonian of a reference holds: its decoupling is held at the current geometry for the gradient
/// (the transforms' own response left out), and the external multipoles and the embedding AIMPs' Coulomb part are in
/// the transformation or not.
#[derive(Debug, Clone, Copy)]
pub struct X2cGradient {
    /// The external multipoles are in the transformation.
    pub multipoles_in_transformation: bool,
    /// The embedding AIMPs' Coulomb part is in the transformation.
    pub embedding_aimps_in_transformation: bool,
}

/// The functional of a Kohn-Sham reference and the grid its SCF integrated it on.
pub struct KohnSham<'a> {
    /// The functional.
    pub selection: &'a XcSelection,
    /// The grid the SCF integrated it on.
    pub grid: GridSpec,
}

/// The orbitals of a converged SCF: one set (restricted, occupations up to 2) or one per spin.
pub struct ScfReference<'a> {
    /// The orbitals, alpha or restricted.
    pub alpha: &'a SpinOrbitals,
    /// The beta orbitals of an unrestricted reference.
    pub beta: Option<&'a SpinOrbitals>,
}

/// One term of the gradient, a `(3, n_centres)` matrix, and its name for the report.
pub struct Contribution {
    /// The term's name, for the report.
    pub name: &'static str,
    /// Its gradient, `(3, n_centres)`.
    pub gradient: Matrix<f64>,
}

/// The gradient, `(3, n_centres)` in Eh/bohr, and the terms it is the sum of.
pub struct ScfGradient {
    /// The sum of the terms.
    pub total: Matrix<f64>,
    /// The terms.
    pub contributions: Vec<Contribution>,
}

/// The gradient of `reference` with respect to the gradient centres (`get_n_gradient_centres`), the frozen ones'
/// columns zero and their work skipped. `pairwise_threshold` screens the ERI derivative walk (`set_eri_data` done by
/// the caller, at the screening the SCF had; with a range-separated functional, the long-range ERIs too). Hartree-Fock
/// with `kohn_sham` `None`. With `x2c` the one-electron Hamiltonian is X2C's with its decoupling held (the library's
/// X2C frozen densities, held for the call and freed after it; the primitive pairs set up by the caller): its kinetic
/// part and the part of each potential in the transformation (the nuclear attraction, and the multipoles' operator and
/// the embedding AIMPs' Coulomb operator when they are in it), in place of the plain kinetic and nuclear attraction
/// terms. Anything not in the energy above is refused. Collective under MPI: every rank gets the whole gradient.
pub fn scf_gradient(
    ctx: &mut AedelstenContext,
    reference: &ScfReference<'_>,
    frozen: &FrozenCoordinates,
    pairwise_threshold: Option<f64>,
    kohn_sham: Option<&KohnSham<'_>>,
    x2c: Option<X2cGradient>,
) -> Result<ScfGradient, String> {
    if ctx.has_picture_change() != x2c.is_some() {
        return Err(format!("the gradient was asked for {} Hamiltonian, the context has {}", if x2c.is_some() { "an X2C" } else { "a non-relativistic" }, if ctx.has_picture_change() { "X2C's" } else { "none" }));
    }
    let n_centres = ctx.get_n_gradient_centres();
    if frozen.n_centres() != n_centres {
        return Err(format!("frozen coordinates for {} centres, the gradient has {n_centres}", frozen.n_centres()));
    }
    let n = ctx.get_n_cont();

    // The densities: total, per spin (unrestricted), and the energy-weighted one.
    let alpha = weighted_density(reference.alpha, |occupation, _| occupation);
    let beta = reference.beta.map(|set| weighted_density(set, |occupation, _| occupation));
    let mut total = alpha.clone();
    let mut energy_weighted = weighted_density(reference.alpha, |occupation, energy| -occupation * energy);
    if let (Some(beta_density), Some(beta_set)) = (&beta, reference.beta) {
        total.add_in_place(beta_density);
        energy_weighted.add_in_place(&weighted_density(beta_set, |occupation, energy| -occupation * energy));
    }
    if total.rows() != n {
        return Err(format!("orbitals over {} functions, the basis has {n}", total.rows()));
    }
    let densities = Densities { alpha, beta, total, energy_weighted };

    if x2c.is_some() {
        ctx.set_x2c_frozen_density(densities.total.get_data()).map_err(|e| e.to_string())?;
    }
    let gradient = gradient_terms(ctx, &densities, &frozen.active_centres(), pairwise_threshold, kohn_sham, x2c);
    if x2c.is_some() {
        ctx.free_x2c_frozen_density();
    }
    gradient
}

/// The densities of an SCF reference: per spin (`beta` only unrestricted), the total and the energy-weighted one.
struct Densities {
    alpha: Matrix<f64>,
    beta: Option<Matrix<f64>>,
    total: Matrix<f64>,
    energy_weighted: Matrix<f64>,
}

/// The terms of `scf_gradient` and their sum, the X2C frozen densities held if `x2c`.
fn gradient_terms(
    ctx: &AedelstenContext,
    densities: &Densities,
    active: &[bool],
    pairwise_threshold: Option<f64>,
    kohn_sham: Option<&KohnSham<'_>>,
    x2c: Option<X2cGradient>,
) -> Result<ScfGradient, String> {
    let Densities { alpha, beta, total, energy_weighted } = densities;
    let n_centres = ctx.get_n_gradient_centres();
    let n = ctx.get_n_cont();
    let mask = Some(active);
    let e = |e: AedelstenError| e.to_string();
    let mut contributions = Vec::new();
    let mut term = |name: &'static str, fill: &mut dyn FnMut(&mut [f64]) -> Result<(), AedelstenError>| -> Result<(), String> {
        let mut gradient = Matrix::<f64>::new(3, n_centres);
        report::timed(name, || fill(gradient.get_data_mut())).map_err(e)?;
        contributions.push(Contribution { name, gradient });
        Ok(())
    };
    // `sum` of several calls into one term.
    let summed = |calls: &mut [&mut dyn FnMut(&mut [f64]) -> Result<(), AedelstenError>], out: &mut [f64]| -> Result<(), AedelstenError> {
        let mut part = vec![0.0; out.len()];
        out.fill(0.0);
        for call in calls.iter_mut() {
            call(&mut part)?;
            aedelsten::arrays::vector_math::add_in_place(out, &part);
        }
        Ok(())
    };
    let d = total.get_data();

    term(phases::NUCLEAR_REPULSION, &mut |g| ctx.compute_nuclear_repulsion_gradient(g, mask))?;
    let multipoles_in_x2c = x2c.is_some_and(|x| x.multipoles_in_transformation);
    let aimps_in_x2c = x2c.is_some_and(|x| x.embedding_aimps_in_transformation) && ctx.has_embedding_aimp();
    match x2c {
        Some(_) => {
            term(phases::X2C_KINETIC, &mut |g| ctx.compute_x2c_frozen_kinetic_gradient(g, mask))?;
            term(phases::X2C_NUCLEAR_ATTRACTION, &mut |g| ctx.compute_x2c_frozen_potential_gradient(g, ctx.get_nuclear_attraction_operator(), mask))?;
        }
        None => {
            term(phases::KINETIC, &mut |g| ctx.compute_one_electron_gradient(g, d, OneElectronOperator::kinetic(), mask))?;
            term(phases::NUCLEAR_ATTRACTION, &mut |g| ctx.compute_one_electron_gradient(g, d, ctx.get_nuclear_attraction_operator(), mask))?;
        }
    }
    if ctx.has_core_aimp() {
        term(phases::CORE_AIMPS, &mut |g| {
            summed(
                &mut [
                    &mut |p: &mut [f64]| ctx.compute_one_electron_gradient(p, d, ctx.get_core_aimp_coulomb_operator()?, mask),
                    &mut |p: &mut [f64]| ctx.compute_one_electron_gradient(p, d, ctx.get_core_aimp_exchange_operator()?, mask),
                ],
                g,
            )
        })?;
    }
    // The embedding AIMPs' Coulomb part takes the X2C densities when it is in the transformation.
    if ctx.has_embedding_aimp() && aimps_in_x2c {
        term(phases::EMBEDDING_AIMPS, &mut |g| {
            summed(
                &mut [
                    &mut |p: &mut [f64]| ctx.compute_nuclear_aimp_embedding_gradient(p, mask),
                    &mut |p: &mut [f64]| ctx.compute_x2c_frozen_potential_gradient(p, ctx.get_embedding_aimp_coulomb_operator()?, mask),
                    &mut |p: &mut [f64]| ctx.compute_one_electron_gradient(p, d, ctx.get_embedding_aimp_exchange_operator()?, mask),
                ],
                g,
            )
        })?;
    } else if ctx.has_embedding_aimp() {
        term(phases::EMBEDDING_AIMPS, &mut |g| {
            summed(
                &mut [
                    &mut |p: &mut [f64]| ctx.compute_nuclear_aimp_embedding_gradient(p, mask),
                    &mut |p: &mut [f64]| ctx.compute_one_electron_gradient(p, d, ctx.get_embedding_aimp_coulomb_operator()?, mask),
                    &mut |p: &mut [f64]| ctx.compute_one_electron_gradient(p, d, ctx.get_embedding_aimp_exchange_operator()?, mask),
                ],
                g,
            )
        })?;
    }
    // The multipoles' operator takes the X2C densities when they are in the transformation.
    if ctx.has_external_multipoles() && multipoles_in_x2c {
        term(phases::MULTIPOLES, &mut |g| {
            summed(
                &mut [
                    &mut |p: &mut [f64]| ctx.compute_nuclear_multipole_interaction_gradient(p, mask),
                    &mut |p: &mut [f64]| ctx.compute_x2c_frozen_potential_gradient(p, ctx.get_external_multipole_operator()?, mask),
                ],
                g,
            )
        })?;
    } else if ctx.has_external_multipoles() {
        term(phases::MULTIPOLES, &mut |g| {
            summed(
                &mut [
                    &mut |p: &mut [f64]| ctx.compute_nuclear_multipole_interaction_gradient(p, mask),
                    &mut |p: &mut [f64]| ctx.compute_one_electron_gradient(p, d, ctx.get_external_multipole_operator()?, mask),
                ],
                g,
            )
        })?;
    }
    // -tr(W S^X): the overlap's gradient contracted with -W.
    let w = energy_weighted.get_data();
    term(phases::OVERLAP, &mut |g| ctx.compute_one_electron_gradient(g, w, OneElectronOperator::overlap(), mask))?;

    // E_2e = 1/2 sum_terms coeff W (ab|cd): restricted J - c K/2 of the total density, unrestricted J of the total and
    // c K of each spin's; c the exact exchange's coefficient, of the full-range operator, and of the long-range one
    // for a range-separated functional.
    let mixing = match kohn_sham {
        None => ExchangeMixing::Global(1.0),
        Some(ks) => ks.selection.exchange_mixing()?,
    };
    let (full_range, long_range) = match mixing {
        ExchangeMixing::Global(c) => (c, None),
        ExchangeMixing::RangeSeparated { omega, coeff_long, coeff_short } => (coeff_short, Some((omega, coeff_long - coeff_short))),
    };
    let exchange = |c: f64| -> Vec<TwoElectronTerm<'_>> {
        if c == 0.0 {
            return Vec::new();
        }
        match &beta {
            None => vec![TwoElectronTerm { kind: TwoElectronTermKind::Exchange, left: d, right: d, coeff: -0.5 * c }],
            Some(beta_density) => vec![
                TwoElectronTerm { kind: TwoElectronTermKind::Exchange, left: alpha.get_data(), right: alpha.get_data(), coeff: -c },
                TwoElectronTerm { kind: TwoElectronTermKind::Exchange, left: beta_density.get_data(), right: beta_density.get_data(), coeff: -c },
            ],
        }
    };
    let mut terms = vec![TwoElectronTerm { kind: TwoElectronTermKind::Coulomb, left: d, right: d, coeff: 1.0 }];
    terms.extend(exchange(full_range));
    term(phases::TWO_ELECTRON, &mut |g| ctx.compute_two_electron_gradient(g, &terms, ERIRangeOperator::FullRange, pairwise_threshold, mask))?;
    if let Some((omega, c)) = long_range {
        let terms = exchange(c);
        if !terms.is_empty() {
            term(phases::LONG_RANGE_EXCHANGE, &mut |g| {
                ctx.compute_two_electron_gradient(g, &terms, ERIRangeOperator::LongRange { omega }, pairwise_threshold, mask)
            })?;
        }
    }

    // The dipoles of the converged density, then their derivative at fixed dipoles.
    if ctx.has_polarization() {
        let mut v_ind = Matrix::<f64>::new(n, n);
        term(phases::INDUCTION, &mut |g| {
            ctx.compute_induction(d, v_ind.get_data_mut())?;
            ctx.compute_induction_gradient(g, d, mask)
        })?;
    }

    // E_xc at the converged densities on the SCF's grid, the frozen centres' columns zeroed (the grid's work is
    // shared by every centre).
    if let Some(ks) = kohn_sham {
        let densities = match &beta {
            None => XcDensities::Restricted(&total),
            Some(beta_density) => XcDensities::Unrestricted { alpha: &alpha, beta: beta_density },
        };
        let mut xc = xc::nuclear_gradient(ctx, ks.selection, ks.grid, densities)?.gradient;
        for (column, &moving) in xc.iter_col_mut().zip(active) {
            if !moving {
                column.fill(0.0);
            }
        }
        contributions.push(Contribution { name: phases::EXCHANGE_CORRELATION, gradient: xc });
    }

    let mut sum = Matrix::<f64>::new(3, n_centres);
    for contribution in &contributions {
        sum.add_in_place(&contribution.gradient);
    }
    crate::citations::scf_gradient();
    Ok(ScfGradient { total: sum, contributions })
}

/// `C diag(w) C^T` over the orbitals with a nonzero occupation, `w = weight(occupation, energy)`.
fn weighted_density(set: &SpinOrbitals, weight: impl Fn(f64, f64) -> f64) -> Matrix<f64> {
    let (n, m) = (set.orbitals.rows(), set.orbitals.cols());
    let weights: Vec<f64> = set.occupations.iter().zip(set.energies.iter()).map(|(&o, &eps)| if o != 0.0 { weight(o, eps) } else { 0.0 }).collect();
    let mut scaled = Matrix::<f64>::new(n, m);
    let mut transposed = Matrix::<f64>::new(m, n);
    let mut density = Matrix::<f64>::new(n, n);
    orbitals::density_from_coefficients_into(&set.orbitals, &weights, &mut scaled, &mut transposed, &mut density);
    density
}

/// The spans of the gradient's terms.
pub mod phases {
    pub const NUCLEAR_REPULSION: &str = "Gradient: nuclear repulsion";
    pub const KINETIC: &str = "Gradient: kinetic energy";
    pub const NUCLEAR_ATTRACTION: &str = "Gradient: nuclear attraction";
    pub const X2C_KINETIC: &str = "Gradient: X2C kinetic energy (decoupling held)";
    pub const X2C_NUCLEAR_ATTRACTION: &str = "Gradient: X2C nuclear attraction (decoupling held)";
    pub const CORE_AIMPS: &str = "Gradient: core AIMPs";
    pub const EMBEDDING_AIMPS: &str = "Gradient: embedding AIMPs";
    pub const MULTIPOLES: &str = "Gradient: multipoles";
    pub const OVERLAP: &str = "Gradient: overlap (Pulay)";
    pub const TWO_ELECTRON: &str = "Gradient: two-electron";
    pub const LONG_RANGE_EXCHANGE: &str = "Gradient: long-range exchange";
    pub const EXCHANGE_CORRELATION: &str = xc::XC_GRADIENT_SPAN;
    pub const INDUCTION: &str = "Gradient: induction";
}
