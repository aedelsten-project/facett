// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The ion's basis as the spherical average needs it: per l its primitive exponents, and per basis function its l,
// its radial index (which exponent) and its component.

use aedelsten::AedelstenContext;

use crate::error::AimpError;

/// An uncontracted basis of spherical functions on one centre. Each basis function is one normalized primitive
/// `r^l exp(-z r^2) Y_lm`; the orbital coefficients are on these.
#[derive(Clone, Debug)]
pub struct IonBasis {
    /// Per l (the index): the exponents, in the order of the basis' shells of that l.
    exponents: Vec<Vec<f64>>,
    /// Per basis function, in the basis order: l, the radial index into `exponents[l]`, the component `m + l`.
    functions: Vec<BasisFunction>,
}

/// One basis function: its l, its radial index into `IonBasis::exponents(l)`, its component `m + l`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BasisFunction {
    /// The angular momentum.
    pub l: usize,
    /// The radial index, which exponent of that l.
    pub radial: usize,
    /// The component, `m + l`.
    pub component: usize,
}

impl IonBasis {
    /// The basis of `ctx`, which must be built uncontracted (`ContractionType::Primitive`) on one centre, with
    /// spherical shells from d on.
    pub fn from_context(ctx: &AedelstenContext) -> Result<IonBasis, AimpError> {
        let mut ids = vec![aedelsten::BasisFunctionId::default(); ctx.get_n_cont()];
        ctx.get_basis_function_ids(&mut ids)?;
        let n_rows = ctx.get_n_primitive_rows();
        let mut primitive_ids = vec![aedelsten::PrimitiveId { centre: 0, l: 0, shell: 0 }; n_rows];
        ctx.get_primitive_ids(&mut primitive_ids)?;
        let mut primitives = vec![aedelsten::Primitive { exponent: 0.0, coefficient: 0.0 }; n_rows];
        ctx.get_primitives(&mut primitives)?;

        // Per l and shell (1-based in the ids): its exponent, and how many primitive rows it has.
        let mut exponents: Vec<Vec<f64>> = Vec::new();
        let mut rows: Vec<Vec<usize>> = Vec::new();
        for (id, primitive) in primitive_ids.iter().zip(primitives.iter()) {
            if id.centre != 1 {
                return Err(AimpError::NotSingleCentre);
            }
            if exponents.len() <= id.l {
                exponents.resize(id.l + 1, Vec::new());
                rows.resize(id.l + 1, Vec::new());
            }
            if exponents[id.l].len() < id.shell {
                exponents[id.l].resize(id.shell, 0.0);
                rows[id.l].resize(id.shell, 0);
            }
            exponents[id.l][id.shell - 1] = primitive.exponent;
            rows[id.l][id.shell - 1] += 1;
        }
        for (l, counts) in rows.iter().enumerate() {
            if let Some(shell) = counts.iter().position(|&n| n != 1) {
                return Err(AimpError::Contracted { l, shell: shell + 1 });
            }
        }

        let mut functions = Vec::with_capacity(ids.len());
        for id in ids.iter() {
            if id.get_centre() != 1 {
                return Err(AimpError::NotSingleCentre);
            }
            // Ädelsten gives s and p shells in Cartesian form (p as l = -1): for these the Cartesian and spherical
            // functions are the same, the three p components labelled m = -1, 0, 1. From d on they differ.
            let l = match id.get_l() {
                l if l >= 0 => l as usize,
                -1 => 1,
                l => return Err(AimpError::CartesianShell(l)),
            };
            functions.push(BasisFunction { l, radial: id.get_shell() - 1, component: (id.get_m() + l as i32) as usize });
        }
        Ok(IonBasis { exponents, functions })
    }

    /// A basis from its exponents per l, the functions ordered by l, then exponent, then component.
    pub fn from_exponents(exponents: Vec<Vec<f64>>) -> IonBasis {
        let mut functions = Vec::new();
        for (l, shell) in exponents.iter().enumerate() {
            for radial in 0..shell.len() {
                for component in 0..2 * l + 1 {
                    functions.push(BasisFunction { l, radial, component });
                }
            }
        }
        IonBasis { exponents, functions }
    }

    /// The number of basis functions.
    pub fn n_functions(&self) -> usize {
        self.functions.len()
    }

    /// The highest l with functions, plus one.
    pub fn n_l(&self) -> usize {
        self.exponents.len()
    }

    /// The exponents of l, in the order of the basis' shells of that l.
    pub fn exponents(&self, l: usize) -> &[f64] {
        &self.exponents[l]
    }

    /// The basis functions, in the basis order.
    pub fn functions(&self) -> &[BasisFunction] {
        &self.functions
    }
}

/// The overlap of two normalized primitives `r^l exp(-a r^2) Y_lm` and `r^l exp(-b r^2) Y_lm` on one centre.
pub fn primitive_overlap(a: f64, b: f64, l: usize) -> f64 {
    (2.0 * (a * b).sqrt() / (a + b)).powf(l as f64 + 1.5)
}
