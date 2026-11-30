// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Property integrals in the X2C picture: an operator X becomes, in the two-component picture of the spin-free
// decoupling,
//
//   X_2c = U_L^T X U_L + U_S^T [(sigma.p) X (sigma.p)] U_S,   (sigma.p) X (sigma.p) = p.Xp + i sigma.(pX x p),
//
// U_S with the 1/2c kinetic balance folded in (so the 1/4c^2 is there). The scalar part is a spin-free correction to
// the plain operator; the spin part is a triplet one-electron operator, as the spin-orbit operator is for X = V. The
// first integral pass frees the primitive basis (cheap to regenerate): a property pass sets it up again, has the
// library fold the operator through the decoupling transforms the context keeps, and frees it.

use aedelsten::arrays::array3d::{Array3D, Array3DTrait, Array3DTraitMut};
use aedelsten::arrays::matrix::{Matrix, MatrixTrait, MatrixTraitMut};
use aedelsten::{AedelstenContext, AedelstenError, MomentOrigin};

/// The electronic position operator `r` (about the origin) in the X2C picture, contracted: `r_x,2c = scalar[x] (x) 1 +
/// i sum_k sigma_k (x) spin[x][k]`, `scalar[x]` symmetric, `spin[x][k]` antisymmetric (the convention of
/// `IntegralInput::spin_orbit`). Persistent, `12 n^2`.
pub struct PictureChangedPosition {
    /// The scalar parts, x, y, z.
    pub scalar: [Matrix<f64>; 3],
    /// The spin parts, `spin[x][k]` the k-th spin component of r_x.
    pub spin: [[Matrix<f64>; 3]; 3],
}

/// `r` in the X2C picture (`PictureChangedPosition`), for a context whose X2C decoupling is resident: the primitive
/// basis set up again (`overlap_threshold`, the run's), the library's picture-changed operator (scalar and spin parts,
/// contracted), the primitive basis freed again. One-shot.
pub fn picture_changed_position(ctx: &mut AedelstenContext, overlap_threshold: Option<f64>) -> Result<PictureChangedPosition, AedelstenError> {
    if !ctx.has_picture_change() {
        return Err(AedelstenError::StringError("picture-changed properties need the X2C decoupling (--x2c)".to_string()));
    }
    ctx.set_primitive_shell_pairs(overlap_threshold)?;
    let result = (|| {
        let m = ctx.get_n_cont();
        let operator = ctx.get_moment_operator(MomentOrigin::new([0.0; 3], 1));
        let (mut scalar, mut spin) = (Array3D::<f64>::new(m, m, 3), Array3D::<f64>::new(m, m, 9));
        ctx.compute_picture_changed_one_electron_operator(operator, true, scalar.get_data_mut(), spin.get_data_mut())?;
        // Plane x of `scalar`; plane 3x + k of `spin`, the k-th spin component of r_x.
        let plane = |planes: &Array3D<f64>, k: usize| {
            let mut out = Matrix::<f64>::new(m, m);
            out.get_data_mut().copy_from_slice(planes.view_sub_matrix(k).get_data());
            out
        };
        Ok(PictureChangedPosition {
            scalar: std::array::from_fn(|x| plane(&scalar, x)),
            spin: std::array::from_fn(|x| std::array::from_fn(|k| plane(&spin, 3 * x + k))),
        })
    })();
    ctx.free_primitive_shell_pairs();
    ctx.free_primitive_shells();
    ctx.free_contraction_matrix();
    result
}
