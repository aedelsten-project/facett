// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The 3-RDM and the Fock-contracted 4-RDM from products of generators to normal order (the engines return normal order,
// with a general Fock matrix). Engine-independent algebra on dense arrays, O(N^7) at most: negligible next to building
// the products.
//
// A product of spin-summed generators `E_pq = sum_sigma a+_{p sigma} a_{q sigma}` is its normal-ordered part plus every
// way of contracting the annihilator of one generator with the creator of a later one (`delta_{q_i p_j}`, i < j, each
// annihilator and each creator in at most one contraction), a contraction merging the two generators into one pair:
//
//   E_pq E_rs       = e(pq,rs) + d_qr E_ps
//   E_pq E_rs E_tu  = e(pq,rs,tu) + D[e2, E](pqrstu),
//   D[x4, x2](pqrstu) = d_qr x4(ps,tu) + d_qt x4(pu,rs) + d_st x4(pq,ru) + d_qr d_st x2(pu),
//
// with e the normal-ordered strings: e(pq,rs) = sum a+_p a+_r a_s a_q (`rdm12`'s Gamma), e(pq,rs,tu) = sum a+_p a+_r
// a+_t a_u a_s a_q, a pair being the creator and annihilator of one spin sum. Exchanging two pairs exchanges two
// creators and two annihilators, so the normal-ordered densities (transition ones too) are symmetric under it; the
// formulas below use that.
//
// The Fock-contracted 4-RDM comes from F E_pq E_rs E_tu with F = sum_vw f_vw E_vw: its fifteen terms (no
// contraction, six single, seven double, one triple) group as
//
//   <F E_pq E_rs E_tu> = F4 + C[f, Gamma3] + D[F3 + A + A^swap, F2 + f^T gamma](pqrstu),
//   F4(pq,rs,tu) = sum_vw f_vw e(pq,rs,tu,vw),  F3(pq,rs) = sum_vw f_vw Gamma3(vw,pq,rs),  F2(pq) = sum_vw f_vw Gamma2(vw,pq),
//   C[f, G](pqrstu) = sum_v (f_vp G(vq,rs,tu) + f_vr G(pq,vs,tu) + f_vt G(pq,rs,vu)),
//   A(ab,cd) = sum_v f_va Gamma2(vb,cd),  A^swap(ab,cd) = A(cd,ab),
//
// the contractions of F's annihilator with a later creator giving C (alone) and A (with one more), those of later
// generators among themselves the same pattern D as for the 3-RDM. Both conversions are checked against literal
// spin-orbital operator strings (the reference engine) in the conformance suite.

use aedelsten::arrays::array3d::{Array3DTrait, Array3DTraitMut};
use aedelsten::arrays::array4d::{Array4DTrait, Array4DTraitMut, Array4DView, Array4DViewMut};
use aedelsten::arrays::array6d::{Array6DTrait, Array6DTraitMut, Array6DView, Array6DViewMut};
use aedelsten::arrays::matrix::{ColumnFactor, Factor, MatrixTrait, MatrixTraitMut, MatrixView, MatrixViewMut};
use aedelsten::arrays::vector_math;
use aedelsten::arrays::scratch::{Arena, ArenaError};

/// `out -= D[x4, x2]` (module comment), along contiguous fibres of the first index.
fn subtract_contractions(out: &mut Array6DViewMut<'_, f64>, x4: &Array4DView<'_, f64>, x2: &MatrixView<'_, f64>) {
    let n = x2.rows();
    for u in 0..n {
        for t in 0..n {
            for s in 0..n {
                for q in 0..n {
                    // d_qr x4(ps,tu)
                    vector_math::subtract_in_place(out.get_fibre_mut((q, q, s, t, u)), x4.get_fibre((s, t, u)));
                }
            }
        }
        for s in 0..n {
            for r in 0..n {
                for q in 0..n {
                    // d_qt x4(pu,rs)
                    vector_math::subtract_in_place(out.get_fibre_mut((q, r, s, q, u)), x4.get_fibre((u, r, s)));
                }
            }
        }
        for s in 0..n {
            for r in 0..n {
                for q in 0..n {
                    // d_st x4(pq,ru)
                    vector_math::subtract_in_place(out.get_fibre_mut((q, r, s, s, u)), x4.get_fibre((q, r, u)));
                }
            }
            for q in 0..n {
                // d_qr d_st x2(pu)
                vector_math::subtract_in_place(out.get_fibre_mut((q, q, s, s, u)), x2.get_col(u));
            }
        }
    }
}

/// `<E_pq E_rs E_tu>` in `products` becomes the normal-ordered 3-RDM `Gamma3(pq,rs,tu)`, in place, given the
/// normal-ordered 2-RDM and the 1-RDM of the same bra and ket.
pub fn gamma3_from_products(products: &mut Array6DViewMut<'_, f64>, gamma2: &Array4DView<'_, f64>, gamma1: &MatrixView<'_, f64>) {
    subtract_contractions(products, gamma2, gamma1);
}

/// `<F E_pq E_rs E_tu>` in `products` (F = sum_vw f_vw E_vw) becomes the Fock-contracted 4-RDM `F4(pq,rs,tu) = sum_vw
/// f_vw Gamma4(pq,rs,tu,vw)`, in place, given the normal-ordered 3-, 2- and 1-RDM of the same bra and ket. Scratch
/// (2 n^4 + n^2 doubles) from `arena`.
pub fn fock4_from_products(
    products: &mut Array6DViewMut<'_, f64>,
    f: &MatrixView<'_, f64>,
    gamma3: &Array6DView<'_, f64>,
    gamma2: &Array4DView<'_, f64>,
    gamma1: &MatrixView<'_, f64>,
    arena: &Arena<'_>,
) -> Result<(), ArenaError> {
    let n = f.rows();

    // C[f, Gamma3]: f contracted into the first, third and fifth slot.
    f.view_transposed().matmul_scaled_prealloc(&gamma3.view_as_matrix((1, 5)), &mut products.view_as_matrix_mut((1, 5)), -1.0, 1.0);
    for (mut out, g) in products.view_as_array3d_mut((2, 1, 3)).iter_mut().zip(gamma3.view_as_array3d((2, 1, 3)).iter()) {
        g.matmul_scaled_prealloc(f, &mut out, -1.0, 1.0);
    }
    for (mut out, g) in products.view_as_array3d_mut((4, 1, 1)).iter_mut().zip(gamma3.view_as_array3d((4, 1, 1)).iter()) {
        g.matmul_scaled_prealloc(f, &mut out, -1.0, 1.0);
    }

    // x4 = F3 + A + A^swap; A^swap is A's transpose as an n^2 x n^2 matrix.
    let mut a = Array4DViewMut::<f64>::from_arena(n, n, n, n, arena)?;
    f.view_transposed().matmul_prealloc(&gamma2.view_as_matrix((1, 3)), &mut a.view_as_matrix_mut((1, 3)));
    let mut x4 = Array4DViewMut::<f64>::from_arena(n, n, n, n, arena)?;
    a.view_as_matrix((2, 2)).transpose_prealloc(&mut x4.view_as_matrix_mut((2, 2)));
    vector_math::add_in_place(x4.get_data_mut(), a.get_data());
    gamma3.view_as_matrix((2, 4)).view_transposed().matvec_scaled_prealloc(f.get_data(), x4.get_data_mut(), 1.0, 1.0);

    // x2 = F2 + f^T gamma.
    let mut x2 = MatrixViewMut::<f64>::from_arena(n, n, arena)?;
    f.view_transposed().matmul_prealloc(gamma1, &mut x2);
    gamma2.view_as_matrix((2, 2)).view_transposed().matvec_scaled_prealloc(f.get_data(), x2.get_data_mut(), 1.0, 1.0);

    subtract_contractions(products, &x4.view(), &x2.view());
    Ok(())
}
