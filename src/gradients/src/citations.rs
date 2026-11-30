// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The references of the nuclear gradients and the geometry optimization, cited (`instrumentation::cite`) once a
// gradient is done or an optimization starts.

use instrumentation::{cite, Citation};

const GRADIENTS: &str = "Nuclear gradients";

pub(crate) static PULAY_1969: Citation = Citation {
    authors: "P. Pulay",
    title: "Ab initio calculation of force constants and equilibrium geometries in polyatomic molecules. I. Theory",
    journal: "Mol. Phys.",
    volume: "17",
    pages: "197-204",
    year: 1969,
    doi: "10.1080/00268976900100941",
};

/// The SCF gradient: the energy-weighted density's (Pulay) term.
pub(crate) fn scf_gradient() {
    cite(GRADIENTS, &PULAY_1969);
}

const OPTIMIZATION: &str = "Geometry optimization";

pub(crate) static BANERJEE_1985: Citation = Citation {
    authors: "A. Banerjee, N. Adams, J. Simons, R. Shepard",
    title: "Search for stationary points on surfaces",
    journal: "J. Phys. Chem.",
    volume: "89",
    pages: "52-57",
    year: 1985,
    doi: "10.1021/j100247a015",
};

pub(crate) static BESALU_BOFILL_1998: Citation = Citation {
    authors: "E. Besalú, J. M. Bofill",
    title: "On the automatic restricted-step rational-function-optimization method",
    journal: "Theor. Chem. Acc.",
    volume: "100",
    pages: "265-274",
    year: 1998,
    doi: "10.1007/s002140050387",
};

pub(crate) static LINDH_1995: Citation = Citation {
    authors: "R. Lindh, A. Bernhardsson, G. Karlström, P.-Å. Malmqvist",
    title: "On the use of a Hessian model function in molecular geometry optimizations",
    journal: "Chem. Phys. Lett.",
    volume: "241",
    pages: "423-428",
    year: 1995,
    doi: "10.1016/0009-2614(95)00646-L",
};

pub(crate) static BLONDEL_KARPLUS_1996: Citation = Citation {
    authors: "A. Blondel, M. Karplus",
    title: "New formulation for derivatives of torsion angles and improper torsion angles in molecular mechanics: Elimination of singularities",
    journal: "J. Comput. Chem.",
    volume: "17",
    pages: "1132-1141",
    year: 1996,
    doi: "10.1002/(SICI)1096-987X(19960715)17:9<1132::AID-JCC5>3.0.CO;2-T",
};

pub(crate) static BROYDEN_1970: Citation = Citation {
    authors: "C. G. Broyden",
    title: "The convergence of a class of double-rank minimization algorithms 1. General considerations",
    journal: "IMA J. Appl. Math.",
    volume: "6",
    pages: "76-90",
    year: 1970,
    doi: "10.1093/imamat/6.1.76",
};

pub(crate) static FLETCHER_1970: Citation = Citation {
    authors: "R. Fletcher",
    title: "A new approach to variable metric algorithms",
    journal: "Comput. J.",
    volume: "13",
    pages: "317-322",
    year: 1970,
    doi: "10.1093/comjnl/13.3.317",
};

pub(crate) static GOLDFARB_1970: Citation = Citation {
    authors: "D. Goldfarb",
    title: "A family of variable-metric methods derived by variational means",
    journal: "Math. Comp.",
    volume: "24",
    pages: "23-26",
    year: 1970,
    doi: "10.1090/S0025-5718-1970-0258249-6",
};

pub(crate) static SHANNO_1970: Citation = Citation {
    authors: "D. F. Shanno",
    title: "Conditioning of quasi-Newton methods for function minimization",
    journal: "Math. Comp.",
    volume: "24",
    pages: "647-656",
    year: 1970,
    doi: "10.1090/S0025-5718-1970-0274029-X",
};

/// A geometry optimization: the restricted rational function step, the model Hessian (with its torsions'
/// derivatives) and the BFGS update.
pub fn geometry_optimization() {
    for reference in [&BANERJEE_1985, &BESALU_BOFILL_1998, &LINDH_1995, &BLONDEL_KARPLUS_1996, &BROYDEN_1970, &FLETCHER_1970, &GOLDFARB_1970, &SHANNO_1970] {
        cite(OPTIMIZATION, reference);
    }
}
