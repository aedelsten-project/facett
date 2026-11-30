// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The references of the CASSCF and its orbital step, cited (`instrumentation::cite`) once a CASSCF has run.

use instrumentation::{cite, Citation};

const CASSCF: &str = "CASSCF";

static ROOS_TAYLOR_SIEGBAHN_1980: Citation = Citation {
    authors: "B. O. Roos, P. R. Taylor, P. E. M. Siegbahn",
    title: "A complete active space SCF method (CASSCF) using a density matrix formulated super-CI approach",
    journal: "Chem. Phys.",
    volume: "48",
    pages: "157-173",
    year: 1980,
    doi: "10.1016/0301-0104(80)80045-0",
};

// The perturbative super-CI, the quasi-Newton's initial inverse Hessian, and the solution of its active blocks.
static KOLLMAR_2019: Citation = Citation {
    authors: "C. Kollmar, K. Sivalingam, B. Helmich-Paris, C. Angeli, F. Neese",
    title: "A perturbation-based super-CI approach for the orbital optimization of a CASSCF wave function",
    journal: "J. Comput. Chem.",
    volume: "40",
    pages: "1463-1470",
    year: 2019,
    doi: "10.1002/jcc.25801",
};

static ANGELI_2002: Citation = Citation {
    authors: "C. Angeli, S. Evangelisti, R. Cimiraglia, D. Maynau",
    title: "A novel perturbation-based complete active space-self-consistent-field algorithm: Application to the direct calculation of localized orbitals",
    journal: "J. Chem. Phys.",
    volume: "117",
    pages: "10525-10533",
    year: 2002,
    doi: "10.1063/1.1521434",
};

// The quasi-Newton (L-BFGS) correction of the orbital step.
static LIU_NOCEDAL_1989: Citation = Citation {
    authors: "D. C. Liu, J. Nocedal",
    title: "On the limited memory BFGS method for large scale optimization",
    journal: "Math. Program.",
    volume: "45",
    pages: "503-528",
    year: 1989,
    doi: "10.1007/BF01589116",
};

// The incremental build of the active Fock matrix (direct ERIs): J and K of the change of the active density.
static ALMLOF_FAEGRI_KORSELL_1982: Citation = Citation {
    authors: "J. Almlöf, K. Faegri, K. Korsell",
    title: "Principles for a direct SCF approach to LCAO-MO ab-initio calculations",
    journal: "J. Comput. Chem.",
    volume: "3",
    pages: "385-399",
    year: 1982,
    doi: "10.1002/jcc.540030314",
};

// The MCSCF with the polarizable embedding's induction in its functional.
static HEDEGARD_LIST_JENSEN_KONGSTED_2013: Citation = Citation {
    authors: "E. D. Hedegård, N. H. List, H. J. Aa. Jensen, J. Kongsted",
    title: "The multi-configuration self-consistent field method within a polarizable embedded framework",
    journal: "J. Chem. Phys.",
    volume: "139",
    pages: "044101",
    year: 2013,
    doi: "10.1063/1.4811835",
};

// The state-averaged MCSCF in which each level or root polarizes its own environment, the orbitals shared.
static STATE_SPECIFIC_ENVIRONMENTS: Citation = Citation::unpublished(
    "E. D. Larsson",
    "State-averaged MCSCF with state-specific polarizable environments: each degenerate level (with a point group) or each root self-consistent in the environment its averaged density polarizes, its roots by energy order in its own Hamiltonian, the orbitals optimized for the states' weighted average",
    2026,
);

/// A polarizable CASSCF's references (with `casscf`'s), its induced dipoles solved to its error; `specific`: each
/// state in its own environment.
pub(crate) fn polarizable_casscf(specific: bool) {
    cite(CASSCF, &HEDEGARD_LIST_JENSEN_KONGSTED_2013);
    integrals::cite_inexact_dipoles(CASSCF);
    if specific {
        cite(CASSCF, &STATE_SPECIFIC_ENVIRONMENTS);
    }
}

/// Whether the state-specific polarizable CASSCF's own entry is registered.
#[cfg(test)]
pub(crate) fn state_specific_environments_cited() -> bool {
    instrumentation::citations().iter().any(|r| matches!(r.reference, instrumentation::citations::Reference::Entry(c) if std::ptr::eq(c, &STATE_SPECIFIC_ENVIRONMENTS)))
}

/// A CASSCF's references; `incremental`: the active Fock matrix was built from the change of the active density.
pub(crate) fn casscf(incremental: bool) {
    cite(CASSCF, &ROOS_TAYLOR_SIEGBAHN_1980);
    cite(CASSCF, &KOLLMAR_2019);
    cite(CASSCF, &ANGELI_2002);
    cite(CASSCF, &LIU_NOCEDAL_1989);
    if incremental {
        cite(CASSCF, &ALMLOF_FAEGRI_KORSELL_1982);
    }
}

#[cfg(test)]
pub(crate) fn is_cited(incremental: bool) -> bool {
    let cited = instrumentation::citations();
    [&ROOS_TAYLOR_SIEGBAHN_1980, &KOLLMAR_2019, &ANGELI_2002, &LIU_NOCEDAL_1989]
        .iter()
        .chain(incremental.then_some(&&ALMLOF_FAEGRI_KORSELL_1982))
        .all(|entry| cited.iter().any(|r| r.reference.doi() == Some(entry.doi) && r.topics.iter().any(|t| t == CASSCF)))
}
