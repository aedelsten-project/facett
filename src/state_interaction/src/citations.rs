// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The references of the state interaction, cited (`instrumentation::cite`) where each part has run: the SI itself,
// the biorthonormalization of two runs' orbitals, the spin-orbit states, the g-tensor, the environment's response.

use instrumentation::{cite, Citation};

const SI: &str = "State interaction";

static MALMQVIST_ROOS_1989: Citation = Citation {
    authors: "P.-Å. Malmqvist, B. O. Roos",
    title: "The CASSCF state interaction method",
    journal: "Chem. Phys. Lett.",
    volume: "155",
    pages: "189-194",
    year: 1989,
    doi: "10.1016/0009-2614(89)85347-3",
};

static MALMQVIST_1986: Citation = Citation {
    authors: "P.-Å. Malmqvist",
    title: "Calculation of transition density matrices by nonunitary orbital transformations",
    journal: "Int. J. Quantum Chem.",
    volume: "30",
    pages: "479-494",
    year: 1986,
    doi: "10.1002/qua.560300404",
};

static MALMQVIST_ROOS_SCHIMMELPFENNIG_2002: Citation = Citation {
    authors: "P.-Å. Malmqvist, B. O. Roos, B. Schimmelpfennig",
    title: "The restricted active space (RAS) state interaction approach with spin-orbit coupling",
    journal: "Chem. Phys. Lett.",
    volume: "357",
    pages: "230-240",
    year: 2002,
    doi: "10.1016/S0009-2614(02)00498-0",
};

static CHIBOTARU_UNGUR_2012: Citation = Citation {
    authors: "L. F. Chibotaru, L. Ungur",
    title: "Ab initio calculation of anisotropic magnetic properties of complexes. I. Unique definition of pseudospin Hamiltonians and their derivation",
    journal: "J. Chem. Phys.",
    volume: "137",
    pages: "064112",
    year: 2012,
    doi: "10.1063/1.4739763",
};

static CORNI_CAMMI_MENNUCCI_TOMASI_2005: Citation = Citation {
    authors: "S. Corni, R. Cammi, B. Mennucci, J. Tomasi",
    title: "Electronic excitation energies of molecules in solution: State specific and linear response methods for nonequilibrium continuum solvation models",
    journal: "J. Chem. Phys.",
    volume: "123",
    pages: "134512",
    year: 2005,
    doi: "10.1063/1.2039077",
};

static STATE_SPACE_RESPONSE: Citation = Citation::unpublished(
    "E. D. Larsson",
    "The polarizable environment's linear response to the transitions of a state interaction: the induction kernel between the transition densities from the ground level and the RPA in the space of the computed excitations",
    2026,
);

pub(crate) fn environment_response() {
    cite(SI, &CORNI_CAMMI_MENNUCCI_TOMASI_2005);
    cite(SI, &STATE_SPACE_RESPONSE);
}

pub(crate) fn state_interaction() {
    cite(SI, &MALMQVIST_ROOS_1989);
}

pub(crate) fn biorthonormalization() {
    cite(SI, &MALMQVIST_1986);
}

pub(crate) fn spin_orbit() {
    cite(SI, &MALMQVIST_ROOS_SCHIMMELPFENNIG_2002);
}

pub(crate) fn g_tensor() {
    cite(SI, &CHIBOTARU_UNGUR_2012);
}

#[cfg(test)]
pub(crate) fn is_cited(doi: &str) -> bool {
    instrumentation::citations().iter().any(|r| r.reference.doi() == Some(doi) && r.topics.iter().any(|t| t == SI))
}
