// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The references of the linear response, cited (`instrumentation::cite`) by the stage once done.

use instrumentation::{cite, Citation};

const RESPONSE: &str = "Linear response";

static MCLACHLAN_BALL_1964: Citation = Citation {
    authors: "A. D. McLachlan, M. A. Ball",
    title: "Time-dependent Hartree-Fock theory for molecules",
    journal: "Rev. Mod. Phys.",
    volume: "36",
    pages: "844-855",
    year: 1964,
    doi: "10.1103/RevModPhys.36.844",
};

static OLSEN_JENSEN_JORGENSEN_1988: Citation = Citation {
    authors: "J. Olsen, H. J. Aa. Jensen, P. Jørgensen",
    title: "Solution of the large matrix equations which occur in response theory",
    journal: "J. Comput. Phys.",
    volume: "74",
    pages: "265-282",
    year: 1988,
    doi: "10.1016/0021-9991(88)90081-2",
};

static SAUE_JENSEN_2003: Citation = Citation {
    authors: "T. Saue, H. J. Aa. Jensen",
    title: "Linear response at the 4-component relativistic level: Application to the frequency-dependent dipole polarizabilities of the coinage metal dimers",
    journal: "J. Chem. Phys.",
    volume: "118",
    pages: "522-536",
    year: 2003,
    doi: "10.1063/1.1522407",
};

static HELMICH_PARIS_2019: Citation = Citation {
    authors: "B. Helmich-Paris",
    title: "CASSCF linear response calculations for large open-shell molecules",
    journal: "J. Chem. Phys.",
    volume: "150",
    pages: "174121",
    year: 2019,
    doi: "10.1063/1.5092613",
};

static RUNGE_GROSS_1984: Citation = Citation {
    authors: "E. Runge, E. K. U. Gross",
    title: "Density-functional theory for time-dependent systems",
    journal: "Phys. Rev. Lett.",
    volume: "52",
    pages: "997-1000",
    year: 1984,
    doi: "10.1103/PhysRevLett.52.997",
};

static GROSS_KOHN_1985: Citation = Citation {
    authors: "E. K. U. Gross, W. Kohn",
    title: "Local density-functional theory of frequency-dependent linear response",
    journal: "Phys. Rev. Lett.",
    volume: "55",
    pages: "2850-2852",
    year: 1985,
    doi: "10.1103/PhysRevLett.55.2850",
};

static BAUERNSCHMITT_AHLRICHS_1996: Citation = Citation {
    authors: "R. Bauernschmitt, R. Ahlrichs",
    title: "Treatment of electronic excitations within the adiabatic approximation of time dependent density functional theory",
    journal: "Chem. Phys. Lett.",
    volume: "256",
    pages: "454-464",
    year: 1996,
    doi: "10.1016/0009-2614(96)00440-X",
};

static HEDEGARD_2015: Citation = Citation {
    authors: "E. D. Hedegård, J. M. H. Olsen, S. Knecht, J. Kongsted, H. J. Aa. Jensen",
    title: "Polarizable embedding with a multiconfiguration short-range density functional theory linear response method",
    journal: "J. Chem. Phys.",
    volume: "142",
    pages: "114113",
    year: 2015,
    doi: "10.1063/1.4914922",
};

static OLSEN_JORGENSEN_1985: Citation = Citation {
    authors: "J. Olsen, P. Jørgensen",
    title: "Linear and nonlinear response functions for an exact state and for an MCSCF state",
    journal: "J. Chem. Phys.",
    volume: "82",
    pages: "3235-3264",
    year: 1985,
    doi: "10.1063/1.448223",
};

static JORGENSEN_JENSEN_OLSEN_1988: Citation = Citation {
    authors: "P. Jørgensen, H. J. Aa. Jensen, J. Olsen",
    title: "Linear response calculations for large scale multiconfiguration self-consistent field wave functions",
    journal: "J. Chem. Phys.",
    volume: "89",
    pages: "3654-3661",
    year: 1988,
    doi: "10.1063/1.454885",
};

/// The CASSCF response (MC-RPA) and its paired solver.
pub(crate) fn cas_response() {
    cite(RESPONSE, &OLSEN_JORGENSEN_1985);
    cite(RESPONSE, &JORGENSEN_JENSEN_OLSEN_1988);
    cite(RESPONSE, &OLSEN_JENSEN_JORGENSEN_1988);
    cite(RESPONSE, &SAUE_JENSEN_2003);
    cite(RESPONSE, &HELMICH_PARIS_2019);
}

/// The response of a polarizable embedding: the induced dipoles' response to the transition density.
pub(crate) fn polarizable_embedding() {
    cite(RESPONSE, &HEDEGARD_2015);
}

/// The response of a Kohn-Sham reference (TDDFT): the theorem, the adiabatic kernel, its molecular form.
pub(crate) fn tddft() {
    cite(RESPONSE, &RUNGE_GROSS_1984);
    cite(RESPONSE, &GROSS_KOHN_1985);
    cite(RESPONSE, &BAUERNSCHMITT_AHLRICHS_1996);
}

/// The SCF response (TDHF/RPA) and its paired solver.
pub(crate) fn scf_response() {
    cite(RESPONSE, &MCLACHLAN_BALL_1964);
    cite(RESPONSE, &OLSEN_JENSEN_JORGENSEN_1988);
    cite(RESPONSE, &SAUE_JENSEN_2003);
    cite(RESPONSE, &HELMICH_PARIS_2019);
}
