// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The references of MP2 (and UMP2), CASPT2 and NEVPT2, cited (`instrumentation::cite`) by their stages once done.

use instrumentation::{cite, Citation};

const CASPT2: &str = "CASPT2";
const NEVPT2: &str = "NEVPT2";
const MP2: &str = "MP2";

// The reference weight to expect for N/2 independent pairs, (1 + a)^(-N/2) (on size-extensivity), printed beside each
// root's weight.
static HELGAKER_JORGENSEN_OLSEN_2000: Citation = Citation::book(
    "T. Helgaker, P. Jørgensen, J. Olsen",
    "Molecular Electronic-Structure Theory",
    "Wiley, Chichester",
    2000,
    "10.1002/9781119019572",
);

static ANDERSSON_1990: Citation = Citation {
    authors: "K. Andersson, P.-Å. Malmqvist, B. O. Roos, A. J. Sadlej, K. Wolinski",
    title: "Second-order perturbation theory with a CASSCF reference function",
    journal: "J. Phys. Chem.",
    volume: "94",
    pages: "5483-5488",
    year: 1990,
    doi: "10.1021/j100377a012",
};

static ANDERSSON_1992: Citation = Citation {
    authors: "K. Andersson, P.-Å. Malmqvist, B. O. Roos",
    title: "Second-order perturbation theory with a complete active space self-consistent field reference function",
    journal: "J. Chem. Phys.",
    volume: "96",
    pages: "1218-1226",
    year: 1992,
    doi: "10.1063/1.462209",
};

static GHIGO_ROOS_MALMQVIST_2004: Citation = Citation {
    authors: "G. Ghigo, B. O. Roos, P.-Å. Malmqvist",
    title: "A modified definition of the zeroth-order Hamiltonian in multiconfigurational perturbation theory (CASPT2)",
    journal: "Chem. Phys. Lett.",
    volume: "396",
    pages: "142-149",
    year: 2004,
    doi: "10.1016/j.cplett.2004.08.032",
};

static FORSBERG_MALMQVIST_1997: Citation = Citation {
    authors: "N. Forsberg, P.-Å. Malmqvist",
    title: "Multiconfiguration perturbation theory with imaginary level shift",
    journal: "Chem. Phys. Lett.",
    volume: "274",
    pages: "196-204",
    year: 1997,
    doi: "10.1016/S0009-2614(97)00669-6",
};

static FINLEY_1998: Citation = Citation {
    authors: "J. Finley, P.-Å. Malmqvist, B. O. Roos, L. Serrano-Andrés",
    title: "The multi-state CASPT2 method",
    journal: "Chem. Phys. Lett.",
    volume: "288",
    pages: "299-306",
    year: 1998,
    doi: "10.1016/S0009-2614(98)00252-8",
};

static ANGELI_2001: Citation = Citation {
    authors: "C. Angeli, R. Cimiraglia, S. Evangelisti, T. Leininger, J.-P. Malrieu",
    title: "Introduction of n-electron valence states for multireference perturbation theory",
    journal: "J. Chem. Phys.",
    volume: "114",
    pages: "10252-10264",
    year: 2001,
    doi: "10.1063/1.1361246",
};

static ANGELI_2002: Citation = Citation {
    authors: "C. Angeli, R. Cimiraglia, J.-P. Malrieu",
    title: "n-electron valence state perturbation theory: A spinless formulation and an efficient implementation of the strongly contracted and of the partially contracted variants",
    journal: "J. Chem. Phys.",
    volume: "117",
    pages: "9138-9153",
    year: 2002,
    doi: "10.1063/1.1515317",
};

static ANGELI_2004: Citation = Citation {
    authors: "C. Angeli, S. Borini, M. Cestari, R. Cimiraglia",
    title: "A quasidegenerate formulation of the second order n-electron valence state perturbation theory approach",
    journal: "J. Chem. Phys.",
    volume: "121",
    pages: "4043-4049",
    year: 2004,
    doi: "10.1063/1.1778711",
};

// The 4-RDM contractions of Dyall's H0 from CI-vector intermediates.
static KOLLMAR_2021: Citation = Citation {
    authors: "C. Kollmar, K. Sivalingam, Y. Guo, F. Neese",
    title: "An efficient implementation of the NEVPT2 and CASPT2 methods avoiding higher-order density matrices",
    journal: "J. Chem. Phys.",
    volume: "155",
    pages: "234104",
    year: 2021,
    doi: "10.1063/5.0072129",
};

static MOLLER_PLESSET_1934: Citation = Citation {
    authors: "C. Møller, M. S. Plesset",
    title: "Note on an approximation treatment for many-electron systems",
    journal: "Phys. Rev.",
    volume: "46",
    pages: "618-622",
    year: 1934,
    doi: "10.1103/PhysRev.46.618",
};

// The integral-direct evaluation in batches of occupied orbitals.
static HEAD_GORDON_1988: Citation = Citation {
    authors: "M. Head-Gordon, J. A. Pople, M. J. Frisch",
    title: "MP2 energy evaluation by direct methods",
    journal: "Chem. Phys. Lett.",
    volume: "153",
    pages: "503-506",
    year: 1988,
    doi: "10.1016/0009-2614(88)85250-3",
};

/// MP2, integral-direct, with the imaginary shift if nonzero.
pub(crate) fn mp2(imaginary_shift: bool) {
    cite(MP2, &MOLLER_PLESSET_1934);
    cite(MP2, &HEAD_GORDON_1988);
    if imaginary_shift {
        cite(MP2, &FORSBERG_MALMQVIST_1997);
    }
}

static POPLE_BINKLEY_SEEGER_1976: Citation = Citation {
    authors: "J. A. Pople, J. S. Binkley, R. Seeger",
    title: "Theoretical models incorporating electron correlation",
    journal: "Int. J. Quantum Chem.",
    volume: "10 (S10)",
    pages: "1-19",
    year: 1976,
    doi: "10.1002/qua.560100802",
};

/// UMP2, integral-direct, with the imaginary shift if nonzero.
pub(crate) fn ump2(imaginary_shift: bool) {
    cite(MP2, &MOLLER_PLESSET_1934);
    cite(MP2, &POPLE_BINKLEY_SEEGER_1976);
    cite(MP2, &HEAD_GORDON_1988);
    if imaginary_shift {
        cite(MP2, &FORSBERG_MALMQVIST_1997);
    }
}

/// CASPT2, with whichever shifts were nonzero in any of its settings, and MS-CASPT2.
pub(crate) fn caspt2(ipea: bool, imaginary_shift: bool, multistate: bool) {
    cite(CASPT2, &HELGAKER_JORGENSEN_OLSEN_2000);
    cite(CASPT2, &ANDERSSON_1990);
    cite(CASPT2, &ANDERSSON_1992);
    if ipea {
        cite(CASPT2, &GHIGO_ROOS_MALMQVIST_2004);
    }
    if imaginary_shift {
        cite(CASPT2, &FORSBERG_MALMQVIST_1997);
    }
    if multistate {
        cite(CASPT2, &FINLEY_1998);
    }
}

/// PC- and SC-NEVPT2 with Kollmar's intermediates, and QD-NEVPT2.
pub(crate) fn nevpt2(multistate: bool) {
    cite(NEVPT2, &HELGAKER_JORGENSEN_OLSEN_2000);
    cite(NEVPT2, &ANGELI_2001);
    cite(NEVPT2, &ANGELI_2002);
    cite(NEVPT2, &KOLLMAR_2021);
    if multistate {
        cite(NEVPT2, &ANGELI_2004);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cited(entry: &'static Citation, topic: &str) -> bool {
        instrumentation::citations().iter().any(|r| r.reference.doi() == Some(entry.doi) && r.topics.iter().any(|t| t == topic))
    }

    #[test]
    fn the_methods_cite_their_variants() {
        caspt2(true, true, true);
        nevpt2(true);
        for entry in [&ANDERSSON_1990, &ANDERSSON_1992, &GHIGO_ROOS_MALMQVIST_2004, &FORSBERG_MALMQVIST_1997, &FINLEY_1998] {
            assert!(cited(entry, CASPT2), "{}", entry.title);
        }
        for entry in [&ANGELI_2001, &ANGELI_2002, &ANGELI_2004, &KOLLMAR_2021] {
            assert!(cited(entry, NEVPT2), "{}", entry.title);
        }
        mp2(true);
        ump2(false);
        for entry in [&MOLLER_PLESSET_1934, &HEAD_GORDON_1988, &FORSBERG_MALMQVIST_1997, &POPLE_BINKLEY_SEEGER_1976] {
            assert!(cited(entry, MP2), "{}", entry.title);
        }
    }
}
