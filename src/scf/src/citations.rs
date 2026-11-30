// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The references of the SCF, cited (`instrumentation::cite`) once the solver has run: the method (restricted or
// unrestricted, Hartree-Fock or Kohn-Sham), the solver's methods (scf/solver.rs): DIIS with its restart criterion,
// EDIIS or ADIIS, their blend, and optimal damping, and its quasi-Newton steps when it took them; and incremental Fock
// builds when they ran (scf/incremental.rs).

use instrumentation::{cite, Citation};

use crate::solver::EnergyModel;

const SCF: &str = "SCF";

static ROOTHAAN_1951: Citation = Citation {
    authors: "C. C. J. Roothaan",
    title: "New developments in molecular orbital theory",
    journal: "Rev. Mod. Phys.",
    volume: "23",
    pages: "69-89",
    year: 1951,
    doi: "10.1103/RevModPhys.23.69",
};

static POPLE_NESBET_1954: Citation = Citation {
    authors: "J. A. Pople, R. K. Nesbet",
    title: "Self-consistent orbitals for radicals",
    journal: "J. Chem. Phys.",
    volume: "22",
    pages: "571-572",
    year: 1954,
    doi: "10.1063/1.1740120",
};

static KOHN_SHAM_1965: Citation = Citation {
    authors: "W. Kohn, L. J. Sham",
    title: "Self-consistent equations including exchange and correlation effects",
    journal: "Phys. Rev.",
    volume: "140",
    pages: "A1133-A1138",
    year: 1965,
    doi: "10.1103/PhysRev.140.A1133",
};

static PULAY_1980: Citation = Citation {
    authors: "P. Pulay",
    title: "Convergence acceleration of iterative sequences. The case of SCF iteration",
    journal: "Chem. Phys. Lett.",
    volume: "73",
    pages: "393-398",
    year: 1980,
    doi: "10.1016/0009-2614(80)80396-4",
};

static PULAY_1982: Citation = Citation {
    authors: "P. Pulay",
    title: "Improved SCF convergence acceleration",
    journal: "J. Comput. Chem.",
    volume: "3",
    pages: "556-560",
    year: 1982,
    doi: "10.1002/jcc.540030413",
};

static KUDIN_SCUSERIA_CANCES_2002: Citation = Citation {
    authors: "K. N. Kudin, G. E. Scuseria, E. Cancès",
    title: "A black-box self-consistent field convergence algorithm: One step closer",
    journal: "J. Chem. Phys.",
    volume: "116",
    pages: "8255-8261",
    year: 2002,
    doi: "10.1063/1.1470195",
};

static HU_YANG_2010: Citation = Citation {
    authors: "X. Hu, W. Yang",
    title: "Accelerating self-consistent field convergence with the augmented Roothaan-Hall energy function",
    journal: "J. Chem. Phys.",
    volume: "132",
    pages: "054109",
    year: 2010,
    doi: "10.1063/1.3304922",
};

static CHUPIN_DUPUY_LEGENDRE_SERE_2021: Citation = Citation {
    authors: "M. Chupin, M.-S. Dupuy, G. Legendre, É. Séré",
    title: "Convergence analysis of adaptive DIIS algorithms with application to electronic ground state calculations",
    journal: "ESAIM: Math. Model. Numer. Anal.",
    volume: "55",
    pages: "2785-2825",
    year: 2021,
    doi: "10.1051/m2an/2021069",
};

static GARZA_SCUSERIA_2012: Citation = Citation {
    authors: "A. J. Garza, G. E. Scuseria",
    title: "Comparison of self-consistent field convergence acceleration techniques",
    journal: "J. Chem. Phys.",
    volume: "137",
    pages: "054110",
    year: 2012,
    doi: "10.1063/1.4740249",
};

static CANCES_LE_BRIS_2000: Citation = Citation {
    authors: "E. Cancès, C. Le Bris",
    title: "Can we outperform the DIIS approach for electronic structure calculations?",
    journal: "Int. J. Quantum Chem.",
    volume: "79",
    pages: "82-90",
    year: 2000,
    doi: "10.1002/1097-461X(2000)79:2<82::AID-QUA3>3.0.CO;2-I",
};

static ALMLOF_FAEGRI_KORSELL_1982: Citation = Citation {
    authors: "J. Almlöf, K. Faegri, K. Korsell",
    title: "Principles for a direct SCF approach to LCAO-MO ab-initio calculations",
    journal: "J. Comput. Chem.",
    volume: "3",
    pages: "385-399",
    year: 1982,
    doi: "10.1002/jcc.540030314",
};

static CHABAN_SCHMIDT_GORDON_1997: Citation = Citation {
    authors: "G. Chaban, M. W. Schmidt, M. S. Gordon",
    title: "Approximate second order method for orbital optimization of SCF and MCSCF wavefunctions",
    journal: "Theor. Chem. Acc.",
    volume: "97",
    pages: "88-95",
    year: 1997,
    doi: "10.1007/s002140050241",
};

static LIU_NOCEDAL_1989: Citation = Citation {
    authors: "D. C. Liu, J. Nocedal",
    title: "On the limited memory BFGS method for large scale optimization",
    journal: "Math. Program.",
    volume: "45",
    pages: "503-528",
    year: 1989,
    doi: "10.1007/BF01589116",
};

static SEEGER_POPLE_1977: Citation = Citation {
    authors: "R. Seeger, J. A. Pople",
    title: "Self-consistent molecular orbital methods. XVIII. Constraints and stability in Hartree-Fock theory",
    journal: "J. Chem. Phys.",
    volume: "66",
    pages: "3045-3050",
    year: 1977,
    doi: "10.1063/1.434318",
};

static DAVIDSON_1975: Citation = Citation {
    authors: "E. R. Davidson",
    title: "The iterative calculation of a few of the lowest eigenvalues and corresponding eigenvectors of large real-symmetric matrices",
    journal: "J. Comput. Phys.",
    volume: "17",
    pages: "87-94",
    year: 1975,
    doi: "10.1016/0021-9991(75)90065-0",
};

static OLSEN_JORGENSEN_SIMONS_1990: Citation = Citation {
    authors: "J. Olsen, P. Jørgensen, J. Simons",
    title: "Passing the one-billion limit in full configuration-interaction (FCI) calculations",
    journal: "Chem. Phys. Lett.",
    volume: "169",
    pages: "463-472",
    year: 1990,
    doi: "10.1016/0009-2614(90)85633-N",
};


/// An SCF: `restricted` or not, Kohn-Sham with a `functional`; `model` the interpolation the solver used (EDIIS
/// or ADIIS); `incremental` when its Fock builds were; `quasi_newton` when it took quasi-Newton steps; `stability`
/// when its solution was checked for stability; `induced_dipoles` when its builds solved them to the error
/// (scf/induction.rs).
pub(crate) fn scf(restricted: bool, functional: bool, model: EnergyModel, incremental: bool, quasi_newton: bool, stability: bool, induced_dipoles: bool) {
    cite(SCF, if restricted { &ROOTHAAN_1951 } else { &POPLE_NESBET_1954 });
    if functional {
        cite(SCF, &KOHN_SHAM_1965);
    }
    let interpolation = match model {
        EnergyModel::Ediis => &KUDIN_SCUSERIA_CANCES_2002,
        EnergyModel::Adiis => &HU_YANG_2010,
    };
    for entry in [&PULAY_1980, &PULAY_1982, &CHUPIN_DUPUY_LEGENDRE_SERE_2021, interpolation, &GARZA_SCUSERIA_2012, &CANCES_LE_BRIS_2000] {
        cite(SCF, entry);
    }
    if incremental {
        cite(SCF, &ALMLOF_FAEGRI_KORSELL_1982);
    }
    if quasi_newton {
        cite(SCF, &CHABAN_SCHMIDT_GORDON_1997);
        cite(SCF, &LIU_NOCEDAL_1989);
    }
    if induced_dipoles {
        integrals::cite_inexact_dipoles(SCF);
    }
    if stability {
        cite(SCF, &SEEGER_POPLE_1977);
        cite(SCF, &DAVIDSON_1975);
        cite(SCF, &OLSEN_JORGENSEN_SIMONS_1990);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn is_cited(entry: &Citation) -> bool {
        instrumentation::citations().iter().any(|r| r.reference.doi() == Some(entry.doi) && r.topics.iter().any(|t| t == SCF))
    }

    #[test]
    fn an_scf_with_incremental_builds_and_quasi_newton_steps_cites_them() {
        scf(false, false, EnergyModel::Ediis, true, true, true, true);
        for entry in [
            &POPLE_NESBET_1954,
            &PULAY_1980,
            &KUDIN_SCUSERIA_CANCES_2002,
            &CANCES_LE_BRIS_2000,
            &ALMLOF_FAEGRI_KORSELL_1982,
            &CHABAN_SCHMIDT_GORDON_1997,
            &LIU_NOCEDAL_1989,
            &SEEGER_POPLE_1977,
            &DAVIDSON_1975,
            &OLSEN_JORGENSEN_SIMONS_1990,
        ] {
            assert!(is_cited(entry), "{}", entry.authors);
        }
        assert!(instrumentation::citations().iter().any(|r| r.reference.doi() == Some("10.1137/0719025") && r.topics.iter().any(|t| t == SCF)));
    }
}
