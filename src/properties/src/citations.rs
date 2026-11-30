// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The references of the population analyses, cited (`instrumentation::cite`) once an analysis has been printed.

use instrumentation::{cite, Citation};

const POPULATIONS: &str = "Population analysis";

static MULLIKEN_1955: Citation = Citation {
    authors: "R. S. Mulliken",
    title: "Electronic population analysis on LCAO-MO molecular wave functions. I",
    journal: "J. Chem. Phys.",
    volume: "23",
    pages: "1833-1840",
    year: 1955,
    doi: "10.1063/1.1740588",
};

static MAYER_1983: Citation = Citation {
    authors: "I. Mayer",
    title: "Charge, bond order and valence in the ab initio SCF theory",
    journal: "Chem. Phys. Lett.",
    volume: "97",
    pages: "270-274",
    year: 1983,
    doi: "10.1016/0009-2614(83)80005-0",
};

// The atomic valences from the bond orders and the charges.
static EVARESTOV_VERYAZOV_1991: Citation = Citation {
    authors: "R. A. Evarestov, V. A. Veryazov",
    title: "Quantum-chemical definition of the atomic valence in molecules and crystals",
    journal: "Theor. Chim. Acta",
    volume: "81",
    pages: "95-103",
    year: 1991,
    doi: "10.1007/BF01113380",
};

static GAGLIARDI_LINDH_KARLSTROM_2004: Citation = Citation {
    authors: "L. Gagliardi, R. Lindh, G. Karlström",
    title: "Local properties of quantum chemical systems: The LoProp approach",
    journal: "J. Chem. Phys.",
    volume: "121",
    pages: "4494-4500",
    year: 2004,
    doi: "10.1063/1.1778131",
};

/// Mulliken's populations, with the bond orders and valences every analysis prints.
pub(crate) fn mulliken() {
    cite(POPULATIONS, &MULLIKEN_1955);
    bond_orders_and_valences();
}

/// LoProp's populations, with the bond orders and valences every analysis prints.
pub(crate) fn loprop() {
    cite(POPULATIONS, &GAGLIARDI_LINDH_KARLSTROM_2004);
    bond_orders_and_valences();
}

const POLARIZABILITY_PARTITION: &str = "Polarizability partition";

static SLATER_1964: Citation = Citation {
    authors: "J. C. Slater",
    title: "Atomic radii in crystals",
    journal: "J. Chem. Phys.",
    volume: "41",
    pages: "3199-3204",
    year: 1964,
    doi: "10.1063/1.1725697",
};

// The Bragg-Slater radii of the noble gases and the rare earths.
static BECKE_1988: Citation = Citation {
    authors: "A. D. Becke",
    title: "A multicenter numerical integration scheme for polyatomic molecules",
    journal: "J. Chem. Phys.",
    volume: "88",
    pages: "2547-2553",
    year: 1988,
    doi: "10.1063/1.454033",
};

static SHANNON_1976: Citation = Citation {
    authors: "R. D. Shannon",
    title: "Revised effective ionic radii and systematic studies of interatomic distances in halides and chalcogenides",
    journal: "Acta Cryst. A",
    volume: "32",
    pages: "751-767",
    year: 1976,
    doi: "10.1107/S0567739476001551",
};

static IONIC_CHARGE_FLOW: Citation = Citation::unpublished(
    "E. D. Larsson",
    "LoProp charge flows weighted by effective ionic radii, for the polarizabilities of ions in embedded clusters",
    2026,
);

/// LoProp's polarizability partition, with the radii its charge-flow weights took.
pub(crate) fn loprop_polarizabilities(kind: crate::radii::RadiiKind) {
    cite(POLARIZABILITY_PARTITION, &GAGLIARDI_LINDH_KARLSTROM_2004);
    match kind {
        crate::radii::RadiiKind::BraggSlater => {
            cite(POLARIZABILITY_PARTITION, &SLATER_1964);
            cite(POLARIZABILITY_PARTITION, &BECKE_1988);
        }
        crate::radii::RadiiKind::Shannon => {
            cite(POLARIZABILITY_PARTITION, &SHANNON_1976);
            cite(POLARIZABILITY_PARTITION, &IONIC_CHARGE_FLOW);
        }
    }
}

fn bond_orders_and_valences() {
    cite(POPULATIONS, &MAYER_1983);
    cite(POPULATIONS, &EVARESTOV_VERYAZOV_1991);
}

const NTO: &str = "Natural transition orbitals";

static MARTIN_2003: Citation = Citation {
    authors: "R. L. Martin",
    title: "Natural transition orbitals",
    journal: "J. Chem. Phys.",
    volume: "118",
    pages: "4775-4777",
    year: 2003,
    doi: "10.1063/1.1558471",
};

// The NTOs of multiconfigurational (response) states.
static HELMICH_PARIS_2019: Citation = Citation {
    authors: "B. Helmich-Paris",
    title: "CASSCF linear response calculations for large open-shell molecules",
    journal: "J. Chem. Phys.",
    volume: "150",
    pages: "174121",
    year: 2019,
    doi: "10.1063/1.5092613",
};

static STARTING_ORBITALS: Citation = Citation::unpublished(
    "E. D. Larsson",
    "Starting orbitals for a CASSCF of excited states from averaged natural transition orbitals and the initial state's fractionally occupied natural orbitals",
    2026,
);

/// The NTOs (and, with `starting`, the starting orbitals made from them).
pub(crate) fn nto(starting: bool) {
    cite(NTO, &MARTIN_2003);
    cite(NTO, &HELMICH_PARIS_2019);
    if starting {
        cite(NTO, &STARTING_ORBITALS);
    }
}
