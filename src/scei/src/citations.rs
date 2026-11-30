// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The references of the AIMP construction, cited (`instrumentation::cite`) once an AIMP has been made.

use instrumentation::{Citation, cite};

const AIMP: &str = "Embedding AIMPs (SCEI)";

static HUZINAGA_CANTU_1971: Citation = Citation {
    authors: "S. Huzinaga, A. A. Cantu",
    title: "Theory of separability of many-electron systems",
    journal: "J. Chem. Phys.",
    volume: "55",
    pages: "5543-5549",
    year: 1971,
    doi: "10.1063/1.1675720",
};

static HUZINAGA_SEIJO_BARANDIARAN_KLOBUKOWSKI_1987: Citation = Citation {
    authors: "S. Huzinaga, L. Seijo, Z. Barandiarán, M. Klobukowski",
    title: "The ab initio model potential method. Main group elements",
    journal: "J. Chem. Phys.",
    volume: "86",
    pages: "2132-2145",
    year: 1987,
    doi: "10.1063/1.452111",
};

static BARANDIARAN_SEIJO_1988: Citation = Citation {
    authors: "Z. Barandiarán, L. Seijo",
    title: "The ab initio model potential representation of the crystalline environment. Theoretical study of the local distortion on NaCl:Cu+",
    journal: "J. Chem. Phys.",
    volume: "89",
    pages: "5739-5746",
    year: 1988,
    doi: "10.1063/1.455549",
};

static LARSSON_KROSNICKI_VERYAZOV_2022: Citation = Citation {
    authors: "E. D. Larsson, M. Krośnicki, V. Veryazov",
    title: "A program system for self-consistent embedded potentials for ionic crystals",
    journal: "Chem. Phys.",
    volume: "562",
    pages: "111549",
    year: 2022,
    doi: "10.1016/j.chemphys.2022.111549",
};

static HUZINAGA_KLOBUKOWSKI_1985: Citation = Citation {
    authors: "S. Huzinaga, M. Klobukowski",
    title: "Well-tempered GTF basis sets for the atoms K through Xe",
    journal: "Chem. Phys. Lett.",
    volume: "120",
    pages: "509-512",
    year: 1985,
    doi: "10.1016/0009-2614(85)80543-1",
};

static SPHERICAL_AVERAGE: Citation = Citation::unpublished(
    "E. D. Larsson",
    "Embedding AIMPs from spherically averaged occupation- and energy-weighted ion densities, with a screened Coulomb fit of free exponents seeded by a well-tempered series",
    2026,
);

/// Cites the AIMP method, the SCEI cycle and this program's construction of the AIMP.
pub fn cite_aimp() {
    cite(AIMP, &HUZINAGA_CANTU_1971);
    cite(AIMP, &HUZINAGA_SEIJO_BARANDIARAN_KLOBUKOWSKI_1987);
    cite(AIMP, &BARANDIARAN_SEIJO_1988);
    cite(AIMP, &LARSSON_KROSNICKI_VERYAZOV_2022);
    cite(AIMP, &HUZINAGA_KLOBUKOWSKI_1985);
    cite(AIMP, &SPHERICAL_AVERAGE);
}
