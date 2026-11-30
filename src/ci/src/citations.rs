// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The references of the CI: the determinant engine and the Davidson solver, cited (`instrumentation::cite`) by the
// engine once built and by the solver once it has run. Citing again allocates nothing, so the solver cites every solve.

use instrumentation::{cite, Citation};

const CI: &str = "Configuration interaction";

static KNOWLES_HANDY_1984: Citation = Citation {
    authors: "P. J. Knowles, N. C. Handy",
    title: "A new determinant-based full configuration interaction method",
    journal: "Chem. Phys. Lett.",
    volume: "111",
    pages: "315-321",
    year: 1984,
    doi: "10.1016/0009-2614(84)85513-X",
};

static OLSEN_1988: Citation = Citation {
    authors: "J. Olsen, B. O. Roos, P. Jørgensen, H. J. Aa. Jensen",
    title: "Determinant based configuration interaction algorithms for complete and restricted configuration interaction spaces",
    journal: "J. Chem. Phys.",
    volume: "89",
    pages: "2185-2192",
    year: 1988,
    doi: "10.1063/1.455063",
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

// The restart that keeps the previous iteration's Ritz vectors (GD+k). The journal has no DOIs.
static STATHOPOULOS_SAAD_1998: Citation = Citation {
    authors: "A. Stathopoulos, Y. Saad",
    title: "Restarting techniques for the (Jacobi-)Davidson symmetric eigenvalue methods",
    journal: "Electron. Trans. Numer. Anal.",
    volume: "7",
    pages: "163-181",
    year: 1998,
    doi: "",
};

// The genealogical spin couplings of the CSF basis (section 2.6).
static HELGAKER_JORGENSEN_OLSEN_2000: Citation = Citation::book(
    "T. Helgaker, P. Jørgensen, J. Olsen",
    "Molecular Electronic-Structure Theory",
    "Wiley, Chichester",
    2000,
    "10.1002/9781119019572",
);

// The correction vector of the Davidson step.
static OLSEN_JORGENSEN_SIMONS_1990: Citation = Citation {
    authors: "J. Olsen, P. Jørgensen, J. Simons",
    title: "Passing the one-billion limit in full configuration-interaction (FCI) calculations",
    journal: "Chem. Phys. Lett.",
    volume: "169",
    pages: "463-472",
    year: 1990,
    doi: "10.1016/0009-2614(90)85633-N",
};

/// The string-driven determinant engine (every CI, the CSF basis included, runs its operators in determinants).
pub(crate) fn determinant_engine() {
    cite(CI, &KNOWLES_HANDY_1984);
    cite(CI, &OLSEN_1988);
}

/// A Davidson solve with Olsen's correction; `kept_previous` when a collapse kept the previous Ritz vectors (GD+k).
pub(crate) fn davidson(kept_previous: bool) {
    cite(CI, &DAVIDSON_1975);
    cite(CI, &OLSEN_JORGENSEN_SIMONS_1990);
    if kept_previous {
        cite(CI, &STATHOPOULOS_SAAD_1998);
    }
}

/// A CI in the CSF basis (genealogical spin couplings).
pub(crate) fn csf_basis() {
    cite(CI, &HELGAKER_JORGENSEN_OLSEN_2000);
}

/// Whether the GD+k restart (an entry without a DOI) is cited.
#[cfg(test)]
pub(crate) fn gd_k_is_cited() -> bool {
    instrumentation::citations().iter().any(|r| matches!(r.reference, instrumentation::Reference::Entry(c) if std::ptr::eq(c, &STATHOPOULOS_SAAD_1998)))
}

#[cfg(test)]
pub(crate) fn is_cited(entry_doi: &str) -> bool {
    instrumentation::citations().iter().any(|r| r.reference.doi() == Some(entry_doi) && r.topics.iter().any(|t| t == CI))
}
