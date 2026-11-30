// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The program's own reference, cited when a run starts so that it leads the References section, and the integral
// library's: Ädelsten 0.5.0, which this release builds against, does not cite itself yet.

use instrumentation::{cite, Citation};

const PROGRAM: &str = "Program";
const LIBRARY: &str = "Integral library";

static FACETT: Citation =
    Citation::unpublished("E. D. Larsson", concat!("Facett ", env!("CARGO_PKG_VERSION"), ", a quantum chemistry program"), 2026);

/// Ädelsten 0.5.0, by the DOI of that version.
static AEDELSTEN: Citation = Citation::book(
    "E. D. Larsson",
    "Ädelsten 0.5.0: a library of molecular integrals over Gaussian basis functions",
    "Zenodo",
    2026,
    "10.5281/zenodo.24585066",
);

pub(crate) fn program() {
    cite(PROGRAM, &FACETT);
    cite(LIBRARY, &AEDELSTEN);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_program_cites_itself_and_its_library() {
        program();
        let cited = instrumentation::citations();
        for (entry, topic) in [(&FACETT, PROGRAM), (&AEDELSTEN, LIBRARY)] {
            let found = cited.iter().any(|r| matches!(r.reference, instrumentation::Reference::Entry(c) if std::ptr::eq(c, entry)) && r.topics.iter().any(|t| t == topic));
            assert!(found, "{} not cited", entry.title);
        }
    }
}
