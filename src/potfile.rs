// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Potential files of the polarizable-embedding library (`pe-potential`), converted to the xfield format the
// integral library reads. The format, by sections:
//
//   @COORDINATES             n, then the unit (AA: angstrom, AU: bohr), then n lines `label x y z`
//   @MULTIPOLES              blocks `ORDER k`, a count, then lines `site m_1 ... m_c` (c = (k+1)(k+2)/2 components,
//                            x descending, then y: x y z; xx xy xz yy yz zz; ...), bare Cartesian moments
//   @POLARIZABILITIES        blocks `ORDER 1 1` (dipole-dipole; no other order is taken), a count, then lines
//                            `site xx xy xz yy yz zz`
//   EXCLISTS                 `n m`, then n lines of m site numbers: a site, then the sites it does not interact with
//                            (zeros pad), for both the multipoles' field at it and the polarizabilities' coupling
//
// Sites are numbered from 1 in the order of the coordinates. A site missing from an order's block has zero moments of
// that order. The xfield format excludes by fragment (two sites of one fragment do not see each other), so the
// exclusion lists must split the sites into disjoint groups, each site excluding exactly the other members of its
// group; lists of another shape are refused. The coordinates keep their unit (the integral library converts them as
// it does the molecule's).

use std::collections::HashMap;
use std::fmt::Write as _;

/// A potential file's sites: positions as written, the unit's xfield name, the multipoles by order, the
/// polarizabilities, and each site's fragment from the exclusion lists.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Potential {
    positions: Vec<[f64; 3]>,
    unit: &'static str,
    /// Per order k (0..=the highest), each site's (k+1)(k+2)/2 components, zero where the block leaves it out.
    multipoles: Vec<Vec<Vec<f64>>>,
    polarizabilities: Option<Vec<[f64; 6]>>,
    /// The fragment of every site (from 1), or none without exclusion lists.
    fragments: Option<Vec<usize>>,
}

/// The components of one multipole order.
fn components(order: usize) -> usize {
    (order + 1) * (order + 2) / 2
}

impl Potential {
    /// The potential file's text read (`name` for the messages).
    pub(crate) fn parse(text: &str, name: &str) -> Result<Potential, String> {
        let error = |line: usize, what: String| format!("{name}, line {line}: {what}");
        let mut positions: Option<Vec<[f64; 3]>> = None;
        let mut unit = "";
        let mut multipoles: Vec<Vec<Vec<f64>>> = Vec::new();
        let mut polarizabilities: Option<Vec<[f64; 6]>> = None;
        let mut exclusions: Option<Vec<Vec<usize>>> = None;

        // Blank lines and comments (! or #) skipped.
        let mut lines = text.lines().enumerate().map(|(k, l)| (k + 1, l.trim())).filter(|(_, l)| !l.is_empty() && !l.starts_with('!') && !l.starts_with('#')).peekable();
        let number = |line: usize, token: Option<&str>, what: &str| -> Result<usize, String> {
            token.and_then(|t| t.parse::<usize>().ok()).ok_or_else(|| error(line, format!("expected {what}")))
        };
        let reals = |line: usize, tokens: &[&str], count: usize, what: &str| -> Result<Vec<f64>, String> {
            if tokens.len() < count {
                return Err(error(line, format!("expected {count} numbers ({what}), found {}", tokens.len())));
            }
            tokens[..count].iter().map(|t| t.parse::<f64>().map_err(|_| error(line, format!("'{t}' is not a number ({what})")))).collect()
        };
        while let Some((at, header)) = lines.next() {
            let section = header.to_ascii_uppercase();
            match section.as_str() {
                "@COORDINATES" => {
                    let (line, count) = lines.next().ok_or_else(|| error(at, "the site count missing".to_string()))?;
                    let n = number(line, count.split_whitespace().next(), "the number of sites")?;
                    let (line, given) = lines.next().ok_or_else(|| error(at, "the unit missing".to_string()))?;
                    unit = match given.to_ascii_uppercase().as_str() {
                        "AA" => "Angstrom",
                        "AU" => "Bohr",
                        other => return Err(error(line, format!("unknown unit '{other}' (AA for angstrom, AU for bohr)"))),
                    };
                    let mut sites = Vec::with_capacity(n);
                    for _ in 0..n {
                        let (line, text) = lines.next().ok_or_else(|| error(at, format!("{n} sites announced, the file ends after {}", sites.len())))?;
                        let tokens: Vec<&str> = text.split_whitespace().collect();
                        let xyz = reals(line, tokens.get(1..).unwrap_or(&[]), 3, "a label and x y z")?;
                        sites.push([xyz[0], xyz[1], xyz[2]]);
                    }
                    positions = Some(sites);
                }
                "@MULTIPOLES" | "@POLARIZABILITIES" => {
                    let n_sites = positions.as_ref().map(Vec::len).ok_or_else(|| error(at, format!("{header} before @COORDINATES")))?;
                    let polarizability = section == "@POLARIZABILITIES";
                    while let Some(&(line, text)) = lines.peek() {
                        let tokens: Vec<&str> = text.split_whitespace().collect();
                        if !tokens.first().is_some_and(|t| t.eq_ignore_ascii_case("ORDER")) {
                            break;
                        }
                        lines.next();
                        let orders: Vec<usize> = tokens[1..].iter().map(|t| number(line, Some(t), "an order")).collect::<Result<_, _>>()?;
                        let width = if polarizability {
                            if orders != [1, 1] {
                                return Err(error(line, format!("polarizabilities of order {} are not taken (dipole-dipole, ORDER 1 1, only)", tokens[1..].join(" "))));
                            }
                            6
                        } else {
                            let [k] = orders[..] else { return Err(error(line, "expected ORDER <k>".to_string())) };
                            components(k)
                        };
                        let (count_line, count) = lines.next().ok_or_else(|| error(line, "the count missing".to_string()))?;
                        let count = number(count_line, count.split_whitespace().next(), "the number of sites in the block")?;
                        let mut values = vec![vec![0.0; width]; n_sites];
                        for _ in 0..count {
                            let (line, text) = lines.next().ok_or_else(|| error(count_line, format!("{count} sites announced, the file ends early")))?;
                            let tokens: Vec<&str> = text.split_whitespace().collect();
                            let site = number(line, tokens.first().copied(), "a site number")?;
                            if site == 0 || site > n_sites {
                                return Err(error(line, format!("site {site} of {n_sites}")));
                            }
                            values[site - 1] = reals(line, &tokens[1..], width, "the components")?;
                        }
                        if polarizability {
                            if polarizabilities.is_some() {
                                return Err(error(line, "a second block of dipole-dipole polarizabilities".to_string()));
                            }
                            polarizabilities = Some(values.into_iter().map(|v| [v[0], v[1], v[2], v[3], v[4], v[5]]).collect());
                        } else {
                            let k = orders[0];
                            if multipoles.len() <= k {
                                multipoles.resize(k + 1, Vec::new());
                            }
                            if !multipoles[k].is_empty() {
                                return Err(error(line, format!("a second block of order {k}")));
                            }
                            multipoles[k] = values;
                        }
                    }
                }
                "EXCLISTS" | "@EXCLISTS" => {
                    let n_sites = positions.as_ref().map(Vec::len).ok_or_else(|| error(at, "EXCLISTS before @COORDINATES".to_string()))?;
                    let (line, size) = lines.next().ok_or_else(|| error(at, "the list sizes missing".to_string()))?;
                    let tokens: Vec<&str> = size.split_whitespace().collect();
                    let (count, width) = (number(line, tokens.first().copied(), "the number of lists")?, number(line, tokens.get(1).copied(), "the list length")?);
                    let mut lists = vec![Vec::new(); n_sites];
                    for _ in 0..count {
                        let (line, text) = lines.next().ok_or_else(|| error(at, format!("{count} lists announced, the file ends early")))?;
                        let numbers: Vec<usize> = text.split_whitespace().take(width).map(|t| number(line, Some(t), "a site number")).collect::<Result<_, _>>()?;
                        let site = *numbers.first().ok_or_else(|| error(line, "an empty list".to_string()))?;
                        if site == 0 || site > n_sites || numbers.iter().any(|&j| j > n_sites) {
                            return Err(error(line, format!("a site outside 1..={n_sites}")));
                        }
                        lists[site - 1] = numbers[1..].iter().filter(|&&j| j != 0).map(|&j| j - 1).collect();
                    }
                    exclusions = Some(lists);
                }
                _ if section.starts_with('@') => return Err(error(at, format!("the section {header} is not taken"))),
                _ => return Err(error(at, format!("expected a section (@COORDINATES, @MULTIPOLES, @POLARIZABILITIES, EXCLISTS), found '{header}'"))),
            }
        }

        let positions = positions.ok_or_else(|| format!("{name}: no @COORDINATES section"))?;
        let n_sites = positions.len();
        for order in multipoles.iter_mut().enumerate().filter(|(_, o)| o.is_empty()).map(|(_, o)| o) {
            *order = vec![Vec::new(); n_sites];
        }
        for (k, order) in multipoles.iter_mut().enumerate() {
            order.iter_mut().filter(|v| v.is_empty()).for_each(|v| *v = vec![0.0; components(k)]);
        }
        if multipoles.is_empty() && polarizabilities.is_none() {
            return Err(format!("{name}: neither multipoles nor polarizabilities"));
        }
        let fragments = exclusions.map(|lists| fragments_of(&lists).map_err(|e| format!("{name}: {e}"))).transpose()?;
        Ok(Potential { positions, unit, multipoles, polarizabilities, fragments })
    }

    pub(crate) fn has_multipoles(&self) -> bool {
        !self.multipoles.is_empty()
    }

    pub(crate) fn has_polarizabilities(&self) -> bool {
        self.polarizabilities.is_some()
    }

    /// For the run header: the sites, the multipoles' order, the polarizabilities, the exclusion groups.
    pub(crate) fn describe(&self) -> String {
        let mut parts = vec![format!("{} sites", self.positions.len())];
        if self.has_multipoles() {
            parts.push(format!("multipoles to order {}", self.multipoles.len() - 1));
        }
        if self.has_polarizabilities() {
            parts.push("dipole-dipole polarizabilities".to_string());
        }
        if let Some(fragments) = &self.fragments {
            parts.push(format!("exclusions in {} groups", fragments.iter().max().unwrap_or(&0)));
        }
        parts.join(", ")
    }

    /// The xfield file: the header `n unit nOrd p nFrag`, then per site its fragment (with exclusion lists), x y z,
    /// the moments of orders 0..=nOrd and the anisotropic polarizability.
    pub(crate) fn to_xfield(&self) -> String {
        let n_ord = self.multipoles.len() as i64 - 1;
        let p = if self.has_polarizabilities() { 2 } else { 0 };
        let n_frag = usize::from(self.fragments.is_some());
        let mut out = format!("{} {} {n_ord} {p} {n_frag}\n", self.positions.len(), self.unit);
        for (s, position) in self.positions.iter().enumerate() {
            if let Some(fragments) = &self.fragments {
                let _ = write!(out, "{} ", fragments[s]);
            }
            let values = position
                .iter()
                .chain(self.multipoles.iter().flat_map(|order| order[s].iter()))
                .chain(self.polarizabilities.iter().flat_map(|all| all[s].iter()));
            let line: Vec<String> = values.map(|v| format!("{v:.17e}")).collect();
            out.push_str(&line.join(" "));
            out.push('\n');
        }
        out
    }
}

/// Each site's fragment (from 1, in the order of the first site of each group) from its exclusion list: the groups
/// `{i} + excluded(i)` must be disjoint and each site's list the rest of its group.
fn fragments_of(lists: &[Vec<usize>]) -> Result<Vec<usize>, String> {
    let group = |i: usize| -> Vec<usize> {
        let mut g: Vec<usize> = lists[i].iter().copied().chain(std::iter::once(i)).collect();
        g.sort_unstable();
        g.dedup();
        g
    };
    let mut fragment_of_group: HashMap<Vec<usize>, usize> = HashMap::new();
    let mut fragments = Vec::with_capacity(lists.len());
    for i in 0..lists.len() {
        let mine = group(i);
        if let Some(&j) = mine.iter().find(|&&j| group(j) != mine) {
            return Err(format!(
                "the exclusion lists of sites {} and {} differ: they are taken as fragments (sites that do not see each other in pairs), which needs each site to exclude exactly the other sites of its group",
                i + 1,
                j + 1
            ));
        }
        let next = fragment_of_group.len() + 1;
        fragments.push(*fragment_of_group.entry(mine).or_insert(next));
    }
    Ok(fragments)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two waters' sites in angstrom: charges, dipoles and quadrupoles, anisotropic polarizabilities on four of them,
    /// each water's sites excluding each other.
    const TWO_WATERS: &str = "@COORDINATES\n6\nAA\nO 0.9 1.5 -0.08\nH 0.02 1.3 -0.09\nH 1.1 2.0 0.7\nO 1.6 -1.2 -0.08\nH 1.6 -0.26 -0.09\nH 2.3 -1.5 0.57\n\
        @MULTIPOLES\nORDER 0\n6\n1 -0.74\n2 0.37\n3 0.37\n4 -0.74\n5 0.37\n6 0.37\n\
        ORDER 1\n2\n1 -0.13 0.05 0.13\n4 0.10 0.12 0.11\n\
        ORDER 2\n1\n1 -3.9 0.3 0.17 -4.5 0.42 -4.2\n\
        @POLARIZABILITIES\nORDER 1 1\n4\n1 5.5 -0.09 -0.07 5.6 -0.12 5.5\n2 3.5 0.3 -0.07 1.7 -0.35 1.4\n4 5.6 0.09 -0.12 5.5 0.07 5.6\n5 1.5 -0.04 -0.37 3.6 0.1 1.5\n\
        exclists\n6 3\n1 2 3\n2 1 3\n3 1 2\n4 5 6\n5 4 6\n6 4 5\n";

    fn numbers(line: &str) -> Vec<f64> {
        line.split_whitespace().map(|t| t.parse().unwrap()).collect()
    }

    /// The xfield of the two waters: the header (6 sites in angstrom, quadrupoles, anisotropic polarizabilities, one
    /// fragment number), each water a fragment, the moments of orders a site was not listed in zero, a site without
    /// polarizability all zeros.
    #[test]
    fn a_potential_file_becomes_an_xfield_file() {
        let potential = Potential::parse(TWO_WATERS, "two_waters.pot").unwrap();
        let xfield = potential.to_xfield();
        let lines: Vec<&str> = xfield.lines().collect();
        assert_eq!(lines[0], "6 Angstrom 2 2 1");
        assert_eq!(lines.len(), 7);
        // fragment, x y z, q, mu (3), Q (6), alpha (6).
        let first = numbers(lines[1]);
        assert_eq!(first.len(), 1 + 3 + 1 + 3 + 6 + 6);
        assert_eq!(&first[..5], &[1.0, 0.9, 1.5, -0.08, -0.74]);
        assert_eq!(&first[5..8], &[-0.13, 0.05, 0.13]);
        assert_eq!(&first[8..14], &[-3.9, 0.3, 0.17, -4.5, 0.42, -4.2]);
        assert_eq!(&first[14..], &[5.5, -0.09, -0.07, 5.6, -0.12, 5.5]);
        let third = numbers(lines[3]);
        assert_eq!(third[0], 1.0);
        assert!(third[5..].iter().all(|&v| v == 0.0), "{third:?}");
        let fourth = numbers(lines[4]);
        assert_eq!((fourth[0], fourth[4]), (2.0, -0.74));
        assert_eq!(&fourth[5..8], &[0.10, 0.12, 0.11]);
        assert_eq!(potential.describe(), "6 sites, multipoles to order 2, dipole-dipole polarizabilities, exclusions in 2 groups");
    }

    /// A file of polarizabilities alone (in bohr, no exclusions) has no multipole columns, and one of multipoles alone
    /// no polarizability columns.
    #[test]
    fn multipoles_and_polarizabilities_are_each_optional() {
        let only_alpha = Potential::parse("@COORDINATES\n1\nAU\nX 0 0 5\n@POLARIZABILITIES\nORDER 1 1\n1\n1 2 0 0 2 0 2\n", "a.pot").unwrap();
        assert!(!only_alpha.has_multipoles() && only_alpha.has_polarizabilities());
        assert_eq!(only_alpha.to_xfield().lines().next(), Some("1 Bohr -1 2 0"));
        assert_eq!(numbers(only_alpha.to_xfield().lines().nth(1).unwrap()).len(), 3 + 6);
        let only_charges = Potential::parse("@COORDINATES\n1\nAU\nX 0 0 5\n@MULTIPOLES\nORDER 0\n1\n1 0.5\n", "q.pot").unwrap();
        assert!(only_charges.has_multipoles() && !only_charges.has_polarizabilities());
        assert_eq!(only_charges.to_xfield().lines().next(), Some("1 Bohr 0 0 0"));
    }

    /// Refused: an unknown unit, polarizabilities other than dipole-dipole, exclusion lists that are not groups, a
    /// file with neither multipoles nor polarizabilities, a site number out of range.
    #[test]
    fn what_the_xfield_format_cannot_hold_is_refused() {
        let site = "@COORDINATES\n3\nAU\nX 0 0 0\nX 0 0 3\nX 0 0 6\n";
        let cases = [
            ("@COORDINATES\n1\nNM\nX 0 0 0\n@MULTIPOLES\nORDER 0\n1\n1 1\n".to_string(), "unknown unit 'NM'"),
            (format!("{site}@POLARIZABILITIES\nORDER 1 2\n1\n1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1\n"), "ORDER 1 1, only"),
            (format!("{site}@MULTIPOLES\nORDER 0\n1\n1 1\nEXCLISTS\n3 2\n1 2\n2 3\n3 0\n"), "exclusion lists of sites"),
            (site.to_string(), "neither multipoles nor polarizabilities"),
            (format!("{site}@MULTIPOLES\nORDER 0\n1\n4 1\n"), "site 4 of 3"),
        ];
        for (text, expected) in cases {
            let e = Potential::parse(&text, "x.pot").unwrap_err();
            assert!(e.contains(expected), "{e}");
        }
    }
}
