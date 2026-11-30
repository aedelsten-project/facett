// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Which coordinates move. Every real QM atom moves unless the `frozen` key names it; ghost centres never move.
//
//   frozen = "2-3, 5z, 7-9xy"
//
// Items separated by commas, each a zero-based centre index (the library's centre order, which is the input's) or an
// inclusive range, optionally followed by any of `x`, `y`, `z`: no suffix freezes the whole atom, a suffix on a range
// applies to each atom of it, repeats merge. The components are along the input's Cartesian axes.
//
// A centre with every component frozen goes into the library's centre mask, which skips its work. A centre with only
// some components frozen stays active there (the integral work is shared by x, y and z) and its frozen components are
// zeroed here.

use aedelsten::arrays::matrix::{Matrix, MatrixTrait, MatrixTraitMut};

/// The axes' letters, in the gradient's row order.
const AXES: [char; 3] = ['x', 'y', 'z'];

/// One item of a `frozen` value: centres `first..=last`, and which of their components.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Item {
    first: usize,
    last: usize,
    axes: [bool; 3],
}

/// A parsed `frozen` value, before it is checked against the centres.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FrozenSpec {
    items: Vec<Item>,
}

impl FrozenSpec {
    /// Parses `"2-3, 5z, 7-9xy"`; an empty or blank value freezes nothing.
    pub fn parse(text: &str) -> Result<FrozenSpec, String> {
        let mut items = Vec::new();
        if text.trim().is_empty() {
            return Ok(FrozenSpec { items });
        }
        for raw in text.split(',') {
            let item = raw.trim();
            let bad = |why: &str| format!("frozen: '{item}' {why} (items like 2, 2-5, 5z or 7-9xy, comma-separated)");
            let digits_end = item.find(|c: char| AXES.contains(&c)).unwrap_or(item.len());
            let (range, suffix) = item.split_at(digits_end);
            let index = |s: &str| s.trim().parse::<usize>().map_err(|_| bad("is not a zero-based index or range"));
            let (first, last) = match range.split_once('-') {
                Some((a, b)) => (index(a)?, index(b)?),
                None => {
                    let i = index(range)?;
                    (i, i)
                }
            };
            if first > last {
                return Err(bad("is a range that runs backwards"));
            }
            let axes = if suffix.is_empty() {
                [true; 3]
            } else {
                let mut axes = [false; 3];
                for c in suffix.chars() {
                    let k = AXES.iter().position(|&a| a == c).ok_or_else(|| bad("has a component other than x, y, z"))?;
                    axes[k] = true;
                }
                axes
            };
            items.push(Item { first, last, axes });
        }
        Ok(FrozenSpec { items })
    }

    /// The frozen coordinates of a system whose gradient centres are `real` (one flag per centre: a real atom, or a
    /// ghost that never moves). Naming a ghost, or a centre past the last, is an error.
    pub fn resolve(&self, real: &[bool]) -> Result<FrozenCoordinates, String> {
        let mut frozen: Box<[[bool; 3]]> = real.iter().map(|&r| if r { [false; 3] } else { [true; 3] }).collect();
        let mut named = false;
        for item in &self.items {
            if item.last >= real.len() {
                return Err(format!("frozen: centre {} does not exist (the centres are 0-{})", item.last, real.len().saturating_sub(1)));
            }
            for (centre, (axes, &is_real)) in frozen[item.first..=item.last].iter_mut().zip(&real[item.first..=item.last]).enumerate() {
                if !is_real {
                    return Err(format!("frozen: centre {} is a ghost, which never moves", item.first + centre));
                }
                for (axis, &frozen_axis) in axes.iter_mut().zip(&item.axes) {
                    *axis |= frozen_axis;
                }
                named = true;
            }
        }
        let ghosts = real.iter().any(|&r| !r);
        Ok(FrozenCoordinates { frozen, fixes_frame: named || ghosts })
    }
}

/// Per gradient centre, which of its components are frozen (a ghost's all three).
#[derive(Debug, Clone, PartialEq)]
pub struct FrozenCoordinates {
    frozen: Box<[[bool; 3]]>,
    /// Something that does not move fixes the frame: a frozen component or a ghost centre.
    fixes_frame: bool,
}

impl FrozenCoordinates {
    /// The number of gradient centres.
    pub fn n_centres(&self) -> usize {
        self.frozen.len()
    }

    /// The library's frozen-centre mask: a centre is active while any of its components moves.
    pub fn active_centres(&self) -> Box<[bool]> {
        self.frozen.iter().map(|axes| axes.iter().any(|&f| !f)).collect()
    }

    /// The moving coordinates, `(centre, axis)` in the gradient's order: those a step moves.
    pub fn moving(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.frozen.iter().enumerate().flat_map(|(centre, axes)| axes.iter().enumerate().filter(|(_, f)| !**f).map(move |(axis, _)| (centre, axis)))
    }

    /// The number of moving coordinates.
    pub fn n_moving(&self) -> usize {
        self.frozen.iter().flatten().filter(|&&f| !f).count()
    }

    /// Whether anything that stays put fixes the frame, so that a free molecule's rigid motions are not zero modes.
    pub fn fixes_frame(&self) -> bool {
        self.fixes_frame
    }

    /// Whether a centre's axis is frozen.
    pub fn is_frozen(&self, centre: usize, axis: usize) -> bool {
        self.frozen[centre][axis]
    }

    /// Zeroes the frozen components of `gradient`, a `(3, n_centres)` matrix.
    pub fn zero_frozen(&self, gradient: &mut Matrix<f64>) -> Result<(), String> {
        if gradient.rows() != 3 || gradient.cols() != self.frozen.len() {
            return Err(format!("a gradient of {} x {} for {} centres", gradient.rows(), gradient.cols(), self.frozen.len()));
        }
        for (column, axes) in gradient.iter_col_mut().zip(self.frozen.iter()) {
            for (value, &frozen) in column.iter_mut().zip(axes) {
                if frozen {
                    *value = 0.0;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn items_ranges_and_components_parse_and_merge() {
        let spec = FrozenSpec::parse(" 2-3, 5z ,7-9xy, 5x").unwrap();
        let frozen = spec.resolve(&[true; 11]).unwrap();
        let none = [false; 3];
        let all = [true; 3];
        let expected: [[bool; 3]; 11] =
            [none, none, all, all, none, [true, false, true], none, [true, true, false], [true, true, false], [true, true, false], none];
        assert_eq!(&*frozen.frozen, &expected);
        assert_eq!(&*frozen.active_centres(), &[true, true, false, false, true, true, true, true, true, true, true]);
        assert_eq!(frozen.n_moving(), 33 - 6 - 2 - 6);
        assert!(frozen.fixes_frame());
    }

    #[test]
    fn components_frozen_by_union_freeze_the_centre_in_the_library() {
        let frozen = FrozenSpec::parse("1x, 1yz").unwrap().resolve(&[true; 3]).unwrap();
        assert_eq!(&*frozen.active_centres(), &[true, false, true]);
    }

    #[test]
    fn nothing_frozen_leaves_a_free_molecule_free() {
        let frozen = FrozenSpec::parse("").unwrap().resolve(&[true; 4]).unwrap();
        assert_eq!(frozen.n_moving(), 12);
        assert!(!frozen.fixes_frame());
        let with_ghost = FrozenSpec::parse("  ").unwrap().resolve(&[true, false, true]).unwrap();
        assert_eq!(&*with_ghost.active_centres(), &[true, false, true]);
        assert!(with_ghost.fixes_frame());
    }

    #[test]
    fn the_moving_coordinates_are_in_the_gradients_order() {
        let frozen = FrozenSpec::parse("0xz, 1").unwrap().resolve(&[true, true, true]).unwrap();
        let moving: Vec<_> = frozen.moving().collect();
        assert_eq!(moving, vec![(0, 1), (2, 0), (2, 1), (2, 2)]);
    }

    #[test]
    fn bad_values_are_errors() {
        for bad in ["a", "1-", "3-1", "2w", "1,,2", "-1", "2 x 3"] {
            assert!(FrozenSpec::parse(bad).is_err(), "'{bad}' parsed");
        }
        let spec = FrozenSpec::parse("4").unwrap();
        assert!(spec.resolve(&[true; 4]).is_err());
        let ghost = FrozenSpec::parse("0-2").unwrap();
        assert!(ghost.resolve(&[true, false, true]).is_err());
    }

    #[test]
    fn frozen_components_are_zeroed() {
        let frozen = FrozenSpec::parse("0y, 2").unwrap().resolve(&[true; 3]).unwrap();
        let mut gradient = Matrix::<f64>::new(3, 3);
        gradient.get_data_mut().iter_mut().enumerate().for_each(|(k, g)| *g = (k + 1) as f64);
        frozen.zero_frozen(&mut gradient).unwrap();
        assert_eq!(gradient.get_data(), &[1.0, 0.0, 3.0, 4.0, 5.0, 6.0, 0.0, 0.0, 0.0]);
        assert!(frozen.zero_frozen(&mut Matrix::<f64>::new(3, 2)).is_err());
    }
}
