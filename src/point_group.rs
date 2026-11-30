// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Point-group symmetry of the QM region: setting the group the user asked for
// (`--symmetry`), refusing groups this code cannot use, and printing what was found, for a run and for the
// `symmetry` stage (the dry run that only detects and reports).

use aedelsten::{AedelstenContext, Irrep, PointGroupRequest};

use crate::cli::{SymmetryChoice, SystemArgs};

/// Sets the group `args` asks for, or does nothing for C1 (the default). Any failure ends the run: a geometry
/// outside the tolerance, a name that is not the group or one of its subgroups, a group with complex characters.
pub(crate) fn set(ctx: &mut AedelstenContext, args: &SystemArgs) -> Result<(), String> {
    if args.symmetry == SymmetryChoice::C1 {
        return Ok(());
    }
    detect(ctx, args, &args.symmetry).map_err(|e| format!("{e} (run `facett symmetry --system {}` to see the molecule's group)", args.file))?;
    match refusal(ctx.get_point_group_name().map_err(|e| e.to_string())?, irreps(ctx)?) {
        Some(reason) => Err(reason),
        None => Ok(()),
    }
}

/// `set_symmetry` with `choice` (not C1) and the tolerances of `args`.
fn detect(ctx: &mut AedelstenContext, args: &SystemArgs, choice: &SymmetryChoice) -> Result<(), String> {
    let request = match choice {
        SymmetryChoice::C1 => unreachable!("C1 sets no symmetry"),
        SymmetryChoice::Highest => PointGroupRequest::Highest,
        SymmetryChoice::Named(name) => PointGroupRequest::Named { name, principal_axis: args.symmetry_axis },
    };
    let mut options = aedelsten::SymmetryOptions::default();
    if let Some(tolerance) = args.symmetry_tolerance {
        options.geometry_tolerance = tolerance;
    }
    ctx.set_symmetry(request, options).map_err(|e| format!("point group: {e}"))
}

fn irreps(ctx: &AedelstenContext) -> Result<&[Irrep], String> {
    ctx.get_irreps().map_err(|e| e.to_string())
}

/// Why this code cannot run in `group`, if it cannot: an irrep with complex characters (C3, C4h, S4, T, ...), whose
/// partner components aedelsten does not align.
fn refusal(group: &str, irreps: &[Irrep]) -> Option<String> {
    let complex: Vec<&str> = irreps.iter().filter(|irrep| irrep.reality > 1).map(|irrep| irrep.name.as_str()).collect();
    (!complex.is_empty()).then(|| {
        format!(
            "point group {group} has irreps with complex characters ({}), which this code does not handle: choose a \
             subgroup with real characters (--symmetry <name>, with --symmetry-axis for its orientation) or --symmetry c1",
            complex.join(", ")
        )
    })
}

/// Every irrep one-dimensional and real: determinants and orbitals have pure irreps without partners.
fn is_abelian(irreps: &[Irrep]) -> bool {
    irreps.iter().all(|irrep| irrep.dimension == 1 && irrep.reality == 1)
}

/// The "Point group" block: the group, its irreps with their AO counts, and the standard axes in the input's frame
/// (what the irrep names refer to; the principal axis is the standard z). Nothing without symmetry.
pub(crate) fn print(ctx: &AedelstenContext) -> Result<(), String> {
    let Ok(group) = ctx.get_point_group_name() else {
        return Ok(());
    };
    let irreps = irreps(ctx)?;
    let counts = ctx.get_ao_irrep_counts().map_err(|e| e.to_string())?;
    let axes = ctx.get_symmetry_standard_axes().map_err(|e| e.to_string())?;
    report::section("Point group");
    report::kv("Group", format!("{group}{}", if is_abelian(irreps) { " (Abelian)" } else { "" }));
    let listed: Vec<String> = irreps
        .iter()
        .zip(counts)
        .map(|(irrep, count)| match irrep.dimension {
            1 => format!("{} {count}", irrep.name),
            d => format!("{} {count} (dim {d})", irrep.name),
        })
        .collect();
    report::kv("Basis functions per irrep", listed.join(", "));
    for (label, axis) in ["Standard x", "Standard y", "Standard z (principal)"].iter().zip(&axes) {
        report::kv(label, axis_text(axis));
    }
    Ok(())
}

/// The outputs aedelsten cleans before handing them over, by the names `get_symmetrisation_report` takes (its operator
/// kinds' wire names, part of its C interface), and whether each is averaged (the environment: not symmetric by
/// construction) rather than checked strictly (anything above rounding refused).
const CLEANED_OUTPUTS: [(&str, bool); 18] = [
    ("oneint_overlap", false),
    ("oneint_kinetic", false),
    ("oneint_nuclear_attraction", false),
    ("oneint_external_multipole", true),
    ("oneint_core_aimp_point_charge", false),
    ("oneint_core_aimp_screened_coulomb", false),
    ("oneint_core_aimp_coulomb", false),
    ("oneint_core_aimp_projection", false),
    ("oneint_core_aimp_exchange", false),
    ("oneint_embedding_aimp_point_charge", true),
    ("oneint_embedding_aimp_screened_coulomb", true),
    ("oneint_embedding_aimp_coulomb", true),
    ("oneint_embedding_aimp_projection", true),
    ("oneint_embedding_aimp_spectrally_resolved_exchange", true),
    ("oneint_embedding_aimp_exchange", true),
    ("x2c_one_electron_hamiltonian", true),
    ("x2c_u_large", true),
    ("x2c_u_small", true),
];

/// What aedelsten's cleaning removed from each one-electron output, once the integrals are computed. Strict outputs
/// show rounding; averaged ones show how far the environment is from the group's symmetry, which makes averaging it
/// a model choice when it is large. Nothing without symmetry.
pub(crate) fn print_integral_reports(ctx: &AedelstenContext) -> Result<(), String> {
    if ctx.get_point_group_name().is_err() {
        return Ok(());
    }
    let mut rows = Vec::new();
    for (name, averaged) in CLEANED_OUTPUTS {
        for primitive in [false, true] {
            if let Some(r) = ctx.get_symmetrisation_report(name, primitive).map_err(|e| e.to_string())? {
                let output = format!("{}{}", name.trim_start_matches("oneint_"), if primitive { " (primitive)" } else { "" });
                let relative = if r.norm > 0.0 { r.removed_norm / r.norm } else { 0.0 };
                rows.push(format!(
                    "  {output:<46}{:<10}{:>12}{:>12}",
                    if averaged { "averaged" } else { "strict" },
                    report::short_e(r.max_abs_removed),
                    report::short_e(relative)
                ));
            }
        }
    }
    if rows.is_empty() {
        return Ok(());
    }
    report::section("Symmetrization of the one-electron integrals");
    report::say!("  {:<46}{:<10}{:>12}{:>12}", "Output", "Cleaning", "max change", "removed");
    report::say!("  {}", "-".repeat(80));
    for row in rows {
        report::say!("{row}");
    }
    report::say!("\n  removed: norm of what the cleaning took out, relative to the matrix's. Strict outputs show rounding;");
    report::say!("  averaged ones how far the environment is from the group's symmetry.");
    Ok(())
}

/// The `symmetry` stage: detects the group of the QM region (or checks the one `--symmetry` names), prints it and how
/// to ask for it, and says what would stop a run. A query: whatever it finds, the stage succeeds.
pub(crate) fn dry_run(ctx: &mut AedelstenContext, args: &SystemArgs) -> Result<(), String> {
    let choice = match &args.symmetry {
        SymmetryChoice::C1 => SymmetryChoice::Highest,
        other => other.clone(),
    };
    report::section("Symmetry check");
    report::kv("System file", &args.file);
    report::kv("Basis functions", ctx.get_n_cont());
    report::kv("Request", match &choice {
        SymmetryChoice::Named(name) => match args.symmetry_axis {
            Some(axis) => format!("{name}, principal axis along {}", axis_text(&axis)),
            None => name.clone(),
        },
        _ => "the highest group".to_string(),
    });
    report::kv("Geometry tolerance", format!("{} Bohr", report::short_e(args.symmetry_tolerance.unwrap_or(aedelsten::SymmetryOptions::default().geometry_tolerance))));
    let environment = environment(ctx, args);
    if let Err(e) = detect(ctx, args, &choice) {
        report::say!("\n  Not usable: {e}");
        if choice != SymmetryChoice::Highest && detect(ctx, args, &SymmetryChoice::Highest).is_ok() {
            // The name was the problem, not the geometry: show the group there is.
            report::say!("  The molecule's own group follows.");
        } else {
            // A looser --symmetry-tolerance is no way out: the integrals are computed at the input positions, and S, T
            // and V of a geometry 1e-7 Bohr off fail aedelsten's strict check (1e-10) instead.
            report::say!("  A geometry that is almost symmetric is refused, not treated as C1: give the coordinates");
            report::say!("  symmetric to full precision (the integrals use the input positions, so a looser");
            report::say!("  --symmetry-tolerance only moves the refusal to the overlap matrix), or run in C1 (the default).");
            return Ok(());
        }
    }
    print(ctx)?;
    let group = ctx.get_point_group_name().map_err(|e| e.to_string())?.to_string();
    let irreps = irreps(ctx)?;
    report::say!("");
    if let Some(reason) = refusal(&group, irreps) {
        report::say!("  A run would refuse this group: {reason}.");
    } else if group.eq_ignore_ascii_case("C1") {
        report::say!("  No symmetry: run without --symmetry (C1 is the default).");
    } else {
        let axis = ctx.get_symmetry_standard_axes().map_err(|e| e.to_string())?[2];
        report::say!("  To use it: --symmetry {group} --symmetry-axis {}   (or --symmetry auto)", axis_text(&axis));
        if !is_abelian(irreps) {
            report::say!("  Not Abelian: a CASSCF whose active space holds only part of a degenerate set must run in one of");
            report::say!("  {group}'s Abelian subgroups (--symmetry <name>, --symmetry-axis for its orientation; a name that");
            report::say!("  is not a subgroup is refused with the list of those that are).");
        }
    }
    // The subgroups and their orientations are not listed: Ädelsten does not give them.
    if let Some(environment) = environment {
        report::say!("  Detection saw the QM region only. The environment ({environment}) would be averaged over the group");
        report::say!("  in a run; the integral reports then say by how much it changed.");
    }
    Ok(())
}

/// What of the environment the input and flags bring in, if any.
fn environment(ctx: &AedelstenContext, args: &SystemArgs) -> Option<String> {
    let mut parts = Vec::new();
    if ctx.has_embedding_aimp() {
        parts.push("embedding AIMPs");
    }
    if args.xfield.is_some() {
        parts.push("external multipoles");
    }
    if args.polarizable.is_some() {
        parts.push("polarizable sites");
    }
    (!parts.is_empty()).then(|| parts.join(", "))
}

/// A direction as `x,y,z`, ready for `--symmetry-axis`: six decimals, trailing zeros and negative zeros dropped.
fn axis_text(axis: &[f64; 3]) -> String {
    let component = |x: f64| {
        let text = format!("{x:.6}");
        let text = text.trim_end_matches('0').trim_end_matches('.');
        if text == "-0" { "0".to_string() } else { text.to_string() }
    };
    axis.iter().map(|&x| component(x)).collect::<Vec<_>>().join(",")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn irrep(name: &str, dimension: usize, reality: usize) -> Irrep {
        Irrep { name: name.to_string(), dimension, reality }
    }

    fn context(tag: &str, input: &str) -> AedelstenContext {
        let path = std::env::temp_dir().join(format!("point_group_test_{}_{tag}.inp", std::process::id()));
        std::fs::write(&path, input).unwrap();
        let ctx = AedelstenContext::new(path.to_str().unwrap(), aedelsten::ContractionType::General, &aedelsten_mpi::Communicator::single()).unwrap();
        std::fs::remove_file(&path).ok();
        ctx
    }

    fn args(symmetry: SymmetryChoice) -> SystemArgs {
        SystemArgs { file: "x.inp".to_string(), symmetry, ..SystemArgs::default() }
    }

    // Water in the yz plane, C2 along z.
    const WATER: &str = "Basis set\n    O.STO-3G\n    O1 0.0 0.0 0.2217\nEnd of Basis\n\
                         Basis set\n    H.STO-3G\n    H1 0.0 1.4309 -0.8867\n    H2 0.0 -1.4309 -0.8867\nEnd of Basis\n";
    // Ammonia, C3 along z: C3v, with E.
    const AMMONIA: &str = "Basis set\n    N.STO-3G\n    N1 0.0 0.0 0.0\nEnd of Basis\n\
                           Basis set\n    H.STO-3G\n    H1 1.7720 0.0 -0.7220\n    H2 -0.8860 1.5345970155 -0.7220\n    \
                           H3 -0.8860 -1.5345970155 -0.7220\nEnd of Basis\n";

    #[test]
    fn groups_with_complex_characters_are_refused_and_real_ones_are_not() {
        let c3 = [irrep("A", 1, 1), irrep("E", 2, 2)];
        let reason = refusal("C3", &c3).expect("a refusal");
        assert!(reason.contains("C3") && reason.contains("E") && reason.contains("--symmetry c1"), "{reason}");
        assert_eq!(refusal("C3v", &[irrep("A1", 1, 1), irrep("A2", 1, 1), irrep("E", 2, 1)]), None);
        assert!(!is_abelian(&c3));
        assert!(!is_abelian(&[irrep("A1", 1, 1), irrep("E", 2, 1)]));
        assert!(is_abelian(&[irrep("A1", 1, 1), irrep("B2", 1, 1)]));
    }

    #[test]
    fn axes_print_ready_to_paste() {
        assert_eq!(axis_text(&[0.0, -0.0, 1.0]), "0,0,1");
        assert_eq!(axis_text(&[-1e-12, 0.7071067811865476, -0.7071067811865476]), "0,0.707107,-0.707107");
    }

    #[test]
    fn c1_sets_nothing_and_auto_finds_the_group() {
        let mut ctx = context("c1", WATER);
        set(&mut ctx, &args(SymmetryChoice::C1)).unwrap();
        assert!(ctx.get_point_group_name().is_err(), "C1 is the default: no symmetry set");

        let mut ctx = context("auto", WATER);
        set(&mut ctx, &args(SymmetryChoice::Highest)).unwrap();
        assert_eq!(ctx.get_point_group_name().unwrap(), "C2v");
        let mut ctx = context("ammonia", AMMONIA);
        set(&mut ctx, &args(SymmetryChoice::Highest)).unwrap();
        assert_eq!(ctx.get_point_group_name().unwrap(), "C3v");
    }

    #[test]
    fn a_named_subgroup_is_taken_in_the_orientation_asked_for() {
        // Water's mirror planes are xz and yz: Cs about either, by the plane's normal.
        for normal in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            let mut ctx = context("cs", WATER);
            let a = SystemArgs { symmetry_axis: Some(normal), ..args(SymmetryChoice::Named("Cs".to_string())) };
            set(&mut ctx, &a).unwrap();
            assert_eq!(ctx.get_point_group_name().unwrap(), "Cs");
            let z = ctx.get_symmetry_standard_axes().unwrap()[2];
            assert!((z[0] * normal[0] + z[1] * normal[1] + z[2] * normal[2]).abs() > 1.0 - 1e-8, "{z:?} along {normal:?}");
        }
    }

    #[test]
    fn a_name_outside_the_group_and_a_distorted_geometry_end_the_run() {
        let mut ctx = context("d2h", WATER);
        let error = set(&mut ctx, &args(SymmetryChoice::Named("D2h".to_string()))).unwrap_err();
        assert!(error.contains("facett symmetry"), "{error}");
        let distorted = WATER.replace("H2 0.0 -1.4309", "H2 0.0 -1.4310");
        let mut ctx = context("distorted", &distorted);
        assert!(set(&mut ctx, &args(SymmetryChoice::Highest)).is_err(), "1e-4 Bohr off is refused at the default tolerance");
        let mut ctx = context("loosened", &distorted);
        let loose = SystemArgs { symmetry_tolerance: Some(1e-3), ..args(SymmetryChoice::Highest) };
        set(&mut ctx, &loose).unwrap();
        assert_eq!(ctx.get_point_group_name().unwrap(), "C2v");
    }

    #[test]
    fn the_dry_run_succeeds_whatever_it_finds() {
        let mut ctx = context("dry", WATER);
        dry_run(&mut ctx, &args(SymmetryChoice::C1)).unwrap();
        assert_eq!(ctx.get_point_group_name().unwrap(), "C2v", "C1 (no flag) means: detect the highest group");
        let mut ctx = context("dry_bad", WATER);
        dry_run(&mut ctx, &args(SymmetryChoice::Named("D2h".to_string()))).unwrap();
    }
}
