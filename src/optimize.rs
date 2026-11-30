// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The `optimize` stage: the geometry of the QM atoms optimized (`gradients::Optimizer`) from the SCF of the stage
// right before it, in Cartesian coordinates in the environment's frame. Each new geometry is a new system: the job's
// input with the gradient centres moved (`SystemSetup::at_positions`; the environment stays where it is), built as
// the job built its first, its SCF with the SCF stage's parameters from the previous geometry's orbitals projected
// onto the new basis, then its gradient (`stages::nuclear_gradient`). The system's and the SCF's report of each
// geometry are captured and shown only when that geometry fails; their warnings are shown once each. One row per
// geometry is printed, the trajectory written to `<stem>.opt.xyz` as it goes (the root writes), and at the end the
// final geometry, its orbitals in `<stem>.scf.h5`, and the system at it for the stages after.
//
// The model Hessian has the QM atoms (real gradient centres) and, as fixed atoms, the embedding AIMPs whose block
// names an element (point charges have none). With polarizable sites, each geometry's induced dipoles start from the
// previous geometry's. With a point group the search runs over the totally symmetric displacements only, so every
// geometry keeps the start's symmetry.

use std::collections::HashSet;
use std::io::Write;

use aedelsten::arrays::matrix::MatrixTrait;
use scf::{SCFParameters, SCFResult};

use crate::cli::SystemArgs;
use crate::stages::{self, MovingCoordinates, ScfInput, ScfSettings};
use crate::system::{self, JobNeeds, System, SystemSetup};

/// What a new geometry's system is built from: the job's system settings and needs.
pub(crate) struct Rebuild {
    pub(crate) args: SystemArgs,
    pub(crate) needs: JobNeeds,
}

/// The optimization from `start`, the SCF of `system` with parameters `scf` and settings `settings`. On success
/// `system` is the final geometry's and its SCF is returned; `stem` names the files. Collective under MPI: every rank
/// takes the root's positions.
pub(crate) fn run(system: &mut System, rebuild: &Rebuild, params: &gradients::OptimizeParameters, scf: &SCFParameters, start: SCFResult, settings: &ScfSettings, stem: &str) -> Result<SCFResult, String> {
    let MovingCoordinates { geometry, real, frozen, project } = MovingCoordinates::of(system, &params.moving)?;
    let n_centres = geometry.len();
    let symmetry = point_group_operations(system, n_centres)?;
    let start_positions: Vec<[f64; 3]> = geometry.iter().map(|g| g.position).collect();
    let mut atoms: Vec<gradients::model_hessian::ModelAtom> = geometry
        .iter()
        .enumerate()
        .filter(|(_, g)| g.kind == aedelsten::AtomKind::Real)
        .map(|(centre, g)| gradients::model_hessian::ModelAtom { atomic_number: g.atomic_number, position: g.position, centre: Some(centre) })
        .collect();
    // The embedding AIMPs whose block names an element, fixed atoms of the model.
    let mut sites = vec![aedelsten::EmbeddingAimpSite { atomic_number: 0, position: [0.0; 3], charge: 0.0 }; system.ctx.get_n_embedding_aimps()];
    system.ctx.get_embedding_aimp_sites(&mut sites).map_err(|e| e.to_string())?;
    atoms.extend(sites.iter().filter(|site| site.atomic_number > 0).map(|site| gradients::model_hessian::ModelAtom { atomic_number: site.atomic_number, position: site.position, centre: None }));
    let n_environment = gradients::model_hessian::reached(&atoms).iter().filter(|a| a.centre.is_none()).count();
    let space = gradients::optimizer::coordinate_space(&frozen, &start_positions, project, &symmetry)?;
    let n_searched = space.cols();
    let hessian = gradients::model_hessian::lindh(&atoms, n_centres);
    let mut optimizer = gradients::Optimizer::new(hessian, space, frozen.n_moving(), params.trust_radius, params.convergence)?;
    gradients::cite_geometry_optimization();

    report::section("Geometry optimization");
    report::kv("Method", stages::scf_method(&start, settings));
    report::kv("Moving coordinates", format!("{} of {} (Cartesian, the input's frame)", frozen.n_moving(), 3 * real.iter().filter(|&&r| r).count()));
    if let Ok(group) = system.ctx.get_point_group_name() {
        report::kv("Point group", format!("{group}: the totally symmetric displacements only ({n_searched} coordinates searched)"));
    }
    report::kv("Rigid motions", if project { format!("projected out ({} coordinates searched)", n_searched) } else { "fixed by the environment or what is frozen".to_string() });
    report::kv("Hessian", format!("model (bonds, bends and torsions of the QM atoms and {n_environment} embedding AIMPs within reach), BFGS updates"));
    report::kv("Step", format!("rational function, restricted to a trust radius (first {} bohr)", params.trust_radius));
    let c = &params.convergence;
    report::kv(
        "Convergence",
        format!(
            "gradient max {} and RMS {} Eh/bohr, step max {} and RMS {} bohr, energy change {} Eh",
            report::short_e(c.max_gradient),
            report::short_e(c.rms_gradient),
            report::short_e(c.max_step),
            report::short_e(c.rms_step),
            report::short_e(c.energy_change)
        ),
    );
    report::kv("Steps at most", params.max_steps);
    let trajectory = std::env::current_dir().map_err(|e| e.to_string())?.join(format!("{stem}.opt.xyz"));
    report::kv("Trajectory", trajectory.display());
    if runtime::communicator::is_root() {
        std::fs::File::create(&trajectory).map_err(|e| format!("could not write {}: {e}", trajectory.display()))?;
    }
    report::kv("SCF, Time", "each geometry's Fock builds and wall time, its SCF and gradient (the first: its SCF the stage before, the time its gradient's)");
    report::say!("");
    report::say!(
        "  {:>4}  {:>18}  {:>10}  {:>9}  {:>9}  {:>9}  {:>9}  {:>7}  {:>4}  {:>8}",
        "Geom", "Energy (Eh)", "Change", "Max grad", "RMS grad", "Max step", "RMS step", "Trust", "SCF", "Time (s)"
    );

    let mut positions: Box<[f64]> = start_positions.iter().flatten().copied().collect();
    let mut result = start;
    let mut seen = HashSet::new();
    let mut skipped_updates = 0;
    // The current geometry's wall time so far: its SCF (none for the first, which the stage before made).
    let mut started = std::time::Instant::now();
    for geometry_count in 1..=params.max_steps {
        let gradient = stages::nuclear_gradient(system, &frozen, &result, settings)?;
        let next = optimizer.accept(&positions, result.energy, gradient.get_data());
        let report = match &next {
            gradients::Next::Converged(report) | gradients::Next::Step { report, .. } => *report,
        };
        skipped_updates += usize::from(report.updated == Some(false));
        print_row(geometry_count, &report, result.iterations, started.elapsed().as_secs_f64());
        append_frame(&trajectory, &geometry, &positions, geometry_count, result.energy)?;
        let mut trial = match next {
            gradients::Next::Converged(report) => {
                report::say!("");
                let how = if report.met.iter().all(|&m| m) {
                    String::new()
                } else {
                    format!(" (the gradient below 1/{} of its thresholds and the step within its; the energy change not)", gradients::optimizer::GRADIENT_MARGIN)
                };
                report::kv("Converged", format!("at geometry {geometry_count}{how}"));
                return finish(system, &geometry, &positions, result, &gradient, &real, &frozen, skipped_updates, stem);
            }
            gradients::Next::Step { positions, .. } => positions,
        };
        if geometry_count == params.max_steps {
            break;
        }
        loop {
            system.comm.broadcast(&mut trial, 0).map_err(|e| format!("broadcasting the geometry: {e:?}"))?;
            let tried = geometry_count + 1;
            started = std::time::Instant::now();
            result = captured(&mut seen, &format!("geometry {tried}"), || scf_at(system, rebuild, scf, &result, &trial))?;
            match optimizer.judge(result.energy) {
                gradients::Judgement::Accept => break,
                gradients::Judgement::Retry { positions: retry, rise, trust_radius } => {
                    report::say!(
                        "  {:>4}  {:>18.10}  {:>10}  {:<49}  {:>4}  {:>8.1}",
                        "",
                        result.energy,
                        format!("{rise:+.2e}"),
                        format!("rejected (the energy rose); trust radius {trust_radius:.3}"),
                        result.iterations,
                        started.elapsed().as_secs_f64()
                    );
                    trial = retry;
                }
            }
        }
        positions = trial;
    }
    Err(format!("the geometry optimization did not converge in {} geometries (max-geometries); the last is in {}", params.max_steps, trajectory.display()))
}

/// One row of the table: the geometry, its energy and change, its gradient, the next step and the trust radius it was
/// made with (a criterion met is marked `*`), its SCF's Fock builds and its wall time (s).
fn print_row(count: usize, r: &gradients::StepReport, scf_iterations: usize, seconds: f64) {
    let mark = |value: f64, met: bool| format!("{value:.2e}{}", if met { "*" } else { " " });
    let change = r.energy_change.map_or_else(|| "".to_string(), |d| format!("{d:+.2e}{}", if r.met[4] { "*" } else { " " }));
    report::say!(
        "  {:>4}  {:>18.10}  {:>10}  {:>9}  {:>9}  {:>9}  {:>9}  {:>7.3}  {:>4}  {:>8.1}",
        count,
        r.energy,
        change,
        mark(r.max_gradient, r.met[0]),
        mark(r.rms_gradient, r.met[1]),
        mark(r.max_step, r.met[2]),
        mark(r.rms_step, r.met[3]),
        r.trust_radius,
        scf_iterations,
        seconds
    );
}

/// `work` with its report captured: on failure the report is shown and the error named with `what`; on success only
/// the warnings not shown before.
fn captured<R>(seen: &mut HashSet<String>, what: &str, work: impl FnOnce() -> Result<R, String>) -> Result<R, String> {
    let capture = report::capture();
    let result = work();
    let captured = capture.finish();
    match result {
        Ok(value) => {
            for warning in captured.warnings {
                if seen.insert(warning.clone()) {
                    report::warn(warning);
                }
            }
            Ok(value)
        }
        Err(e) => {
            report::replay(&captured);
            Err(format!("{what}: {e}"))
        }
    }
}

/// The system at `positions` and its SCF from `previous`'s orbitals (and the previous geometry's induced dipoles): the
/// previous geometry's two-electron integrals and polarization freed first, the new system built, its SCF converged.
/// The point group's operations on the `n_centres` gradient centres, none without a point group. Every geometry's
/// system finds its group again from the input; the steps keep the start's symmetry, so it is the same group.
fn point_group_operations(system: &System, n_centres: usize) -> Result<Vec<gradients::CentreOperation>, String> {
    if system.ctx.get_point_group_name().is_err() {
        return Ok(Vec::new());
    }
    let error = |e: aedelsten::AedelstenError| e.to_string();
    let n_symmetry = system.ctx.get_n_symmetry_centres().map_err(error)?;
    let mut operations = Vec::new();
    for op in 0..system.ctx.get_symmetry_operation_count().map_err(error)? {
        let matrix = system.ctx.get_symmetry_operation_matrix(op).map_err(error)?;
        let mut images = vec![0; n_symmetry];
        system.ctx.get_symmetry_centre_images(op, &mut images).map_err(error)?;
        // The orthogonality ghosts come after the gradient centres and are their own kind: never an image of one.
        images.truncate(n_centres);
        operations.push(gradients::CentreOperation { matrix, images });
    }
    Ok(operations)
}

fn scf_at(system: &mut System, rebuild: &Rebuild, scf: &SCFParameters, previous: &SCFResult, positions: &[f64]) -> Result<SCFResult, String> {
    system.integrals.eris = None;
    system.integrals.sr_eris = None;
    if system.eri_storage == integrals::EriStorage::Direct {
        system.ctx.free_eri_data();
    }
    // The previous geometry's dipoles, then its polarization (with its kept field integrals) freed, so that the new
    // system's ERI decision sees the memory.
    let dipoles = if system.ctx.has_polarization() {
        let mut dipoles = vec![0.0; 3 * system.ctx.count_electric_field_sites(aedelsten::SiteSelection::Polarizable).map_err(|e| e.to_string())?];
        system.ctx.get_induced_dipoles(&mut dipoles).map_err(|e| e.to_string())?;
        system.ctx.free_polarization();
        Some(dipoles)
    } else {
        None
    };
    let setup = SystemSetup::at_positions(rebuild.args.clone(), positions)?;
    let method = [("Method", "a geometry of the optimization".to_string())];
    let header = system::Header { method: &method, electrons: setup.electrons(scf.total_charge()), start: ("Start", "the previous geometry's orbitals, projected") };
    let mut built = setup.build(rebuild.needs.clone(), &header)?;
    if let Some(dipoles) = dipoles {
        built.ctx.set_induced_dipoles(&dipoles).map_err(|e| e.to_string())?;
    }
    let old = std::mem::replace(system, built);
    let input = ScfInput::at_new_geometry(previous, old.ctx)?;
    let outcome = stages::scf(system, scf.clone(), input, None)?;
    if !outcome.result.converged {
        return Err("the SCF did not converge".to_string());
    }
    Ok(outcome.result)
}

/// Appends a geometry to the trajectory (XYZ, angstrom; the real atoms; the root writes).
fn append_frame(path: &std::path::Path, geometry: &[aedelsten::CentreGeometry], positions: &[f64], count: usize, energy: f64) -> Result<(), String> {
    if !runtime::communicator::is_root() {
        return Ok(());
    }
    let mut text = format!("{}\ngeometry {count}, energy {energy:.10} Eh\n", geometry.iter().filter(|g| g.kind == aedelsten::AtomKind::Real).count());
    let angstrom = |x: f64| x / constants::ANGSTROM2AU;
    for (g, xyz) in geometry.iter().zip(positions.chunks_exact(3)).filter(|(g, _)| g.kind == aedelsten::AtomKind::Real) {
        text.push_str(&format!("{:<3} {:>16.10} {:>16.10} {:>16.10}\n", constants::ELEMENT_SYMBOLS[usize::from(g.atomic_number)], angstrom(xyz[0]), angstrom(xyz[1]), angstrom(xyz[2])));
    }
    let mut file = std::fs::OpenOptions::new().append(true).open(path).map_err(|e| format!("could not write {}: {e}", path.display()))?;
    file.write_all(text.as_bytes()).map_err(|e| format!("could not write {}: {e}", path.display()))
}

/// The converged geometry printed (as input lines, bohr) with its gradient, its orbitals written.
#[allow(clippy::too_many_arguments)]
fn finish(
    system: &System,
    geometry: &[aedelsten::CentreGeometry],
    positions: &[f64],
    result: SCFResult,
    gradient: &aedelsten::arrays::matrix::Matrix<f64>,
    real: &[bool],
    frozen: &gradients::FrozenCoordinates,
    skipped_updates: usize,
    stem: &str,
) -> Result<SCFResult, String> {
    report::kv("Final energy", format!("{:.10} Eh", result.energy));
    if skipped_updates > 0 {
        report::kv("Hessian updates skipped", format!("{skipped_updates} (curvature not positive along the step)"));
    }
    report::section("Optimized geometry (bohr)");
    for (centre, (g, xyz)) in geometry.iter().zip(positions.chunks_exact(3)).enumerate() {
        if g.kind != aedelsten::AtomKind::Real {
            continue;
        }
        let label = system.ctx.get_centre_label(centre).map_or_else(|| format!("#{}", centre + 1), |l| l.to_string());
        report::say!("    {label:<8} {:>16.10} {:>16.10} {:>16.10}", xyz[0], xyz[1], xyz[2]);
    }
    report::section("Gradient at the optimized geometry");
    stages::print_gradient(system, gradient, real, frozen);
    let path = std::env::current_dir().map_err(|e| e.to_string())?.join(format!("{stem}.scf.h5"));
    stages::write_scf_file(system, &result, &path)?;
    report::say!("");
    report::kv("Orbital file", path.display());
    Ok(result)
}
