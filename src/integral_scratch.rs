// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The integral scratch: the integral library's scratch, sized once at setup from the library's query
// (`AedelstenContext::scratch_breakdown`, from the input alone) over the operations the job's stages run, so a run
// never fails for want of it and the budget counts it from the start. `--integral-scratch` overrides the size (below
// the measured need: a warning, and the run goes on). The query depends on the basis's shell shapes and size only, not
// the geometry, and is cached per basis between rebuilds (`optimize`'s geometries, the SCEI's cycles). A stage whose
// operation was not known at setup (a CASSCF whose active space comes from an earlier stage) checks it at its start
// and grows the scratch if it needs more (`System::ensure_scratch`).
//
// The scratch is never set below `FLOOR`: in a minimal basis the ERI needs are tens of KiB, and
// what the query does not measure (AMFI, the point group's symmetry scratch) can need more; the measured need only
// raises it. An override below it is allowed, with a warning.
//
// Covered without being asked: the one-electron integrals, their gradients, X2C's primitive-basis operations (with the
// ERI data on the primitive blocks, `primitive`) and the stored ERIs' walk need less than the ERI operation of the same
// shells (Ädelsten's scratch query, by dominance); not covered: the AIMP projections.

use std::collections::HashMap;
use std::sync::Mutex;

use aedelsten::{AedelstenContext, OperationNeed, ScratchItem, ScratchOperation};

/// The least integral scratch, whatever the measured need.
pub(crate) const FLOOR: usize = 1 << 20;

/// One operation's need as measured: on the basis's shells, or on its primitive blocks (`primitive`).
#[derive(Clone, Debug)]
pub(crate) struct Need {
    pub(crate) need: OperationNeed,
    pub(crate) primitive: bool,
}

/// The needs of a job's operations and how long the query took (0 when cached).
#[derive(Clone, Debug)]
pub(crate) struct Measured {
    pub(crate) needs: Vec<Need>,
    pub(crate) seconds: f64,
}

impl Measured {
    /// The largest need, in bytes (0 without operations).
    pub(crate) fn bytes(&self) -> usize {
        self.needs.iter().map(|n| n.need.bytes).max().unwrap_or(0)
    }

    /// The scratch these operations take: the largest need, at least `FLOOR`.
    pub(crate) fn need(&self) -> usize {
        self.bytes().max(FLOOR)
    }

    /// The operation that sets the largest need.
    fn largest(&self) -> Option<&Need> {
        self.needs.iter().max_by_key(|n| n.need.bytes)
    }
}

/// The basis the query is cached for: the input's basis-set labels and the basis's sizes, which with the contraction
/// fix its shell shapes, whatever the geometry.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct BasisKey {
    labels: Vec<String>,
    sizes: [usize; 3],
}

impl BasisKey {
    /// The key of `ctx`, built from `file`: the label line of every `Basis set` block, sorted.
    pub(crate) fn of(ctx: &AedelstenContext, file: &str) -> Result<BasisKey, String> {
        let text = std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
        let lines: Vec<&str> = text.lines().collect();
        let mut labels: Vec<String> = lines
            .iter()
            .enumerate()
            .filter(|(_, line)| line.trim().eq_ignore_ascii_case("basis set"))
            .filter_map(|(i, _)| lines[i + 1..].iter().map(|l| l.trim()).find(|l| !l.is_empty()).map(str::to_string))
            .collect();
        labels.sort();
        labels.dedup();
        Ok(BasisKey { labels, sizes: [ctx.get_n_cont(), ctx.get_n_shells(), ctx.get_n_prim_unique()] })
    }
}

type CacheKey = (BasisKey, String, bool);

static CACHE: Mutex<Option<HashMap<CacheKey, OperationNeed>>> = Mutex::new(None);

/// The needs of `operations` on `ctx`'s basis (`key`), and with `primitive` the ERI data on its primitive blocks (X2C):
/// from the cache where the same basis was measured before.
pub(crate) fn measure(ctx: &AedelstenContext, key: &BasisKey, operations: &[ScratchOperation], primitive: bool) -> Result<Measured, String> {
    let started = std::time::Instant::now();
    let mut asked: Vec<(ScratchOperation, bool)> = operations.iter().map(|op| (*op, false)).collect();
    if primitive {
        asked.push((ScratchOperation::EriData, true));
    }
    let mut cache = CACHE.lock().map_err(|_| "the integral scratch's cache is poisoned".to_string())?;
    let cache = cache.get_or_insert_with(HashMap::new);
    let mut queried = false;
    let mut needs = Vec::with_capacity(asked.len());
    for (operation, on_primitives) in asked {
        let cache_key = (key.clone(), format!("{operation:?}"), on_primitives);
        let need = match cache.get(&cache_key) {
            Some(need) => need.clone(),
            None => {
                queried = true;
                let need = ctx.scratch_breakdown(&[operation], on_primitives).map_err(|e| format!("the integral scratch's query: {e}"))?.remove(0);
                cache.insert(cache_key, need.clone());
                need
            }
        };
        needs.push(Need { need, primitive: on_primitives });
    }
    Ok(Measured { needs, seconds: if queried { started.elapsed().as_secs_f64() } else { 0.0 } })
}

/// The size the scratch is set to: the override if given (a warning below the need), else the need (at least `FLOOR`).
pub(crate) fn size(measured: &Measured, override_bytes: Option<usize>) -> usize {
    let need = measured.need();
    match override_bytes {
        Some(given) => {
            if given < need {
                let by = measured.largest().map_or(String::new(), |n| format!(", set by {}", operation_name(n)));
                report::warn(format!(
                    "--integral-scratch {} is below the integral scratch's need {} (the measured need, at least {}){by}: a computation that needs more will stop",
                    report::bytes(given),
                    report::bytes(need),
                    report::bytes(FLOOR)
                ));
            }
            given
        }
        None => need,
    }
}

/// The operation's name in the report.
fn operation_name(need: &Need) -> String {
    let name = match need.need.operation {
        ScratchOperation::EriData => "ERI data".to_string(),
        ScratchOperation::RestrictedFock => "restricted Fock".to_string(),
        ScratchOperation::UnrestrictedFock => "unrestricted Fock".to_string(),
        ScratchOperation::TwoElectronGradient { terms } => format!("two-electron gradient ({terms} terms)"),
        ScratchOperation::GeneralFock => "general Fock".to_string(),
        ScratchOperation::GeneralMultiFock { densities } => format!("general Fock of {densities} densities"),
        ScratchOperation::ActiveSpaceFock { active } => format!("active-space Fock ({active} active)"),
        ScratchOperation::MixedActiveSpaceFock { active } => format!("mixed active-space Fock ({active} active)"),
        ScratchOperation::HalfTransform { left, right, node_ranks, .. } => {
            let sides = right.map_or(format!("{left} orbitals"), |right| format!("{left} and {right} orbitals"));
            if node_ranks > 1 { format!("half transform ({sides}, {node_ranks} ranks a node)") } else { format!("half transform ({sides})") }
        }
        ScratchOperation::Amfi => "AMFI".to_string(),
    };
    if need.primitive { format!("{name}, primitive blocks") } else { name }
}

fn mib(bytes: usize) -> String {
    format!("{:.1} MiB", bytes as f64 / (1u64 << 20) as f64)
}

fn item_name(item: ScratchItem) -> &'static str {
    match item {
        ScratchItem::EriDataEntry => "pair's ERI data",
        ScratchItem::GradientPairData => "pair's gradient data",
        ScratchItem::DerivativeBound => "pair's derivative bound",
        ScratchItem::Quartet => "quartet",
        ScratchItem::AmfiAtomKind => "atom kind's AMFI mean field",
    }
}

const L_LETTERS: [char; 8] = ['s', 'p', 'd', 'f', 'g', 'h', 'i', 'k'];

/// The item's shells, `f 12x6, f 12x6 | f 12x6, d 10x5` (l, primitives x contracted).
fn shells_text(need: &OperationNeed) -> String {
    let shell = |s: &aedelsten::ShellShape| format!("{} {}x{}", L_LETTERS.get(s.l).copied().unwrap_or('?'), s.primitives, s.contracted);
    let pair = |pair: &[aedelsten::ShellShape]| pair.iter().map(shell).collect::<Vec<_>>().join(", ");
    match need.shells.len() {
        4 => format!("{} | {}", pair(&need.shells[..2]), pair(&need.shells[2..])),
        _ => pair(&need.shells),
    }
}

/// The *Integral scratch* block: its size, what sets it (the item, its row and the tables), the item's shells and every
/// operation's need.
pub(crate) fn report(measured: &Measured, override_bytes: Option<usize>, set: usize) {
    report::section("Integral scratch");
    let timing = if measured.seconds > 0.0 { format!("{:.2} s", measured.seconds) } else { "cached".to_string() };
    let floor = if measured.bytes() < FLOOR { format!(", the floor; measured {}", mib(measured.bytes())) } else { String::new() };
    match override_bytes {
        Some(_) => report::kv("Size", format!("{}, given (--integral-scratch); need {}{floor} ({timing})", mib(set), mib(measured.need()))),
        None => report::kv("Size", format!("{}, measured from the basis{floor} ({timing})", mib(set))),
    }
    if let Some(largest) = measured.largest() {
        let n = &largest.need;
        let mut parts = vec![format!("the {} {}", item_name(n.item), mib(n.item_bytes))];
        if n.row > 0 {
            parts.push(format!("its row {}", mib(n.row)));
        }
        if n.tables > 0 {
            parts.push(format!("tables {}", mib(n.tables)));
        }
        if n.buffers > 0 {
            parts.push(format!("the half transform's buffers {}", mib(n.buffers)));
        }
        report::kv("Set by", format!("{}: {}", operation_name(largest), parts.join(", ")));
        if !n.shells.is_empty() {
            report::kv("  Shells", format!("{}   (l, primitives x contracted)", shells_text(n)));
        }
    }
    let each: Vec<String> = measured.needs.iter().map(|n| format!("{} {}", operation_name(n), mib(n.need.bytes))).collect();
    report::kv("Per operation", each.join("; "));
}

/// The operations each kind of stage runs, for the setup's query (`runner`) and the stage's own check
/// (`System::ensure_scratch`) alike.
pub(crate) mod operations {
    use aedelsten::ScratchOperation as Op;

    /// An SCF's J and K builds.
    pub(crate) fn scf(unrestricted: bool) -> Vec<Op> {
        vec![if unrestricted { Op::UnrestrictedFock } else { Op::RestrictedFock }]
    }

    /// A CASCI's or CASSCF's active integrals over `active` orbitals.
    pub(crate) fn active_space(active: usize) -> Vec<Op> {
        vec![Op::ActiveSpaceFock { active }]
    }

    /// The state interaction's mixed active integrals between runs of `active` orbitals.
    pub(crate) fn state_interaction(active: usize) -> Vec<Op> {
        vec![Op::MixedActiveSpaceFock { active }]
    }

    /// A CASPT2's or MP2's half transform of `orbitals` orbitals, by one rank or `node_ranks` ranks of a node (both,
    /// when the stage decides only when it runs), and the CASPT2's Fock matrices of `densities` densities in one walk.
    pub(crate) fn pt2(orbitals: usize, node_ranks: usize, densities: Option<usize>) -> Vec<Op> {
        let half = |node_ranks| Op::HalfTransform { left: orbitals, right: None, sigma: None, node_ranks };
        let mut ops = vec![half(1)];
        if node_ranks > 1 {
            ops.push(half(node_ranks));
        }
        if let Some(densities) = densities {
            ops.push(Op::GeneralMultiFock { densities });
        }
        ops
    }

    /// A linear response: an SCF's general J and K, a CASSCF's of up to `2 batch` densities a walk.
    pub(crate) fn response(batch: usize) -> Vec<Op> {
        vec![Op::GeneralFock, Op::GeneralMultiFock { densities: 2 * batch.max(1) }]
    }

    /// A nuclear gradient's two-electron term: J and one K, or two (unrestricted).
    pub(crate) fn gradient(unrestricted: bool) -> Vec<Op> {
        vec![Op::TwoElectronGradient { terms: if unrestricted { 3 } else { 2 } }]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn context(dir: &std::path::Path) -> (AedelstenContext, String) {
        std::fs::create_dir_all(dir).unwrap();
        let path = dir.join("water.inp");
        std::fs::write(&path, "Basis set\n O.ANO-RCC...3s2p1d\n O1 0.0 0.0 0.0\nEnd of Basis\nBasis set\n H.ANO-RCC...2s1p\n H1 0.0 1.4 1.1\n H2 0.0 -1.4 1.1\nEnd of Basis\n").unwrap();
        let file = path.to_string_lossy().into_owned();
        let ctx = AedelstenContext::new(&file, aedelsten::ContractionType::General, &aedelsten_mpi::Communicator::single()).unwrap();
        (ctx, file)
    }

    #[test]
    fn the_need_is_the_librarys_query_and_a_second_measurement_is_cached() {
        let dir = std::env::temp_dir().join(format!("facett_integral_scratch_{}", std::process::id()));
        let (ctx, file) = context(&dir);
        let key = BasisKey::of(&ctx, &file).unwrap();
        assert_eq!(key.labels, vec!["H.ANO-RCC...2s1p".to_string(), "O.ANO-RCC...3s2p1d".to_string()]);
        let operations = [ScratchOperation::EriData, ScratchOperation::RestrictedFock, ScratchOperation::TwoElectronGradient { terms: 2 }];
        let first = measure(&ctx, &key, &operations, true).unwrap();
        assert_eq!(first.needs.len(), 4);
        let query = ctx.scratch_bytes(&operations, false).unwrap().max(ctx.scratch_bytes(&[ScratchOperation::EriData], true).unwrap());
        assert_eq!(first.bytes(), query);
        // Above the floor here (2 MiB and more): the need is the measured one.
        assert!(first.bytes() > FLOOR);
        assert_eq!((first.need(), size(&first, None)), (first.bytes(), first.bytes()));
        // The same basis again (another geometry would do): from the cache, the same needs.
        let again = measure(&ctx, &key, &operations, true).unwrap();
        assert_eq!(again.seconds, 0.0);
        assert_eq!(again.bytes(), first.bytes());
        // The override wins, below the need too (with a warning).
        assert_eq!(size(&first, Some(first.bytes() / 2)), first.bytes() / 2);
        assert_eq!(size(&first, Some(2 * first.bytes())), 2 * first.bytes());

        // A need below the floor (one operation, its bytes made small): the floor; an override below it wins.
        let mut small = first.clone();
        small.needs.truncate(1);
        small.needs[0].need.bytes = 1000;
        assert_eq!((small.need(), size(&small, None)), (FLOOR, FLOOR));
        assert_eq!(size(&small, Some(FLOOR / 2)), FLOOR / 2);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn amfi_is_measured_on_the_atom_kinds_and_named() {
        let dir = std::env::temp_dir().join(format!("facett_integral_scratch_amfi_{}", std::process::id()));
        let (ctx, file) = context(&dir);
        let key = BasisKey::of(&ctx, &file).unwrap();
        let measured = measure(&ctx, &key, &[ScratchOperation::Amfi], false).unwrap();
        let need = &measured.needs[0];
        assert_eq!(need.need.bytes, ctx.scratch_bytes(&[ScratchOperation::Amfi], false).unwrap());
        assert!(need.need.bytes > 0 && need.need.shells.is_empty());
        assert_eq!((operation_name(need).as_str(), item_name(need.need.item)), ("AMFI", "atom kind's AMFI mean field"));
        std::fs::remove_dir_all(&dir).ok();
    }
}
