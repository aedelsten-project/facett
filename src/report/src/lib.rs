// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

//! Everything this binary tells the user goes through here.
//!
//! - Output is rank-0 only and gated in one place, so no call site has to remember `is_root()`. A rank that works
//!   apart from rank 0 (a group of ranks on its own roots) captures its output instead ([`capture`]), and rank 0
//!   prints it later in its place ([`replay`]).
//! - Warnings go to stderr as they happen *and* are collected, so the run ends by repeating them on
//!   stdout: stderr is often redirected to a file nobody reads until something looks wrong.
//! - Timings are not printed where they are measured. Every rank records its spans (`instrumentation::span`, and
//!   [`timed`]) as a tree: stage, phase, kernel, the library's spans under the call that made them. At the end the
//!   ranks' trees are gathered on rank 0 and printed as one table, one column per rank, so a glance shows how evenly
//!   the work was distributed. A span's time inside MPI collectives (the spans `aedelsten_mpi` opens around them) is
//!   left out of the rank columns and shown apart: a parallel loop ends in a collective that waits for the slowest
//!   rank, so wall-clock time alone is the same on every rank.
//!
//! The rank is read once, in [`init`], before MPI is finalized: the error report after `main`'s work
//! is done must not query MPI again.

use std::fmt::{Arguments, Display};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

static ROOT: OnceLock<bool> = OnceLock::new();
static START: OnceLock<Instant> = OnceLock::new();

/// Call once, right after MPI is up and before anything is printed.
pub fn init() {
    ROOT.get_or_init(runtime::communicator::is_root);
    START.get_or_init(Instant::now);
}

/// Whether this process prints the report: the world's rank 0, as read by [`init`].
pub fn is_root() -> bool {
    *ROOT.get_or_init(runtime::communicator::is_root)
}

// ---------------------------------------------------------------------------------------------
// Text output
// ---------------------------------------------------------------------------------------------

/// One line of text output from formatted arguments (what [`say!`] expands to).
pub fn say_args(args: Arguments) {
    emit(args);
}

/// One line of text output: into the capture when this rank captures ([`capture`]), else on stdout from rank 0.
fn emit(args: Arguments) {
    if let Ok(mut capture) = CAPTURE.lock()
        && let Some(captured) = capture.as_mut()
    {
        use std::fmt::Write;
        let _ = writeln!(captured.text, "{args}");
        return;
    }
    if is_root() {
        println!("{args}");
    }
}

/// What a rank captured of the report: its text and its warnings, in order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Captured {
    /// The text output, line by line.
    pub text: String,
    /// The warnings, as given to [`warn`].
    pub warnings: Vec<String>,
}

/// The capture of this rank's report while a [`Capture`] lives.
static CAPTURE: Mutex<Option<Captured>> = Mutex::new(None);

/// Text output and warnings of this rank collected instead of printed, from [`capture`] until [`Capture::finish`]
/// (or the drop, which discards them): for output made on a rank other than 0 (a group of ranks working apart) that
/// rank 0 prints later with [`replay`].
pub struct Capture(());

/// Starts collecting this rank's report (any rank's, not only rank 0's). One capture at a time.
pub fn capture() -> Capture {
    if let Ok(mut capture) = CAPTURE.lock() {
        *capture = Some(Captured::default());
    }
    Capture(())
}

impl Capture {
    /// What was collected; output is printed again from here on.
    pub fn finish(self) -> Captured {
        CAPTURE.lock().ok().and_then(|mut capture| capture.take()).unwrap_or_default()
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        if let Ok(mut capture) = CAPTURE.lock() {
            *capture = None;
        }
    }
}

/// Prints what a rank captured (rank 0 only): its text as it was, its warnings as [`warn`] gives them.
pub fn replay(captured: &Captured) {
    if is_root() {
        print!("{}", captured.text);
    }
    for warning in &captured.warnings {
        warn(warning.clone());
    }
}

/// `report::say!("...")`: one line on stdout, from rank 0 only.
#[macro_export]
macro_rules! say {
    ($($arg:tt)*) => { $crate::say_args(format_args!($($arg)*)) };
}

/// A titled block: a blank line, the title, an underline.
pub fn section(title: &str) {
    emit(format_args!("\n{title}\n{}", "-".repeat(title.chars().count())));
}

const LABEL_WIDTH: usize = 26;

/// `  label ........ value`, the label padded so values line up within a section.
pub fn kv(label: &str, value: impl Display) {
    emit(format_args!("  {label:<LABEL_WIDTH$}{value}"));
}

// ---------------------------------------------------------------------------------------------
// Warnings and errors
// ---------------------------------------------------------------------------------------------

static WARNINGS: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// A warning: printed to stderr now (rank 0 only) and kept for [`print_warning_summary`]; while this rank captures,
/// collected with the capture instead.
pub fn warn(message: impl Into<String>) {
    if let Ok(mut capture) = CAPTURE.lock()
        && let Some(captured) = capture.as_mut()
    {
        captured.warnings.push(message.into());
        return;
    }
    if !is_root() {
        return;
    }
    let message = message.into();
    eprintln!("Warning: {message}");
    if let Ok(mut warnings) = WARNINGS.lock() {
        warnings.push(message);
    }
}

/// The end-of-run block that repeats every warning on stdout. Prints nothing if there were none.
pub fn print_warning_summary() {
    let warnings = WARNINGS.lock().map(|w| w.clone()).unwrap_or_default();
    if warnings.is_empty() {
        return;
    }
    section(&format!("Warnings ({})", warnings.len()));
    for (i, warning) in warnings.iter().enumerate() {
        say!("  {}. {warning}", i + 1);
    }
}

// ---------------------------------------------------------------------------------------------
// References
// ---------------------------------------------------------------------------------------------

/// The References section, from everything rank 0 cited, and the same references as a BibTeX file at `bib`. A file
/// that cannot be written is a warning: by the time this runs, the results are.
pub fn print_references(bib: &std::path::Path) {
    if !is_root() {
        return;
    }
    let records = in_print_order(instrumentation::citations());
    if records.is_empty() {
        return;
    }
    section("References");
    for line in render_references(&records).lines() {
        say!("{line}");
    }
    match std::fs::write(bib, instrumentation::bibtex(&records)) {
        Ok(()) => kv("BibTeX", bib.display()),
        Err(e) => warn(format!("could not write the references to {}: {e}", bib.display())),
    }
}

// The records grouped by their first topic, the groups in the order first cited, within a group as cited.
fn in_print_order(mut records: Vec<instrumentation::Record>) -> Vec<instrumentation::Record> {
    let mut topics: Vec<String> = Vec::new();
    for topic in records.iter().filter_map(|r| r.topics.first()) {
        if !topics.iter().any(|t| t == topic) {
            topics.push(topic.to_string());
        }
    }
    records.sort_by_key(|r| r.topics.first().and_then(|first| topics.iter().position(|t| t == first)));
    records
}

// Each reference once, numbered, under the first topic it was cited for; the other topics named below it.
fn render_references(records: &[instrumentation::Record]) -> String {
    let mut out = String::new();
    let mut topic: Option<&str> = None;
    for (i, record) in records.iter().enumerate() {
        let first = record.topics.first().map_or("Other", |t| t.as_ref());
        if topic != Some(first) {
            out.push_str(&format!("  {first}\n"));
            topic = Some(first);
        }
        out.push_str(&format!("    [{}] {}\n", i + 1, record.reference));
        if record.topics.len() > 1 {
            out.push_str(&format!("        also for: {}\n", record.topics[1..].join(", ")));
        }
    }
    out
}

/// A fatal error, on stderr (rank 0 only). An error on another rank aborts the job through mpirun;
/// identical failures (bad input, bad flag) are reported once instead of once per rank.
pub fn error(message: &str) {
    if is_root() {
        eprintln!("Error: {message}");
    }
}

/// The C libraries (libxc, HDF5) print through stdio, which is block-buffered when stdout is redirected to a file;
/// flush it so their lines land where they were printed.
pub fn flush_c_output() {
    unsafe extern "C" {
        fn fflush(stream: *mut std::ffi::c_void) -> i32;
    }
    unsafe { fflush(std::ptr::null_mut()) };
}

// ---------------------------------------------------------------------------------------------
// Formatting
// ---------------------------------------------------------------------------------------------

/// A byte count in the largest binary unit that keeps it >= 1.
pub fn bytes(n: usize) -> String {
    Bytes(n).to_string()
}

/// `bytes` as a `Display`, for output that must not allocate (`format_args!`): the memory plans, printed during setups
/// that allocation tests count.
pub struct Bytes(pub usize);

impl Display for Bytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        const KIB: f64 = 1024.0;
        let (n, x) = (self.0, self.0 as f64);
        if x >= KIB * KIB * KIB {
            write!(f, "{:.2} GiB", x / (KIB * KIB * KIB))
        } else if x >= KIB * KIB {
            write!(f, "{:.1} MiB", x / (KIB * KIB))
        } else if x >= KIB {
            write!(f, "{:.1} KiB", x / KIB)
        } else {
            write!(f, "{n} B")
        }
    }
}

/// Seconds for a table column: three decimals, four when the value is small enough for three to
/// show nothing.
fn column_seconds(t: f64) -> String {
    if t > 0.0 && t < 0.01 { format!("{t:.4}") } else { format!("{t:.3}") }
}

/// A number in scientific notation without float noise or trailing zeros: `1e-11`, `3.5e-9`.
pub fn short_e(x: f64) -> String {
    let text = format!("{x:.3e}");
    let (mantissa, exponent) = text.split_once('e').unwrap_or((&text, "0"));
    let mantissa = if mantissa.contains('.') { mantissa.trim_end_matches('0').trim_end_matches('.') } else { mantissa };
    format!("{mantissa}e{exponent}")
}

/// A wall time for reading: `42.3 s`, `8 min 12.3 s`, `2 h 5 min 3 s`.
pub fn wall_time(seconds: f64) -> String {
    if seconds < 60.0 {
        format!("{seconds:.1} s")
    } else if seconds < 3600.0 {
        let minutes = (seconds / 60.0).floor();
        format!("{minutes:.0} min {:.1} s", seconds - 60.0 * minutes)
    } else {
        let hours = (seconds / 3600.0).floor();
        let minutes = ((seconds - 3600.0 * hours) / 60.0).floor();
        format!("{hours:.0} h {minutes:.0} min {:.0} s", seconds - 3600.0 * hours - 60.0 * minutes)
    }
}

// ---------------------------------------------------------------------------------------------
// Memory plans
// ---------------------------------------------------------------------------------------------

/// The "Memory plan" block of `plan` against `budget`: the budget and what earlier plans hold,
/// each item (a phase's under the phase's name), and the total, persistent data plus the largest phase.
pub fn memory_plan(plan: &runtime::budget::Plan, budget: &runtime::budget::Budget) {
    use runtime::budget::{BudgetSource, When};
    // The values through `format_args!` and `Bytes`: what is measured (the held heap) must not change how often this
    // allocates (`macro_iterations_allocate_nothing` counts the setup's allocations).
    STAGE_PLANNED.fetch_max(budget.committed() + plan.total(), Relaxed);
    section(&format!("Memory plan: {} (per rank)", plan.title()));
    let source = match budget.source() {
        BudgetSource::Default => "default; --memory <GiB> to change",
        BudgetSource::Given => "--memory",
    };
    plan_line("Budget", format_args!("{} ({source})", Bytes(budget.bytes())));
    if budget.committed() > 0 {
        plan_line("Held now", format_args!("{} (measured: what the process holds before this plan)", Bytes(budget.committed())));
    }
    for item in plan.items() {
        let label = match item.when {
            When::Persistent => item.name.clone(),
            When::Phase(phase) => format!("{phase}: {}", item.name),
        };
        let gap = if item.note.is_empty() { "" } else { "  " };
        plan_line(&label, format_args!("{}{gap}{}", Bytes(item.bytes), item.note));
    }
    match plan.largest_phase() {
        Some((phase, _)) => plan_line("Planned", format_args!("{} (persistent + phase \"{phase}\")", Bytes(plan.total()))),
        None => plan_line("Planned", format_args!("{} (persistent)", Bytes(plan.total()))),
    }
    // While it runs: the budget less what is held and the whole plan (its largest phase included), or how much it
    // lacks; after it: what its persistent data leaves for the stages that follow.
    match budget.available().checked_sub(plan.total()) {
        Some(left) => plan_line("Left while it runs", format_args!("{} of {}", Bytes(left), Bytes(budget.bytes()))),
        None => plan_line("Left while it runs", format_args!("none: {} short", Bytes(plan.total() - budget.available()))),
    }
    plan_line("Left after it", format_args!("{} of {} (its phases freed)", Bytes(budget.after(plan).available()), Bytes(budget.bytes())));
    let (least, best) = (gib_up(budget.needed_for(plan)), gib_up(budget.preferred_for(plan)));
    if least < best {
        plan_line("Runs with", format_args!("--memory {least} at least, best with {best}"));
    }
}

/// A line of a memory plan: `kv` with room for the longer labels of phase items.
fn plan_line(label: &str, value: impl Display) {
    emit(format_args!("  {label:<36}{value}"));
}

/// A line under a memory plan, aligned with it: what the plan leaves room for, say.
pub fn memory_note(label: &str, value: impl Display) {
    plan_line(label, value);
}

/// This rank's Rust heap as measured (the tracking allocator), for a report line: what it holds now and the most it
/// has held over a stretch of work: the stage so far ([`Heap::Stage`]), or since the last [`reset_peak`], named
/// (`Heap::Since("this root")`).
pub enum Heap {
    Stage,
    Since(&'static str),
}

impl Display for Heap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        use instrumentation::memory::{is_tracking, live_bytes, peak_bytes};
        if !is_tracking() {
            return f.write_str("not measured (no tracking allocator)");
        }
        match self {
            Heap::Stage => write!(f, "{} held, {} at most in this stage so far (measured)", Bytes(live_bytes()), Bytes(stage_peak())),
            Heap::Since(window) => write!(f, "{} held, {} at most in {window} (measured)", Bytes(live_bytes()), Bytes(peak_bytes())),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Memory per stage
// ---------------------------------------------------------------------------------------------

/// The largest plan of the stage running (what was held when it was made included), and the heap's peak in the stage
/// before the last [`reset_peak`] within it. Atomics, so that noting them allocates nothing.
static STAGE_PLANNED: AtomicUsize = AtomicUsize::new(0);
static STAGE_FOLDED: AtomicUsize = AtomicUsize::new(0);

/// Each finished stage's label, planned peak, measured peak and heap held after it, on this rank.
static STAGES: Mutex<Vec<(String, [usize; 3])>> = Mutex::new(Vec::new());

/// The most heap held since the stage began, across the windows [`reset_peak`] started within it.
fn stage_peak() -> usize {
    STAGE_FOLDED.load(Relaxed).max(instrumentation::memory::peak_bytes())
}

/// Starts a new window of the heap's peak within a stage (a root of a stage, say), its stage's peak kept.
pub fn reset_peak() {
    STAGE_FOLDED.fetch_max(instrumentation::memory::peak_bytes(), Relaxed);
    instrumentation::memory::reset_peak();
}

/// A stage's memory, measured from [`StageMemory::start`] until it is dropped: then its peak heap, beside its largest
/// plan, and the heap still held are printed (rank 0) and kept for the end of the run's table.
pub struct StageMemory {
    label: String,
}

impl StageMemory {
    /// Starts measuring the stage `label`: its largest plan and the heap's peak start over.
    pub fn start(label: impl Into<String>) -> StageMemory {
        STAGE_PLANNED.store(0, Relaxed);
        STAGE_FOLDED.store(0, Relaxed);
        instrumentation::memory::reset_peak();
        StageMemory { label: label.into() }
    }
}

impl Drop for StageMemory {
    fn drop(&mut self) {
        use instrumentation::memory::{is_tracking, live_bytes};
        let (planned, peak, held) = (STAGE_PLANNED.load(Relaxed), stage_peak(), live_bytes());
        if is_tracking() {
            let plan = if planned > 0 { format!(" (planned {})", Bytes(planned)) } else { String::new() };
            kv(&format!("Heap, {}", self.label), format_args!("{} at most{plan}, {} held after it (measured)", Bytes(peak), Bytes(held)));
        }
        if let Ok(mut stages) = STAGES.lock() {
            stages.push((std::mem::take(&mut self.label), [planned, peak, held]));
        }
    }
}

/// The `--memory` (GiB, rounded up to a tenth) `plan` runs with at all on top of what `budget` holds.
pub fn least_memory(plan: &runtime::budget::Plan, budget: &runtime::budget::Budget) -> f64 {
    gib_up(budget.needed_for(plan))
}

// Bytes as GiB for `--memory`, rounded up to a tenth.
fn gib_up(n: usize) -> f64 {
    (n as f64 / (1u64 << 30) as f64 * 10.0).ceil() / 10.0
}

/// The error of a plan that does not fit: what it needs, what the budget leaves, and the `--memory` that would do.
pub fn memory_overrun(plan: &runtime::budget::Plan, budget: &runtime::budget::Budget) -> String {
    let best = if gib_up(budget.needed_for(plan)) < gib_up(budget.preferred_for(plan)) { format!(" (best with {})", gib_up(budget.preferred_for(plan))) } else { String::new() };
    format!(
        "{} needs at least {} per rank and {} of the {} budget is available (the memory plan above): give --memory {} or more{best}",
        plan.title(),
        bytes(plan.minimum_total()),
        bytes(budget.available()),
        bytes(budget.bytes()),
        gib_up(budget.needed_for(plan)),
    )
}

// ---------------------------------------------------------------------------------------------
// Timing
// ---------------------------------------------------------------------------------------------

/// Runs `f` inside the coarse span `label` (`instrumentation::span`): its time is recorded under `label` at its place
/// in this thread's span tree, below the span open when it starts.
pub fn timed<T>(label: &'static str, f: impl FnOnce() -> T) -> T {
    let _span = instrumentation::span(label);
    f()
}

/// Every rank's `local` (the same length on all) on the world's rank 0: one vector per rank, in rank order, there;
/// `None` on the other ranks. Collective.
fn gather_on_root(local: &[f64]) -> Result<Option<Vec<Vec<f64>>>, String> {
    let world = runtime::communicator::world();
    let mut all = if world.is_root() { vec![0.0; local.len() * world.size()] } else { Vec::new() };
    world.gather(local, &mut all, 0).map_err(|e| e.to_string())?;
    Ok(world.is_root().then(|| all.chunks(local.len().max(1)).take(world.size()).map(<[f64]>::to_vec).collect()))
}

/// One node of a rank's span tree as it travels to rank 0: its time in MPI is the time of the collectives' spans
/// (`aedelsten_mpi::COLLECTIVE_SPAN`) below it, which are themselves left out.
#[derive(Clone, Debug, PartialEq)]
struct RankNode {
    label: String,
    depth: usize,
    fine: bool,
    seconds: f64,
    calls: u64,
    mpi: f64,
}

/// This thread's span tree without the collectives' nodes, each node carrying their time below it.
fn rank_nodes(tree: &instrumentation::SpanTree) -> Vec<RankNode> {
    let nodes = tree.nodes();
    let mut out = Vec::new();
    for (k, node) in nodes.iter().enumerate() {
        if node.label == aedelsten_mpi::COLLECTIVE_SPAN {
            continue;
        }
        let below = nodes[k + 1..].iter().take_while(|n| n.depth > node.depth);
        let mpi = below.filter(|n| n.label == aedelsten_mpi::COLLECTIVE_SPAN).map(|n| n.total.as_secs_f64()).sum();
        out.push(RankNode { label: node.label.to_string(), depth: node.depth, fine: node.fine, seconds: node.total.as_secs_f64(), calls: node.calls, mpi });
    }
    out
}

/// `nodes` as `f64`s for a gather: the labels' bytes, then per node depth, fine, seconds, calls, MPI seconds.
fn encode_nodes(nodes: &[RankNode]) -> (Vec<f64>, Vec<f64>) {
    let text = encode_labels(nodes.iter().map(|n| n.label.as_str()));
    let numbers = nodes.iter().flat_map(|n| [n.depth as f64, n.fine as u8 as f64, n.seconds, n.calls as f64, n.mpi]).collect();
    (text, numbers)
}

fn decode_nodes(text: &[f64], numbers: &[f64]) -> Vec<RankNode> {
    decode_labels(text)
        .into_iter()
        .zip(numbers.chunks_exact(5))
        .map(|(label, v)| RankNode { label, depth: v[0] as usize, fine: v[1] != 0.0, seconds: v[2], calls: v[3] as u64, mpi: v[4] })
        .collect()
}

/// A row of the merged table: a path of labels and, per rank, its seconds, calls and seconds in MPI.
#[derive(Clone, Debug, PartialEq)]
struct Row {
    label: String,
    depth: usize,
    fine: bool,
    seconds: Vec<f64>,
    calls: Vec<u64>,
    mpi: Vec<f64>,
}

/// The ranks' trees as one, depth-first: nodes with the same path of labels share a row, a path only some ranks have
/// placed after its siblings, in the order first met (rank 0's first).
fn merge_trees(per_rank: &[Vec<RankNode>]) -> Vec<Row> {
    let ranks = per_rank.len();
    let mut rows: Vec<Row> = Vec::new();
    let subtree_end = |rows: &[Row], index: usize| (index + 1..rows.len()).find(|&i| rows[i].depth <= rows[index].depth).unwrap_or(rows.len());
    for (r, nodes) in per_rank.iter().enumerate() {
        let mut path: Vec<usize> = Vec::new();
        for node in nodes {
            path.truncate(node.depth);
            let (start, end) = match path.last() {
                Some(&p) => (p + 1, subtree_end(&rows, p)),
                None => (0, rows.len()),
            };
            let found = (start..end).find(|&i| rows[i].depth == node.depth && rows[i].label == node.label && rows[i].fine == node.fine);
            let index = found.unwrap_or_else(|| {
                rows.insert(end, Row { label: node.label.clone(), depth: node.depth, fine: node.fine, seconds: vec![0.0; ranks], calls: vec![0; ranks], mpi: vec![0.0; ranks] });
                end
            });
            rows[index].seconds[r] += node.seconds;
            rows[index].calls[r] += node.calls;
            rows[index].mpi[r] += node.mpi;
            path.push(index);
        }
    }
    rows
}

/// Gathers every rank's span tree on rank 0 and prints it as one table, then the whole run's memory per rank.
/// Collective under MPI: call it on every rank, at the same point, on the success path only, with no span open.
pub fn print_timing_breakdown() -> Result<(), String> {
    let world = runtime::communicator::world();
    let ranks = world.size();
    let nodes = rank_nodes(&instrumentation::tree());
    let (text, numbers) = encode_nodes(&nodes);
    let mut sizes = vec![0.0; 2 * ranks];
    world.all_gather(&[text.len() as f64, numbers.len() as f64], &mut sizes).map_err(|e| e.to_string())?;
    let max_text = sizes.iter().step_by(2).fold(0.0, |a: f64, &b| a.max(b)) as usize;
    let max_numbers = sizes.iter().skip(1).step_by(2).fold(0.0, |a: f64, &b| a.max(b)) as usize;

    // [label bytes, padded][numbers, padded][peak resident, peak heap, peak node-shared]: the same length on every
    // rank.
    let mut local = text;
    local.resize(max_text, 0.0);
    local.extend(numbers);
    local.resize(max_text + max_numbers, 0.0);
    local.push(instrumentation::memory::peak_rss_bytes() as f64);
    local.push(instrumentation::memory::process_peak_bytes() as f64);
    local.push(aedelsten_mpi::shared_memory_peak() as f64);
    if let Some(per_rank) = gather_on_root(&local)? {
        let trees: Vec<Vec<RankNode>> = per_rank
            .iter()
            .enumerate()
            .map(|(r, data)| decode_nodes(&data[..sizes[2 * r] as usize], &data[max_text..max_text + sizes[2 * r + 1] as usize]))
            .collect();
        let wall = START.get().map(|s| s.elapsed().as_secs_f64()).unwrap_or(0.0);
        section("Timing");
        for line in render_timing_table(&merge_trees(&trees), ranks, wall).lines() {
            say!("{line}");
        }
        let peaks: Vec<Peaks> = per_rank
            .iter()
            .map(|r| {
                let p = &r[max_text + max_numbers..];
                Peaks { resident: p[0] as usize, heap: p[1] as usize, shared: p[2] as usize }
            })
            .collect();
        section("Memory, whole run (per rank)");
        for line in render_memory_table(&peaks).lines() {
            say!("{line}");
        }
    }
    print_stage_memory()
}

/// Gathers every rank's memory per stage on rank 0 and prints it. Every rank ran the same stages. Collective.
fn print_stage_memory() -> Result<(), String> {
    let stages = STAGES.lock().map(|s| s.clone()).unwrap_or_default();
    if stages.is_empty() || !instrumentation::memory::is_tracking() {
        return Ok(());
    }
    let local: Vec<f64> = stages.iter().flat_map(|(_, v)| v.map(|b| b as f64)).collect();
    if let Some(per_rank) = gather_on_root(&local)? {
        let labels: Vec<&str> = stages.iter().map(|(label, _)| label.as_str()).collect();
        let values: Vec<Vec<[usize; 3]>> = per_rank.iter().map(|r| r.chunks_exact(3).map(|v| [v[0] as usize, v[1] as usize, v[2] as usize]).collect()).collect();
        section("Memory per stage (Rust heap, per rank)");
        for line in render_stage_memory(&labels, &values).lines() {
            say!("{line}");
        }
    }
    Ok(())
}

/// The table for `values[rank][stage] = [planned, peak, held after]`: per stage its peak and what it left held, rank
/// by rank, the largest plan over the ranks beside the peak.
fn render_stage_memory(labels: &[&str], values: &[Vec<[usize; 3]>]) -> String {
    let ranks = values.len();
    let width = labels.iter().map(|l| l.chars().count() + 2).max().unwrap_or(0).max(24);
    let mut out = format!("  {:<width$}{:>12}{:>12}", "", "", "planned");
    let cells = |column: Vec<usize>| -> String {
        if ranks <= MAX_RANK_COLUMNS {
            column.iter().map(|&b| format!("{:>12}", bytes(b))).collect()
        } else {
            let (min, max) = (*column.iter().min().unwrap_or(&0), *column.iter().max().unwrap_or(&0));
            format!("{:>12}{:>12}{:>12}", bytes(min), bytes(column.iter().sum::<usize>() / ranks.max(1)), bytes(max))
        }
    };
    if ranks <= MAX_RANK_COLUMNS {
        for rank in 0..ranks {
            out.push_str(&format!("{:>12}", format!("rank {rank}")));
        }
    } else {
        out.push_str(&format!("{:>12}{:>12}{:>12}", "min", "mean", "max"));
    }
    out.push('\n');
    for (k, label) in labels.iter().enumerate() {
        let planned = values.iter().map(|r| r[k][0]).max().unwrap_or(0);
        let planned = if planned > 0 { bytes(planned) } else { "-".to_string() };
        out.push_str(&format!("  {label:<width$}{:>12}{planned:>12}{}\n", "peak", cells(values.iter().map(|r| r[k][1]).collect())));
        out.push_str(&format!("  {:<width$}{:>12}{:>12}{}\n", "", "held after", "", cells(values.iter().map(|r| r[k][2]).collect())));
    }
    out.push_str("  planned: the stage's largest memory plan, with what was held when it was made. Rust heap only: the C and\n");
    out.push_str("  C++ libraries (the SCF's solver, HDF5, the BLAS) are not counted; the resident peak above covers them.");
    out
}

/// Up to this many ranks the table has one column per rank; beyond it, min / mean / max.
const MAX_RANK_COLUMNS: usize = 12;

/// The table body for the merged span tree, children indented under their parents. With several ranks, the rank
/// columns are the time outside MPI collectives (each rank's own work, and what max/mean compares) and the last
/// column the mean time inside them. Rows no rank called are left out. Pure, so it can be tested without MPI.
fn render_timing_table(rows: &[Row], ranks: usize, wall: f64) -> String {
    let per_rank_columns = ranks <= MAX_RANK_COLUMNS;
    let labels: Vec<String> = rows.iter().map(|row| format!("{}{}", "  ".repeat(row.depth), row.label)).collect();
    let width = labels.iter().map(|l| l.chars().count()).max().unwrap_or(0).max(34);

    let mut out = String::new();
    out.push_str(&format!("  {:<width$}{:>8}", "seconds", "calls"));
    if ranks > 1 {
        if per_rank_columns {
            for rank in 0..ranks {
                out.push_str(&format!("{:>10}", format!("rank {rank}")));
            }
        } else {
            out.push_str(&format!("{:>10}{:>10}{:>10}", "min", "mean", "max"));
        }
        out.push_str(&format!("{:>10}{:>10}", "max/mean", "in MPI"));
    } else {
        out.push_str(&format!("{:>10}", "time"));
    }
    out.push('\n');

    for (row, label) in rows.iter().zip(&labels) {
        if row.calls.iter().all(|&c| c == 0) {
            continue;
        }
        let n_calls = row.calls.iter().copied().max().unwrap_or(0);
        out.push_str(&format!("  {label:<width$}{n_calls:>8}"));
        let times: Vec<f64> = row.seconds.iter().zip(&row.mpi).map(|(&t, &m)| if ranks > 1 { (t - m).max(0.0) } else { t }).collect();
        if ranks > 1 {
            let mean = times.iter().sum::<f64>() / ranks as f64;
            let max = times.iter().cloned().fold(0.0, f64::max);
            if per_rank_columns {
                for &t in &times {
                    out.push_str(&format!("{:>10}", column_seconds(t)));
                }
            } else {
                let min = times.iter().cloned().fold(f64::INFINITY, f64::min);
                out.push_str(&format!("{:>10}{:>10}{:>10}", column_seconds(min), column_seconds(mean), column_seconds(max)));
            }
            out.push_str(&if mean > 0.0 { format!("{:>10.2}", max / mean) } else { format!("{:>10}", "-") });
            out.push_str(&format!("{:>10}", column_seconds(row.mpi.iter().sum::<f64>() / ranks as f64)));
        } else {
            out.push_str(&format!("{:>10}", column_seconds(times[0])));
        }
        out.push('\n');
    }
    if ranks > 1 {
        out.push_str("  Rank columns: time outside MPI collectives. in MPI: mean time inside them (communication and\n");
        out.push_str("  waiting for the slowest rank).\n");
    }
    if rows.iter().any(|row| row.fine) {
        out.push_str("  Fine spans (profile build) included.\n");
    }
    out.push_str(&format!("  Wall time (rank 0): {}", wall_time(wall)));
    out
}

/// One rank's whole-run memory peaks, in bytes.
#[derive(Clone, Copy)]
struct Peaks {
    /// The resident set size, from the operating system.
    resident: usize,
    /// Rust's heap.
    heap: usize,
    /// The node-shared memory mapped at once (`aedelsten_mpi::shared_memory_peak`): held once by the node, but counted
    /// in the resident size of every rank that touches it.
    shared: usize,
}

/// The whole-run memory table for `peaks[r]` of rank `r`. The resident peak less the heap and the node-shared
/// windows is what goes through neither: the C++ solver, the libraries, the program itself. The node-shared line is
/// left out when no rank mapped any (one rank, or no shared arrays).
fn render_memory_table(peaks: &[Peaks]) -> String {
    let ranks = peaks.len();
    let mut rows: Vec<(&str, Vec<usize>)> = vec![
        ("Peak resident (from the OS)", peaks.iter().map(|p| p.resident).collect()),
        ("Peak Rust heap", peaks.iter().map(|p| p.heap).collect()),
    ];
    if peaks.iter().any(|p| p.shared > 0) {
        rows.push(("Node-shared (in every rank's)", peaks.iter().map(|p| p.shared).collect()));
    }
    rows.push(("Other (C++ solver, libraries)", peaks.iter().map(|p| p.resident.saturating_sub(p.heap + p.shared)).collect()));
    let mut out = format!("  {:<34}", "");
    if ranks <= MAX_RANK_COLUMNS {
        for rank in 0..ranks {
            out.push_str(&format!("{:>12}", format!("rank {rank}")));
        }
    } else {
        out.push_str(&format!("{:>12}{:>12}{:>12}", "min", "mean", "max"));
    }
    out.push('\n');
    for (label, values) in rows {
        out.push_str(&format!("  {label:<34}"));
        if ranks <= MAX_RANK_COLUMNS {
            for &v in &values {
                out.push_str(&format!("{:>12}", bytes(v)));
            }
        } else {
            let min = *values.iter().min().unwrap_or(&0);
            let max = *values.iter().max().unwrap_or(&0);
            let mean = values.iter().sum::<usize>() / ranks.max(1);
            out.push_str(&format!("{:>12}{:>12}{:>12}", bytes(min), bytes(mean), bytes(max)));
        }
        out.push('\n');
    }
    out.trim_end().to_string()
}

/// The labels, newline-separated, one byte per value: what the gather (of `f64`s) carries.
fn encode_labels<'a>(labels: impl Iterator<Item = &'a str>) -> Vec<f64> {
    labels.collect::<Vec<_>>().join("\n").bytes().map(f64::from).collect()
}

fn decode_labels(text: &[f64]) -> Vec<String> {
    if text.is_empty() {
        return Vec::new();
    }
    let bytes: Vec<u8> = text.iter().map(|&b| b as u8).collect();
    String::from_utf8_lossy(&bytes).split('\n').map(str::to_string).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// While a capture lives, lines and warnings are collected in order (other tests' output in the same process may
    /// land in it too, so the lines are looked for, not matched whole); after `finish` nothing is collected.
    #[test]
    fn a_capture_collects_lines_and_warnings_in_order() {
        let capture = capture();
        section("Root 2");
        kv("E2", "-0.25");
        warn("a small gap");
        let captured = capture.finish();
        let (at_title, at_e2) = (captured.text.find("\nRoot 2\n------\n"), captured.text.find("  E2"));
        assert!(at_title.is_some() && at_e2.is_some() && at_title < at_e2, "{captured:?}");
        assert!(captured.warnings.contains(&"a small gap".to_string()), "{captured:?}");
        assert!(CAPTURE.lock().unwrap().is_none());
    }

    #[test]
    fn the_memory_table_splits_the_resident_peak_into_heap_and_the_rest() {
        let gib = 1usize << 30;
        let table = render_memory_table(&[Peaks { resident: 2 * gib, heap: gib + gib / 2, shared: 0 }, Peaks { resident: 3 * gib, heap: 2 * gib, shared: 0 }]);
        let lines: Vec<&str> = table.lines().collect();
        assert_eq!(lines.len(), 4, "no node-shared line when nothing was shared: {table}");
        assert!(lines[0].contains("rank 0") && lines[0].contains("rank 1"), "{table}");
        assert!(lines[1].contains("Peak resident") && lines[1].contains("2.00 GiB") && lines[1].contains("3.00 GiB"), "{table}");
        assert!(lines[2].contains("Peak Rust heap") && lines[2].contains("1.50 GiB"), "{table}");
        assert!(lines[3].contains("Other") && lines[3].contains("512.0 MiB") && lines[3].contains("1.00 GiB"), "{table}");
    }

    #[test]
    fn the_memory_table_never_reports_a_negative_remainder() {
        let table = render_memory_table(&[Peaks { resident: 100, heap: 200, shared: 50 }]);
        assert!(table.lines().last().unwrap().contains("0 B"), "{table}");
    }

    #[test]
    fn the_memory_table_names_the_node_shared_windows_apart_from_the_rest() {
        let gib = 1usize << 30;
        let table = render_memory_table(&[Peaks { resident: 45 * gib, heap: 2 * gib, shared: 42 * gib }; 2]);
        let lines: Vec<&str> = table.lines().collect();
        assert!(lines[3].contains("Node-shared") && lines[3].contains("42.00 GiB"), "{table}");
        assert!(lines[4].contains("Other") && lines[4].contains("1.00 GiB"), "{table}");
    }

    #[test]
    fn the_memory_table_uses_min_mean_max_for_many_ranks() {
        let peaks: Vec<Peaks> = (0..20).map(|r| Peaks { resident: (r + 1) << 20, heap: 0, shared: 0 }).collect();
        let table = render_memory_table(&peaks);
        assert!(table.lines().next().unwrap().contains("mean") && !table.contains("rank 0"), "{table}");
        assert!(table.contains("1.0 MiB") && table.contains("20.0 MiB"), "{table}");
    }

    #[test]
    fn the_stage_table_shows_peak_beside_plan_and_what_is_held() {
        let mib = 1usize << 20;
        let values = vec![vec![[0, 10 * mib, 8 * mib], [30 * mib, 25 * mib, 9 * mib]], vec![[0, 11 * mib, 8 * mib], [32 * mib, 26 * mib, 9 * mib]]];
        let table = render_stage_memory(&["Setup", "1. CASSCF"], &values);
        let lines: Vec<&str> = table.lines().collect();
        assert!(lines[0].contains("planned") && lines[0].contains("rank 1"), "{table}");
        assert!(lines[1].starts_with("  Setup") && lines[1].contains(" - ") && lines[1].contains("10.0 MiB") && lines[1].contains("11.0 MiB"), "{table}");
        assert!(lines[2].contains("held after") && lines[2].contains("8.0 MiB"), "{table}");
        assert!(lines[3].contains("1. CASSCF") && lines[3].contains("32.0 MiB") && lines[3].contains("26.0 MiB"), "the largest plan over the ranks: {table}");
    }

    #[test]
    fn references_are_grouped_by_their_first_topic() {
        use instrumentation::{Citation, Record, Reference};
        use std::borrow::Cow::Borrowed;
        static A: Citation = Citation { authors: "A. Author", title: "A", journal: "J. Test", volume: "1", pages: "2-3", year: 2000, doi: "10.1000/a" };
        static B: Citation = Citation::unpublished("B. Author", "B", 2026);
        let record = |topics: &[&'static str], reference| Record { topics: topics.iter().map(|&t| Borrowed(t)).collect(), reference };
        let records = in_print_order(vec![
            record(&["Program"], Reference::Entry(&B)),
            record(&["Integrals", "Gradients"], Reference::Entry(&A)),
            record(&["Program"], Reference::Data { text: "C. Author, J. Data 4, 5 (2001)".to_string(), doi: None }),
        ]);
        assert_eq!(
            render_references(&records),
            "  Program\n    [1] B. Author, \"B\", unpublished work (2026)\n    [2] C. Author, J. Data 4, 5 (2001)\n  \
             Integrals\n    [3] A. Author, \"A\", J. Test 1, 2-3 (2000). doi:10.1000/a\n        also for: Gradients\n"
        );
    }

    #[test]
    fn byte_counts_use_the_largest_binary_unit() {
        assert_eq!(bytes(0), "0 B");
        assert_eq!(bytes(1000), "1000 B");
        assert_eq!(bytes(2048), "2.0 KiB");
        assert_eq!(bytes(6_679_736), "6.4 MiB");
        assert_eq!(bytes(1_244_160_000), "1.16 GiB");
    }

    #[test]
    fn scientific_notation_has_no_float_noise() {
        assert_eq!(short_e(1e-11), "1e-11");
        assert_eq!(short_e(0.01 * 1e-9), "1e-11");
        assert_eq!(short_e(3.5e-9), "3.5e-9");
        assert_eq!(short_e(0.0), "0e0");
    }

    #[test]
    fn small_times_get_a_fourth_decimal() {
        assert_eq!(column_seconds(0.0), "0.000");
        assert_eq!(column_seconds(0.0024), "0.0024");
        assert_eq!(column_seconds(15.098), "15.098");
    }

    #[test]
    fn wall_times_are_readable() {
        assert_eq!(wall_time(42.34), "42.3 s");
        assert_eq!(wall_time(492.3), "8 min 12.3 s");
        assert_eq!(wall_time(7503.0), "2 h 5 min 3 s");
    }

    fn node(label: &str, depth: usize, seconds: f64, calls: u64, mpi: f64) -> RankNode {
        RankNode { label: label.to_string(), depth, fine: false, seconds, calls, mpi }
    }

    #[test]
    fn the_collectives_fold_into_every_node_above_them() {
        instrumentation::reset();
        {
            let _stage = instrumentation::span("stage");
            let _phase = instrumentation::span("phase");
            let _collective = instrumentation::span(aedelsten_mpi::COLLECTIVE_SPAN);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let nodes = rank_nodes(&instrumentation::tree());
        let shape: Vec<(&str, usize)> = nodes.iter().map(|n| (n.label.as_str(), n.depth)).collect();
        assert_eq!(shape, [("stage", 0), ("phase", 1)]);
        assert!(nodes[0].mpi > 0.0 && nodes[0].mpi == nodes[1].mpi && nodes[1].mpi <= nodes[1].seconds);
    }

    #[test]
    fn trees_travel_as_numbers() {
        let nodes = vec![node("SCF", 0, 2.5, 1, 0.5), node("eri::direct::rows", 1, 1.25, 20, 0.0)];
        let (text, numbers) = encode_nodes(&nodes);
        assert_eq!(decode_nodes(&text, &numbers), nodes);
    }

    #[test]
    fn the_ranks_trees_merge_by_path() {
        // Rank 1 met a walk under the SCF that rank 0 did not, and a kernel under the setup's "walk" too.
        let rank0 = vec![node("Setup", 0, 1.0, 1, 0.0), node("walk", 1, 0.5, 1, 0.0), node("SCF", 0, 4.0, 1, 1.0)];
        let rank1 = vec![node("Setup", 0, 1.5, 1, 0.0), node("walk", 1, 0.75, 1, 0.0), node("kernel", 2, 0.25, 3, 0.0), node("SCF", 0, 3.0, 1, 2.0), node("walk", 1, 2.0, 2, 1.0)];
        let rows = merge_trees(&[rank0, rank1]);
        let shape: Vec<(&str, usize)> = rows.iter().map(|r| (r.label.as_str(), r.depth)).collect();
        assert_eq!(shape, [("Setup", 0), ("walk", 1), ("kernel", 2), ("SCF", 0), ("walk", 1)]);
        assert_eq!(rows[0].seconds, [1.0, 1.5]);
        assert_eq!(rows[2].calls, [0, 3]);
        assert_eq!(rows[4].seconds, [0.0, 2.0]);
        assert_eq!(rows[3].mpi, [1.0, 2.0]);
    }

    fn row(label: &str, depth: usize, seconds: &[f64], calls: u64, mpi: &[f64]) -> Row {
        Row { label: label.to_string(), depth, fine: false, seconds: seconds.to_vec(), calls: vec![calls; seconds.len()], mpi: mpi.to_vec() }
    }

    #[test]
    fn the_table_has_one_column_per_rank_and_the_imbalance() {
        let rows = [
            row("SCF", 0, &[30.0, 30.0, 30.0, 30.0], 1, &[0.0; 4]),
            row("Direct Fock (full range)", 1, &[10.0, 20.0, 10.0, 20.0], 20, &[0.0; 4]),
        ];
        let table = render_timing_table(&rows, 4, 75.0);
        let lines: Vec<&str> = table.lines().collect();
        assert!(lines[0].contains("rank 0") && lines[0].contains("rank 3") && lines[0].contains("max/mean"), "{table}");
        let fock = lines.iter().find(|l| l.contains("Direct Fock (full range)")).expect("row");
        assert!(fock.starts_with("    Direct Fock"), "indented under its parent: {fock}");
        // max 20 over mean 15, nothing in MPI.
        assert!(fock.trim_end().ends_with("1.33     0.000"), "{fock}");
        assert!(table.ends_with("Wall time (rank 0): 1 min 15.0 s"), "{table}");
    }

    #[test]
    fn rows_no_rank_called_are_left_out() {
        let rows = [row("Overlap integrals", 0, &[0.5, 0.5], 1, &[0.0; 2]), row("open", 0, &[0.0, 0.0], 0, &[0.0; 2])];
        let table = render_timing_table(&rows, 2, 1.0);
        assert!(table.contains("Overlap integrals") && !table.contains("open"), "{table}");
    }

    #[test]
    fn a_single_rank_gets_one_time_column_and_no_imbalance() {
        let table = render_timing_table(&[row("Overlap integrals", 0, &[0.5], 1, &[0.0])], 1, 1.0);
        assert!(table.lines().next().unwrap().contains("time") && !table.contains("max/mean"), "{table}");
    }

    #[test]
    fn many_ranks_fall_back_to_min_mean_max() {
        let times: Vec<f64> = (0..20).map(|r| 1.0 + r as f64).collect();
        let table = render_timing_table(&[row("SCF iterations", 0, &times, 1, &[0.0; 20])], 20, 30.0);
        let header = table.lines().next().unwrap();
        assert!(header.contains("min") && header.contains("mean") && header.contains("max") && !header.contains("rank 0"), "{header}");
        let line = table.lines().find(|l| l.contains("SCF iterations")).unwrap();
        assert!(line.contains("1.000") && line.contains("20.000") && line.contains("10.500"), "{line}");
    }

    #[test]
    fn time_in_mpi_collectives_is_left_out_of_the_rank_columns() {
        // Every rank's wall time is 20 s (the allreduce waits for the slowest), of which 10, 15, 0 and 15 s
        // were spent in collectives: the work was 10, 5, 20 and 5 s.
        let rows = [row("Direct Fock", 0, &[20.0; 4], 9, &[10.0, 15.0, 0.0, 15.0])];
        let table = render_timing_table(&rows, 4, 30.0);
        assert!(table.lines().next().unwrap().contains("in MPI"), "{table}");
        let line = table.lines().find(|l| l.contains("Direct Fock")).unwrap();
        assert!(line.contains("10.000") && line.contains("5.000") && line.contains("20.000"), "{line}");
        // max 20 over mean 10; mean time in MPI 10.
        assert!(line.trim_end().ends_with("2.00    10.000"), "{line}");
    }

    #[test]
    fn labels_survive_the_trip_through_f64() {
        let labels = ["eri::direct::rows", "eri::batch_xxxx", "mpi"];
        assert_eq!(decode_labels(&encode_labels(labels.into_iter())), labels);
        assert!(decode_labels(&encode_labels(std::iter::empty())).is_empty());
    }
}
