// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The memory budget of a rank and the plans made against it. The budget is the one `--memory` gives (per rank) or the
// default; nothing here detects memory. A plan lists the large, size-dependent allocations of the system or of a stage
// before they are made: what stays for the whole of it (persistent) and what each phase needs only while it runs (one
// arena serves the phases, so only the largest counts). What is already held when a plan is made is measured, not
// summed from earlier plans: the live Rust heap (`instrumentation::memory`, the integral library's included), so data
// kept between stages counts without a list to keep up to date. Printing is the report crate's (`report::memory_plan`);
// this module holds the numbers.

/// The budget when `--memory` is not given: 2 GiB per rank.
pub const DEFAULT_BUDGET_BYTES: usize = 2 << 30;

/// Where the budget's number came from, for the "Memory plan" block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetSource {
    /// `DEFAULT_BUDGET_BYTES`.
    Default,
    /// `--memory`.
    Given,
}

/// The memory one rank may plan for, and how much of it is already held (measured by `held_now`, or the persistent
/// data of an earlier plan by `after`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Budget {
    bytes: usize,
    committed: usize,
    source: BudgetSource,
}

impl Default for Budget {
    fn default() -> Self {
        Budget { bytes: DEFAULT_BUDGET_BYTES, committed: 0, source: BudgetSource::Default }
    }
}

impl Budget {
    /// `gib` GiB as given by the user; an error unless it is a positive, finite number.
    pub fn given_gib(gib: f64) -> Result<Budget, String> {
        if !(gib.is_finite() && gib > 0.0) {
            return Err(format!("expected a memory budget > 0 in GiB per rank (e.g. 8), not {gib}"));
        }
        Ok(Budget { bytes: (gib * (1u64 << 30) as f64) as usize, committed: 0, source: BudgetSource::Given })
    }

    /// The whole budget of the rank.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// What is already held.
    pub fn committed(&self) -> usize {
        self.committed
    }

    /// What a plan made now may use (zero when the earlier plans already exceed the budget).
    pub fn available(&self) -> usize {
        self.bytes.saturating_sub(self.committed)
    }

    /// The whole budget `plan` needs at least on top of what is held: the `--memory` it runs with at all.
    pub fn needed_for(&self, plan: &Plan) -> usize {
        self.committed + plan.minimum_total()
    }

    /// The whole budget `plan` runs best with on top of what is held: the `--memory` that gives every knob its
    /// preferred size.
    pub fn preferred_for(&self, plan: &Plan) -> usize {
        self.committed + plan.preferred_total()
    }

    /// Where the whole budget's number came from.
    pub fn source(&self) -> BudgetSource {
        self.source
    }

    /// This budget with what the process holds now: the live Rust heap (the library's included; not C++ or C
    /// libraries, whose memory the plans that use them count). What a plan made at this point has besides.
    pub fn held_now(&self) -> Budget {
        Budget { committed: instrumentation::memory::live_bytes(), ..*self }
    }

    /// The budget of what comes after `plan`'s persistent data, e.g. a stage's after the system's (its phases are
    /// over by then).
    pub fn after(&self, plan: &Plan) -> Budget {
        Budget { committed: self.committed + plan.persistent_bytes(), ..*self }
    }
}

/// When a planned item is in memory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum When {
    /// For the whole of what the plan covers.
    Persistent,
    /// Only while the named phase runs.
    Phase(&'static str),
}

/// One planned allocation. A knob (a setting that trades memory for time: a batch size, a number of vectors) has a
/// smallest size it can run with and a size it runs best with; the chosen size lies between. Anything else is all
/// three at once.
#[derive(Debug, Clone, PartialEq)]
pub struct Item {
    /// What the item is, as the plan prints it.
    pub name: String,
    /// The size chosen.
    pub bytes: usize,
    /// The smallest size it can run with.
    pub minimum: usize,
    /// The size it runs best with.
    pub preferred: usize,
    /// When it is in memory.
    pub when: When,
    /// The setting chosen, and why when it is not the preferred one; empty if there is nothing to say.
    pub note: String,
}

/// The planned allocations of the system or of a stage. Built once, before the work it plans, so its own
/// allocations are setup, not part of that work.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    title: String,
    items: Vec<Item>,
}

impl Plan {
    /// An empty plan, titled `title`.
    pub fn new(title: impl Into<String>) -> Plan {
        Plan { title: title.into(), items: Vec::new() }
    }

    /// The plan's title, as printed.
    pub fn title(&self) -> &str {
        &self.title
    }

    /// The planned allocations, in the order they were added.
    pub fn items(&self) -> &[Item] {
        &self.items
    }

    /// An item held for the whole of what the plan covers.
    pub fn persistent(&mut self, name: impl Into<String>, bytes: usize, note: impl Into<String>) -> &mut Plan {
        self.push(When::Persistent, name.into(), [bytes; 3], note.into())
    }

    /// An item held only while `phase` runs.
    pub fn phase(&mut self, phase: &'static str, name: impl Into<String>, bytes: usize, note: impl Into<String>) -> &mut Plan {
        self.push(When::Phase(phase), name.into(), [bytes; 3], note.into())
    }

    /// A knob held for the whole of what the plan covers: `[minimum, chosen, preferred]` bytes.
    pub fn persistent_knob(&mut self, name: impl Into<String>, sizes: [usize; 3], note: impl Into<String>) -> &mut Plan {
        self.push(When::Persistent, name.into(), sizes, note.into())
    }

    /// A knob held only while `phase` runs: `[minimum, chosen, preferred]` bytes.
    pub fn phase_knob(&mut self, phase: &'static str, name: impl Into<String>, sizes: [usize; 3], note: impl Into<String>) -> &mut Plan {
        self.push(When::Phase(phase), name.into(), sizes, note.into())
    }

    fn push(&mut self, when: When, name: String, [minimum, bytes, preferred]: [usize; 3], note: String) -> &mut Plan {
        debug_assert!(minimum <= bytes && bytes <= preferred, "{name}: {minimum} <= {bytes} <= {preferred}");
        self.items.push(Item { name, bytes, minimum, preferred, when, note });
        self
    }

    /// The persistent items' sizes, as chosen, summed.
    pub fn persistent_bytes(&self) -> usize {
        self.items.iter().filter(|item| item.when == When::Persistent).map(|item| item.bytes).sum()
    }

    /// The phases in the order they were first named, each with the sum of its items' `size`.
    fn phases_by(&self, size: fn(&Item) -> usize) -> Vec<(&'static str, usize)> {
        let mut phases: Vec<(&'static str, usize)> = Vec::new();
        for item in &self.items {
            if let When::Phase(phase) = item.when {
                match phases.iter_mut().find(|(name, _)| *name == phase) {
                    Some((_, bytes)) => *bytes += size(item),
                    None => phases.push((phase, size(item))),
                }
            }
        }
        phases
    }

    /// The phases in the order they were first named, each with the sum of its items as chosen.
    pub fn phases(&self) -> Vec<(&'static str, usize)> {
        self.phases_by(|item| item.bytes)
    }

    /// The phase that needs the most, if there are phases.
    pub fn largest_phase(&self) -> Option<(&'static str, usize)> {
        largest(self.phases())
    }

    /// Persistent data plus the largest phase, every item at `size`.
    fn total_by(&self, size: fn(&Item) -> usize) -> usize {
        let persistent: usize = self.items.iter().filter(|item| item.when == When::Persistent).map(size).sum();
        persistent + largest(self.phases_by(size)).map_or(0, |(_, bytes)| bytes)
    }

    /// Persistent data plus the largest phase, as chosen.
    pub fn total(&self) -> usize {
        self.total_by(|item| item.bytes)
    }

    /// The total with every knob at its smallest: the least the plan can run with.
    pub fn minimum_total(&self) -> usize {
        self.total_by(|item| item.minimum)
    }

    /// The total with every knob at its preferred size: what it runs best with.
    pub fn preferred_total(&self) -> usize {
        self.total_by(|item| item.preferred)
    }

    /// Whether the total as chosen fits what `budget` leaves.
    pub fn fits(&self, budget: &Budget) -> bool {
        self.total() <= budget.available()
    }
}

/// The largest of `phases`, the first of equals.
fn largest(phases: Vec<(&'static str, usize)>) -> Option<(&'static str, usize)> {
    phases.into_iter().fold(None, |best, phase| match best {
        Some((_, bytes)) if bytes >= phase.1 => best,
        _ => Some(phase),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_total_is_the_persistent_items_plus_the_largest_phase() {
        let mut plan = Plan::new("stage");
        plan.persistent("X", 100, "").phase("walk", "scratch", 30, "").phase("walk", "buffers", 20, "").phase("solve", "amplitudes", 40, "").persistent("classes", 5, "");
        assert_eq!(plan.persistent_bytes(), 105);
        assert_eq!(plan.phases(), vec![("walk", 50), ("solve", 40)]);
        assert_eq!(plan.largest_phase(), Some(("walk", 50)));
        assert_eq!(plan.total(), 155);
        assert!(plan.fits(&Budget::given_gib(1.0).unwrap()));
        assert!(!Plan::new("empty").persistent("big", DEFAULT_BUDGET_BYTES + 1, "").fits(&Budget::default()));
    }

    #[test]
    fn a_knob_gives_the_least_and_the_best_totals() {
        let mut plan = Plan::new("stage");
        plan.persistent("X", 100, "").phase_knob("densities", "batch", [10, 40, 90], "").phase("solve", "amplitudes", 50, "");
        assert_eq!((plan.minimum_total(), plan.total(), plan.preferred_total()), (150, 150, 190));
        let budget = Budget::given_gib(1.0).unwrap();
        assert_eq!((budget.needed_for(&plan), budget.preferred_for(&plan)), (150, 190));
    }

    #[test]
    fn a_later_plan_gets_what_the_earlier_persistent_data_leaves() {
        let budget = Budget::default();
        let mut system = Plan::new("system");
        system.persistent("ERIs", 1 << 30, "").phase("integrals", "scratch", 1 << 29, "");
        let stage_budget = budget.after(&system);
        assert_eq!((stage_budget.bytes(), stage_budget.committed(), stage_budget.available()), (2 << 30, 1 << 30, 1 << 30));
        let mut stage = Plan::new("stage");
        stage.persistent("X", 3 << 29, "");
        assert!(!stage.fits(&stage_budget));
        assert_eq!(stage_budget.needed_for(&stage), 5 << 29);
        system.persistent("more", 2 << 30, "");
        assert_eq!(budget.after(&system).available(), 0);
    }

    #[test]
    fn what_is_held_now_is_the_live_heap() {
        let held = vec![1u8; 1 << 20];
        let budget = Budget::default().held_now();
        assert!(budget.committed() >= held.len());
        assert_eq!(budget.available(), budget.bytes() - budget.committed());
        drop(held);
    }

    #[test]
    fn a_given_budget_is_positive_and_finite() {
        assert_eq!(Budget::given_gib(0.5).unwrap().bytes(), 1 << 29);
        assert_eq!(Budget::given_gib(0.5).unwrap().source(), BudgetSource::Given);
        assert!(Budget::given_gib(0.0).is_err());
        assert!(Budget::given_gib(-1.0).is_err());
        assert!(Budget::given_gib(f64::NAN).is_err());
    }
}
