// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The PT2 stage's ranks in groups, each group treating its share of the roots over its own ranks: root j (from 0, in
// the order treated) goes to group j mod G. One group is every rank treating the roots in turn. A group is part of
// one node or whole nodes, never part of a node and more, so the ranks sharing one node's memory within a group are
// the group's on that node (the half-transformed ERIs once per node and group). Each group's results reach every rank
// from the group's first rank (`share`): its roots' energies, couplings and report.

use runtime::communicator::Communicator;

use crate::caspt2::Caspt2Result;
use crate::cases::Case;
use crate::nevpt2::Nevpt2Result;

/// How the stage's ranks are grouped over the roots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupSetting {
    /// This many groups of equal size; 1: every rank on each root in turn.
    Count(usize),
    /// A group per node.
    Nodes,
}

impl GroupSetting {
    /// From the job's text: `nodes` or a count from 1.
    pub fn parse(value: &str) -> Result<GroupSetting, String> {
        match value.trim().to_lowercase().as_str() {
            "nodes" => Ok(GroupSetting::Nodes),
            count => match count.parse::<usize>() {
                Ok(n) if n >= 1 => Ok(GroupSetting::Count(n)),
                _ => Err(format!("root-groups: '{value}' is neither nodes nor a number of groups (from 1)")),
            },
        }
    }
}

/// This rank's group (`group`) among `count` of the stage's ranks (`world`), `index` its number from 0, and every
/// group's first rank in `world` (`leaders`).
pub struct RootGroups {
    /// The stage's ranks.
    pub world: Communicator,
    /// This rank's group.
    pub group: Communicator,
    /// The group's number, from 0.
    pub index: usize,
    /// How many groups.
    pub count: usize,
    leaders: Vec<usize>,
}

impl RootGroups {
    /// One group of all of `comm`'s ranks.
    pub fn whole(comm: &Communicator) -> RootGroups {
        RootGroups { world: comm.clone(), group: comm.clone(), index: 0, count: 1, leaders: vec![0] }
    }

    /// `comm`'s ranks grouped as `setting` asks, for `roots` roots: the ranks ordered by node (the nodes in the order
    /// of their first rank, the ranks in order within one) and cut into equal runs, a run per group; for
    /// [`GroupSetting::Nodes`] a node's ranks. An error, on every rank, for more groups than roots or ranks, ranks
    /// not divisible into the groups, or a group that holds part of a node and ranks of another. Collective.
    pub fn split(comm: &Communicator, setting: GroupSetting, roots: usize) -> Result<RootGroups, String> {
        if setting == GroupSetting::Count(1) {
            return Ok(RootGroups::whole(comm));
        }
        let (size, rank) = (comm.size(), comm.rank());
        // Each rank's node, as the node's first rank in `comm`.
        let node = comm.node().map_err(mpi)?;
        let mut first = [if node.rank() == 0 { rank as f64 } else { 0.0 }];
        node.sum(&mut first).map_err(mpi)?;
        let mut firsts = vec![0.0; size];
        comm.all_gather(&first, &mut firsts).map_err(mpi)?;
        let node_of = node_numbers(&firsts.iter().map(|&r| r as usize).collect::<Vec<_>>());
        let group_of = groups_of(&node_of, setting, roots)?;
        let count = group_of.iter().max().map_or(1, |&g| g + 1);
        let index = group_of[rank];
        let leaders: Vec<usize> = (0..count).map(|g| group_of.iter().position(|&h| h == g).unwrap_or(0)).collect();
        let key = group_of[..rank].iter().filter(|&&g| g == index).count();
        let group = comm.split(Some(index), key).map_err(mpi)?.ok_or("root-groups: this rank joined no group")?;
        Ok(RootGroups { world: comm.clone(), group, index, count, leaders })
    }

    /// Whether this rank's group treats root `j` (from 0, in the order treated).
    pub fn owns(&self, j: usize) -> bool {
        j % self.count == self.index
    }

    /// Whether this rank is its group's first, which keeps its group's report.
    pub fn is_leader(&self) -> bool {
        self.group.rank() == 0
    }

    /// `mine` as the first rank of root `j`'s group holds it, on every rank (what the others pass is not read).
    /// Collective over `world`.
    pub fn share(&self, j: usize, mine: &[f64]) -> Result<Vec<f64>, String> {
        let from = self.leaders[j % self.count];
        let mut len = [mine.len() as f64];
        self.world.broadcast(&mut len, from).map_err(|e| e.to_string())?;
        let mut data = vec![0.0; len[0] as usize];
        if self.world.rank() == from {
            data.copy_from_slice(mine);
        }
        self.world.broadcast(&mut data, from).map_err(|e| e.to_string())?;
        Ok(data)
    }

    /// The text `mine` as root `j`'s group's first rank holds it, on every rank. Collective over `world`.
    pub fn share_text(&self, j: usize, mine: &str) -> Result<String, String> {
        let bytes: Vec<f64> = mine.bytes().map(f64::from).collect();
        let shared = self.share(j, &bytes)?;
        String::from_utf8(shared.into_iter().map(|b| b as u8).collect()).map_err(|e| format!("a group's report: {e}"))
    }

    /// `outcome` agreed over every group: every rank fails if a group failed, with the message of the first group that
    /// did (as its first rank has it). The groups work apart, so a failed group must not leave the others waiting in
    /// a later collective over `world`. Collective over `world`.
    pub fn agree<T>(&self, outcome: Result<T, String>) -> Result<T, String> {
        if self.count == 1 {
            return outcome;
        }
        let mut failed = vec![0.0; self.count];
        if outcome.is_err() {
            failed[self.index] = 1.0;
        }
        self.world.sum(&mut failed).map_err(|e| e.to_string())?;
        let Some(g) = failed.iter().position(|&f| f > 0.0) else {
            return outcome;
        };
        let message = match &outcome {
            Err(e) => e.clone(),
            Ok(_) => String::new(),
        };
        let shared = self.share_text(g, &message)?;
        match outcome {
            Err(e) if g == self.index => Err(e),
            _ => Err(format!("root group {} of {}: {shared}", g + 1, self.count)),
        }
    }

    /// The report line of the grouping: the groups, their ranks and roots (`roots` the roots treated, from 1).
    /// Collective over `world`.
    pub fn describe(&self, roots: &[usize]) -> Result<String, String> {
        let mut sizes = vec![0.0; self.count];
        if self.is_leader() {
            sizes[self.index] = self.group.size() as f64;
        }
        self.world.sum(&mut sizes).map_err(|e| e.to_string())?;
        let groups: Vec<String> = (0..self.count)
            .map(|g| {
                let mine: Vec<String> = roots.iter().enumerate().filter(|(j, _)| j % self.count == g).map(|(_, r)| r.to_string()).collect();
                format!("{} rank(s): root(s) {}", sizes[g] as usize, mine.join(", "))
            })
            .collect();
        Ok(format!("{} groups, each its roots over its own ranks; {}", self.count, groups.join("; ")))
    }
}

/// The ranks of a group under `setting` before the groups are formed, for the memory a rank needs: the ranks over the
/// count of groups, or this node's for a group per node. Collective (the node's ranks).
pub fn ranks_per_group(comm: &Communicator, setting: GroupSetting) -> Result<usize, String> {
    Ok(match setting {
        GroupSetting::Count(n) => (comm.size() / n.max(1)).max(1),
        GroupSetting::Nodes => comm.node().map_err(mpi)?.size(),
    })
}

fn mpi(e: impl std::fmt::Display) -> String {
    format!("root-groups: {e}")
}

/// The node of each rank, numbered from 0 in the order of the nodes' first ranks, from each rank's node as its first
/// rank.
fn node_numbers(firsts: &[usize]) -> Vec<usize> {
    let mut seen: Vec<usize> = Vec::new();
    firsts
        .iter()
        .map(|first| match seen.iter().position(|s| s == first) {
            Some(k) => k,
            None => {
                seen.push(*first);
                seen.len() - 1
            }
        })
        .collect()
}

/// Each rank's group from its node (`node_of`, numbered as `node_numbers` gives them): see `RootGroups::split`.
fn groups_of(node_of: &[usize], setting: GroupSetting, roots: usize) -> Result<Vec<usize>, String> {
    let size = node_of.len();
    let nodes = node_of.iter().max().map_or(1, |&k| k + 1);
    let count = match setting {
        GroupSetting::Nodes => nodes,
        GroupSetting::Count(n) => n,
    };
    let what = match setting {
        GroupSetting::Nodes => format!("root-groups = \"nodes\" ({nodes} nodes)"),
        GroupSetting::Count(n) => format!("root-groups = {n}"),
    };
    if count > roots {
        return Err(format!("{what}: more groups than the {roots} root(s) treated"));
    }
    if setting == GroupSetting::Nodes {
        return Ok(node_of.to_vec());
    }
    if count > size || !size.is_multiple_of(count) {
        return Err(format!("{what}: the {size} ranks do not divide into {count} groups of equal size"));
    }
    // The ranks in node order, cut into runs of equal length.
    let mut order: Vec<usize> = (0..size).collect();
    order.sort_by_key(|&r| (node_of[r], r));
    let run = size / count;
    let mut group_of = vec![0; size];
    for (position, &r) in order.iter().enumerate() {
        group_of[r] = position / run;
    }
    // A group over several nodes holds each of them whole.
    let ranks_on = |k: usize| node_of.iter().filter(|&&n| n == k).count();
    for g in 0..count {
        let mut touched: Vec<usize> = (0..size).filter(|&r| group_of[r] == g).map(|r| node_of[r]).collect();
        touched.sort_unstable();
        touched.dedup();
        if touched.len() > 1
            && let Some(&k) = touched.iter().find(|&&k| (0..size).any(|r| node_of[r] == k && group_of[r] != g))
        {
            return Err(format!(
                "{what}: group {} would hold part of node {} ({} ranks) and ranks of another node; a group is part of one node or whole nodes",
                g + 1,
                k + 1,
                ranks_on(k)
            ));
        }
    }
    Ok(group_of)
}

/// `result` appended to `out` as numbers (`read_caspt2` reads it back).
pub(crate) fn write_caspt2(result: &Caspt2Result, out: &mut Vec<f64>) {
    out.extend([result.e2, result.e2_nonvariational, result.reference_weight, result.iterations as f64, result.residual, f64::from(u8::from(result.converged))]);
    write_cases(&result.per_case, out);
    write_cases(&result.diagonal, out);
}

pub(crate) fn read_caspt2(data: &mut impl Iterator<Item = f64>) -> Result<Caspt2Result, String> {
    let mut next = || data.next().ok_or_else(|| "a group's CASPT2 result is cut short".to_string());
    let (e2, e2_nonvariational, reference_weight, iterations, residual, converged) = (next()?, next()?, next()?, next()? as usize, next()?, next()? > 0.0);
    let per_case = read_cases(data)?;
    let diagonal = read_cases(data)?;
    Ok(Caspt2Result { e2, e2_nonvariational, reference_weight, per_case, diagonal, iterations, residual, converged })
}

/// `result` appended to `out` as numbers (`read_nevpt2` reads it back).
pub(crate) fn write_nevpt2(result: &Nevpt2Result, out: &mut Vec<f64>) {
    write_cases(&result.pc, out);
    write_cases(&result.sc, out);
    write_cases(&result.sc_external, out);
    out.extend([result.pc_reference_weight, result.sc_reference_weight]);
}

pub(crate) fn read_nevpt2(data: &mut impl Iterator<Item = f64>) -> Result<Nevpt2Result, String> {
    let (pc, sc, sc_external) = (read_cases(data)?, read_cases(data)?, read_cases(data)?);
    let mut next = || data.next().ok_or_else(|| "a group's NEVPT2 result is cut short".to_string());
    Ok(Nevpt2Result { pc, sc, sc_external, pc_reference_weight: next()?, sc_reference_weight: next()? })
}

/// A list of (case, value): its length, then each case's place in `Case::ALL` and its value.
fn write_cases(cases: &[(Case, f64)], out: &mut Vec<f64>) {
    out.push(cases.len() as f64);
    for (case, value) in cases {
        out.extend([Case::ALL.iter().position(|c| c == case).unwrap_or(0) as f64, *value]);
    }
}

fn read_cases(data: &mut impl Iterator<Item = f64>) -> Result<Vec<(Case, f64)>, String> {
    let short = || "a group's result per case is cut short".to_string();
    let len = data.next().ok_or_else(short)? as usize;
    (0..len)
        .map(|_| {
            let case = *Case::ALL.get(data.next().ok_or_else(short)? as usize).ok_or("a group's result names no case")?;
            Ok((case, data.next().ok_or_else(short)?))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The world in two groups when its ranks divide so (2 and 4 ranks: a run of ranks each, on this one node), else
    /// refused on every rank: each rank in one group of half the ranks, a group's first rank's numbers and text on
    /// every rank, and one group's failure every rank's. One rank under `cargo test`; every rank under `mpirun -n k
    /// <test binary> on_all_ranks` (tools/mpi-ci-tests.sh).
    #[test]
    fn two_groups_share_their_results_on_all_ranks() {
        let world = runtime::communicator::world_for_tests();
        let (size, rank) = (world.size(), world.rank());
        let split = RootGroups::split(&world, GroupSetting::Count(2), 3);
        if size % 2 != 0 {
            assert!(split.is_err(), "{size} rank(s) in two groups");
            return;
        }
        let groups = split.unwrap();
        assert_eq!((groups.count, groups.index, groups.group.size(), groups.group.rank()), (2, rank / (size / 2), size / 2, rank % (size / 2)));
        assert!(groups.owns(groups.index) && !groups.owns(1 - groups.index) && groups.owns(2) == (groups.index == 0));
        for j in 0..3 {
            let mine = [groups.index as f64, groups.group.rank() as f64, 7.0];
            assert_eq!(groups.share(j, &mine).unwrap(), vec![(j % 2) as f64, 0.0, 7.0], "root {j} on rank {rank}");
            let text = groups.share_text(j, &format!("group {} rank {}", groups.index, groups.group.rank())).unwrap();
            assert_eq!(text, format!("group {} rank 0", j % 2));
        }
        assert_eq!(groups.agree(Ok(3)), Ok(3));
        let outcome = if groups.index == 1 { Err("no convergence".to_string()) } else { Ok(()) };
        let agreed = groups.agree(outcome).unwrap_err();
        assert!(agreed.contains("no convergence"), "{agreed}");
        assert!(RootGroups::split(&world, GroupSetting::Count(2), 1).is_err());
    }

    #[test]
    fn the_settings_parse() {
        assert_eq!(GroupSetting::parse("nodes"), Ok(GroupSetting::Nodes));
        assert_eq!(GroupSetting::parse(" 3 "), Ok(GroupSetting::Count(3)));
        assert!(GroupSetting::parse("0").is_err());
        assert!(GroupSetting::parse("two").is_err());
    }

    #[test]
    fn the_nodes_are_numbered_by_their_first_ranks() {
        assert_eq!(node_numbers(&[0, 0, 2, 2]), vec![0, 0, 1, 1]);
        assert_eq!(node_numbers(&[0, 1, 0, 1]), vec![0, 1, 0, 1]);
    }

    #[test]
    fn groups_are_runs_of_ranks_in_node_order() {
        // One node of four ranks: 2 + 2.
        assert_eq!(groups_of(&[0, 0, 0, 0], GroupSetting::Count(2), 2), Ok(vec![0, 0, 1, 1]));
        // Two nodes, their ranks interleaved: a group per node, by count or by nodes.
        assert_eq!(groups_of(&[0, 1, 0, 1], GroupSetting::Count(2), 4), Ok(vec![0, 1, 0, 1]));
        assert_eq!(groups_of(&[0, 1, 0, 1], GroupSetting::Nodes, 2), Ok(vec![0, 1, 0, 1]));
        // Four nodes of two ranks in two groups of whole nodes.
        assert_eq!(groups_of(&[0, 0, 1, 1, 2, 2, 3, 3], GroupSetting::Count(2), 2), Ok(vec![0, 0, 0, 0, 1, 1, 1, 1]));
        // Two nodes of two ranks in four groups: each node split.
        assert_eq!(groups_of(&[0, 0, 1, 1], GroupSetting::Count(4), 4), Ok(vec![0, 1, 2, 3]));
    }

    #[test]
    fn groups_that_cannot_be_formed_are_refused() {
        // More groups than roots.
        assert!(groups_of(&[0, 0, 0, 0], GroupSetting::Count(2), 1).is_err());
        assert!(groups_of(&[0, 0, 1, 1], GroupSetting::Nodes, 1).is_err());
        // Ranks not divisible.
        assert!(groups_of(&[0, 0, 0], GroupSetting::Count(2), 2).is_err());
        assert!(groups_of(&[0, 0], GroupSetting::Count(3), 3).is_err());
        // Three nodes of two ranks in two groups: the middle node would be split between them.
        assert!(groups_of(&[0, 0, 1, 1, 2, 2], GroupSetting::Count(2), 2).is_err());
    }

    #[test]
    fn results_travel_as_numbers() {
        let caspt2 = Caspt2Result {
            e2: -0.25,
            e2_nonvariational: -0.26,
            reference_weight: 0.9,
            per_case: vec![(Case::A, -0.1), (Case::HMinus, -0.15)],
            diagonal: vec![(Case::GPlus, -0.2)],
            iterations: 17,
            residual: 3e-11,
            converged: true,
        };
        let nevpt2 = Nevpt2Result { pc: vec![(Case::BPlus, -0.3)], sc: vec![(Case::C, -0.31)], sc_external: Vec::new(), pc_reference_weight: 0.91, sc_reference_weight: 0.92 };
        let mut data = Vec::new();
        write_caspt2(&caspt2, &mut data);
        write_nevpt2(&nevpt2, &mut data);
        let mut read = data.into_iter();
        let back = read_caspt2(&mut read).unwrap();
        assert_eq!((back.e2, back.e2_nonvariational, back.reference_weight, back.iterations, back.residual, back.converged), (-0.25, -0.26, 0.9, 17, 3e-11, true));
        assert_eq!(back.per_case, caspt2.per_case);
        assert_eq!(back.diagonal, caspt2.diagonal);
        let back = read_nevpt2(&mut read).unwrap();
        assert_eq!((back.pc, back.sc, back.sc_external), (nevpt2.pc, nevpt2.sc, nevpt2.sc_external));
        assert_eq!((back.pc_reference_weight, back.sc_reference_weight), (0.91, 0.92));
        assert!(read.next().is_none());
    }
}
