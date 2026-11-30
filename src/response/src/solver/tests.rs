// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The paired solvers against dense paired problems: the excitations against the eigenvalues of
// (A - B)^1/2 (A + B) (A - B)^1/2 (S = 1), with a small capacity (collapses) too; with a general metric, the residual
// and the normalization in the full space; the linear equations against the dense 2n x 2n solve; no allocation in a
// second solve.

use super::*;

/// A dense paired problem: E+ and E- symmetric positive definite, diagonally dominant; S the identity or a
/// non-symmetric perturbation of it.
struct Dense {
    e_plus: Matrix<f64>,
    e_minus: Matrix<f64>,
    s: Matrix<f64>,
    diagonal: Vec<f64>,
    s_diagonal: Vec<f64>,
}

impl Dense {
    fn new(len: usize, general_metric: bool) -> Dense {
        let symmetric = |salt: f64, shift: f64| {
            let mut m = Matrix::<f64>::new(len, len);
            for j in 0..len {
                for i in 0..len {
                    let (lo, hi) = (i.min(j), i.max(j));
                    m[(i, j)] = if i == j { shift + 0.13 * i as f64 } else { 0.04 * ((lo * 7 + hi * 3) as f64 + salt).sin() / (1.0 + (hi - lo) as f64 * 0.3) };
                }
            }
            m
        };
        let (e_plus, e_minus) = (symmetric(0.3, 0.6), symmetric(1.7, 0.5));
        let mut s = Matrix::<f64>::new(len, len);
        for j in 0..len {
            for i in 0..len {
                s[(i, j)] = if i == j { 1.0 } else if general_metric { 0.02 * ((i * 5 + j * 11) as f64).cos() / (1.0 + (i as f64 - j as f64).abs()) } else { 0.0 };
            }
        }
        // The diagonal approximation: E+'s (E- has its own, close to it).
        let diagonal = (0..len).map(|i| e_plus[(i, i)]).collect();
        let s_diagonal = (0..len).map(|i| s[(i, i)]).collect();
        Dense { e_plus, e_minus, s, diagonal, s_diagonal }
    }
}

impl PairedProducts for Dense {
    fn len(&self) -> usize {
        self.diagonal.len()
    }

    fn products(&mut self, plus: &[f64], minus: &[f64], sigma_plus: &mut [f64], sigma_minus: &mut [f64]) {
        self.e_plus.matvec_prealloc(plus, sigma_plus);
        self.e_minus.matvec_prealloc(minus, sigma_minus);
    }

    fn metric(&self, minus: &[f64], out: &mut [f64]) {
        self.s.matvec_prealloc(minus, out);
    }

    fn metric_transposed(&self, plus: &[f64], out: &mut [f64]) {
        self.s.view_transposed().matvec_prealloc(plus, out);
    }

    fn diagonal(&self) -> &[f64] {
        &self.diagonal
    }

    fn metric_diagonal(&self) -> &[f64] {
        &self.s_diagonal
    }
}

fn eigen(m: &Matrix<f64>) -> (Vec<f64>, Matrix<f64>) {
    let n = m.rows();
    let (mut values, mut vectors, mut work) = (vec![0.0; n], Matrix::<f64>::new(n, n), vec![0.0; eigenvectors_work_len(n)]);
    assert!(m.eigenvectors_prealloc(&mut values, &mut vectors, &mut work));
    (values, vectors)
}

/// The excitation energies of a problem with S = 1, ascending: the square roots of the eigenvalues of
/// (A - B)^1/2 (A + B) (A - B)^1/2.
fn dense_excitations(problem: &Dense) -> Vec<f64> {
    let n = problem.len();
    let (values, vectors) = eigen(&problem.e_minus);
    let mut scaled = vectors.clone();
    for (column, &v) in scaled.iter_mut().zip(&values) {
        column.iter_mut().for_each(|x| *x *= v.sqrt());
    }
    let root = scaled.matmul(&vectors.view_transposed());
    let product = root.matmul(&problem.e_plus.matmul(&root));
    let (squares, _) = eigen(&product);
    assert_eq!(squares.len(), n);
    squares.iter().map(|w2| w2.sqrt()).collect()
}

fn settings(capacity: usize) -> Settings {
    Settings { convergence: 1e-9, max_iterations: 200, capacity }
}

#[test]
fn the_excitations_are_the_dense_problems_lowest() {
    let mut problem = Dense::new(40, false);
    let exact = dense_excitations(&problem);
    for capacity in [30, 9] {
        let roots = 4;
        let mut solver = Excitations::new(Shape::replicated(problem.len()), roots, settings(capacity)).unwrap();
        let outcome = solver.solve(&mut problem, |_| {}).unwrap();
        assert!(outcome.converged, "capacity {capacity}: {outcome:?}");
        for r in 0..roots {
            assert!((solver.omega(r) - exact[r]).abs() < 1e-10, "capacity {capacity}, root {r}: {} against {}", solver.omega(r), exact[r]);
        }
    }
}

/// With a non-symmetric metric the solutions satisfy the full equations and their normalization.
#[test]
fn with_a_general_metric_the_solutions_satisfy_the_full_equations() {
    let mut problem = Dense::new(36, true);
    let roots = 3;
    let mut solver = Excitations::new(Shape::replicated(problem.len()), roots, settings(24)).unwrap();
    let outcome = solver.solve(&mut problem, |_| {}).unwrap();
    assert!(outcome.converged, "{outcome:?}");
    let n = problem.len();
    let mut previous = 0.0;
    for r in 0..roots {
        let omega = solver.omega(r);
        assert!(omega > previous, "the roots ascend: {omega} after {previous}");
        previous = omega;
        let (x_plus, x_minus) = solver.vectors(r);
        let (mut a, mut b, mut c, mut d) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        problem.e_plus.matvec_prealloc(x_plus, &mut a[..]);
        problem.s.matvec_prealloc(x_minus, &mut b[..]);
        problem.e_minus.matvec_prealloc(x_minus, &mut c[..]);
        problem.s.view_transposed().matvec_prealloc(x_plus, &mut d[..]);
        let residual: f64 = a.iter().zip(&b).map(|(x, y)| (x - omega * y).powi(2)).chain(c.iter().zip(&d).map(|(x, y)| (x - omega * y).powi(2))).sum::<f64>().sqrt();
        assert!(residual < 1e-8, "root {r}: residual {residual:e}");
        let norm = vector_math::dot(x_plus, &b);
        assert!((norm - 1.0).abs() < 1e-10, "root {r}: X+ . S X- = {norm}");
    }
}

#[test]
fn the_linear_equations_are_the_dense_solution() {
    let n = 30;
    let mut problem = Dense::new(n, true);
    let v_plus: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.7).sin()).collect();
    let v_minus: Vec<f64> = (0..n).map(|i| ((i as f64) * 1.3).cos() * 0.5).collect();
    let zero = vec![0.0; n];
    let rhs: [(&[f64], &[f64]); 2] = [(&v_plus, &zero), (&v_plus, &v_minus)];
    let frequencies = [0.0, 0.21];
    for capacity in [30, 8] {
        let mut solver = LinearEquations::new(Shape::replicated(n), rhs.len(), frequencies.len(), settings(capacity)).unwrap();
        let outcome = solver.solve(&mut problem, &rhs, &frequencies, |_| {}).unwrap();
        assert!(outcome.converged, "capacity {capacity}: {outcome:?}");
        for (f, &omega) in frequencies.iter().enumerate() {
            // The dense 2n x 2n system [E+, -omega S; -omega S^T, E-].
            let mut system = Matrix::<f64>::new(2 * n, 2 * n);
            for j in 0..n {
                for i in 0..n {
                    system[(i, j)] = problem.e_plus[(i, j)];
                    system[(n + i, n + j)] = problem.e_minus[(i, j)];
                    system[(i, n + j)] = -omega * problem.s[(i, j)];
                    system[(n + j, i)] = -omega * problem.s[(i, j)];
                }
            }
            let (mut inverse, mut work, mut pivot) = (Matrix::<f64>::new(2 * n, 2 * n), vec![0.0; 4 * n * n], vec![0; 2 * n]);
            assert!(system.invert_prealloc(&mut inverse, &mut work, &mut pivot));
            for (j, (vp, vm)) in rhs.iter().enumerate() {
                let right: Vec<f64> = vp.iter().chain(vm.iter()).copied().collect();
                let mut exact = vec![0.0; 2 * n];
                inverse.matvec_prealloc(&right[..], &mut exact[..]);
                let (u_plus, u_minus) = solver.solution(j, f);
                let largest = u_plus.iter().chain(u_minus).zip(&exact).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
                assert!(largest < 1e-8, "capacity {capacity}, rhs {j}, omega {omega}: off by {largest:e}");
            }
        }
    }
}

/// A second solve with the same solver allocates nothing, for both solvers.
#[test]
fn a_solve_allocates_nothing() {
    let n = 24;
    let mut problem = Dense::new(n, true);
    let mut excitations = Excitations::new(Shape::replicated(n), 2, settings(12)).unwrap();
    excitations.solve(&mut problem, |_| {}).unwrap();
    let before = instrumentation::memory::thread_allocations();
    let outcome = excitations.solve(&mut problem, |_| {}).unwrap();
    assert_eq!(instrumentation::memory::thread_allocations(), before);
    assert!(outcome.converged);

    let v: Vec<f64> = (0..n).map(|i| 1.0 / (1.0 + i as f64)).collect();
    let zero = vec![0.0; n];
    let rhs: [(&[f64], &[f64]); 1] = [(&v, &zero)];
    let mut linear = LinearEquations::new(Shape::replicated(n), 1, 2, settings(12)).unwrap();
    linear.solve(&mut problem, &rhs, &[0.0, 0.1], |_| {}).unwrap();
    let before = instrumentation::memory::thread_allocations();
    let outcome = linear.solve(&mut problem, &rhs, &[0.0, 0.1], |_| {}).unwrap();
    assert_eq!(instrumentation::memory::thread_allocations(), before);
    assert!(outcome.converged);
}
