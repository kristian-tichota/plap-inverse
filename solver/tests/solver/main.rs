use plap::cvode::{Cvode, Settings, System};
use plap::similarity::SelfSimilar;
use plap::steady::steady_state;
use plap::*;

fn max_error(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

fn law(terms: Terms) -> Problem {
    Problem { terms, ..Problem::new(Exponent::Constant(2.0), 1.5) }
}

#[test]
fn jacobian_matches_finite_differences() {
    let exponent = Exponent::Piecewise { breaks: vec![0.43], values: vec![2.5, 7.0] };
    let other = [
        Terms::default(),
        Terms { rise: 0.5, delay: 0.2, absorption: 3.0, growth: 2.0, drift: 1.5, ..Terms::default() },
        Terms { drift: -2.0, ..Terms::default() },
        Terms { diffusivity: 0.7, power: 2.5, rise: -0.3, delay: 1.0, ..Terms::default() },
    ];
    for terms in other {
        let problem = Problem { terms, ..Problem::new(exponent.clone(), 1.5) };
        let n = 20;
        let t = 0.3;
        let mut grid = Grid::new(&problem, n);
        let y: Vec<f64> = (1..n).map(|i| 1.5 * (1.0 - i as f64 / n as f64).powi(2) + 0.01 * (i as f64).sin()).collect();
        let (mut lower, mut diag, mut upper) = (vec![0.0; n - 1], vec![0.0; n - 1], vec![0.0; n - 1]);
        grid.jacobian(t, &y, &mut lower, &mut diag, &mut upper);
        let mut base = vec![0.0; n - 1];
        grid.rhs(t, &y, &mut base);
        for j in 0..n - 1 {
            let step = 1e-7;
            let mut shifted = y.clone();
            shifted[j] += step;
            let mut f = vec![0.0; n - 1];
            grid.rhs(t, &shifted, &mut f);
            for i in j.saturating_sub(1)..(j + 2).min(n - 1) {
                let analytic = if i + 1 == j { upper[i] } else if i == j + 1 { lower[i] } else { diag[i] };
                let numeric = (f[i] - base[i]) / step;
                assert!((analytic - numeric).abs() < 1e-4 * analytic.abs().max(1.0), "{terms:?} J({i}, {j}): {analytic} vs {numeric}");
            }
        }
    }
}

#[test]
fn terms_reach_their_steady_states() {
    let options = Options { cells: 200, start: Start::Zero, ..Options::default() };
    let h = 1.5;
    let late = [1e3];
    let k: f64 = 4.0;
    let decay = solve(&law(Terms { absorption: k, ..Terms::default() }), &late, &options).unwrap();
    let exact: Vec<f64> = decay.x.iter().map(|x| h * (k.sqrt() * (1.0 - x)).sinh() / k.sqrt().sinh()).collect();
    assert!(max_error(decay.row(0), &exact) < 1e-4);

    let (v, dx) = (2.0, 1.0 / 200.0);
    let carried = solve(&law(Terms { drift: v, ..Terms::default() }), &late, &options).unwrap();
    let r: f64 = 1.0 + v * dx;
    let discrete: Vec<f64> = (0..=200).map(|i| h * (r.powi(200) - r.powi(i)) / (r.powi(200) - 1.0)).collect();
    assert!(max_error(carried.row(0), &discrete) < 1e-9);

    let raised = solve(&law(Terms { rise: 0.4, delay: 0.5, ..Terms::default() }), &late, &options).unwrap();
    let line: Vec<f64> = raised.x.iter().map(|x| 1.4 * h * (1.0 - x)).collect();
    assert!(max_error(raised.row(0), &line) < 1e-9);

    let porous = solve(&law(Terms { diffusivity: 1.0, power: 1.0, ..Terms::default() }), &late, &options).unwrap();
    let root: Vec<f64> = porous.x.iter().map(|x| h * (1.0 - x).sqrt()).collect();
    let inner = porous.x.iter().take_while(|&&x| x <= 0.9).count();
    assert!(max_error(&porous.row(0)[..inner], &root[..inner]) < 1e-2);
}

#[test]
fn converges_to_the_self_similar_solution() {
    let exact = SelfSimilar::new(4.0, 2.0);
    let times = [exact.time_of_front(0.05), exact.time_of_front(0.5), exact.time_of_front(0.9)];
    let options = Options { cells: 200, start: Start::SelfSimilar { front: Some(0.1) }, ..Options::default() };
    let solution = solve(&Problem::new(Exponent::Constant(4.0), 2.0), &times, &options).unwrap();
    assert_eq!(solution.row(0), exact.profile(times[0], &solution.x).as_slice());
    let error = max_error(solution.row(2), &exact.profile(times[2], &solution.x));
    assert!(error < 1e-4, "max error {error:e}");
    assert!((solution.fronts[2] / 0.9 - 1.0).abs() < 1e-3);
}

#[test]
fn reaches_the_exact_steady_state_with_a_cut_cell() {
    let exponent = Exponent::Piecewise { breaks: vec![0.3037], values: vec![3.0, 6.0] };
    let problem = Problem::new(exponent.clone(), 2.0);
    let times = [1e3];
    let solution = solve(&problem, &times, &Options { cells: 100, ..Options::default() }).unwrap();
    let (_, steady) = steady_state(&exponent, 2.0, &solution.x);
    let error = max_error(solution.row(0), &steady);
    assert!(error < 1e-9, "max error {error:e}");
}

#[test]
fn batch_matches_sequential_solves() {
    let problems: Vec<Problem> = [2.5, 4.0, 9.0]
        .iter()
        .map(|&p| Problem::new(Exponent::Piecewise { breaks: vec![0.5], values: vec![p, 3.0] }, 0.7))
        .collect();
    let times = [0.01, 0.1, 1.0];
    let options = Options { cells: 100, stride: 4, ..Options::default() };
    let batch = solve_batch(&problems, &times, &options);
    for (problem, result) in problems.iter().zip(batch) {
        let result = result.unwrap();
        assert_eq!(result, solve(problem, &times, &options).unwrap());
        assert_eq!(result.x.len(), 26);
        assert_eq!(result.u.len(), 3 * 26);
    }
}

#[test]
fn continuation_from_a_stored_state_matches_one_solve() {
    let values: Vec<f64> = (0..100).map(|j| 2.5 + 3.0 * (j as f64 / 100.0)).collect();
    let problem = Problem::new(Exponent::Cells(values), 0.8);
    let options = Options { cells: 100, ..Options::default() };
    let whole = solve(&problem, &[0.05, 0.07, 0.3], &options).unwrap();
    let from = solve_from(&problem, 0.05, whole.row(0), &[0.05, 0.07, 0.3], &options).unwrap();
    assert_eq!(from.row(0), whole.row(0));
    assert!(max_error(&from.u, &whole.u) < 1e-5 * 0.8);
    assert!(solve_from(&problem, 0.1, whole.row(0), &[0.05], &options).is_err());
    assert!(solve_from(&problem, 0.05, &whole.row(0)[1..], &[0.1], &options).is_err());
}

#[test]
fn large_exponents_start_without_failure() {
    let problem = Problem::new(Exponent::Constant(40.0), 1.0);
    let t = SelfSimilar::new(40.0, 1.0).time_of_front(1.0);
    let options = Options { cells: 100, start: Start::SelfSimilar { front: Some(0.04) }, retries: 0, ..Options::default() };
    assert!(solve(&problem, &[t], &options).is_ok());
}

#[test]
fn rejects_invalid_input() {
    let problem = Problem::new(Exponent::Constant(3.0), 1.0);
    let options = Options::default();
    assert!(solve(&problem, &[0.2, 0.1], &options).is_err());
    assert!(solve(&Problem::new(Exponent::Constant(1.5), 1.0), &[0.1], &options).is_err());
    assert!(solve(&Problem::new(Exponent::Cells(vec![3.0; 7]), 1.0), &[0.1], &options).is_err());
    assert!(solve(&problem, &[0.1], &Options { stride: 3, ..options.clone() }).is_err());
    let zero = solve(&problem, &[0.0, 0.1], &Options { start: Start::Zero, cells: 50, ..options }).unwrap();
    assert_eq!(zero.row(0)[0], 1.0);
    assert!(zero.row(0)[1..].iter().all(|&u| u == 0.0));
}

#[test]
fn equivalent_exponent_fields_have_identical_fronts() {
    let mut values = vec![12.0; 400];
    values[..201].fill(2.3);
    let cells = Exponent::Cells(values);
    let pieces = Exponent::Piecewise { breaks: vec![201.0 / 400.0], values: vec![2.3, 12.0] };
    let run = |p| solve(&Problem::new(p, 0.5), &[0.01686506713334526], &Options::default()).unwrap();
    let (a, b) = (run(cells), run(pieces));
    assert_eq!(a.u, b.u);
    assert_eq!(a.fronts, b.fronts);
    assert!(a.fronts[0] < 0.51);
}

#[test]
fn heat_and_cubic_profiles_converge_quadratically() {
    for (p, t, start) in [
        (2.0, 0.03, Start::Zero),
        (3.0, 0.9_f64.powi(3) / 18.0, Start::SelfSimilar { front: Some(0.05) }),
    ] {
        let problem = Problem::new(Exponent::Constant(p), 1.0);
        let mut previous = f64::INFINITY;
        for cells in [50, 100, 200] {
            let options = Options { cells, start, rtol: 1e-10, atol: 1e-12, ..Options::default() };
            let solution = solve(&problem, &[t], &options).unwrap();
            let exact = |&x: &f64| {
                if p == 2.0 {
                    let modes = (1..=20).map(|k| {
                        let a = k as f64 * std::f64::consts::PI;
                        (-a * a * t).exp() * (a * x).sin() / a
                    });
                    1.0 - x - 2.0 * modes.sum::<f64>()
                } else {
                    let eta = x / 0.9;
                    (1.0 - eta).max(0.0).powi(2) * (1.0 + eta / 2.0)
                }
            };
            let reference: Vec<f64> = solution.x.iter().map(exact).collect();
            assert!(solution.u.iter().all(|v| v.is_finite()));
            let error = max_error(solution.row(0), &reference);
            assert!(error < previous / 3.8, "p = {p}, cells = {cells}, error = {error}");
            previous = error;
        }
        assert!(previous < 1.2e-5);
    }
}

#[test]
fn advance_rejects_an_unreachable_output_time() {
    let grid = Grid::new(&Problem::new(Exponent::Constant(2.0), 1.0), 2);
    let settings = Settings {
        rtol: 1e-7,
        atol: 1e-9,
        max_steps: 1000,
        max_order: 5,
        initial_step: 0.0,
        stop_time: 0.05,
        fresh_jacobian: false,
        max_newton_iters: 3,
        max_convergence_fails: 10,
    };
    let mut system = Cvode::new(grid, 0.0, &[0.0], &settings).unwrap();
    let result = system.advance(0.1);
    assert!(result.is_err(), "{result:?}");
}
