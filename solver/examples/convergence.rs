use std::time::Instant;

use plap::similarity::SelfSimilar;
use plap::steady::steady_state;
use plap::*;

fn max_error(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

fn main() {
    let grids = [100, 200, 400, 800, 1600];
    println!("Space: error against the self-similar solution at front 0.9, start at front 0.05");
    println!("{:>5} {:>5} {:>10} {:>10} {:>11}", "p", "N", "max", "L1", "front");
    for p in [2.5, 3.0, 4.0, 6.0, 10.0] {
        let exact = SelfSimilar::new(p, 1.0);
        let t = exact.time_of_front(0.9);
        for cells in grids {
            let options = Options { cells, rtol: 1e-10, atol: 1e-12, start: Start::SelfSimilar { front: Some(0.05) }, ..Options::default() };
            let solution = solve(&Problem::new(Exponent::Constant(p), 1.0), &[t], &options).unwrap();
            let reference = exact.profile(t, &solution.x);
            let l1 = solution.row(0).iter().zip(&reference).map(|(a, b)| (a - b).abs()).sum::<f64>() / cells as f64;
            let front = solution.fronts[0] / 0.9 - 1.0;
            println!("{p:>5} {cells:>5} {:>10.2e} {l1:>10.2e} {front:>+11.2e}", max_error(solution.row(0), &reference));
        }
    }

    println!("\nTime: error of the default tolerances against rtol 1e-11 on the same grid, N = 400");
    for p in [3.0, 6.0, 10.0] {
        let problem = Problem::new(Exponent::Constant(p), 1.0);
        let t = SelfSimilar::new(p, 1.0).time_of_front(1.0);
        let times: Vec<f64> = (1..=40).map(|k| 3.0 * t * k as f64 / 40.0).collect();
        let start = Start::SelfSimilar { front: Some(0.02) };
        let reference = solve(&problem, &times, &Options { rtol: 1e-11, atol: 1e-13, start, ..Options::default() }).unwrap();
        let solution = solve(&problem, &times, &Options { start, ..Options::default() }).unwrap();
        println!("p = {p:>4}: max error {:.2e}, steps {}", max_error(&solution.u, &reference.u), solution.stats.steps);
    }

    println!("\nSteady state: error at t = 1e4 against the exact solution, h = 2, N = 400");
    for (breaks, values) in [(vec![0.3], vec![3.0, 6.0]), (vec![0.3037], vec![6.0, 2.5]), (vec![0.2, 0.55, 0.8], vec![2.2, 9.0, 4.0, 3.0])] {
        let exponent = Exponent::Piecewise { breaks: breaks.clone(), values: values.clone() };
        let solution = solve(&Problem::new(exponent.clone(), 2.0), &[1e4], &Options::default()).unwrap();
        let (_, steady) = steady_state(&exponent, 2.0, &solution.x);
        println!("breaks {breaks:?}, p {values:?}: max error {:.2e}", max_error(solution.row(0), &steady));
    }

    println!("\nCost: one solve with default settings, 50 output times up to 5 times the constant p = 8 arrival time");
    for cells in [200, 400, 800] {
        for (label, exponent) in [
            ("constant p = 4", Exponent::Constant(4.0)),
            ("jump 4 -> 8 at 0.3", Exponent::Piecewise { breaks: vec![0.3], values: vec![4.0, 8.0] }),
        ] {
            let t = 5.0 * SelfSimilar::new(8.0, 1.0).time_of_front(1.0);
            let times: Vec<f64> = (1..=50).map(|k| t * k as f64 / 50.0).collect();
            let clock = Instant::now();
            let solution = solve(&Problem::new(exponent, 1.0), &times, &Options { cells, ..Options::default() }).unwrap();
            println!("N = {cells:>4}, {label:<19}: {:>7.1} ms, {} steps", 1e3 * clock.elapsed().as_secs_f64(), solution.stats.steps);
        }
    }
}
