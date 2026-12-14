use std::cell::Cell;
use std::time::Instant;

use plap::similarity::SelfSimilar;
use plap::*;
use rayon::prelude::*;

fn main() {
    let count: usize = std::env::args().nth(1).map_or(480, |a| a.parse().unwrap());
    let p_max: f64 = std::env::args().nth(2).map_or(30.0, |a| a.parse().unwrap());
    let state = Cell::new(0x9e37_79b9_7f4a_7c15u64);
    let uniform = || {
        let mut x = state.get();
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        state.set(x);
        (x >> 11) as f64 / (1u64 << 53) as f64
    };
    let exponent = || 2.02 + (p_max - 2.02) * uniform().powi(2);
    let problems: Vec<Problem> = (0..count)
        .map(|i| {
            let h = 10f64.powf(-2.0 + 4.0 * uniform());
            let exponent = match i % 3 {
                0 => Exponent::Constant(exponent()),
                1 => {
                    let k = 1 + (uniform() * 3.0) as usize;
                    let mut breaks: Vec<f64> = (0..k).map(|_| 0.05 + 0.9 * uniform()).collect();
                    breaks.sort_by(f64::total_cmp);
                    Exponent::Piecewise { breaks, values: (0..=k).map(|_| exponent()).collect() }
                }
                _ => {
                    let (a, b, c) = (exponent(), 3.0 * uniform(), 6.0 * uniform());
                    let cells = Options::default().cells;
                    Exponent::Cells((0..cells).map(|j| (a + b * (c * (j as f64 + 0.5) / cells as f64).sin()).max(2.02)).collect())
                }
            };
            Problem::new(exponent, h)
        })
        .collect();

    let clock = Instant::now();
    let results: Vec<_> = problems
        .par_iter()
        .map(|problem| {
            let p_max = problem.exponent.pieces().iter().map(|piece| piece.1).fold(0.0, f64::max);
            let horizon = 20.0 * SelfSimilar::new(p_max, problem.h).time_of_front(1.0);
            let times: Vec<f64> = (1..=50).map(|k| horizon * (k as f64 / 50.0).powi(3)).collect();
            let clock = Instant::now();
            (solve(problem, &times, &Options::default()), clock.elapsed().as_secs_f64())
        })
        .collect();
    let wall = clock.elapsed().as_secs_f64();

    let (mut retried, mut failed, mut out_of_bounds, mut total, mut worst) = (0, 0, 0, 0.0, 0.0f64);
    for ((result, seconds), problem) in results.iter().zip(&problems) {
        total += seconds;
        worst = worst.max(*seconds);
        match result {
            Ok(solution) => {
                retried += (solution.attempts > 1) as usize;
                let low = solution.u.iter().copied().fold(f64::MAX, f64::min);
                let high = solution.u.iter().copied().fold(f64::MIN, f64::max);
                if low < -1e-6 * problem.h || high > (1.0 + 1e-6) * problem.h {
                    out_of_bounds += 1;
                }
            }
            Err(error) => {
                failed += 1;
                println!("failed: p(0) = {:.2}, h = {:.3}: {error}", problem.exponent.at_origin(), problem.h);
            }
        }
    }
    println!(
        "{count} solves, p <= {p_max}: wall {wall:.2} s, mean {:.1} ms, worst {:.1} ms, retried {retried}, failed {failed}, out of bounds {out_of_bounds}",
        1e3 * total / count as f64,
        1e3 * worst
    );
}
