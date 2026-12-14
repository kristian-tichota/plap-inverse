use rayon::prelude::*;

use crate::solver::{solve, Options, Problem, Solution, SolveError};

/// Solves every problem in parallel at the same output times.
pub fn solve_batch(problems: &[Problem], times: &[f64], options: &Options) -> Vec<Result<Solution, SolveError>> {
    problems.par_iter().map(|problem| solve(problem, times, options)).collect()
}
