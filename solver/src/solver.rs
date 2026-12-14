use std::fmt;

use crate::cvode::{Cvode, Settings, Stats, System};
use crate::exponent::Exponent;
use crate::fastpow;
use crate::law::{power_slope, Laws};
use crate::similarity::SelfSimilar;

/// Problem u_t = (|u_x|^(p(x)-2) u_x)_x + terms on (0, 1), u(t, 0) = h, u(t, 1) = 0, u(0, x) = 0.
#[derive(Clone, Debug, PartialEq)]
pub struct Problem {
    pub exponent: Exponent,
    pub h: f64,
    pub terms: Terms,
}

impl Problem {
    pub fn new(exponent: Exponent, h: f64) -> Self {
        Self { exponent, h, terms: Terms::default() }
    }
}

/// Terms of other laws; the default adds none.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Terms {
    /// Boundary value h (1 + rise (1 - exp(-t / delay))).
    pub rise: f64,
    pub delay: f64,
    /// Rate k of the absorption -k u.
    pub absorption: f64,
    /// Rate r of the logistic growth r u (1 - u / h).
    pub growth: f64,
    /// Speed v of the upwind transport -v u_x.
    pub drift: f64,
    /// Diffusivity D of the flux D (u / h)^m u_x, which replaces the p-law flux when positive.
    pub diffusivity: f64,
    /// Exponent m of that flux.
    pub power: f64,
}

impl Terms {
    pub fn is_plain(&self) -> bool {
        *self == Self::default()
    }

    /// Returns the boundary value at x = 0 and time t.
    pub fn boundary(&self, h: f64, t: f64) -> f64 {
        if self.rise == 0.0 {
            h
        } else {
            h * (1.0 + self.rise * (1.0 - (-t / self.delay).exp()))
        }
    }

    fn validate(&self) -> Result<(), String> {
        let values = [self.rise, self.delay, self.absorption, self.growth, self.drift, self.diffusivity, self.power];
        if values.iter().any(|v| !v.is_finite()) {
            return Err("terms must be finite".into());
        }
        if self.rise != 0.0 && !(self.rise > -1.0 && self.delay > 0.0) {
            return Err(format!("rise {} needs rise > -1 and a positive delay", self.rise));
        }
        if self.absorption < 0.0 || self.growth < 0.0 || self.diffusivity < 0.0 {
            return Err("absorption, growth and diffusivity must not be negative".into());
        }
        if self.diffusivity > 0.0 && self.power < 1.0 {
            return Err(format!("power {} of the porous-medium flux must be at least 1", self.power));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Start {
    /// Zero datum at t = 0.
    Zero,
    /// Start at the specified front or the first exponent change for the plain equation.
    SelfSimilar { front: Option<f64> },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    pub cells: usize,
    pub rtol: f64,
    /// Absolute tolerance relative to h.
    pub atol: f64,
    pub start: Start,
    /// Step budget of one attempt.
    pub max_steps: i64,
    /// Output every `stride`-th node.
    pub stride: usize,
    pub retries: usize,
    /// Pressure level (u/h)^((p-2)/(p-1)) above which nodes enter the front estimate.
    pub front_level: f64,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            cells: 400,
            rtol: 1e-7,
            atol: 1e-8,
            start: Start::SelfSimilar { front: None },
            max_steps: 500_000,
            stride: 1,
            retries: 2,
            front_level: 1e-2,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Solution {
    pub times: Vec<f64>,
    pub x: Vec<f64>,
    /// Row-major values, one row of `x.len()` nodes per time.
    pub u: Vec<f64>,
    pub fronts: Vec<f64>,
    /// Time from which CVODE integrates; earlier rows are the self-similar profile.
    pub t_start: f64,
    pub stats: Stats,
    pub attempts: usize,
}

impl Solution {
    pub fn row(&self, k: usize) -> &[f64] {
        let m = self.x.len();
        &self.u[k * m..(k + 1) * m]
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SolveError {
    pub failures: Vec<String>,
    pub attempts: usize,
    pub stats: Stats,
}

impl fmt::Display for SolveError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        if self.attempts == 0 {
            return f.write_str(&self.failures.join("; "));
        }
        write!(f, "all {} attempts failed: {}", self.attempts, self.failures.join("; "))
    }
}

impl std::error::Error for SolveError {}

/// Semi-discrete system on a uniform grid; the unknowns are the interior nodes.
pub struct Grid {
    h: f64,
    left: f64,
    inv_dx: f64,
    laws: Laws,
    terms: Terms,
    nodes: Vec<f64>,
    flux: Vec<f64>,
}

impl Grid {
    pub fn new(problem: &Problem, cells: usize) -> Self {
        Grid {
            h: problem.h,
            left: problem.h,
            inv_dx: cells as f64,
            laws: problem.exponent.laws(cells),
            terms: problem.terms,
            nodes: boundary(vec![0.0; cells + 1], problem.h),
            flux: vec![0.0; cells],
        }
    }

    fn slope(&self, y: &[f64], edge: usize) -> f64 {
        let left = if edge == 0 { self.left } else { y[edge - 1] };
        let right = if edge == y.len() { 0.0 } else { y[edge] };
        (right - left) * self.inv_dx
    }

    fn porous(&mut self, y: &[f64]) {
        let q = self.terms.power + 1.0;
        let scale = self.terms.diffusivity * self.h / q * self.inv_dx;
        let mut previous = (self.left / self.h).powf(q);
        for (flux, u) in self.flux.iter_mut().zip(y.iter().copied().chain([0.0])) {
            let next = (u.max(0.0) / self.h).powf(q);
            *flux = scale * (next - previous);
            previous = next;
        }
    }

    fn add_terms(&self, y: &[f64], ydot: &mut [f64]) {
        let Terms { absorption, growth, drift, .. } = self.terms;
        let n = y.len();
        for k in 0..n {
            let u = y[k];
            let mut value = growth * u * (1.0 - u / self.h) - absorption * u;
            if drift > 0.0 {
                value -= drift * (u - if k == 0 { self.left } else { y[k - 1] }) * self.inv_dx;
            } else if drift < 0.0 {
                value -= drift * ((if k + 1 == n { 0.0 } else { y[k + 1] }) - u) * self.inv_dx;
            }
            ydot[k] += value;
        }
    }
}

impl System for Grid {
    fn rhs(&mut self, t: f64, y: &[f64], ydot: &mut [f64]) -> bool {
        let n = y.len();
        let inv_dx = self.inv_dx;
        self.left = self.terms.boundary(self.h, t);
        if self.terms.diffusivity > 0.0 {
            self.porous(y);
        } else {
            self.nodes[0] = self.left;
            self.nodes[1..=n].copy_from_slice(y);
            fastpow::fluxes(&self.nodes, &self.laws.pm2, inv_dx, &mut self.flux);
            for k in 0..self.laws.series.len() {
                let edge = self.laws.series[k].0;
                let s = self.slope(y, edge);
                self.flux[edge] = self.laws.series[k].1.flux(s).0;
            }
        }
        for (value, pair) in ydot.iter_mut().zip(self.flux.windows(2)) {
            *value = (pair[1] - pair[0]) * inv_dx;
        }
        if !self.terms.is_plain() {
            self.add_terms(y, ydot);
        }
        ydot.iter().sum::<f64>().is_finite()
    }

    fn jacobian(&mut self, t: f64, y: &[f64], lower: &mut [f64], diag: &mut [f64], upper: &mut [f64]) {
        let n = y.len();
        self.left = self.terms.boundary(self.h, t);
        if self.terms.diffusivity > 0.0 {
            self.porous_jacobian(y, lower, diag, upper);
        } else {
            self.power_jacobian(y, lower, diag, upper);
        }
        if self.terms.is_plain() {
            return;
        }
        let Terms { absorption, growth, drift, .. } = self.terms;
        let upwind = drift.abs() * self.inv_dx;
        for k in 0..n {
            diag[k] += growth * (1.0 - 2.0 * y[k] / self.h) - absorption - upwind;
            if drift > 0.0 {
                lower[k] += upwind;
            } else if drift < 0.0 {
                upper[k] += upwind;
            }
        }
    }
}

impl Grid {
    fn porous_jacobian(&mut self, y: &[f64], lower: &mut [f64], diag: &mut [f64], upper: &mut [f64]) {
        let scale = self.terms.diffusivity * self.inv_dx * self.inv_dx;
        let m = self.terms.power;
        for (i, &u) in y.iter().enumerate() {
            let mobility = scale * (u.max(0.0) / self.h).powf(m);
            diag[i] = -2.0 * mobility;
            if i > 0 {
                upper[i - 1] = mobility;
            }
            if i + 1 < y.len() {
                lower[i + 1] = mobility;
            }
        }
        lower[0] = 0.0;
        upper[y.len() - 1] = 0.0;
    }

    fn power_jacobian(&mut self, y: &[f64], lower: &mut [f64], diag: &mut [f64], upper: &mut [f64]) {
        let n = y.len();
        let (inv_dx, pm2) = (self.inv_dx, &self.laws.pm2);
        let slope = &mut self.flux;
        slope[0] = power_slope((y[0] - self.left) * inv_dx, pm2[0]);
        for j in 1..n {
            slope[j] = power_slope((y[j] - y[j - 1]) * inv_dx, pm2[j]);
        }
        slope[n] = power_slope(-y[n - 1] * inv_dx, pm2[n]);
        for k in 0..self.laws.series.len() {
            let edge = self.laws.series[k].0;
            let s = self.slope(y, edge);
            self.flux[edge] = self.laws.series[k].1.flux(s).1;
        }
        let scale = inv_dx * inv_dx;
        for k in 0..n {
            lower[k] = self.flux[k] * scale;
            upper[k] = self.flux[k + 1] * scale;
            diag[k] = -(lower[k] + upper[k]);
        }
    }
}

/// Solves the problem and records the full-grid state at each of the ascending `times`.
pub fn solve(problem: &Problem, times: &[f64], options: &Options) -> Result<Solution, SolveError> {
    let fail = |message: String| SolveError { failures: vec![message], attempts: 0, stats: Stats::default() };
    validate(problem, times, options).map_err(fail)?;
    let n = options.cells;
    let h = problem.h;
    let nodes: Vec<f64> = (0..=n).map(|i| i as f64 / n as f64).collect();
    let (t_start, initial, similar) = start(problem, options, &nodes).map_err(fail)?;

    let mut rows: Vec<Vec<f64>> = Vec::with_capacity(times.len());
    for &t in times.iter().take_while(|&&t| t <= t_start) {
        rows.push(match &similar {
            Some(similar) => boundary(similar.profile(t, &nodes), h),
            None => initial.clone(),
        });
    }
    let later = &times[rows.len()..];
    let (stats, attempts) = attempts(problem, options, &initial, t_start, later, &mut rows)?;
    let mut solution = finish(problem, options, &nodes, times, rows, t_start, stats, attempts);
    if let Some(exact) = similar {
        let limit = problem.exponent.uniform_until();
        let attained = exact.front(t_start).min(limit);
        let arrival = exact.time_of_front(1.0);
        for (&time, position) in times.iter().zip(&mut solution.fronts) {
            if limit == 1.0 && time >= arrival {
                *position = 1.0;
            } else if time <= t_start {
                *position = exact.front(time).min(limit);
            } else {
                *position = position.max(attained);
            }
        }
    }
    Ok(solution)
}

/// Continues the problem from the full-grid state `initial` at time `t0` to each of the ascending `times` >= t0.
pub fn solve_from(problem: &Problem, t0: f64, initial: &[f64], times: &[f64], options: &Options) -> Result<Solution, SolveError> {
    let fail = |message: String| SolveError { failures: vec![message], attempts: 0, stats: Stats::default() };
    validate(problem, times, options).map_err(fail)?;
    let n = options.cells;
    if initial.len() != n + 1 || initial.iter().any(|v| !v.is_finite()) {
        return Err(fail(format!("the initial state needs {} finite values", n + 1)));
    }
    if !(t0.is_finite() && t0 >= 0.0) || times.first().is_some_and(|&t| t < t0) {
        return Err(fail(format!("times must not precede the initial time {t0}")));
    }
    let nodes: Vec<f64> = (0..=n).map(|i| i as f64 / n as f64).collect();
    let mut rows: Vec<Vec<f64>> = times.iter().take_while(|&&t| t <= t0)
        .map(|_| boundary(initial.to_vec(), problem.terms.boundary(problem.h, t0)))
        .collect();
    let later = &times[rows.len()..];
    let (stats, attempts) = attempts(problem, options, initial, t0, later, &mut rows)?;
    Ok(finish(problem, options, &nodes, times, rows, t0, stats, attempts))
}

#[allow(clippy::too_many_arguments)]
fn finish(problem: &Problem, options: &Options, nodes: &[f64], times: &[f64], rows: Rows, t_start: f64, stats: Stats, attempts: usize) -> Solution {
    let h = problem.h;
    let porous = (problem.terms.diffusivity > 0.0).then_some(problem.terms.power);
    let fronts = rows.iter()
        .map(|row| resolved_front(nodes, row, h, &problem.exponent, options.front_level, options.atol, porous))
        .collect();
    let stride = options.stride;
    let x: Vec<f64> = nodes.iter().step_by(stride).copied().collect();
    let u = rows.iter().flat_map(|row| row.iter().step_by(stride).copied()).collect();
    Solution { times: times.to_vec(), x, u, fronts, t_start, stats, attempts }
}

/// Integrates from `initial` at `t_start` through `later` with the retry schedule, appending one row per time.
fn attempts(problem: &Problem, options: &Options, initial: &[f64], t_start: f64, later: &[f64], rows: &mut Rows) -> Result<(Stats, usize), SolveError> {
    let h = problem.h;
    let mut stats = Stats::default();
    let mut failures = Vec::new();
    let mut attempts = 0;
    if let Some(&stop_time) = later.last() {
        let initial_step = if t_start > 0.0 { 1e-4 * t_start } else { 0.0 };
        let base = Settings {
            rtol: options.rtol,
            atol: options.atol * h,
            max_steps: options.max_steps,
            max_order: 5,
            initial_step,
            stop_time,
            fresh_jacobian: false,
            max_newton_iters: 3,
            max_convergence_fails: 10,
        };
        let careful = Settings {
            rtol: options.rtol / 10.0,
            atol: options.atol * h / 10.0,
            initial_step: if t_start > 0.0 { 1e-8 * t_start } else { 1e-12 * (stop_time - t_start) },
            fresh_jacobian: true,
            max_newton_iters: 6,
            max_convergence_fails: 100,
            ..base
        };
        let schedule = [base, careful, Settings { max_order: 2, max_steps: options.max_steps.saturating_mul(2), max_newton_iters: 10, ..careful }];
        let mut done = false;
        for settings in schedule.iter().take(options.retries.saturating_add(1)) {
            attempts += 1;
            match integrate(problem, options, initial, t_start, later, settings) {
                Ok((states, used)) => {
                    stats += used;
                    rows.extend(states);
                    done = true;
                    break;
                }
                Err((message, used)) => {
                    stats += used;
                    failures.push(format!("attempt {attempts}: {message}"));
                }
            }
        }
        if !done {
            return Err(SolveError { failures, attempts, stats });
        }
    }
    Ok((stats, attempts))
}

fn validate(problem: &Problem, times: &[f64], options: &Options) -> Result<(), String> {
    problem.exponent.validate(options.cells)?;
    problem.terms.validate()?;
    if !(problem.h.is_finite() && problem.h > 0.0) {
        return Err(format!("h = {} must be positive", problem.h));
    }
    if options.cells < 2 {
        return Err("at least two cells are needed".into());
    }
    if options.stride == 0 || !options.cells.is_multiple_of(options.stride) {
        return Err(format!("stride {} must divide {} cells", options.stride, options.cells));
    }
    let atol = options.atol * problem.h;
    if !(options.rtol.is_finite() && options.rtol > 0.0 && atol.is_finite() && atol > 0.0) {
        return Err("tolerances must be finite and positive".into());
    }
    if !(0.0..1.0).contains(&options.front_level) {
        return Err("front level must lie in [0, 1)".into());
    }
    if options.max_steps <= 0 {
        return Err("step budget must be positive".into());
    }
    if times.iter().any(|t| !(t.is_finite() && *t >= 0.0)) || times.windows(2).any(|w| w[1] < w[0]) {
        return Err("times must be finite, non-negative and ascending".into());
    }
    Ok(())
}

fn start(problem: &Problem, options: &Options, nodes: &[f64]) -> Result<(f64, Vec<f64>, Option<SelfSimilar>), String> {
    let h = problem.h;
    match options.start {
        Start::Zero => Ok((0.0, boundary(vec![0.0; nodes.len()], h), None)),
        Start::SelfSimilar { .. } if !problem.terms.is_plain() => Ok((0.0, boundary(vec![0.0; nodes.len()], h), None)),
        Start::SelfSimilar { front } => {
            let p = problem.exponent.at_origin();
            if p <= 2.0 {
                return Err("the self-similar start needs p(0) > 2".into());
            }
            let limit = problem.exponent.uniform_until();
            let front = front.unwrap_or(limit);
            if !(front > 0.0 && front <= limit) {
                return Err(format!("start front {front} must lie in (0, {limit}]"));
            }
            let similar = SelfSimilar::new(p, h);
            let t = similar.time_of_front(front);
            if !(t.is_finite() && t > 0.0) {
                return Err("self-similar start time is outside the representable range".into());
            }
            Ok((t, boundary(similar.profile(t, nodes), h), Some(similar)))
        }
    }
}

fn boundary(mut row: Vec<f64>, h: f64) -> Vec<f64> {
    row[0] = h;
    *row.last_mut().unwrap() = 0.0;
    row
}

type Rows = Vec<Vec<f64>>;

fn integrate(
    problem: &Problem,
    options: &Options,
    initial: &[f64],
    t_start: f64,
    times: &[f64],
    settings: &Settings,
) -> Result<(Rows, Stats), (String, Stats)> {
    let n = options.cells;
    let mut cvode = Cvode::new(Grid::new(problem, n), t_start, &initial[1..n], settings).map_err(|e| (e, Stats::default()))?;
    let mut rows = Vec::with_capacity(times.len());
    for &t in times {
        match cvode.advance(t) {
            Ok(y) => {
                let mut row = Vec::with_capacity(n + 1);
                row.push(problem.terms.boundary(problem.h, t));
                row.extend_from_slice(y);
                row.push(0.0);
                rows.push(row);
            }
            Err(message) => return Err((format!("t = {t:e}: {message}"), cvode.stats())),
        }
    }
    Ok((rows, cvode.stats()))
}

pub fn front(x: &[f64], u: &[f64], h: f64, exponent: &Exponent, level: f64) -> f64 {
    resolved_front(x, u, h, exponent, level, Options::default().atol, None)
}

fn resolved_front(x: &[f64], u: &[f64], h: f64, exponent: &Exponent, level: f64, atol: f64, porous: Option<f64>) -> f64 {
    let Some(tip) = (1..x.len() - 1).rev().find(|&i| u[i] > atol * h) else {
        return 0.0;
    };
    let mut local = x[tip];
    for i in (1..=tip).rev() {
        let dx = x[i] - x[i - 1];
        let mut previous = u[i - 1];
        let power = porous.unwrap_or_else(|| {
            let mut p = exponent.at(x[i] - 0.5 * dx);
            if i + 2 == x.len() && previous > u[i] {
                let last = exponent.at(0.5 * (x[i] + x[i + 1]));
                if last != p {
                    let slope = (previous - u[i]) / dx;
                    previous = u[i] + dx * slope.powf((p - 1.0) / (last - 1.0));
                    p = last;
                }
            }
            if p > 2.0 { (p - 2.0) / (p - 1.0) } else { 1.0 }
        });
        let outer = (u[i] / h).max(0.0).powf(power);
        if outer > level || i == tip {
            let inner = (previous / h).max(0.0).powf(power);
            let estimate = if inner > outer {
                x[i] + outer * dx / (inner - outer)
            } else {
                x[i]
            };
            if i == tip {
                local = estimate.min(x[tip + 1]);
                if local == x[x.len() - 1] {
                    return local;
                }
            }
            if outer > level {
                let resolved = x[tip.saturating_sub(2)]..=x[tip + 1];
                return if resolved.contains(&estimate) { estimate } else { local };
            }
        }
    }
    local
}
