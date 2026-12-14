use numpy::{PyArray1, PyArrayMethods};
use plap::similarity::SelfSimilar;
use plap::{Exponent, Options, Problem, Solution, SolveError, Start, Terms};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

fn exponent(value: &Bound<'_, PyAny>) -> PyResult<Exponent> {
    if let Ok(p) = value.extract::<f64>() {
        return Ok(Exponent::Constant(p));
    }
    if let Ok((breaks, values)) = value.extract::<(Vec<f64>, Vec<f64>)>() {
        return Ok(Exponent::Piecewise { breaks, values });
    }
    value
        .extract::<Vec<f64>>()
        .map(Exponent::Cells)
        .map_err(|_| PyValueError::new_err("p must be a float, a (breaks, values) pair or one value per cell"))
}

fn terms(value: Option<&Bound<'_, PyDict>>) -> PyResult<Terms> {
    let mut terms = Terms::default();
    for (key, item) in value.into_iter().flat_map(|d| d.iter()) {
        let v: f64 = item.extract()?;
        match key.extract::<String>()?.as_str() {
            "rise" => terms.rise = v,
            "delay" => terms.delay = v,
            "absorption" => terms.absorption = v,
            "growth" => terms.growth = v,
            "drift" => terms.drift = v,
            "diffusivity" => terms.diffusivity = v,
            "power" => terms.power = v,
            other => return Err(PyValueError::new_err(format!("unknown term {other}"))),
        }
    }
    Ok(terms)
}

fn problem(item: &Bound<'_, PyAny>) -> PyResult<Problem> {
    if let Ok((p, h)) = item.extract::<(Bound<PyAny>, f64)>() {
        return Ok(Problem::new(exponent(&p)?, h));
    }
    let (p, h, extra) = item
        .extract::<(Bound<PyAny>, f64, Bound<PyDict>)>()
        .map_err(|_| PyValueError::new_err("a problem is (p, h) or (p, h, terms)"))?;
    Ok(Problem { exponent: exponent(&p)?, h, terms: terms(Some(&extra))? })
}

#[allow(clippy::too_many_arguments)]
fn options(
    cells: usize,
    rtol: f64,
    atol: f64,
    stride: usize,
    start_front: Option<f64>,
    zero_start: bool,
    retries: usize,
    max_steps: i64,
    front_level: f64,
) -> Options {
    let start = if zero_start { Start::Zero } else { Start::SelfSimilar { front: start_front } };
    Options { cells, rtol, atol, start, max_steps, stride, retries, front_level }
}

fn grid(options: &Options) -> Vec<f64> {
    (0..=options.cells).step_by(options.stride).map(|i| i as f64 / options.cells as f64).collect()
}

/// Solves one problem with optional terms of other laws; returns x, u[time, node], fronts, t_start, attempts and steps.
#[pyfunction]
#[pyo3(signature = (p, h, times, *, cells=400, rtol=1e-7, atol=1e-8, stride=1, start_front=None, zero_start=false, retries=2, max_steps=500_000, front_level=1e-2, terms=None))]
#[allow(clippy::too_many_arguments)]
fn solve<'py>(
    py: Python<'py>,
    p: &Bound<'py, PyAny>,
    h: f64,
    times: Vec<f64>,
    cells: usize,
    rtol: f64,
    atol: f64,
    stride: usize,
    start_front: Option<f64>,
    zero_start: bool,
    retries: usize,
    max_steps: i64,
    front_level: f64,
    terms: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let problem = Problem { exponent: exponent(p)?, h, terms: self::terms(terms)? };
    let options = options(cells, rtol, atol, stride, start_front, zero_start, retries, max_steps, front_level);
    let solution = py
        .detach(|| plap::solve(&problem, &times, &options))
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let (rows, columns) = (solution.times.len(), solution.x.len());
    let result = PyDict::new(py);
    result.set_item("x", PyArray1::from_vec(py, solution.x))?;
    result.set_item("u", PyArray1::from_vec(py, solution.u).reshape([rows, columns])?)?;
    result.set_item("fronts", PyArray1::from_vec(py, solution.fronts))?;
    result.set_item("t_start", solution.t_start)?;
    result.set_item("attempts", solution.attempts)?;
    result.set_item("steps", solution.stats.steps)?;
    Ok(result)
}

/// Solves (p, h) or (p, h, terms) problems in parallel; failed rows are NaN with ok False and their error message.
/// `starts` continues each problem from a (t0, u0) state on all nodes instead of its start.
#[pyfunction]
#[pyo3(signature = (problems, times, *, cells=400, rtol=1e-7, atol=1e-8, stride=1, start_front=None, zero_start=false, retries=2, max_steps=500_000, front_level=1e-2, threads=None, starts=None))]
#[allow(clippy::too_many_arguments)]
fn solve_batch<'py>(
    py: Python<'py>,
    problems: Vec<Bound<'py, PyAny>>,
    times: &Bound<'py, PyAny>,
    cells: usize,
    rtol: f64,
    atol: f64,
    stride: usize,
    start_front: Option<f64>,
    zero_start: bool,
    retries: usize,
    max_steps: i64,
    front_level: f64,
    threads: Option<usize>,
    starts: Option<Vec<(f64, Vec<f64>)>>,
) -> PyResult<Bound<'py, PyDict>> {
    if cells < 2 || stride == 0 || !cells.is_multiple_of(stride) {
        return Err(PyValueError::new_err("use at least two cells and a positive stride dividing the cell count"));
    }
    let problems: Vec<Problem> = problems.iter().map(problem).collect::<PyResult<_>>()?;
    if starts.as_ref().is_some_and(|s| s.len() != problems.len()) {
        return Err(PyValueError::new_err("starts must have one (t0, u0) per problem"));
    }
    let times: Vec<Vec<f64>> = match times.extract::<Vec<f64>>() {
        Ok(shared) => vec![shared],
        Err(_) => times.extract::<Vec<Vec<f64>>>()?,
    };
    let count = problems.len();
    if times.len() != 1 && times.len() != count {
        return Err(PyValueError::new_err("times must be one row or one row per problem"));
    }
    let steps = times[0].len();
    if times.iter().any(|row| row.len() != steps) {
        return Err(PyValueError::new_err("every row of times must have the same length"));
    }
    let options = options(cells, rtol, atol, stride, start_front, zero_start, retries, max_steps, front_level);
    let results: Vec<Result<Solution, SolveError>> = py.detach(|| {
        let run = || {
            problems
                .par_iter()
                .enumerate()
                .map(|(i, problem)| {
                    let times = &times[i.min(times.len() - 1)];
                    match &starts {
                        Some(starts) => plap::solve_from(problem, starts[i].0, &starts[i].1, times, &options),
                        None => plap::solve(problem, times, &options),
                    }
                })
                .collect()
        };
        match threads {
            Some(threads) => rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .map(|pool| pool.install(run))
                .map_err(|e| e.to_string()),
            None => Ok(run()),
        }
    })
    .map_err(PyRuntimeError::new_err)?;

    let x = grid(&options);
    let columns = x.len();
    let mut u = Vec::with_capacity(count * steps * columns);
    let mut fronts = Vec::with_capacity(count * steps);
    let (mut t_start, mut attempts, mut used, mut ok, mut errors) = (vec![], vec![], vec![], vec![], vec![]);
    for result in results {
        match result {
            Ok(solution) => {
                u.extend_from_slice(&solution.u);
                fronts.extend_from_slice(&solution.fronts);
                t_start.push(solution.t_start);
                attempts.push(solution.attempts as i64);
                used.push(solution.stats.steps);
                ok.push(true);
                errors.push(None);
            }
            Err(error) => {
                u.resize(u.len() + steps * columns, f64::NAN);
                fronts.resize(fronts.len() + steps, f64::NAN);
                t_start.push(f64::NAN);
                attempts.push(error.attempts as i64);
                used.push(error.stats.steps);
                ok.push(false);
                errors.push(Some(error.to_string()));
            }
        }
    }
    let result = PyDict::new(py);
    result.set_item("x", PyArray1::from_vec(py, x))?;
    result.set_item("u", PyArray1::from_vec(py, u).reshape([count, steps, columns])?)?;
    result.set_item("fronts", PyArray1::from_vec(py, fronts).reshape([count, steps])?)?;
    result.set_item("t_start", PyArray1::from_vec(py, t_start))?;
    result.set_item("attempts", PyArray1::from_vec(py, attempts))?;
    result.set_item("steps", PyArray1::from_vec(py, used))?;
    result.set_item("ok", PyArray1::from_vec(py, ok))?;
    result.set_item("errors", errors)?;
    Ok(result)
}

/// Returns the front constant c_p of the self-similar solution.
#[pyfunction]
fn front_constant(p: f64) -> PyResult<f64> {
    if !p.is_finite() || p <= 2.0 {
        return Err(PyValueError::new_err("p must be finite and exceed 2"));
    }
    Ok(plap::similarity::front_constant(p))
}

/// Returns the self-similar solution u(t, x) for constant p > 2.
#[pyfunction]
fn self_similar<'py>(py: Python<'py>, p: f64, h: f64, t: f64, x: Vec<f64>) -> PyResult<Bound<'py, PyArray1<f64>>> {
    if !p.is_finite() || p <= 2.0 {
        return Err(PyValueError::new_err("p must be finite and exceed 2"));
    }
    if !h.is_finite() || h <= 0.0 || !t.is_finite() || t < 0.0 || x.iter().any(|&v| !v.is_finite() || v < 0.0) {
        return Err(PyValueError::new_err("h must be finite and positive, t and x finite and nonnegative"));
    }
    Ok(PyArray1::from_vec(py, SelfSimilar::new(p, h).profile(t, &x)))
}

/// Returns the flux magnitude C and the exact steady state at x.
#[pyfunction]
fn steady_state<'py>(py: Python<'py>, p: &Bound<'py, PyAny>, h: f64, x: Vec<f64>) -> PyResult<(f64, Bound<'py, PyArray1<f64>>)> {
    let exponent = exponent(p)?;
    let cells = if let Exponent::Cells(values) = &exponent { values.len() } else { 1 };
    if cells == 0 || !h.is_finite() || h <= 0.0 || x.iter().any(|v| !(0.0..=1.0).contains(v)) {
        return Err(PyValueError::new_err("supply a nonempty exponent, finite positive h and x in [0, 1]"));
    }
    exponent.validate(cells).map_err(PyValueError::new_err)?;
    let (c, u) = plap::steady::steady_state(&exponent, h, &x);
    Ok((c, PyArray1::from_vec(py, u)))
}

#[pymodule]
#[pyo3(name = "plap")]
fn plap_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(solve, m)?)?;
    m.add_function(wrap_pyfunction!(solve_batch, m)?)?;
    m.add_function(wrap_pyfunction!(front_constant, m)?)?;
    m.add_function(wrap_pyfunction!(self_similar, m)?)?;
    m.add_function(wrap_pyfunction!(steady_state, m)?)?;
    Ok(())
}
