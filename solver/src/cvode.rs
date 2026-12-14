use std::ffi::{c_char, c_int, c_long, c_void, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};

use sundials_sys as sys;

/// Tridiagonal ODE system y' = f(t, y) for the CVODE BDF method.
pub trait System {
    /// Evaluates f; returns false to request a smaller step.
    fn rhs(&mut self, t: f64, y: &[f64], ydot: &mut [f64]) -> bool;
    /// Writes the three Jacobian diagonals; `lower[0]` and `upper[n-1]` are unused.
    fn jacobian(&mut self, t: f64, y: &[f64], lower: &mut [f64], diag: &mut [f64], upper: &mut [f64]);
}

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub rtol: f64,
    pub atol: f64,
    /// Step budget of the whole integration.
    pub max_steps: i64,
    pub max_order: i32,
    pub initial_step: f64,
    pub stop_time: f64,
    /// Rebuild the Jacobian at every linear solver setup and set up at every step.
    pub fresh_jacobian: bool,
    pub max_newton_iters: i32,
    pub max_convergence_fails: i32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub steps: i64,
    pub rhs_evals: i64,
    pub jac_evals: i64,
    pub lin_setups: i64,
    pub newton_iters: i64,
    pub newton_fails: i64,
    pub error_test_fails: i64,
}

impl std::ops::AddAssign for Stats {
    fn add_assign(&mut self, other: Self) {
        self.steps += other.steps;
        self.rhs_evals += other.rhs_evals;
        self.jac_evals += other.jac_evals;
        self.lin_setups += other.lin_setups;
        self.newton_iters += other.newton_iters;
        self.newton_fails += other.newton_fails;
        self.error_test_fails += other.error_test_fails;
    }
}

struct Callback<S> {
    system: S,
    n: usize,
    message: String,
    lower: Vec<f64>,
    diag: Vec<f64>,
    upper: Vec<f64>,
}

/// CVODE instance with a band matrix of bandwidth one, factored without pivoting by the Thomas algorithm.
pub struct Cvode<S: System> {
    ctx: sys::SUNContext,
    mem: *mut c_void,
    y: sys::N_Vector,
    matrix: sys::SUNMatrix,
    solver: sys::SUNLinearSolver,
    callback: Box<Callback<S>>,
    interval: std::ops::RangeInclusive<f64>,
    max_steps: i64,
}

impl<S: System> Cvode<S> {
    pub fn new(system: S, t0: f64, y0: &[f64], settings: &Settings) -> Result<Self, String> {
        let n = y0.len();
        if n == 0 || !t0.is_finite() || !settings.stop_time.is_finite() || y0.iter().any(|v| !v.is_finite()) {
            return Err("integration needs finite times and a nonempty finite state".into());
        }
        let callback = Box::new(Callback {
            system,
            n,
            message: String::new(),
            lower: vec![0.0; n],
            diag: vec![0.0; n],
            upper: vec![0.0; n],
        });
        let mut cvode = Cvode {
            ctx: std::ptr::null_mut(),
            mem: std::ptr::null_mut(),
            y: std::ptr::null_mut(),
            matrix: std::ptr::null_mut(),
            solver: std::ptr::null_mut(),
            callback,
            interval: t0.min(settings.stop_time)..=t0.max(settings.stop_time),
            max_steps: settings.max_steps,
        };
        unsafe {
            if sys::SUNContext_Create(sys::SUN_COMM_NULL, &mut cvode.ctx) != 0 {
                return Err("SUNContext_Create failed".into());
            }
            sys::SUNContext_ClearErrHandlers(cvode.ctx);
            let message = &mut cvode.callback.message as *mut String as *mut c_void;
            sys::SUNContext_PushErrHandler(cvode.ctx, Some(record_error), message);
            cvode.y = sys::N_VNew_Serial(n as sys::sunindextype, cvode.ctx);
            cvode.matrix = sys::SUNBandMatrix(n as sys::sunindextype, 1, 1, cvode.ctx);
            if cvode.y.is_null() || cvode.matrix.is_null() {
                return Err("vector or matrix allocation failed".into());
            }
            cvode.check(sys::N_VEnableFusedOps_Serial(cvode.y, 1))?;
            cvode.y_mut().copy_from_slice(y0);
            cvode.solver = thomas(n, cvode.ctx);
            cvode.mem = sys::CVodeCreate(sys::CV_BDF, cvode.ctx);
            if cvode.solver.is_null() || cvode.mem.is_null() {
                return Err("CVODE allocation failed".into());
            }
            let user_data = &mut *cvode.callback as *mut Callback<S> as *mut c_void;
            let mem = cvode.mem;
            cvode.check(sys::CVodeInit(mem, Some(rhs::<S>), t0, cvode.y))?;
            cvode.check(sys::CVodeSetUserData(mem, user_data))?;
            cvode.check(sys::CVodeSStolerances(mem, settings.rtol, settings.atol))?;
            cvode.check(sys::CVodeSetLinearSolver(mem, cvode.solver, cvode.matrix))?;
            cvode.check(sys::CVodeSetJacFn(mem, Some(jacobian::<S>)))?;
            cvode.check(sys::CVodeSetMaxOrd(mem, settings.max_order))?;
            cvode.check(sys::CVodeSetMaxHnilWarns(mem, -1))?;
            cvode.check(sys::CVodeSetStopTime(mem, settings.stop_time))?;
            cvode.check(sys::CVodeSetMaxNonlinIters(mem, settings.max_newton_iters))?;
            cvode.check(sys::CVodeSetMaxConvFails(mem, settings.max_convergence_fails))?;
            if settings.fresh_jacobian {
                cvode.check(sys::CVodeSetJacEvalFrequency(mem, 1))?;
                cvode.check(sys::CVodeSetLSetupFrequency(mem, 1))?;
            }
            if settings.initial_step > 0.0 {
                cvode.check(sys::CVodeSetInitStep(mem, settings.initial_step))?;
            }
        }
        Ok(cvode)
    }

    /// Integrates to `t` within the remaining step budget and returns the state there.
    pub fn advance(&mut self, t: f64) -> Result<&[f64], String> {
        if !self.interval.contains(&t) {
            return Err(format!("requested time {t:e} is outside {:?}", self.interval));
        }
        let mut steps = 0;
        self.check(unsafe { sys::CVodeGetNumSteps(self.mem, &mut steps) })?;
        let remaining = self.max_steps.saturating_sub(steps);
        if remaining <= 0 {
            if steps > 0 && unsafe { sys::CVodeGetDky(self.mem, t, 0, self.y) } == 0 {
                return Ok(self.y_mut());
            }
            return Err(format!("step budget of {} exhausted", self.max_steps));
        }
        self.check(unsafe { sys::CVodeSetMaxNumSteps(self.mem, remaining as c_long) })?;
        let mut reached = 0.0;
        let flag = unsafe { sys::CVode(self.mem, t, self.y, &mut reached, sys::CV_NORMAL) };
        if flag < 0 {
            return Err(self.describe(flag));
        }
        if reached != t {
            self.check(unsafe { sys::CVodeGetDky(self.mem, t, 0, self.y) })?;
        }
        Ok(self.y_mut())
    }

    pub fn stats(&self) -> Stats {
        let mut stats = Stats::default();
        unsafe {
            let mut value: c_long = 0;
            sys::CVodeGetNumSteps(self.mem, &mut value);
            stats.steps = value as i64;
            sys::CVodeGetNumRhsEvals(self.mem, &mut value);
            stats.rhs_evals = value as i64;
            sys::CVodeGetNumJacEvals(self.mem, &mut value);
            stats.jac_evals = value as i64;
            sys::CVodeGetNumLinSolvSetups(self.mem, &mut value);
            stats.lin_setups = value as i64;
            sys::CVodeGetNumNonlinSolvIters(self.mem, &mut value);
            stats.newton_iters = value as i64;
            sys::CVodeGetNumNonlinSolvConvFails(self.mem, &mut value);
            stats.newton_fails = value as i64;
            sys::CVodeGetNumErrTestFails(self.mem, &mut value);
            stats.error_test_fails = value as i64;
        }
        stats
    }

    fn y_mut(&mut self) -> &mut [f64] {
        unsafe { std::slice::from_raw_parts_mut(sys::N_VGetArrayPointer(self.y), self.callback.n) }
    }

    fn check(&self, flag: c_int) -> Result<(), String> {
        if flag < 0 {
            Err(self.describe(flag))
        } else {
            Ok(())
        }
    }

    fn describe(&self, flag: c_int) -> String {
        let ptr = unsafe { sys::CVodeGetReturnFlagName(flag as c_long) };
        if ptr.is_null() {
            return format!("CVODE error {flag}");
        }
        let name = unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned();
        unsafe { sys::free(ptr.cast()) };
        if self.callback.message.is_empty() {
            name
        } else {
            format!("{name}: {}", self.callback.message)
        }
    }
}

impl<S: System> Drop for Cvode<S> {
    fn drop(&mut self) {
        unsafe {
            if !self.mem.is_null() {
                sys::CVodeFree(&mut self.mem);
            }
            if !self.solver.is_null() {
                sys::SUNLinSolFree(self.solver);
            }
            if !self.matrix.is_null() {
                sys::SUNMatDestroy(self.matrix);
            }
            if !self.y.is_null() {
                sys::N_VDestroy(self.y);
            }
            if !self.ctx.is_null() {
                sys::SUNContext_Free(&mut self.ctx);
            }
        }
    }
}

unsafe extern "C" fn record_error(
    _line: c_int,
    function: *const c_char,
    _file: *const c_char,
    message: *const c_char,
    _code: sys::SUNErrCode,
    data: *mut c_void,
    _ctx: sys::SUNContext,
) {
    let text = |p: *const c_char| if p.is_null() { String::new() } else { CStr::from_ptr(p).to_string_lossy().into_owned() };
    *(data as *mut String) = format!("{} in {}", text(message), text(function));
}

unsafe extern "C" fn rhs<S: System>(t: f64, y: sys::N_Vector, ydot: sys::N_Vector, data: *mut c_void) -> c_int {
    let callback = &mut *(data as *mut Callback<S>);
    let n = callback.n;
    let y = std::slice::from_raw_parts(sys::N_VGetArrayPointer(y), n);
    let ydot = std::slice::from_raw_parts_mut(sys::N_VGetArrayPointer(ydot), n);
    match catch_unwind(AssertUnwindSafe(|| callback.system.rhs(t, y, ydot))) {
        Ok(true) => 0,
        Ok(false) => 1,
        Err(_) => -1,
    }
}

unsafe extern "C" fn jacobian<S: System>(
    t: f64,
    y: sys::N_Vector,
    _fy: sys::N_Vector,
    matrix: sys::SUNMatrix,
    data: *mut c_void,
    _tmp1: sys::N_Vector,
    _tmp2: sys::N_Vector,
    _tmp3: sys::N_Vector,
) -> c_int {
    let callback = &mut *(data as *mut Callback<S>);
    let n = callback.n;
    let y = std::slice::from_raw_parts(sys::N_VGetArrayPointer(y), n);
    let Callback { system, lower, diag, upper, .. } = callback;
    if catch_unwind(AssertUnwindSafe(|| system.jacobian(t, y, lower, diag, upper))).is_err() {
        return -1;
    }
    for j in 0..n {
        let column = sys::SUNBandMatrix_Column(matrix, j as sys::sunindextype);
        *column = diag[j];
        if j > 0 {
            *column.offset(-1) = upper[j - 1];
        }
        if j + 1 < n {
            *column.offset(1) = lower[j + 1];
        }
    }
    0
}

/// Factors of a tridiagonal matrix: sub-diagonal multipliers, inverse pivots and the super-diagonal.
struct Thomas {
    lower: Vec<f64>,
    inverse: Vec<f64>,
    upper: Vec<f64>,
}

// Only the C adapter needs the layout of SUNLinearSolver and its operation table.
unsafe extern "C" {
    fn plap_thomas_init(
        solver: sys::SUNLinearSolver,
        content: *mut c_void,
        setup: unsafe extern "C" fn(sys::SUNLinearSolver, sys::SUNMatrix) -> c_int,
        solve: unsafe extern "C" fn(sys::SUNLinearSolver, sys::SUNMatrix, sys::N_Vector, sys::N_Vector, sys::sunrealtype) -> c_int,
        destroy: unsafe extern "C" fn(sys::SUNLinearSolver) -> sys::SUNErrCode,
    );
    fn plap_thomas_content(solver: sys::SUNLinearSolver) -> *mut c_void;
}

fn thomas(n: usize, ctx: sys::SUNContext) -> sys::SUNLinearSolver {
    unsafe {
        let solver = sys::SUNLinSolNewEmpty(ctx);
        if solver.is_null() {
            return solver;
        }
        let content = Box::new(Thomas { lower: vec![0.0; n], inverse: vec![0.0; n], upper: vec![0.0; n] });
        plap_thomas_init(solver, Box::into_raw(content).cast(), thomas_setup, thomas_solve, thomas_free);
        solver
    }
}

unsafe extern "C" fn thomas_setup(solver: sys::SUNLinearSolver, matrix: sys::SUNMatrix) -> c_int {
    let factors = &mut *plap_thomas_content(solver).cast::<Thomas>();
    let n = factors.lower.len();
    let cols = sys::SUNBandMatrix_Cols(matrix);
    let mu = sys::SUNBandMatrix_StoredUpperBandwidth(matrix) as isize;
    let at = |i: usize, j: usize| *(*cols.add(j)).offset(i as isize - j as isize + mu);
    let mut pivot = at(0, 0);
    for i in 0..n {
        if i > 0 {
            let factor = at(i, i - 1) * factors.inverse[i - 1];
            factors.lower[i] = factor;
            pivot = at(i, i) - factor * factors.upper[i - 1];
        }
        if pivot == 0.0 || !pivot.is_finite() {
            return sys::SUNLS_LUFACT_FAIL as c_int;
        }
        factors.inverse[i] = 1.0 / pivot;
        factors.upper[i] = if i + 1 < n { at(i, i + 1) } else { 0.0 };
    }
    0
}

unsafe extern "C" fn thomas_solve(solver: sys::SUNLinearSolver, _: sys::SUNMatrix, x: sys::N_Vector, b: sys::N_Vector, _: f64) -> c_int {
    let factors = &*plap_thomas_content(solver).cast::<Thomas>();
    let n = factors.lower.len();
    let b = std::slice::from_raw_parts(sys::N_VGetArrayPointer(b), n);
    let x = std::slice::from_raw_parts_mut(sys::N_VGetArrayPointer(x), n);
    let mut carry = 0.0;
    for ((x, &b), &lower) in x.iter_mut().zip(b).zip(&factors.lower) {
        carry = b - lower * carry;
        *x = carry;
    }
    carry = 0.0;
    for ((x, &upper), &inverse) in x.iter_mut().zip(&factors.upper).zip(&factors.inverse).rev() {
        carry = (*x - upper * carry) * inverse;
        *x = carry;
    }
    0
}

unsafe extern "C" fn thomas_free(solver: sys::SUNLinearSolver) -> sys::SUNErrCode {
    if solver.is_null() {
        return 0;
    }
    let content = plap_thomas_content(solver).cast::<Thomas>();
    if !content.is_null() {
        drop(Box::from_raw(content));
    }
    sys::SUNLinSolFreeEmpty(solver);
    0
}
