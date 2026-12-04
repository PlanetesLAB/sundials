use std::ffi::{CString, c_int, c_void};
use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::panic::resume_unwind;
use std::ptr::NonNull;

use sundials_sys::{
    CV_BDF, CV_NORMAL, CV_ONE_STEP, CVode, CVodeCreate, CVodeFree, CVodeGetCurrentStep,
    CVodeGetCurrentTime, CVodeGetLastStep, CVodeInit, CVodePrintAllStats, CVodeReInit,
    CVodeSVtolerances, CVodeSetConstraints, CVodeSetEpsLin, CVodeSetEtaConvFail, CVodeSetInitStep,
    CVodeSetJacEvalFrequency, CVodeSetLSetupFrequency, CVodeSetLinearSolver, CVodeSetMaxConvFails,
    CVodeSetMaxErrTestFails, CVodeSetMaxHnilWarns, CVodeSetMaxNonlinIters,
    CVodeSetMaxNumConstraintFails, CVodeSetMaxNumSteps, CVodeSetMaxOrd, CVodeSetMaxStep,
    CVodeSetMinStep, CVodeSetPreconditioner, CVodeSetStabLimDet, CVodeSetUserData,
    CVodeWFtolerances, FILE, N_Vector, SUNContext, SUNOutputFormat_SUN_OUTPUTFORMAT_TABLE, fclose,
    fopen,
};

use crate::callback::{UserData, serial, serial_mut};
use crate::{CallbackError, LinearSolver, NVector, PreconditionerType, SunContext};

/// An ODE system $\dot y = f(t, y)$ integrated by [`Cvode`].
pub trait Problem {
    /// Evaluate $f(t, y)$ into `ydot`.
    ///
    /// # Errors
    /// A recoverable error makes CVODE retry with a smaller step.
    fn rhs(&mut self, t: f64, y: &[f64], ydot: &mut [f64]) -> Result<(), CallbackError>;
}

/// Error weights computed by the problem, registered with
/// [`Cvode::set_wf_tolerances`].
pub trait ErrorWeights: Problem {
    /// Fill `ewt` with the error weights for the state `y`.
    ///
    /// # Errors
    /// Any error stops the integration.
    fn error_weights(&mut self, y: &[f64], ewt: &mut [f64]) -> Result<(), CallbackError>;
}

/// A preconditioner for an iterative linear solver, registered with
/// [`Cvode::set_preconditioner`]. Implemented by a type that is never
/// constructed, so that the choice is made once, at registration.
pub trait Preconditioner<P> {
    /// Prepare the preconditioner for $M = I - \gamma J$. `jok` is true when
    /// saved Jacobian data may be reused. Returns whether the Jacobian data
    /// were recomputed.
    ///
    /// # Errors
    /// A recoverable error makes CVODE retry with a smaller step. A failed
    /// setup counts as a recomputation of the Jacobian data.
    fn setup(
        problem: &mut P,
        t: f64,
        y: &[f64],
        fy: &[f64],
        jok: bool,
        gamma: f64,
    ) -> Result<bool, CallbackError>;

    /// Solve $P z = r$ to the tolerance `delta`.
    ///
    /// # Errors
    /// A recoverable error makes CVODE retry with a smaller step.
    #[allow(clippy::too_many_arguments)]
    fn solve(
        problem: &mut P,
        t: f64,
        y: &[f64],
        fy: &[f64],
        r: &[f64],
        z: &mut [f64],
        gamma: f64,
        delta: f64,
        side: PreconditionerType,
    ) -> Result<(), CallbackError>;
}

pub struct Cvode<'ctx, P> {
    ptr: *mut c_void,
    ctx: SUNContext,
    /// Registered as CVODE user data; owned, freed after CVODE.
    user_data: NonNull<UserData<P>>,
    linear_solver: Option<LinearSolver<'ctx>>,
    dimension: Option<usize>,
    context: PhantomData<&'ctx SunContext>,
    owns: PhantomData<UserData<P>>,
}

impl<'ctx, P: Problem> Cvode<'ctx, P> {
    /// Create a new CVODE solver in BDF mode that owns `problem`.
    ///
    /// # Panics
    /// Panics if the solver creation fails (i.e., if the returned pointer is null
    /// which can happen if there is an issue with the context).
    #[must_use]
    pub fn new_bdf(ctx: &'ctx SunContext, problem: P) -> Self {
        let p = unsafe { CVodeCreate(CV_BDF, ctx.as_raw()) };
        assert!(!p.is_null());
        let user_data = NonNull::from(Box::leak(Box::new(UserData::new(problem))));
        let status = unsafe { CVodeSetUserData(p, user_data.as_ptr().cast::<c_void>()) };
        assert_eq!(status, 0, "CVODE rejected the user data");
        Self {
            ptr: p,
            ctx: ctx.as_raw(),
            user_data,
            linear_solver: None,
            dimension: None,
            context: PhantomData,
            owns: PhantomData,
        }
    }

    #[must_use]
    #[inline]
    pub fn as_raw(&self) -> *mut c_void {
        self.ptr
    }

    #[must_use]
    #[inline]
    pub fn user_data(&self) -> &P {
        // CVODE uses the user data only during `integrate`, which borrows `self` mutably.
        unsafe { &self.user_data.as_ref().problem }
    }

    #[must_use]
    #[inline]
    pub fn user_data_mut(&mut self) -> &mut P {
        unsafe { &mut self.user_data.as_mut().problem }
    }

    /// Free the solver and return its user data.
    #[must_use]
    pub fn into_user_data(self) -> P {
        let mut solver = ManuallyDrop::new(self);
        unsafe { CVodeFree(&raw mut solver.ptr) };
        // The linear solver may be freed only after CVODE.
        drop(unsafe { std::ptr::read(&raw const solver.linear_solver) });
        unsafe { Box::from_raw(solver.user_data.as_ptr()) }.problem
    }

    /// Initialize CVODE with the initial time and the initial state, whose
    /// length sets the problem dimension.
    ///
    /// # Errors
    /// Returns an error if the solver is already initialized, `y` belongs to
    /// another context, or CVODE rejects the initialization.
    pub fn init(&mut self, t0: f64, y: &NVector<'ctx>) -> Result<(), CvodeError> {
        if self.dimension.is_some() {
            return Err(CvodeError::AlreadyInitialized);
        }
        self.check_context(y.context_raw())?;
        CvodeError::from_raw(unsafe { CVodeInit(self.ptr, Some(rhs::<P>), t0, y.as_raw()) })?;
        self.dimension = Some(y.len());
        unsafe { self.user_data.as_mut() }.dimension = y.len();
        Ok(())
    }

    /// Restart the integration from `t0` and `y`, keeping all settings.
    ///
    /// # Errors
    /// Returns an error if `y` belongs to another context or has the wrong
    /// length, or CVODE rejects the restart.
    pub fn reinit(&mut self, t0: f64, y: &NVector<'ctx>) -> Result<(), CvodeError> {
        self.check_vector("state", y)?;
        CvodeError::from_raw(unsafe { CVodeReInit(self.ptr, t0, y.as_raw()) })
    }

    /// Set a scalar relative and a vector absolute tolerance.
    ///
    /// # Errors
    /// Returns an error if `abstol` belongs to another context or has the
    /// wrong length, or CVODE rejects the tolerances.
    pub fn set_tolerances(
        &mut self,
        reltol: f64,
        abstol: &NVector<'ctx>,
    ) -> Result<(), CvodeError> {
        self.check_vector("absolute tolerance", abstol)?;
        CvodeError::from_raw(unsafe { CVodeSVtolerances(self.ptr, reltol, abstol.as_raw()) })
    }

    /// Attach a linear solver and take ownership of it and its optional matrix.
    ///
    /// # Errors
    /// Returns an error if a linear solver is already attached, the solver
    /// belongs to another context or has another dimension, or CVODE rejects it.
    pub fn set_linear_solver(&mut self, linsol: LinearSolver<'ctx>) -> Result<(), CvodeError> {
        if self.linear_solver.is_some() {
            return Err(CvodeError::LinearSolverAlreadyAttached);
        }
        self.check_context(linsol.context_raw())?;
        self.check_dimension("linear solver", linsol.dimension())?;
        let status =
            unsafe { CVodeSetLinearSolver(self.ptr, linsol.as_raw(), linsol.matrix_raw()) };
        if status != 0 {
            return Err(CvodeError::LinearInterface(status));
        }
        self.linear_solver = Some(linsol);
        Ok(())
    }

    /// Integrate the ODE system up to time `tout`, storing the solution in `y` and the actual time reached in `t`.
    ///
    /// # Errors
    /// Returns an error if the integration fails, which can happen for various reasons such as exceeding
    /// the maximum number of steps, convergence failures, or issues with the right-hand side function.
    ///
    /// # Panics
    /// Resumes a panic raised in a callback.
    pub fn integrate(
        &mut self,
        tout: f64,
        y: &mut NVector<'ctx>,
        t: &mut f64,
    ) -> Result<(), CvodeError> {
        self.check_vector("state", y)?;
        let retval = unsafe { CVode(self.ptr, tout, y.as_raw(), t, CV_NORMAL) };
        self.resume_panic();
        CvodeError::from_raw(retval)
    }

    /// Take one internal step towards `tout`, storing the solution in `y` and
    /// the time reached in `t`.
    ///
    /// # Errors
    /// As [`integrate`](Self::integrate).
    ///
    /// # Panics
    /// Resumes a panic raised in a callback.
    pub fn integrate_one_step(
        &mut self,
        tout: f64,
        y: &mut NVector<'ctx>,
        t: &mut f64,
    ) -> Result<(), CvodeError> {
        self.check_vector("state", y)?;
        let retval = unsafe { CVode(self.ptr, tout, y.as_raw(), t, CV_ONE_STEP) };
        self.resume_panic();
        CvodeError::from_raw(retval)
    }

    fn resume_panic(&mut self) {
        if let Some(payload) = unsafe { self.user_data.as_mut() }.panic.take() {
            resume_unwind(payload);
        }
    }

    #[must_use]
    #[inline]
    pub fn get_current_time(&self) -> f64 {
        let mut t = 0.0;
        unsafe { CVodeGetCurrentTime(self.ptr, &raw mut t) };
        t
    }

    #[must_use]
    #[inline]
    pub fn get_last_step(&self) -> f64 {
        let mut h = 0.0;
        unsafe { CVodeGetLastStep(self.ptr, &raw mut h) };
        h
    }

    #[must_use]
    #[inline]
    pub fn get_current_step(&self) -> f64 {
        let mut h = 0.0;
        unsafe { CVodeGetCurrentStep(self.ptr, &raw mut h) };
        h
    }

    /// Register the preconditioner `Q` for an iterative linear solver.
    ///
    /// # Errors
    /// Returns the linear-solver interface status if CVODE rejects the
    /// preconditioner, for example without an attached linear solver.
    pub fn set_preconditioner<Q: Preconditioner<P>>(&mut self) -> Result<(), CvodeError> {
        let status = unsafe {
            CVodeSetPreconditioner(
                self.ptr,
                Some(preconditioner_setup::<P, Q>),
                Some(preconditioner_solve::<P, Q>),
            )
        };
        if status == 0 {
            Ok(())
        } else {
            Err(CvodeError::LinearInterface(status))
        }
    }

    /// Use the problem's own error weights.
    pub fn set_wf_tolerances(&mut self)
    where
        P: ErrorWeights,
    {
        unsafe { CVodeWFtolerances(self.ptr, Some(error_weights::<P>)) };
    }

    /// Set inequality constraints on the solution components.
    ///
    /// # Errors
    /// Returns an error if `constraints` belongs to another context or has the
    /// wrong length, or CVODE rejects the constraints.
    pub fn set_constraints(&mut self, constraints: &NVector<'ctx>) -> Result<(), CvodeError> {
        self.check_vector("constraints", constraints)?;
        CvodeError::from_raw(unsafe { CVodeSetConstraints(self.ptr, constraints.as_raw()) })
    }

    fn check_context(&self, ctx: SUNContext) -> Result<(), CvodeError> {
        if self.ctx == ctx {
            Ok(())
        } else {
            Err(CvodeError::ContextMismatch)
        }
    }

    fn check_dimension(&self, vector: &'static str, actual: usize) -> Result<(), CvodeError> {
        let expected = self.dimension.ok_or(CvodeError::NotInitialized)?;
        if actual == expected {
            Ok(())
        } else {
            Err(CvodeError::InvalidVectorLength {
                vector,
                expected,
                actual,
            })
        }
    }

    fn check_vector(&self, vector: &'static str, value: &NVector<'ctx>) -> Result<(), CvodeError> {
        self.check_context(value.context_raw())?;
        self.check_dimension(vector, value.len())
    }

    pub fn set_max_nonlin_iters(&mut self, n: i32) {
        unsafe { CVodeSetMaxNonlinIters(self.ptr, n) };
    }

    pub fn set_max_conv_fails(&mut self, n: i32) {
        unsafe { CVodeSetMaxConvFails(self.ptr, n) };
    }

    pub fn set_eta_conv_fail(&mut self, eta: f64) {
        unsafe { CVodeSetEtaConvFail(self.ptr, eta) };
    }

    pub fn set_max_err_test_fails(&mut self, n: i32) {
        unsafe { CVodeSetMaxErrTestFails(self.ptr, n) };
    }

    pub fn set_max_constraints_fails(&mut self, n: i32) {
        unsafe { CVodeSetMaxNumConstraintFails(self.ptr, n) };
    }

    pub fn set_init_step(&mut self, h0: f64) {
        unsafe { CVodeSetInitStep(self.ptr, h0) };
    }

    pub fn set_min_step(&mut self, hmin: f64) {
        unsafe { CVodeSetMinStep(self.ptr, hmin) };
    }

    pub fn set_max_step(&mut self, hmax: f64) {
        unsafe { CVodeSetMaxStep(self.ptr, hmax) };
    }

    pub fn set_max_ord(&mut self, ord: i32) {
        unsafe { CVodeSetMaxOrd(self.ptr, ord) };
    }

    pub fn set_max_num_steps(&mut self, n: i64) {
        unsafe { CVodeSetMaxNumSteps(self.ptr, n) };
    }

    pub fn set_max_hnil_warns(&mut self, n: i32) {
        unsafe { CVodeSetMaxHnilWarns(self.ptr, n) };
    }

    pub fn set_stability_limit_detection(&mut self, enable: i32) {
        unsafe { CVodeSetStabLimDet(self.ptr, enable) };
    }

    pub fn set_jac_eval_frequency(&mut self, freq: i64) {
        unsafe { CVodeSetJacEvalFrequency(self.ptr, freq) };
    }

    pub fn set_linear_solver_setup_frequency(&mut self, freq: i64) {
        unsafe { CVodeSetLSetupFrequency(self.ptr, freq) };
    }

    pub fn set_epslin(&mut self, eps: f64) {
        unsafe { CVodeSetEpsLin(self.ptr, eps) };
    }

    /// Save CVODE statistics to a file named ``cvode_stats.txt`` in a human-readable table format.
    ///
    /// # Panics
    /// Panics if the file cannot be opened for writing, which can happen due to permission
    /// issues or if the filesystem is read-only.
    /// Panics if the CVODE statistics cannot be printed, which can happen if there is an internal error in the CVODE library.
    /// Note that this function will overwrite the file ``cvode_stats.txt`` if it already exists.
    pub fn save_statistics(&self, fname: &str) {
        unsafe {
            let filename = CString::new(fname).unwrap();
            let mode = CString::new("w").unwrap();

            let file: *mut FILE = fopen(filename.as_ptr(), mode.as_ptr());
            assert!(!file.is_null(), "Failed to open file");

            let retval = CVodePrintAllStats(self.ptr, file, SUNOutputFormat_SUN_OUTPUTFORMAT_TABLE);
            if retval != 0 {
                eprintln!("Failed to print CVode statistics");
            }
            fclose(file);
        };
    }
}

impl<P> Drop for Cvode<'_, P> {
    #[inline(always)]
    fn drop(&mut self) {
        unsafe { CVodeFree(&raw mut self.ptr) };
        // CVODE no longer holds the user data.
        drop(unsafe { Box::from_raw(self.user_data.as_ptr()) });
    }
}

// The callbacks below receive the `UserData<P>` registered by `Cvode<P>`.
// CVODE calls them only from within `CVode`, during which `Cvode` is borrowed
// mutably, and passes distinct serial vectors of the problem dimension, all
// clones of the state given to `init`.

unsafe extern "C" fn rhs<P: Problem>(
    t: f64,
    y: N_Vector,
    ydot: N_Vector,
    user_data: *mut c_void,
) -> c_int {
    let data = unsafe { &mut *user_data.cast::<UserData<P>>() };
    let n = data.dimension;
    let (y, ydot) = unsafe { (serial(y, n), serial_mut(ydot, n)) };
    match data.guard(|problem| problem.rhs(t, y, ydot)) {
        Ok(()) => 0,
        Err(code) => code,
    }
}

unsafe extern "C" fn error_weights<P: ErrorWeights>(
    y: N_Vector,
    ewt: N_Vector,
    user_data: *mut c_void,
) -> c_int {
    let data = unsafe { &mut *user_data.cast::<UserData<P>>() };
    let n = data.dimension;
    let (y, ewt) = unsafe { (serial(y, n), serial_mut(ewt, n)) };
    match data.guard(|problem| problem.error_weights(y, ewt)) {
        Ok(()) => 0,
        Err(code) => code,
    }
}

unsafe extern "C" fn preconditioner_setup<P, Q: Preconditioner<P>>(
    t: f64,
    y: N_Vector,
    fy: N_Vector,
    jok: c_int,
    jcur: *mut c_int,
    gamma: f64,
    user_data: *mut c_void,
) -> c_int {
    let data = unsafe { &mut *user_data.cast::<UserData<P>>() };
    let n = data.dimension;
    let (y, fy) = unsafe { (serial(y, n), serial(fy, n)) };
    let (recomputed, status) =
        match data.guard(|problem| Q::setup(problem, t, y, fy, jok != 0, gamma)) {
            Ok(recomputed) => (recomputed, 0),
            // CVODE reads `jcur` even after a failed setup.
            Err(code) => (true, code),
        };
    unsafe { *jcur = c_int::from(recomputed) };
    status
}

#[allow(clippy::too_many_arguments, clippy::many_single_char_names)]
unsafe extern "C" fn preconditioner_solve<P, Q: Preconditioner<P>>(
    t: f64,
    y: N_Vector,
    fy: N_Vector,
    r: N_Vector,
    z: N_Vector,
    gamma: f64,
    delta: f64,
    lr: c_int,
    user_data: *mut c_void,
) -> c_int {
    let data = unsafe { &mut *user_data.cast::<UserData<P>>() };
    let n = data.dimension;
    let (y, fy, r, z) = unsafe { (serial(y, n), serial(fy, n), serial(r, n), serial_mut(z, n)) };
    let side = if lr == 1 {
        PreconditionerType::Left
    } else {
        PreconditionerType::Right
    };
    match data.guard(|problem| Q::solve(problem, t, y, fy, r, z, gamma, delta, side)) {
        Ok(()) => 0,
        Err(code) => code,
    }
}

#[derive(Debug, PartialEq)]
pub enum CvodeError {
    ContextMismatch,
    NotInitialized,
    AlreadyInitialized,
    LinearSolverAlreadyAttached,
    InvalidVectorLength {
        vector: &'static str,
        expected: usize,
        actual: usize,
    },
    LinearInterface(i32),
    Unknown(i32),
    Warning,
    TStopReturn,
    RootReturn,
    MemNull,
    NoMalloc,
    IllInput,
    TooClose,
    TooMuchWork,
    TooMuchAccuracy,
    ErrFailure,
    ConvergenceFailure,
    LinearInitFailure,
    LinearSetupFailure,
    LinearSolveFailure,
    ConstraintsFailure,
    RHSFuncFailure,
    FirstRHSFuncFailure,
    RepeatedRHSFuncFailure,
    UnrecoverableRHSFuncFailure,
    RootFindingFuncFailure,
}

impl CvodeError {
    fn from_raw(code: i32) -> Result<(), Self> {
        match code {
            0 => Ok(()), // CV_SUCCESS
            1 => Err(CvodeError::TStopReturn),
            2 => Err(CvodeError::RootReturn),
            99 => Err(CvodeError::Warning),
            -1 => Err(CvodeError::TooMuchWork),
            -2 => Err(CvodeError::TooMuchAccuracy),
            -3 => Err(CvodeError::ErrFailure),
            -4 => Err(CvodeError::ConvergenceFailure),
            -5 => Err(CvodeError::LinearInitFailure),
            -6 => Err(CvodeError::LinearSetupFailure),
            -7 => Err(CvodeError::LinearSolveFailure),
            -8 => Err(CvodeError::RHSFuncFailure),
            -9 => Err(CvodeError::FirstRHSFuncFailure),
            -10 => Err(CvodeError::RepeatedRHSFuncFailure),
            -11 => Err(CvodeError::UnrecoverableRHSFuncFailure),
            -12 => Err(CvodeError::RootFindingFuncFailure),
            -15 => Err(CvodeError::ConstraintsFailure),
            -21 => Err(CvodeError::MemNull),
            -22 => Err(CvodeError::IllInput),
            -23 => Err(CvodeError::NoMalloc),
            -27 => Err(CvodeError::TooClose),
            _ => Err(CvodeError::Unknown(code)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DenseMatrix, SpgmrOptions};

    /// $\dot y = -k y$.
    struct Decay {
        rate: f64,
        rhs_calls: usize,
        setups: i64,
    }

    impl Problem for Decay {
        fn rhs(&mut self, _t: f64, y: &[f64], ydot: &mut [f64]) -> Result<(), CallbackError> {
            self.rhs_calls += 1;
            for (d, &v) in ydot.iter_mut().zip(y) {
                *d = -self.rate * v;
            }
            Ok(())
        }
    }

    impl ErrorWeights for Decay {
        fn error_weights(&mut self, y: &[f64], ewt: &mut [f64]) -> Result<(), CallbackError> {
            for (w, &v) in ewt.iter_mut().zip(y) {
                *w = 1.0 / (1e-8 * v.abs() + 1e-10);
            }
            Ok(())
        }
    }

    /// Exact inverse of $I - \gamma J$.
    struct DecayPreconditioner;

    impl Preconditioner<Decay> for DecayPreconditioner {
        fn setup(
            _problem: &mut Decay,
            _t: f64,
            _y: &[f64],
            _fy: &[f64],
            _jok: bool,
            _gamma: f64,
        ) -> Result<bool, CallbackError> {
            Ok(true)
        }

        fn solve(
            problem: &mut Decay,
            _t: f64,
            _y: &[f64],
            _fy: &[f64],
            r: &[f64],
            z: &mut [f64],
            gamma: f64,
            _delta: f64,
            _side: PreconditionerType,
        ) -> Result<(), CallbackError> {
            for (z, &r) in z.iter_mut().zip(r) {
                *z = r / (1.0 + gamma * problem.rate);
            }
            Ok(())
        }
    }

    fn decay() -> Decay {
        Decay {
            rate: 1.0,
            rhs_calls: 0,
            setups: 0,
        }
    }

    #[test]
    fn dense_solver_owns_matrix_and_returns_user_data() {
        let ctx = SunContext::new();
        let mut state = NVector::new_serial(1, &ctx).unwrap();
        state.slice_mut()[0] = 1.0;
        let mut absolute_tolerance = NVector::new_serial(1, &ctx).unwrap();
        absolute_tolerance.slice_mut()[0] = 1e-12;
        let matrix = DenseMatrix::new(1, 1, &ctx).unwrap();
        let linear = LinearSolver::dense(&state, matrix).unwrap();
        let mut solver = Cvode::new_bdf(&ctx, decay());

        solver.init(0.0, &state).unwrap();
        solver.set_tolerances(1e-10, &absolute_tolerance).unwrap();
        solver.set_linear_solver(linear).unwrap();
        let second = LinearSolver::spgmr(&state).unwrap();
        assert_eq!(
            solver.set_linear_solver(second),
            Err(CvodeError::LinearSolverAlreadyAttached)
        );

        let mut time = 0.0;
        solver.integrate(1.0, &mut state, &mut time).unwrap();
        assert!((state.slice()[0] - (-1.0_f64).exp()).abs() < 1e-7);
        assert!((time - 1.0).abs() < 1e-12);
        assert!(solver.user_data().rhs_calls > 0);
        assert!(solver.into_user_data().rhs_calls > 0);
    }

    #[test]
    fn preconditioned_spgmr_with_own_error_weights() {
        let ctx = SunContext::new();
        let mut state = NVector::new_serial(2, &ctx).unwrap();
        state.slice_mut().copy_from_slice(&[1.0, 2.0]);
        let linear = LinearSolver::spgmr_with_options(&state, SpgmrOptions::default()).unwrap();
        let mut solver = Cvode::new_bdf(&ctx, decay());
        solver.init(0.0, &state).unwrap();
        solver.set_wf_tolerances();
        solver.set_linear_solver(linear).unwrap();
        solver.set_preconditioner::<DecayPreconditioner>().unwrap();

        let mut time = 0.0;
        solver.integrate(1.0, &mut state, &mut time).unwrap();
        let e = (-1.0_f64).exp();
        assert!((state.slice()[0] - e).abs() < 1e-7);
        assert!((state.slice()[1] - 2.0 * e).abs() < 1e-7);

        // The problem can change between integrations.
        solver.user_data_mut().rate = 0.0;
        solver.reinit(time, &state).unwrap();
        let before = state.slice().to_vec();
        solver.integrate(2.0, &mut state, &mut time).unwrap();
        assert!((state.slice()[0] - before[0]).abs() < 1e-7);
    }

    /// Recomputes on every setup, whatever `jok`, and fails every third time.
    struct FailingPreconditioner;

    impl Preconditioner<Decay> for FailingPreconditioner {
        fn setup(
            problem: &mut Decay,
            _t: f64,
            _y: &[f64],
            _fy: &[f64],
            _jok: bool,
            _gamma: f64,
        ) -> Result<bool, CallbackError> {
            problem.setups += 1;
            if problem.setups % 3 == 0 {
                Err(CallbackError::Recoverable)
            } else {
                Ok(true)
            }
        }

        fn solve(
            problem: &mut Decay,
            t: f64,
            y: &[f64],
            fy: &[f64],
            r: &[f64],
            z: &mut [f64],
            gamma: f64,
            delta: f64,
            side: PreconditionerType,
        ) -> Result<(), CallbackError> {
            DecayPreconditioner::solve(problem, t, y, fy, r, z, gamma, delta, side)
        }
    }

    #[test]
    fn failed_setup_counts_as_preconditioner_evaluation() {
        let ctx = SunContext::new();
        let mut state = NVector::new_serial(1, &ctx).unwrap();
        state.slice_mut()[0] = 1.0;
        let linear = LinearSolver::spgmr(&state).unwrap();
        let mut solver = Cvode::new_bdf(&ctx, decay());
        solver.init(0.0, &state).unwrap();
        solver.set_tolerances(1e-8, &state.clone()).unwrap();
        solver.set_linear_solver(linear).unwrap();
        solver
            .set_preconditioner::<FailingPreconditioner>()
            .unwrap();
        let mut time = 0.0;
        solver.integrate(10.0, &mut state, &mut time).unwrap();
        let mut evaluations = 0;
        unsafe { sundials_sys::CVodeGetNumPrecEvals(solver.as_raw(), &raw mut evaluations) };
        let setups = solver.user_data().setups;
        assert!(setups >= 3);
        assert_eq!(evaluations, setups);
    }

    struct Failing {
        panic: bool,
    }

    impl Problem for Failing {
        fn rhs(&mut self, _t: f64, _y: &[f64], _ydot: &mut [f64]) -> Result<(), CallbackError> {
            assert!(!self.panic, "rhs panicked");
            Err(CallbackError::Unrecoverable)
        }
    }

    fn integrate_failing(panic: bool) -> Result<(), CvodeError> {
        let ctx = SunContext::new();
        let mut state = NVector::new_serial(1, &ctx).unwrap();
        state.slice_mut()[0] = 1.0;
        let mut solver = Cvode::new_bdf(&ctx, Failing { panic });
        solver.init(0.0, &state).unwrap();
        solver.set_tolerances(1e-6, &state.clone()).unwrap();
        let matrix = DenseMatrix::new(1, 1, &ctx).unwrap();
        solver
            .set_linear_solver(LinearSolver::dense(&state, matrix).unwrap())
            .unwrap();
        let mut time = 0.0;
        solver.integrate(1.0, &mut state, &mut time)
    }

    #[test]
    fn callback_error_stops_integration() {
        assert_eq!(integrate_failing(false), Err(CvodeError::RHSFuncFailure));
    }

    #[test]
    fn callback_panic_is_resumed() {
        let payload = std::panic::catch_unwind(|| integrate_failing(true)).unwrap_err();
        assert!(
            payload
                .downcast_ref::<&str>()
                .is_some_and(|m| *m == "rhs panicked")
        );
    }

    #[test]
    fn rejects_wrong_vector_length_before_ffi() {
        let ctx = SunContext::new();
        let state = NVector::new_serial(2, &ctx).unwrap();
        let short = NVector::new_serial(1, &ctx).unwrap();
        let mut solver = Cvode::new_bdf(&ctx, decay());
        solver.init(0.0, &state).unwrap();
        assert_eq!(
            solver.set_tolerances(1e-6, &short),
            Err(CvodeError::InvalidVectorLength {
                vector: "absolute tolerance",
                expected: 2,
                actual: 1,
            })
        );
    }
}
