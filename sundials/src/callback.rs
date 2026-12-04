use std::any::Any;
use std::ffi::c_int;
use std::panic::{AssertUnwindSafe, catch_unwind};

use sundials_sys::{_N_VectorContent_Serial, N_Vector};

/// Failure reported by a callback. SUNDIALS retries after a recoverable
/// failure (for example with a smaller step) and stops after an
/// unrecoverable one.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CallbackError {
    Recoverable,
    Unrecoverable,
}

impl CallbackError {
    #[inline(always)]
    pub(crate) fn code(self) -> c_int {
        match self {
            Self::Recoverable => 1,
            Self::Unrecoverable => -1,
        }
    }
}

/// What a solver registers as SUNDIALS user data: the problem, the length of
/// the vectors SUNDIALS passes back, and a panic caught in a callback.
pub(crate) struct UserData<P> {
    pub(crate) problem: P,
    pub(crate) dimension: usize,
    pub(crate) panic: Option<Box<dyn Any + Send>>,
}

impl<P> UserData<P> {
    pub(crate) fn new(problem: P) -> Self {
        Self {
            problem,
            dimension: 0,
            panic: None,
        }
    }

    /// Run a callback body. A panic is kept, to be resumed once SUNDIALS has
    /// returned, and reported to SUNDIALS as an unrecoverable failure.
    #[inline(always)]
    pub(crate) fn guard<R>(
        &mut self,
        body: impl FnOnce(&mut P) -> Result<R, CallbackError>,
    ) -> Result<R, c_int> {
        let problem = &mut self.problem;
        match catch_unwind(AssertUnwindSafe(|| body(problem))) {
            Ok(Ok(value)) => Ok(value),
            Ok(Err(error)) => Err(error.code()),
            Err(payload) => {
                self.panic = Some(payload);
                Err(CallbackError::Unrecoverable.code())
            }
        }
    }
}

/// Borrow the data of a serial vector passed to a callback.
///
/// # Safety
/// `v` must be a live serial vector of length `n` whose data nothing writes
/// during `'a`. The solvers only hand out serial clones of their own vectors.
#[inline(always)]
pub(crate) unsafe fn serial<'a>(v: N_Vector, n: usize) -> &'a [f64] {
    unsafe { std::slice::from_raw_parts(data(v, n), n) }
}

/// Mutably borrow the data of a serial vector passed to a callback.
///
/// # Safety
/// As [`serial`], and nothing else may access the data during `'a`.
#[inline(always)]
pub(crate) unsafe fn serial_mut<'a>(v: N_Vector, n: usize) -> &'a mut [f64] {
    unsafe { std::slice::from_raw_parts_mut(data(v, n), n) }
}

/// The data pointer of a serial vector, read as `NV_DATA_S` does.
#[inline(always)]
unsafe fn data(v: N_Vector, n: usize) -> *mut f64 {
    debug_assert!(!v.is_null());
    debug_assert_eq!(
        unsafe { sundials_sys::N_VGetVectorID(v) },
        sundials_sys::N_Vector_ID_SUNDIALS_NVEC_SERIAL
    );
    debug_assert_eq!(
        usize::try_from(unsafe { sundials_sys::N_VGetLength_Serial(v) }),
        Ok(n)
    );
    unsafe { (*(*v).content.cast::<_N_VectorContent_Serial>()).data }
}
