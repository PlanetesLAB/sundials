use std::ffi::CStr;
use std::marker::PhantomData;

use sundials_sys::{
    SUN_COMM_NULL, SUNContext, SUNContext_Create, SUNContext_Free, SUNContext_GetLogger, SUNLogger,
    SUNLogger_SetErrorFilename, SUNLogger_SetWarningFilename,
};

pub struct SunContext {
    ptr: SUNContext,
}

impl Default for SunContext {
    fn default() -> Self {
        Self::new()
    }
}

impl SunContext {
    /// Create a new [`SunContext`].
    ///
    /// # Panics
    /// Panics if the context creation fails (i.e., if the returned pointer is null
    /// which should not happen under normal circumstances).
    #[must_use]
    pub fn new() -> Self {
        let mut ctx = std::ptr::null_mut();
        let status = unsafe { SUNContext_Create(SUN_COMM_NULL, &raw mut ctx) };
        assert_eq!(status, 0, "SUNDIALS failed to create a context");
        assert!(!ctx.is_null(), "SUNDIALS returned a null context");
        Self { ptr: ctx }
    }

    #[must_use]
    #[inline]
    pub fn as_raw(&self) -> SUNContext {
        self.ptr
    }

    /// The logger of this context.
    ///
    /// # Panics
    /// Panics if SUNDIALS reports no logger, which cannot happen for a
    /// context created by [`SunContext::new`].
    #[must_use]
    pub fn logger(&self) -> SunLogger<'_> {
        let mut ptr = std::ptr::null_mut();
        let status = unsafe { SUNContext_GetLogger(self.ptr, &raw mut ptr) };
        assert!(
            status == 0 && !ptr.is_null(),
            "SUNDIALS context has no logger"
        );
        SunLogger {
            ptr,
            context: PhantomData,
        }
    }
}

impl Drop for SunContext {
    #[inline]
    fn drop(&mut self) {
        unsafe { SUNContext_Free(&raw mut self.ptr) };
    }
}

/// The logger of a [`SunContext`].
pub struct SunLogger<'ctx> {
    ptr: SUNLogger,
    context: PhantomData<&'ctx SunContext>,
}

impl SunLogger<'_> {
    /// Write error messages to the file `filename`; an empty name disables them.
    ///
    /// # Errors
    /// Returns the SUNDIALS error code if the file cannot be opened.
    pub fn set_error_filename(&self, filename: &CStr) -> Result<(), i32> {
        match unsafe { SUNLogger_SetErrorFilename(self.ptr, filename.as_ptr()) } {
            0 => Ok(()),
            code => Err(code),
        }
    }

    /// Write warning messages to the file `filename`; an empty name disables them.
    ///
    /// # Errors
    /// Returns the SUNDIALS error code if the file cannot be opened.
    pub fn set_warning_filename(&self, filename: &CStr) -> Result<(), i32> {
        match unsafe { SUNLogger_SetWarningFilename(self.ptr, filename.as_ptr()) } {
            0 => Ok(()),
            code => Err(code),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::CString;

    use super::*;
    use crate::cvode::Problem;
    use crate::{CallbackError, Cvode, CvodeError, NVector};

    /// $\dot y = 0$.
    struct Zero;

    impl Problem for Zero {
        fn rhs(&mut self, _t: f64, _y: &[f64], ydot: &mut [f64]) -> Result<(), CallbackError> {
            ydot.fill(0.0);
            Ok(())
        }
    }

    #[test]
    fn logger_writes_errors_to_the_chosen_file() {
        let path = std::env::temp_dir().join(format!("sundials-logger-{}.txt", std::process::id()));
        let filename = CString::new(path.to_str().unwrap()).unwrap();
        {
            let ctx = SunContext::new();
            ctx.logger().set_error_filename(&filename).unwrap();
            ctx.logger().set_warning_filename(c"").unwrap();

            // A negative relative tolerance is an input error that CVODE logs.
            let y = NVector::new_serial(1, &ctx).unwrap();
            let mut solver = Cvode::new_bdf(&ctx, Zero);
            solver.init(0.0, &y).unwrap();
            assert_eq!(solver.set_tolerances(-1.0, &y), Err(CvodeError::IllInput));
            // Dropping the context at the end of this block closes the log file.
        }

        let log = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert!(log.contains("CVodeSVtolerances"), "{log}");
    }
}
