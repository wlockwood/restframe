//! Global host state + thin safe wrappers over the property / effect / param
//! suites.
//!
//! The host pointer arrives in `setHost` (before any action) and the suites are
//! fetched exactly once in `kOfxActionLoad`. Both are stored in process-global
//! statics because OFX gives us no per-plugin context to hang them off.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::ptr;
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::OnceLock;

use super::consts::*;
use super::suites::*;
use super::types::*;

/// Resolved suite vtables. Raw pointers into host-owned static memory; valid
/// from `kOfxActionLoad` until `kOfxActionUnload`.
pub struct Suites {
    pub prop: *const OfxPropertySuiteV1,
    pub effect: *const OfxImageEffectSuiteV1,
    pub param: *const OfxParameterSuiteV1,
    /// May be null: hosts are not required to expose it.
    pub thread: *const OfxMultiThreadSuiteV1,
}

// SAFETY: the pointees are immutable vtables owned by the host and shared by
// every thread it renders on; that is precisely the OFX contract.
unsafe impl Send for Suites {}
unsafe impl Sync for Suites {}

static HOST: AtomicPtr<OfxHost> = AtomicPtr::new(ptr::null_mut());
static SUITES: OnceLock<Suites> = OnceLock::new();

pub fn set_host(host: *mut OfxHost) {
    HOST.store(host, Ordering::Release);
}

pub fn host() -> Option<&'static OfxHost> {
    let p = HOST.load(Ordering::Acquire);
    // SAFETY: the host guarantees the struct outlives the plugin.
    unsafe { p.as_ref() }
}

/// Fetch every suite we need. Called once from `kOfxActionLoad`.
pub fn load_suites() -> OfxStatus {
    if SUITES.get().is_some() {
        return OFX_STAT_OK;
    }
    let Some(h) = host() else {
        return OFX_STAT_ERR_BAD_HANDLE;
    };
    let Some(fetch) = h.fetch_suite else {
        return OFX_STAT_ERR_BAD_HANDLE;
    };

    // SAFETY: `fetch` is the host's own function; the name pointers are
    // 'static NUL-terminated literals.
    let (prop, effect, param, thread) = unsafe {
        (
            fetch(h.host, SUITE_PROPERTY.as_ptr(), 1) as *const OfxPropertySuiteV1,
            fetch(h.host, SUITE_IMAGE_EFFECT.as_ptr(), 1) as *const OfxImageEffectSuiteV1,
            fetch(h.host, SUITE_PARAMETER.as_ptr(), 1) as *const OfxParameterSuiteV1,
            fetch(h.host, SUITE_MULTI_THREAD.as_ptr(), 1) as *const OfxMultiThreadSuiteV1,
        )
    };

    if prop.is_null() || effect.is_null() || param.is_null() {
        return OFX_STAT_ERR_MISSING_HOST_FEATURE;
    }

    let _ = SUITES.set(Suites {
        prop,
        effect,
        param,
        thread,
    });
    OFX_STAT_OK
}

pub fn unload_suites() {
    // `OnceLock` has no clear(); the statics are process-lifetime anyway and
    // OFX permits load/unload/load cycles to re-use the same suites.
}

#[inline]
pub fn suites() -> &'static Suites {
    SUITES
        .get()
        .expect("suite access before kOfxActionLoad — host protocol violation")
}

#[inline]
pub fn prop_suite() -> &'static OfxPropertySuiteV1 {
    // SAFETY: non-null checked in `load_suites`.
    unsafe { &*suites().prop }
}

#[inline]
pub fn effect_suite() -> &'static OfxImageEffectSuiteV1 {
    unsafe { &*suites().effect }
}

#[inline]
pub fn param_suite() -> &'static OfxParameterSuiteV1 {
    unsafe { &*suites().param }
}

/// Host-reported CPU count, falling back to rayon's view of the machine.
pub fn num_cpus() -> usize {
    let t = suites().thread;
    if !t.is_null() {
        let mut n: std::os::raw::c_uint = 0;
        // SAFETY: `t` is a valid vtable; `n` is a live local.
        let st = unsafe { ((*t).multiThreadNumCPUs)(&mut n) };
        if st == OFX_STAT_OK && n > 0 {
            return n as usize;
        }
    }
    rayon::current_num_threads().max(1)
}

// ---------------------------------------------------------------------------
// Property set wrapper
// ---------------------------------------------------------------------------

/// Borrowed handle to an OFX property set. `Copy` because it is just a pointer;
/// ownership of the underlying set always belongs to the host.
#[derive(Clone, Copy)]
pub struct Props(pub OfxPropertySetHandle);

impl Props {
    #[inline]
    pub fn is_null(&self) -> bool {
        self.0.is_null()
    }

    pub fn set_string(&self, name: &CStr, index: i32, value: &CStr) -> OfxStatus {
        unsafe { (prop_suite().propSetString)(self.0, name.as_ptr(), index, value.as_ptr()) }
    }

    pub fn set_int(&self, name: &CStr, index: i32, value: i32) -> OfxStatus {
        unsafe { (prop_suite().propSetInt)(self.0, name.as_ptr(), index, value) }
    }

    pub fn set_double(&self, name: &CStr, index: i32, value: f64) -> OfxStatus {
        unsafe { (prop_suite().propSetDouble)(self.0, name.as_ptr(), index, value) }
    }

    pub fn set_doubles(&self, name: &CStr, values: &[f64]) -> OfxStatus {
        unsafe {
            (prop_suite().propSetDoubleN)(
                self.0,
                name.as_ptr(),
                values.len() as c_int,
                values.as_ptr(),
            )
        }
    }

    /// Same as [`Self::set_doubles`] but for a runtime-built name (the
    /// `OfxImageClipPropRoI_<clip>` family).
    pub fn set_doubles_dyn(&self, name: &str, values: &[f64]) -> OfxStatus {
        let Ok(c) = CString::new(name) else {
            return OFX_STAT_ERR_VALUE;
        };
        unsafe {
            (prop_suite().propSetDoubleN)(
                self.0,
                c.as_ptr(),
                values.len() as c_int,
                values.as_ptr(),
            )
        }
    }

    pub fn set_pointer(&self, name: &CStr, index: i32, value: *mut c_void) -> OfxStatus {
        unsafe { (prop_suite().propSetPointer)(self.0, name.as_ptr(), index, value) }
    }

    pub fn get_int(&self, name: &CStr, index: i32) -> Option<i32> {
        let mut v: c_int = 0;
        let st = unsafe { (prop_suite().propGetInt)(self.0, name.as_ptr(), index, &mut v) };
        (st == OFX_STAT_OK).then_some(v)
    }

    pub fn get_double(&self, name: &CStr, index: i32) -> Option<f64> {
        let mut v: f64 = 0.0;
        let st = unsafe { (prop_suite().propGetDouble)(self.0, name.as_ptr(), index, &mut v) };
        (st == OFX_STAT_OK).then_some(v)
    }

    pub fn get_pointer(&self, name: &CStr, index: i32) -> Option<*mut c_void> {
        let mut v: *mut c_void = ptr::null_mut();
        let st = unsafe { (prop_suite().propGetPointer)(self.0, name.as_ptr(), index, &mut v) };
        (st == OFX_STAT_OK).then_some(v)
    }

    /// Copies the host-owned string out; the host's buffer is only guaranteed
    /// valid until the next suite call, so we never hand back a borrow.
    pub fn get_string(&self, name: &CStr, index: i32) -> Option<Vec<u8>> {
        let mut v: *mut c_char = ptr::null_mut();
        let st = unsafe { (prop_suite().propGetString)(self.0, name.as_ptr(), index, &mut v) };
        if st != OFX_STAT_OK || v.is_null() {
            return None;
        }
        // SAFETY: the host returns a NUL-terminated string on success.
        Some(unsafe { CStr::from_ptr(v) }.to_bytes().to_vec())
    }

    pub fn get_rect_i(&self, name: &CStr) -> Option<OfxRectI> {
        let mut v = [0 as c_int; 4];
        let st = unsafe { (prop_suite().propGetIntN)(self.0, name.as_ptr(), 4, v.as_mut_ptr()) };
        (st == OFX_STAT_OK).then_some(OfxRectI {
            x1: v[0],
            y1: v[1],
            x2: v[2],
            y2: v[3],
        })
    }

    pub fn get_rect_d(&self, name: &CStr) -> Option<OfxRectD> {
        let mut v = [0.0f64; 4];
        let st = unsafe { (prop_suite().propGetDoubleN)(self.0, name.as_ptr(), 4, v.as_mut_ptr()) };
        (st == OFX_STAT_OK).then_some(OfxRectD {
            x1: v[0],
            y1: v[1],
            x2: v[2],
            y2: v[3],
        })
    }

    pub fn get_point_d(&self, name: &CStr) -> Option<OfxPointD> {
        let mut v = [0.0f64; 2];
        let st = unsafe { (prop_suite().propGetDoubleN)(self.0, name.as_ptr(), 2, v.as_mut_ptr()) };
        (st == OFX_STAT_OK).then_some(OfxPointD { x: v[0], y: v[1] })
    }
}

// ---------------------------------------------------------------------------
// Parameter access
// ---------------------------------------------------------------------------

/// Borrowed parameter handle. Handles fetched at instance-creation time stay
/// valid for the life of the instance, so we cache them (see `instance.rs`).
#[derive(Clone, Copy)]
pub struct Param(pub OfxParamHandle);

// SAFETY: an `OfxParamHandle` is an opaque host object; reading a value at a
// given time is a const operation on the host side and is documented as safe to
// call from the render thread.
unsafe impl Send for Param {}
unsafe impl Sync for Param {}

impl Param {
    pub fn get_double(&self, time: OfxTime) -> f64 {
        let mut v = 0.0f64;
        // SAFETY: variadic call matching `paramGetValueAtTime(handle, time,
        // double*)` for a Double parameter.
        unsafe {
            (param_suite().paramGetValueAtTime)(self.0, time, &mut v as *mut f64);
        }
        v
    }

    pub fn get_double2(&self, time: OfxTime) -> (f64, f64) {
        let (mut x, mut y) = (0.0f64, 0.0f64);
        unsafe {
            (param_suite().paramGetValueAtTime)(
                self.0,
                time,
                &mut x as *mut f64,
                &mut y as *mut f64,
            );
        }
        (x, y)
    }

    pub fn get_int(&self, time: OfxTime) -> i32 {
        let mut v: c_int = 0;
        unsafe {
            (param_suite().paramGetValueAtTime)(self.0, time, &mut v as *mut c_int);
        }
        v
    }

    /// OFX booleans and choices are both transported as `int`.
    pub fn get_bool(&self, time: OfxTime) -> bool {
        self.get_int(time) != 0
    }
}

/// Look a parameter up by name, returning its handle and property set.
pub fn param_handle(param_set: OfxParamSetHandle, name: &CStr) -> Option<Param> {
    let mut h: OfxParamHandle = ptr::null_mut();
    let st = unsafe {
        (param_suite().paramGetHandle)(param_set, name.as_ptr(), &mut h, ptr::null_mut())
    };
    (st == OFX_STAT_OK && !h.is_null()).then_some(Param(h))
}

/// Define a parameter and return its descriptor property set.
pub fn param_define(
    param_set: OfxParamSetHandle,
    ty: &CStr,
    name: &CStr,
) -> Option<Props> {
    let mut p: OfxPropertySetHandle = ptr::null_mut();
    let st =
        unsafe { (param_suite().paramDefine)(param_set, ty.as_ptr(), name.as_ptr(), &mut p) };
    (st == OFX_STAT_OK && !p.is_null()).then_some(Props(p))
}
