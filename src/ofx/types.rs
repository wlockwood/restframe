//! Raw OpenFX C ABI types.
//!
//! Hand-transcribed from `ofxCore.h`, `ofxImageEffect.h` and `ofxParam.h`
//! (OpenFX 1.4). Field order is load-bearing: these structs are laid out by
//! the host, so a reordered member is a jump into hyperspace. Every struct is
//! `#[repr(C)]` and every function pointer is `Option<extern "C" fn>` so the
//! null case is representable without a niche hack.

#![allow(non_camel_case_types)]

use std::os::raw::{c_char, c_int, c_uint, c_void};

pub type OfxStatus = c_int;
pub type OfxTime = f64;

// --- OfxStatus values (ofxCore.h) ------------------------------------------

pub const OFX_STAT_OK: OfxStatus = 0;
pub const OFX_STAT_FAILED: OfxStatus = 1;
pub const OFX_STAT_ERR_FATAL: OfxStatus = 2;
pub const OFX_STAT_ERR_UNKNOWN: OfxStatus = 3;
pub const OFX_STAT_ERR_MISSING_HOST_FEATURE: OfxStatus = 4;
pub const OFX_STAT_ERR_UNSUPPORTED: OfxStatus = 5;
pub const OFX_STAT_ERR_EXISTS: OfxStatus = 6;
pub const OFX_STAT_ERR_FORMAT: OfxStatus = 7;
pub const OFX_STAT_ERR_MEMORY: OfxStatus = 8;
pub const OFX_STAT_ERR_BAD_HANDLE: OfxStatus = 9;
pub const OFX_STAT_ERR_BAD_INDEX: OfxStatus = 10;
pub const OFX_STAT_ERR_VALUE: OfxStatus = 11;
pub const OFX_STAT_REPLY_YES: OfxStatus = 12;
pub const OFX_STAT_REPLY_NO: OfxStatus = 13;
pub const OFX_STAT_REPLY_DEFAULT: OfxStatus = 14;

// --- Opaque handles ---------------------------------------------------------

pub type OfxPropertySetHandle = *mut c_void;
pub type OfxImageEffectHandle = *mut c_void;
pub type OfxImageClipHandle = *mut c_void;
pub type OfxParamSetHandle = *mut c_void;
pub type OfxParamHandle = *mut c_void;
pub type OfxImageMemoryHandle = *mut c_void;
pub type OfxMutexHandle = *mut c_void;

// --- Plain-old-data ---------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OfxRectI {
    pub x1: c_int,
    pub y1: c_int,
    pub x2: c_int,
    pub y2: c_int,
}

impl OfxRectI {
    #[inline]
    pub fn width(&self) -> i32 {
        (self.x2 - self.x1).max(0)
    }
    #[inline]
    pub fn height(&self) -> i32 {
        (self.y2 - self.y1).max(0)
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.x2 <= self.x1 || self.y2 <= self.y1
    }
    #[inline]
    pub fn area(&self) -> usize {
        self.width() as usize * self.height() as usize
    }
    #[inline]
    pub fn intersect(&self, o: &OfxRectI) -> OfxRectI {
        OfxRectI {
            x1: self.x1.max(o.x1),
            y1: self.y1.max(o.y1),
            x2: self.x2.min(o.x2),
            y2: self.y2.min(o.y2),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OfxRectD {
    pub x1: f64,
    pub y1: f64,
    pub x2: f64,
    pub y2: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OfxRangeD {
    pub min: f64,
    pub max: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OfxPointD {
    pub x: f64,
    pub y: f64,
}

// --- Host / plugin structs --------------------------------------------------

pub type FetchSuiteFn =
    unsafe extern "C" fn(host: OfxPropertySetHandle, suite: *const c_char, version: c_int) -> *const c_void;

#[repr(C)]
pub struct OfxHost {
    /// Property set describing the host application.
    pub host: OfxPropertySetHandle,
    pub fetch_suite: Option<FetchSuiteFn>,
}

pub type SetHostFn = unsafe extern "C" fn(host: *mut OfxHost);

pub type MainEntryFn = unsafe extern "C" fn(
    action: *const c_char,
    handle: *const c_void,
    in_args: OfxPropertySetHandle,
    out_args: OfxPropertySetHandle,
) -> OfxStatus;

#[repr(C)]
pub struct OfxPlugin {
    pub plugin_api: *const c_char,
    pub api_version: c_int,
    pub plugin_identifier: *const c_char,
    pub plugin_version_major: c_uint,
    pub plugin_version_minor: c_uint,
    pub set_host: Option<SetHostFn>,
    pub main_entry: Option<MainEntryFn>,
}

/// SAFETY: the struct is written exactly once, during static initialisation,
/// and thereafter only read by the host. The pointers it holds are `'static`
/// byte-string literals and `fn` items.
unsafe impl Sync for OfxPlugin {}
