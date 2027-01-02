//! # Restframe: Hold the world still. Let the frame move.
//!
//! Also includes an OpenFX plugin that removes the black wedges left by an arbitrary rotation
//! (horizon levelling, a 45-degree dutch, a stabilisation solve) *without*
//! zooming in and without smearing a blur across the edge. The uncovered pixels
//! are synthesised from the footage itself: neighbouring frames are registered
//! to the current one and back-projected into the hole.
//!
//! ## Pipeline
//!
//! ```text
//!            +-- clipGetImage(T)   --> coverage mask, hole list, distance field
//!            |
//!  render ---+-- clipGetImage(T-1) --\
//!            |   clipGetImage(T+1)    >-- align --> inverse warp --> accumulate
//!            |   clipGetImage(T-2) --/                                   |
//!            |            ...                                            v
//!            +-------------------------------------------> resolve: choose source,
//!                                                           fallback, single blit
//! ```
//!
//! * [`warp`] — inverse warp kernels, generic over pixel depth.
//! * [`motion`] — analytic model + pyramidal inverse-compositional Lucas-Kanade.
//! * [`stitch`] — accumulation, ghost rejection, vector distance transform.
//! * [`clip`] — RAII around `clipGetImage` / `clipReleaseImage`.
//! * [`instance`] — the reused, zero-allocation scratch arena.
//! * [`plugin`] — OFX action dispatch.
//!
//! ## GPU / SIMD
//!
//! The CPU path is already structured for both; see `docs/gpu-notes.md`.

// OFX handles (`OfxImageEffectHandle`, `OfxParamSetHandle`, ...) are typedef'd
// to `*mut c_void`, but they are opaque *tokens*: we never dereference one, we
// only hand it back to a host suite function. Clippy cannot tell the difference,
// and marking every wrapper `unsafe` would move the real safety contract — which
// is about image buffers and instance data, not these — into the noise.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

pub mod clip;
pub mod image;
pub mod infill;
pub mod instance;
pub mod math;
pub mod motion;
pub mod ofx;
pub mod panogif;
#[cfg(feature = "cli")]
pub mod solver;
pub mod panorama;
pub mod params;
pub mod photometric;
pub mod plugin;
pub mod priority;
pub mod progress;
pub mod render;
pub mod stitch;
pub mod tracking;
pub mod trajectory;
pub mod viewer;
pub mod warp;

#[cfg(feature = "cli")]
pub mod engine;

use std::cell::UnsafeCell;
use std::os::raw::{c_char, c_int};

use ofx::consts::IMAGE_EFFECT_PLUGIN_API;
use ofx::types::{OfxHost, OfxPlugin};

const PLUGIN_IDENTIFIER: &[u8] = b"com.restframe.TemporalBorderFill\0";
const PLUGIN_VERSION_MAJOR: u32 = 1;
const PLUGIN_VERSION_MINOR: u32 = 0;

/// The host receives a `*mut OfxPlugin` and reads it for the process lifetime.
/// It is written exactly once, at static-initialisation time.
struct PluginSlot(UnsafeCell<OfxPlugin>);

// SAFETY: never mutated after initialisation; the host only reads it.
unsafe impl Sync for PluginSlot {}

static PLUGIN: PluginSlot = PluginSlot(UnsafeCell::new(OfxPlugin {
    plugin_api: IMAGE_EFFECT_PLUGIN_API.as_ptr() as *const c_char,
    api_version: ofx::consts::IMAGE_EFFECT_PLUGIN_API_VERSION,
    plugin_identifier: PLUGIN_IDENTIFIER.as_ptr() as *const c_char,
    plugin_version_major: PLUGIN_VERSION_MAJOR,
    plugin_version_minor: PLUGIN_VERSION_MINOR,
    set_host: Some(set_host),
    main_entry: Some(plugin::main_entry),
}));

/// # Safety
/// Called once by the host before any action, with a pointer that outlives the
/// plugin.
unsafe extern "C" fn set_host(host: *mut OfxHost) {
    ofx::host::set_host(host);
}

/// OFX entry point: how many plugins does this binary export?
#[no_mangle]
pub extern "C" fn OfxGetNumberOfPlugins() -> c_int {
    1
}

/// OFX entry point: hand out the `nth` plugin descriptor.
#[no_mangle]
pub extern "C" fn OfxGetPlugin(nth: c_int) -> *mut OfxPlugin {
    if nth == 0 {
        PLUGIN.0.get()
    } else {
        std::ptr::null_mut()
    }
}

/// Optional OFX entry point. Hosts normally call `OfxPlugin::setHost`, but a few
/// look for this symbol as well; exporting both is free.
///
/// # Safety
/// See [`set_host`].
#[no_mangle]
pub unsafe extern "C" fn OfxSetHost(host: *mut OfxHost) {
    ofx::host::set_host(host);
}
