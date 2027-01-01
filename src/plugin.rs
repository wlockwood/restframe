//! Action dispatcher and the describe/instance lifecycle.

use std::ffi::CStr;
use std::os::raw::{c_char, c_void};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::sync::atomic::Ordering;

use crate::clip::Clip;
use crate::instance::Instance;
use crate::ofx::consts::*;
use crate::ofx::host::{effect_suite, load_suites, unload_suites};
use crate::ofx::types::*;
use crate::ofx::Props;
use crate::params::{self, Handles};
use crate::render;

/// Wrap an action body so a Rust panic never unwinds across the C ABI.
///
/// Unwinding into the host is undefined behaviour and, in Resolve, a crash that
/// takes the project down with it. Anything that panics here is a bug on our
/// side; the host should hear "this render failed" and stay alive.
fn guard<F: FnOnce() -> OfxStatus>(f: F) -> OfxStatus {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(s) => s,
        Err(_) => OFX_STAT_FAILED,
    }
}

/// The single `mainEntry` exported to the host.
///
/// # Safety
/// Called by the host with a NUL-terminated `action` and handles matching that
/// action's signature.
pub unsafe extern "C" fn main_entry(
    action: *const c_char,
    handle: *const c_void,
    in_args: OfxPropertySetHandle,
    out_args: OfxPropertySetHandle,
) -> OfxStatus {
    if action.is_null() {
        return OFX_STAT_ERR_BAD_HANDLE;
    }
    let action = CStr::from_ptr(action).to_bytes();
    let effect = handle as OfxImageEffectHandle;
    let in_args = Props(in_args);
    let out_args = Props(out_args);

    guard(|| match action {
        ACTION_LOAD => {
            crate::priority::init_low_priority_rayon_pool();
            load_suites()
        }
        ACTION_UNLOAD => {
            unload_suites();
            OFX_STAT_OK
        }
        ACTION_DESCRIBE => describe(effect),
        ACTION_DESCRIBE_IN_CONTEXT => describe_in_context(effect, in_args),
        ACTION_CREATE_INSTANCE => create_instance(effect),
        ACTION_DESTROY_INSTANCE => destroy_instance(effect),
        ACTION_GET_FRAMES_NEEDED => get_frames_needed(effect, in_args, out_args),
        ACTION_GET_REGIONS_OF_INTEREST => get_regions_of_interest(effect, in_args, out_args),
        ACTION_GET_CLIP_PREFERENCES => get_clip_preferences(out_args),
        ACTION_IS_IDENTITY => is_identity(effect, in_args, out_args),
        ACTION_RENDER => render::render(effect, in_args),
        ACTION_INSTANCE_CHANGED if is_new_footage(in_args) => forget_footage(effect),
        ACTION_PURGE_CACHES => forget_footage(effect),
        // Everything else (begin/end sequence render, a parameter changed, ...)
        // takes the host's default behaviour.
        _ => OFX_STAT_REPLY_DEFAULT,
    })
}

/// A clip was replaced or edited, as opposed to a parameter being changed or the
/// playhead being moved.
fn is_new_footage(in_args: Props) -> bool {
    in_args.get_string(PROP_TYPE, 0).as_deref() == Some(TYPE_CLIP.to_bytes())
        && in_args.get_string(PROP_CHANGE_REASON, 0).as_deref() != Some(CHANGE_TIME.to_bytes())
}

fn forget_footage(effect: OfxImageEffectHandle) -> OfxStatus {
    if let Some(inst) = render::instance_from(effect) {
        // A host may be short of memory, so do not leave it to the next render
        // unless one is running now.
        match inst.cache.try_lock() {
            Ok(mut cache) => cache.forget(),
            Err(_) => inst.source_changed.store(true, Ordering::Release),
        }
    }
    OFX_STAT_OK
}

fn effect_props(effect: OfxImageEffectHandle) -> Option<Props> {
    let mut p: OfxPropertySetHandle = ptr::null_mut();
    let st = unsafe { (effect_suite().getPropertySet)(effect, &mut p) };
    (st == OFX_STAT_OK && !p.is_null()).then_some(Props(p))
}

fn param_set(effect: OfxImageEffectHandle) -> Option<OfxParamSetHandle> {
    let mut s: OfxParamSetHandle = ptr::null_mut();
    let st = unsafe { (effect_suite().getParamSet)(effect, &mut s) };
    (st == OFX_STAT_OK && !s.is_null()).then_some(s)
}

// ---------------------------------------------------------------------------
// Describe
// ---------------------------------------------------------------------------

fn describe(effect: OfxImageEffectHandle) -> OfxStatus {
    let Some(p) = effect_props(effect) else {
        return OFX_STAT_ERR_BAD_HANDLE;
    };

    p.set_string(PROP_LABEL, 0, c"Temporal Border Fill");
    p.set_string(PROP_SHORT_LABEL, 0, c"Temporal Fill");
    p.set_string(PROP_LONG_LABEL, 0, c"Temporal Border Fill");
    p.set_string(IE_PROP_PLUGIN_GROUPING, 0, c"Restframe");
    p.set_string(
        PROP_PLUGIN_DESCRIPTION,
        0,
        c"Reconstructs the uncovered border left by an arbitrary rotation or a stabilisation \
          pass by back-projecting and stitching pixels from neighbouring frames, instead of \
          zooming in or smearing a blur across the edge.",
    );

    p.set_string(IE_PROP_SUPPORTED_CONTEXTS, 0, CONTEXT_FILTER);
    p.set_string(IE_PROP_SUPPORTED_CONTEXTS, 1, CONTEXT_GENERAL);

    p.set_string(IE_PROP_SUPPORTED_PIXEL_DEPTHS, 0, BIT_DEPTH_FLOAT);
    p.set_string(IE_PROP_SUPPORTED_PIXEL_DEPTHS, 1, BIT_DEPTH_SHORT);
    p.set_string(IE_PROP_SUPPORTED_PIXEL_DEPTHS, 2, BIT_DEPTH_BYTE);

    // *** The capability this whole plugin rests on. *** Without it the host is
    // free to refuse `clipGetImage` at any time other than the render time.
    p.set_int(IE_PROP_TEMPORAL_CLIP_ACCESS, 0, 1);

    // Tiling is refused deliberately: a hole near the left edge of a tile is
    // filled from source pixels that may lie anywhere in the frame, so a
    // tile-local region of interest is meaningless here. Asking for whole
    // frames costs memory and buys correctness.
    p.set_int(IE_PROP_SUPPORTS_TILES, 0, 0);
    p.set_int(IE_PROP_SUPPORTS_MULTI_RESOLUTION, 0, 0);
    p.set_int(IE_PROP_SUPPORTS_MULTIPLE_CLIP_DEPTHS, 0, 0);
    p.set_int(IE_PROP_SUPPORTS_MULTIPLE_CLIP_PARS, 0, 0);
    p.set_int(IE_PROP_HOST_FRAME_THREADING, 0, 0);

    // One render per instance at a time. The instance owns a scratch arena that
    // is reused across frames; `FullySafe` would mean re-allocating it per
    // concurrent call, which is exactly what we are trying to avoid. Rayon
    // already saturates the machine inside a single render.
    p.set_string(IE_PROP_RENDER_THREAD_SAFETY, 0, RENDER_INSTANCE_SAFE);

    OFX_STAT_OK
}

fn describe_in_context(effect: OfxImageEffectHandle, in_args: Props) -> OfxStatus {
    let _context = in_args.get_string(IE_PROP_CONTEXT, 0);

    let es = effect_suite();

    // --- Source -----------------------------------------------------------
    let mut src: OfxPropertySetHandle = ptr::null_mut();
    if unsafe { (es.clipDefine)(effect, CLIP_SOURCE.as_ptr(), &mut src) } != OFX_STAT_OK {
        return OFX_STAT_FAILED;
    }
    let src = Props(src);
    src.set_string(IE_PROP_SUPPORTED_COMPONENTS, 0, COMPONENT_RGBA);
    src.set_int(IE_PROP_SUPPORTS_TILES, 0, 0);
    src.set_int(CLIP_PROP_OPTIONAL, 0, 0);
    // Per-clip temporal access. The effect-level flag says "this plugin may ask
    // for other times"; this one says "this clip is one of the ones it will ask
    // about".
    src.set_int(IE_PROP_TEMPORAL_CLIP_ACCESS, 0, 1);
    // Declare that we are prepared to sample the clip at arbitrary, including
    // non-integer, times. Strictly this is a clip-preferences property that the
    // host publishes on input clip *instances*; writing it on the descriptor is
    // how you opt in to being offered it, and hosts that do not support
    // continuous sampling simply ignore it. `get_clip_preferences` below then
    // reports what we actually produce.
    src.set_int(CLIP_PROP_CONTINUOUS_SAMPLES, 0, 1);

    // --- Output -----------------------------------------------------------
    let mut dst: OfxPropertySetHandle = ptr::null_mut();
    if unsafe { (es.clipDefine)(effect, CLIP_OUTPUT.as_ptr(), &mut dst) } != OFX_STAT_OK {
        return OFX_STAT_FAILED;
    }
    let dst = Props(dst);
    dst.set_string(IE_PROP_SUPPORTED_COMPONENTS, 0, COMPONENT_RGBA);
    dst.set_int(IE_PROP_SUPPORTS_TILES, 0, 0);

    let Some(set) = param_set(effect) else {
        return OFX_STAT_ERR_BAD_HANDLE;
    };
    params::describe(set)
}

// ---------------------------------------------------------------------------
// Instance lifecycle
// ---------------------------------------------------------------------------

fn create_instance(effect: OfxImageEffectHandle) -> OfxStatus {
    let (Some(props), Some(set)) = (effect_props(effect), param_set(effect)) else {
        return OFX_STAT_ERR_BAD_HANDLE;
    };
    let (Some(source), Some(output)) = (
        Clip::fetch(effect, CLIP_SOURCE),
        Clip::fetch(effect, CLIP_OUTPUT),
    ) else {
        return OFX_STAT_ERR_BAD_HANDLE;
    };
    let Some(handles) = Handles::fetch(set) else {
        return OFX_STAT_ERR_BAD_HANDLE;
    };

    let inst = Box::new(Instance::new(source, output, handles));
    props.set_pointer(PROP_INSTANCE_DATA, 0, Box::into_raw(inst) as *mut c_void);
    OFX_STAT_OK
}

fn destroy_instance(effect: OfxImageEffectHandle) -> OfxStatus {
    let Some(props) = effect_props(effect) else {
        return OFX_STAT_ERR_BAD_HANDLE;
    };
    if let Some(raw) = props.get_pointer(PROP_INSTANCE_DATA, 0) {
        if !raw.is_null() {
            // SAFETY: matches the `Box::into_raw` in `create_instance`. Cleared
            // first so a double destroy cannot double free.
            props.set_pointer(PROP_INSTANCE_DATA, 0, ptr::null_mut());
            drop(unsafe { Box::from_raw(raw as *mut Instance) });
        }
    }
    OFX_STAT_OK
}

// ---------------------------------------------------------------------------
// Temporal / spatial dependency declarations
// ---------------------------------------------------------------------------

/// Tell the host which frames of the Source clip a given output frame depends
/// on, so it schedules, caches and (for a render farm) requests them.
///
/// Skipping this action is the classic reason a temporal plugin "works in the
/// timeline but renders black on the farm".
fn get_frames_needed(
    effect: OfxImageEffectHandle,
    in_args: Props,
    out_args: Props,
) -> OfxStatus {
    let (Some(inst), Some(time)) = (
        render::instance_from(effect),
        in_args.get_double(PROP_TIME, 0),
    ) else {
        return OFX_STAT_REPLY_DEFAULT;
    };
    let (lo, hi) = render::temporal_reach(inst, time);
    out_args.set_doubles(CLIP_PROP_FRAME_RANGE_SOURCE, &[lo, hi]);
    OFX_STAT_OK
}

/// We always need the whole source frame: a border pixel on the left can be
/// filled by content that was on the right two seconds ago.
fn get_regions_of_interest(
    effect: OfxImageEffectHandle,
    in_args: Props,
    out_args: Props,
) -> OfxStatus {
    let (Some(inst), Some(time)) = (
        render::instance_from(effect),
        in_args.get_double(PROP_TIME, 0),
    ) else {
        return OFX_STAT_REPLY_DEFAULT;
    };
    let Some(rod) = inst.source.region_of_definition(time) else {
        return OFX_STAT_REPLY_DEFAULT;
    };
    out_args.set_doubles(CLIP_PROP_ROI_SOURCE, &[rod.x1, rod.y1, rod.x2, rod.y2]);
    OFX_STAT_OK
}

/// Tell the host it can bypass us when the parameters cannot change a pixel.
///
/// Returning `kOfxStatOK` with the clip name and time means "render that clip
/// instead"; `kOfxStatReplyDefault` means "actually render me".
fn is_identity(effect: OfxImageEffectHandle, in_args: Props, out_args: Props) -> OfxStatus {
    let (Some(inst), Some(time)) = (
        render::instance_from(effect),
        in_args.get_double(PROP_TIME, 0),
    ) else {
        return OFX_STAT_REPLY_DEFAULT;
    };
    if !render::is_pass_through(inst, time) {
        return OFX_STAT_REPLY_DEFAULT;
    }
    out_args.set_string(PROP_NAME, 0, CLIP_SOURCE);
    out_args.set_double(PROP_TIME, 0, time);
    OFX_STAT_OK
}

fn get_clip_preferences(out_args: Props) -> OfxStatus {
    // The output at frame T is a function of frames T-k..T+k, so it must not be
    // treated as cacheable-by-parameters-alone. Hosts that skip this will
    // happily re-use a stale frame when only the neighbours changed.
    out_args.set_int(IE_PROP_FRAME_VARYING, 0, 1);
    // We synthesise from whole frames and do not interpolate between them, so
    // the output is defined on integer times only.
    out_args.set_int(CLIP_PROP_CONTINUOUS_SAMPLES, 0, 0);
    out_args.set_int(CLIP_PROP_CONTINUOUS_SAMPLES_OUTPUT, 0, 0);
    out_args.set_int(CLIP_PROP_CONTINUOUS_SAMPLES_SOURCE, 0, 0);
    OFX_STAT_OK
}
