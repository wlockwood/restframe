//! Clip and image fetching.
//!
//! [`Image`] is an RAII guard around `clipGetImage`/`clipReleaseImage`. The
//! temporal loop fetches and drops up to 60 images per rendered frame across
//! several early-exit paths; tying the release to `Drop` is the only way to make
//! "every fetched handle is released exactly once" a property of the type rather
//! than of reviewer diligence — it survives `?`, `break`, and unwinding.

use std::os::raw::c_void;
use std::ptr;

use crate::image::{Component, ImageView, RowWriter};
use crate::ofx::consts::*;
use crate::ofx::host::effect_suite;
use crate::ofx::types::*;
use crate::ofx::Props;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PixelDepth {
    Byte,
    Short,
    Float,
}

impl PixelDepth {
    fn parse(s: &[u8]) -> Option<PixelDepth> {
        match s {
            b"OfxBitDepthByte" => Some(PixelDepth::Byte),
            b"OfxBitDepthShort" => Some(PixelDepth::Short),
            b"OfxBitDepthFloat" => Some(PixelDepth::Float),
            _ => None,
        }
    }
    pub fn bytes(self) -> usize {
        match self {
            PixelDepth::Byte => 1,
            PixelDepth::Short => 2,
            PixelDepth::Float => 4,
        }
    }
}

/// A clip handle. Fetched once per instance and valid for its lifetime.
#[derive(Clone, Copy)]
pub struct Clip(pub OfxImageClipHandle);

// SAFETY: OFX clip handles are opaque host objects; `clipGetImage` is
// explicitly documented as callable from render threads.
unsafe impl Send for Clip {}
unsafe impl Sync for Clip {}

impl Clip {
    pub fn fetch(effect: OfxImageEffectHandle, name: &std::ffi::CStr) -> Option<Clip> {
        let mut h: OfxImageClipHandle = ptr::null_mut();
        let st = unsafe {
            (effect_suite().clipGetHandle)(effect, name.as_ptr(), &mut h, ptr::null_mut())
        };
        (st == OFX_STAT_OK && !h.is_null()).then_some(Clip(h))
    }

    pub fn props(&self) -> Option<Props> {
        let mut p: OfxPropertySetHandle = ptr::null_mut();
        let st = unsafe { (effect_suite().clipGetPropertySet)(self.0, &mut p) };
        (st == OFX_STAT_OK && !p.is_null()).then_some(Props(p))
    }

    pub fn is_connected(&self) -> bool {
        self.props()
            .and_then(|p| p.get_int(CLIP_PROP_CONNECTED, 0))
            .unwrap_or(0)
            != 0
    }

    pub fn region_of_definition(&self, time: OfxTime) -> Option<OfxRectD> {
        let mut r = OfxRectD::default();
        let st = unsafe { (effect_suite().clipGetRegionOfDefinition)(self.0, time, &mut r) };
        (st == OFX_STAT_OK).then_some(r)
    }

    /// Fetch the whole region of definition at `time`.
    ///
    /// Returns `None` when the host has no image there — routine at the ends of
    /// a clip, and the reason the temporal loop treats a missing frame as
    /// "skip", not "fail".
    pub fn image(&self, time: OfxTime) -> Option<Image> {
        let mut h: OfxPropertySetHandle = ptr::null_mut();
        let st = unsafe { (effect_suite().clipGetImage)(self.0, time, ptr::null(), &mut h) };
        if st != OFX_STAT_OK || h.is_null() {
            return None;
        }
        // From here on `h` is owned: any early return must release it, which is
        // why `Image` is constructed immediately and the validation happens
        // afterwards through it.
        let img = Image {
            handle: h,
            props: Props(h),
        };
        Some(img)
    }
}

/// An OFX image, released on drop.
pub struct Image {
    handle: OfxPropertySetHandle,
    props: Props,
}

impl Drop for Image {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: `handle` came from `clipGetImage` and is released once.
            unsafe {
                (effect_suite().clipReleaseImage)(self.handle);
            }
            self.handle = ptr::null_mut();
        }
    }
}

/// Everything the warp kernels need, read once from the image's property set.
#[derive(Clone, Copy, Debug)]
pub struct ImageSpec {
    pub bounds: OfxRectI,
    pub rod: OfxRectI,
    pub row_bytes: isize,
    pub depth: PixelDepth,
    pub rgba: bool,
    pub pixel_aspect: f64,
}

impl Image {
    pub fn spec(&self) -> Option<ImageSpec> {
        let depth = PixelDepth::parse(&self.props.get_string(IE_PROP_PIXEL_DEPTH, 0)?)?;
        let comps = self.props.get_string(IE_PROP_COMPONENTS, 0)?;
        let bounds = self.props.get_rect_i(IMAGE_PROP_BOUNDS)?;
        let rod = self
            .props
            .get_rect_i(IMAGE_PROP_ROD)
            .unwrap_or(bounds);
        let row_bytes = self.props.get_int(IMAGE_PROP_ROW_BYTES, 0)? as isize;
        Some(ImageSpec {
            bounds,
            rod,
            row_bytes,
            depth,
            rgba: comps == b"OfxImageComponentRGBA",
            pixel_aspect: self
                .props
                .get_double(IMAGE_PROP_PIXEL_ASPECT_RATIO, 0)
                .unwrap_or(1.0),
        })
    }

    fn data(&self) -> *mut c_void {
        self.props
            .get_pointer(IMAGE_PROP_DATA, 0)
            .unwrap_or(ptr::null_mut())
    }

    /// Read-only typed view. The returned view borrows `self`, so it cannot
    /// outlive the release in `Drop`.
    pub fn view<C: Component>(&self, spec: &ImageSpec) -> Option<ImageView<'_, C>> {
        // SAFETY: `data` points at pixel (bounds.x1, bounds.y1) with `row_bytes`
        // stride, per the OFX image property contract. The caller has checked
        // that `C` matches `spec.depth`.
        unsafe { ImageView::new(self.data() as *const C, spec.row_bytes, spec.bounds) }
    }

    pub fn writer<C: Component>(&self, spec: &ImageSpec) -> Option<RowWriter<C>> {
        unsafe { RowWriter::new(self.data() as *mut C, spec.row_bytes, spec.bounds) }
    }
}
