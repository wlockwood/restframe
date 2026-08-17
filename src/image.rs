//! Typed views over host-owned OFX image buffers, plus the sampling kernels.
//!
//! OFX hands us a raw pointer to the pixel at `(bounds.x1, bounds.y1)` and a
//! `rowBytes` stride that **may be negative** (bottom-up images). All indexing
//! goes through [`ImageView::row_ptr`] so that sign is handled in exactly one
//! place.
//!
//! Pixel-centre convention: pixel `(i, j)` occupies `[i, i+1) x [j, j+1)` and
//! its centre is `(i + 0.5, j + 0.5)`. Every sampler takes continuous
//! coordinates in that space.

use std::marker::PhantomData;

use crate::ofx::OfxRectI;

/// A pixel component type we can read from and write to an OFX buffer.
pub trait Component: Copy + Send + Sync + 'static {
    /// Normalise to `0.0..=1.0` (float buffers are passed through unclamped so
    /// scene-referred HDR data survives the round trip).
    fn to_f32(self) -> f32;
    fn from_f32(v: f32) -> Self;
}

impl Component for f32 {
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self
    }
    #[inline(always)]
    fn from_f32(v: f32) -> f32 {
        v
    }
}

impl Component for u8 {
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self as f32 * (1.0 / 255.0)
    }
    #[inline(always)]
    fn from_f32(v: f32) -> u8 {
        // `clamp` before the cast: a float->int cast of NaN/out-of-range in
        // Rust saturates, but clamping keeps rounding predictable.
        (v * 255.0 + 0.5).clamp(0.0, 255.0) as u8
    }
}

impl Component for u16 {
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self as f32 * (1.0 / 65535.0)
    }
    #[inline(always)]
    fn from_f32(v: f32) -> u16 {
        (v * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16
    }
}

/// We only ever render RGBA. `render.rs` rejects other layouts up front rather
/// than paying a per-pixel component-count branch.
pub const COMPS: usize = 4;

pub type Rgba = [f32; COMPS];

// ---------------------------------------------------------------------------
// Read-only view
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub struct ImageView<'a, C: Component> {
    base: *const C,
    /// Stride between rows measured in *components*, signed.
    row_stride: isize,
    pub bounds: OfxRectI,
    _life: PhantomData<&'a C>,
}

// SAFETY: an `ImageView` is a shared, read-only window onto a buffer the host
// owns for the duration of the render action. It has no interior mutability and
// the lifetime parameter ties it to the `Image` RAII guard that keeps the OFX
// handle alive, so sharing it across rayon workers is sound.
unsafe impl<C: Component> Send for ImageView<'_, C> {}
unsafe impl<C: Component> Sync for ImageView<'_, C> {}

impl<'a, C: Component> ImageView<'a, C> {
    /// # Safety
    /// `base` must point at the pixel `(bounds.x1, bounds.y1)` of a buffer with
    /// `row_bytes` stride and at least `COMPS` components per pixel, and must
    /// stay valid for `'a`.
    pub unsafe fn new(base: *const C, row_bytes: isize, bounds: OfxRectI) -> Option<Self> {
        let elem = std::mem::size_of::<C>() as isize;
        if base.is_null() || row_bytes % elem != 0 || bounds.is_empty() {
            return None;
        }
        Some(ImageView {
            base,
            row_stride: row_bytes / elem,
            bounds,
            _life: PhantomData,
        })
    }

    #[inline(always)]
    fn row_ptr(&self, y: i32) -> *const C {
        // SAFETY: callers clamp `y` into `bounds` first.
        unsafe {
            self.base
                .offset((y - self.bounds.y1) as isize * self.row_stride)
        }
    }

    /// Read a contiguous horizontal slice of components on scanline `y`.
    ///
    /// # Safety
    /// `y` and `[x1, x2]` must lie within `bounds`.
    #[inline(always)]
    pub unsafe fn row(&self, y: i32, x1: i32, x2: i32) -> &[C] {
        let p = self
            .base
            .offset((y - self.bounds.y1) as isize * self.row_stride)
            .offset((x1 - self.bounds.x1) as isize * COMPS as isize);
        std::slice::from_raw_parts(p, ((x2 - x1) as usize) * COMPS)
    }

    #[inline(always)]
    pub fn pixel(&self, x: i32, y: i32) -> Rgba {
        let p = unsafe { self.row_ptr(y).offset((x - self.bounds.x1) as isize * COMPS as isize) };
        // SAFETY: `x`/`y` are inside `bounds`; COMPS components are readable.
        unsafe { [(*p).to_f32(), (*p.add(1)).to_f32(), (*p.add(2)).to_f32(), (*p.add(3)).to_f32()] }
    }

    /// True when a full 2x2 bilinear footprint at `(sx, sy)` lies at least
    /// `inset` pixels inside the buffer.
    #[inline(always)]
    pub fn contains_footprint(&self, sx: f64, sy: f64, inset: f64) -> bool {
        let b = &self.bounds;
        sx >= b.x1 as f64 + 0.5 + inset
            && sy >= b.y1 as f64 + 0.5 + inset
            && sx <= b.x2 as f64 - 0.5 - inset
            && sy <= b.y2 as f64 - 0.5 - inset
    }

    /// Signed distance, in pixels, from `(sx, sy)` to the nearest buffer edge.
    /// Negative outside. Drives the analytic seam feather — no distance
    /// transform needed for the source-rectangle boundary.
    #[inline(always)]
    pub fn edge_distance(&self, sx: f64, sy: f64) -> f32 {
        let b = &self.bounds;
        let dx = (sx - b.x1 as f64).min(b.x2 as f64 - sx);
        let dy = (sy - b.y1 as f64).min(b.y2 as f64 - sy);
        dx.min(dy) as f32
    }

    /// Bilinear sample with edge clamping.
    ///
    /// Written as four `[f32; 4]` fetches combined with two lerps: LLVM turns
    /// the channel loops into single 128-bit `mulps`/`addps` pairs on SSE and
    /// the equivalent on NEON, so this is the SIMD path for the float format
    /// without any intrinsics or nightly features.
    // The indexed channel loop is deliberate: it keeps the four fetches in
    // lockstep over fixed-size arrays, which is what lets LLVM widen them. An
    // iterator chain over four separate arrays does not vectorise as reliably.
    #[allow(clippy::needless_range_loop)]
    #[inline]
    pub fn sample_bilinear(&self, sx: f64, sy: f64) -> Rgba {
        let fx = sx - 0.5;
        let fy = sy - 0.5;
        let x0 = fx.floor();
        let y0 = fy.floor();
        let u = (fx - x0) as f32;
        let v = (fy - y0) as f32;
        let (x0, y0) = (x0 as i32, y0 as i32);

        let b = &self.bounds;
        let xa = x0.clamp(b.x1, b.x2 - 1);
        let xb = (x0 + 1).clamp(b.x1, b.x2 - 1);
        let ya = y0.clamp(b.y1, b.y2 - 1);
        let yb = (y0 + 1).clamp(b.y1, b.y2 - 1);

        let p00 = self.pixel(xa, ya);
        let p10 = self.pixel(xb, ya);
        let p01 = self.pixel(xa, yb);
        let p11 = self.pixel(xb, yb);

        let mut out = [0.0f32; COMPS];
        for c in 0..COMPS {
            let top = p00[c] + (p10[c] - p00[c]) * u;
            let bot = p01[c] + (p11[c] - p01[c]) * u;
            out[c] = top + (bot - top) * v;
        }
        out
    }
}

/// Fixed-point bilinear for 8-bit buffers.
///
/// Weights are Q8 (`0..=256`), products accumulate in `u32` and the final
/// `>> 16` is exact, so the result matches the rounded float one and the
/// interpolation stays in the integer pipe.
///
/// **Not currently on the render path.** The warp kernels are generic over
/// [`Component`] and go through [`ImageView::sample_bilinear`] for every depth,
/// including `u8`. Routing 8-bit through here would save the four float lerps
/// but not the `u8 -> f32` conversion, because the accumulator, the ghost gate
/// and the seam blend are all `f32` — the win would be small and it would cost a
/// per-depth specialisation in five call sites. It is kept, and tested, as the
/// building block for an end-to-end integer path should 8-bit media ever matter
/// enough to justify one; Resolve works in float internally.
#[inline]
pub fn sample_bilinear_q8(img: &ImageView<'_, u8>, sx: f64, sy: f64) -> [u8; COMPS] {
    let fx = sx - 0.5;
    let fy = sy - 0.5;
    let x0f = fx.floor();
    let y0f = fy.floor();
    let u = (((fx - x0f) * 256.0) as u32).min(256);
    let v = (((fy - y0f) * 256.0) as u32).min(256);
    let (x0, y0) = (x0f as i32, y0f as i32);

    let b = &img.bounds;
    let xa = x0.clamp(b.x1, b.x2 - 1);
    let xb = (x0 + 1).clamp(b.x1, b.x2 - 1);
    let ya = y0.clamp(b.y1, b.y2 - 1);
    let yb = (y0 + 1).clamp(b.y1, b.y2 - 1);

    let w00 = (256 - u) * (256 - v);
    let w10 = u * (256 - v);
    let w01 = (256 - u) * v;
    let w11 = u * v;

    // SAFETY: all four coordinates are clamped into `bounds`.
    unsafe {
        let r = |x: i32, y: i32| -> *const u8 {
            img.row_ptr(y).offset((x - b.x1) as isize * COMPS as isize)
        };
        let (p00, p10, p01, p11) = (r(xa, ya), r(xb, ya), r(xa, yb), r(xb, yb));
        let mut out = [0u8; COMPS];
        for (c, o) in out.iter_mut().enumerate() {
            let acc = *p00.add(c) as u32 * w00
                + *p10.add(c) as u32 * w10
                + *p01.add(c) as u32 * w01
                + *p11.add(c) as u32 * w11;
            *o = ((acc + 32768) >> 16) as u8;
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Write side
// ---------------------------------------------------------------------------

/// Row-granular writer for the destination image.
///
/// Rayon workers each take a disjoint set of scanlines; handing out raw row
/// pointers is the only way to express "these `&mut [C]` slices are disjoint"
/// across a non-contiguous, possibly negatively-strided buffer.
#[derive(Clone, Copy)]
pub struct RowWriter<C: Component> {
    base: *mut C,
    row_stride: isize,
    pub bounds: OfxRectI,
    _ty: PhantomData<C>,
}

// SAFETY: every `row` call in this crate is issued from a loop that partitions
// scanlines across threads, so no two workers ever receive overlapping slices.
unsafe impl<C: Component> Send for RowWriter<C> {}
unsafe impl<C: Component> Sync for RowWriter<C> {}

impl<C: Component> RowWriter<C> {
    /// # Safety
    /// Same contract as [`ImageView::new`], for a writable buffer.
    pub unsafe fn new(base: *mut C, row_bytes: isize, bounds: OfxRectI) -> Option<Self> {
        let elem = std::mem::size_of::<C>() as isize;
        if base.is_null() || row_bytes % elem != 0 || bounds.is_empty() {
            return None;
        }
        Some(RowWriter {
            base,
            row_stride: row_bytes / elem,
            bounds,
            _ty: PhantomData,
        })
    }

    /// Borrow scanline `y` over `[x1, x2)`.
    ///
    /// # Safety
    /// The caller must guarantee that no other live borrow covers the same
    /// `(y, x)` range, and that `y`/`x1`/`x2` lie within `bounds`.
    // `&self -> &mut [C]` is the point of the type, not an oversight: handing
    // out provably-disjoint mutable scanlines from a shared handle is what lets
    // rayon partition the destination. The disjointness obligation is on the
    // caller, which is why this is `unsafe`.
    #[allow(clippy::mut_from_ref)]
    #[inline]
    pub unsafe fn row(&self, y: i32, x1: i32, x2: i32) -> &mut [C] {
        let p = self
            .base
            .offset((y - self.bounds.y1) as isize * self.row_stride)
            .offset((x1 - self.bounds.x1) as isize * COMPS as isize);
        std::slice::from_raw_parts_mut(p, ((x2 - x1) as usize) * COMPS)
    }
}

#[inline(always)]
pub fn store_rgba<C: Component>(dst: &mut [C], px: usize, v: &Rgba) {
    let o = px * COMPS;
    dst[o] = C::from_f32(v[0]);
    dst[o + 1] = C::from_f32(v[1]);
    dst[o + 2] = C::from_f32(v[2]);
    dst[o + 3] = C::from_f32(v[3]);
}

#[inline(always)]
pub fn lerp_rgba(a: &Rgba, b: &Rgba, t: f32) -> Rgba {
    let mut o = [0.0f32; COMPS];
    for c in 0..COMPS {
        o[c] = a[c] + (b[c] - a[c]) * t;
    }
    o
}

impl<'a> ImageView<'a, u8> {
    #[inline(always)]
    pub fn sample_bilinear_q8(&self, sx: f64, sy: f64) -> [u8; COMPS] {
        sample_bilinear_q8(self, sx, sy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bilinear_q8_matches_float() {
        let bounds = OfxRectI {
            x1: 0,
            y1: 0,
            x2: 4,
            y2: 4,
        };
        let mut data = [0u8; 4 * 4 * 4];
        for y in 0..4 {
            for x in 0..4 {
                let o = (y * 4 + x) * 4;
                data[o] = (x * 60) as u8;
                data[o + 1] = (y * 60) as u8;
                data[o + 2] = ((x + y) * 30) as u8;
                data[o + 3] = 255;
            }
        }
        let view = unsafe { ImageView::new(data.as_ptr(), 4 * 4, bounds) }.unwrap();

        for sy in [0.5, 1.25, 2.0, 2.75, 3.5] {
            for sx in [0.5, 1.25, 2.0, 2.75, 3.5] {
                let got_q8 = sample_bilinear_q8(&view, sx, sy);
                let got_f32 = view.sample_bilinear(sx, sy);
                for c in 0..4 {
                    let expected_u8 = u8::from_f32(got_f32[c]);
                    assert!(
                        (got_q8[c] as i32 - expected_u8 as i32).abs() <= 1,
                        "at ({sx}, {sy}) ch{c}: q8 {} vs float {}",
                        got_q8[c],
                        expected_u8
                    );
                }
            }
        }
    }
}
