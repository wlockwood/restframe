//! Photometric alignment: what exposure a frame was shot at, relative to another.
//!
//! ## Why the border needs this
//!
//! Every kernel in this crate assumes a pixel borrowed from frame `T-k` can be
//! dropped into frame `T`'s border as-is. On real footage it cannot. A phone's
//! auto-exposure re-meters continuously, and on high-contrast material it moves
//! fast: measured on handheld fireworks, frames four apart differ by a factor of
//! **11** in overall level. Pasting that into a border produces a band that is
//! simply the wrong brightness, and no amount of feathering at the seam fixes
//! it — feathering only decides how gradually the wrong answer arrives.
//!
//! The fix is to measure the relationship and undo it.
//!
//! ## The model
//!
//! Over the region where two frames see the same scene, one is the other scaled
//! by a per-channel constant:
//!
//! ```text
//!   L_b = g_c * L_a        (c = R, G, B, in *linear light*)
//! ```
//!
//! Per-channel rather than one scalar because auto-white-balance moves
//! independently of exposure; a single gain leaves a colour cast behind.
//!
//! **In linear light** is the part that is easy to get wrong. Camera output is
//! gamma-encoded, and a gain in linear light is not a gain in encoded values —
//! doubling the light does not double the code value. Estimating a ratio on
//! encoded pixels fits a model the data does not follow, which is why it
//! recovers only part of the error. [`TransferFn`] decodes to linear first.
//!
//! ## Estimating it
//!
//! Per-pixel ratios are taken in log space and reduced with a **median**, which
//! survives up to half the samples being wrong. That matters here: fireworks put
//! bright transient objects in the overlap, and those pixels are not related by
//! the exposure ratio at all. Samples are rejected when either frame is near
//! black (ratios of noise) or near clipping (a clipped pixel understates the
//! ratio, and clipping is exactly what a big exposure change causes).
//!
//! ## Why links are consecutive
//!
//! Same argument as [`crate::trajectory`], for the same reason. Adjacent frames
//! overlap almost completely, so the estimate is well conditioned; frames twelve
//! apart may share very little, and during a fast pan the direct estimate is
//! computed from a sliver. Gains compose by multiplication, so a chain of
//! consecutive ratios reaches any baseline, and [`PhotoTrajectory`] caches them
//! per footage exactly as the geometric links are cached.

use std::collections::HashMap;

use rayon::prelude::*;

use crate::image::{Component, ImageView, Rgba};
use crate::math::{v2, Mat3};
use crate::trajectory::FrameIx;

/// Opto-electronic transfer function of the material being processed.
///
/// Pick the one the *buffer* is in, not the one the display expects: an OFX
/// float clip is usually already linear, an 8-bit clip usually is not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransferFn {
    /// Already linear — scene-referred float. Decode and encode are identity.
    Linear,
    /// ITU-R BT.709 camera OETF. The right default for camera-originated video.
    Bt709,
    /// sRGB. Close to BT.709 but with a different toe; correct for stills.
    Srgb,
}

impl TransferFn {
    /// Encoded code value -> linear light.
    #[inline]
    pub fn decode(self, v: f32) -> f32 {
        match self {
            TransferFn::Linear => v,
            // Negatives are mirrored rather than clamped so the round trip stays
            // monotonic either side of zero; float buffers can legitimately hold
            // small negative values after a colour transform.
            TransferFn::Bt709 => {
                let s = v.signum();
                let a = v.abs();
                s * if a < 0.081 {
                    a / 4.5
                } else {
                    ((a + 0.099) / 1.099).powf(1.0 / 0.45)
                }
            }
            TransferFn::Srgb => {
                let s = v.signum();
                let a = v.abs();
                s * if a <= 0.04045 {
                    a / 12.92
                } else {
                    ((a + 0.055) / 1.055).powf(2.4)
                }
            }
        }
    }

    /// Linear light -> encoded code value.
    #[inline]
    pub fn encode(self, l: f32) -> f32 {
        match self {
            TransferFn::Linear => l,
            TransferFn::Bt709 => {
                let s = l.signum();
                let a = l.abs();
                s * if a < 0.018 {
                    a * 4.5
                } else {
                    1.099 * a.powf(0.45) - 0.099
                }
            }
            TransferFn::Srgb => {
                let s = l.signum();
                let a = l.abs();
                s * if a <= 0.0031308 {
                    a * 12.92
                } else {
                    1.055 * a.powf(1.0 / 2.4) - 0.055
                }
            }
        }
    }
}

/// The exposure relationship between one frame and the next.
///
/// `gain` takes *this* frame's linear values into the next frame's.
#[derive(Clone, Copy, Debug)]
pub struct PhotoLink {
    pub gain: [f32; 3],
    /// `0..1`. Falls with the sample count and with the spread of the ratios.
    pub confidence: f32,
}

impl PhotoLink {
    pub const IDENTITY: PhotoLink = PhotoLink {
        gain: [1.0; 3],
        confidence: 1.0,
    };

    /// A pair we could not measure. Unit gain is the least-wrong guess; the zero
    /// confidence marks any chain through it as unusable.
    pub const UNKNOWN: PhotoLink = PhotoLink {
        gain: [1.0; 3],
        confidence: 0.0,
    };
}

/// A composed exposure path between two frames.
#[derive(Clone, Copy, Debug)]
pub struct PhotoChain {
    pub gain: [f32; 3],
    /// Product of the link confidences. Honest, but it decays fast: over a long
    /// chain of merely-decent links it approaches zero even when the composed
    /// gain is good. Gate on [`PhotoChain::min_confidence`] instead.
    pub confidence: f32,
    /// Confidence of the *weakest* link on the path. This is the useful gate:
    /// it answers "was any step of this a guess?" without punishing length.
    pub min_confidence: f32,
    pub hops: u32,
}

impl PhotoChain {
    pub const IDENTITY: PhotoChain = PhotoChain {
        gain: [1.0; 3],
        confidence: 1.0,
        min_confidence: 1.0,
        hops: 0,
    };

    /// True when this chain is close enough to unit gain to skip the work.
    #[inline]
    pub fn is_negligible(&self) -> bool {
        self.gain
            .iter()
            .all(|g| (g - 1.0).abs() < 1e-3)
    }

    /// Largest per-channel correction, as a factor `>= 1`. Useful for gating: a
    /// 10x correction is a sign the two frames should not be mixed at all.
    #[inline]
    pub fn magnitude(&self) -> f32 {
        self.gain
            .iter()
            .fold(1.0f32, |m, &g| m.max(if g > 0.0 { g.max(1.0 / g) } else { f32::INFINITY }))
    }

    /// Correct an encoded colour into the target frame's exposure.
    ///
    /// Alpha is passed through: it is coverage, not light.
    #[inline]
    pub fn apply(&self, c: &Rgba, tf: TransferFn) -> Rgba {
        if self.is_negligible() {
            return *c;
        }
        let mut out = [0.0f32; 4];
        for i in 0..3 {
            out[i] = tf.encode(tf.decode(c[i]) * self.gain[i]);
        }
        out[3] = c[3];
        out
    }
}

/// A chain plus the transfer function to apply it in — what a kernel needs to
/// put a borrowed pixel into the exposure of the frame being rendered.
#[derive(Clone, Copy, Debug)]
pub struct Correction {
    pub chain: PhotoChain,
    pub tf: TransferFn,
}

impl Correction {
    /// Leave colours exactly as they are.
    pub const NONE: Correction = Correction {
        chain: PhotoChain::IDENTITY,
        tf: TransferFn::Linear,
    };

    pub fn new(chain: PhotoChain, tf: TransferFn) -> Correction {
        Correction { chain, tf }
    }

    #[inline]
    pub fn is_noop(&self) -> bool {
        self.chain.is_negligible()
    }

    #[inline]
    pub fn apply(&self, c: &Rgba) -> Rgba {
        self.chain.apply(c, self.tf)
    }
}

/// Tuning for [`estimate_gain`].
#[derive(Clone, Copy, Debug)]
pub struct GainOpts {
    /// Sample every `stride`-th pixel on every `stride`-th row.
    pub stride: usize,
    /// Reject samples at or below this *encoded* value: ratios of noise.
    pub floor: f32,
    /// Reject samples at or above this *encoded* value: clipped pixels
    /// understate the ratio, and a big exposure change is what causes clipping.
    pub ceiling: f32,
    /// Below this many usable samples a channel is not measured.
    pub min_samples: usize,
}

impl Default for GainOpts {
    fn default() -> Self {
        GainOpts {
            stride: 3,
            floor: 0.02,
            ceiling: 0.94,
            min_samples: 256,
        }
    }
}

/// What the fit looked like, for validation and for choosing a model.
#[derive(Clone, Copy, Debug)]
pub struct GainFit {
    pub link: PhotoLink,
    /// Usable samples per channel.
    pub samples: [usize; 3],
    /// Median absolute deviation of the log-ratios, per channel. This is the
    /// residual the gain model could not explain: near zero means a pure gain
    /// describes the pair, large means it does not and something nonlinear is
    /// going on.
    pub mad: [f32; 3],
}

/// Estimate the per-channel gain taking `a`'s exposure to `b`'s.
///
/// `a_to_b` maps `a`'s source pixels into `b`'s, i.e. the same `W(a -> b)` the
/// geometric trajectory stores, so the two frames are compared where they
/// actually see the same scene.
///
/// Returns `None` when the frames overlap too little to measure.
pub fn estimate_gain<C: Component>(
    a: &ImageView<'_, C>,
    b: &ImageView<'_, C>,
    a_to_b: Mat3,
    tf: TransferFn,
    opts: &GainOpts,
) -> Option<GainFit> {
    let stride = opts.stride.max(1) as i32;

    // Log-ratios per channel. Log space so the median is a geometric median of
    // ratios, and so a 2x and a 0.5x error weigh the same.
    //
    // Gathered per scanline in parallel: this runs once per contributing frame
    // on the render path, and at a useful stride it is a few hundred thousand
    // transforms and bilinear taps — enough to show up next to the warp itself
    // if left serial.
    let rows: Vec<i32> = (a.bounds.y1..a.bounds.y2)
        .step_by(stride as usize)
        .collect();

    let gathered: Vec<(usize, [Vec<f32>; 3])> = rows
        .par_iter()
        .map(|&y| {
            let mut local: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            let mut tried = 0usize;
            let mut x = a.bounds.x1;
            while x < a.bounds.x2 {
                tried += 1;
                let p = a_to_b.transform_point(v2(x as f64 + 0.5, y as f64 + 0.5));
                if b.contains_footprint(p.x, p.y, 0.0) {
                    let ca = a.pixel(x, y);
                    let cb = b.sample_bilinear(p.x, p.y);
                    for (c, slot) in local.iter_mut().enumerate() {
                        let (va, vb) = (ca[c], cb[c]);
                        if va <= opts.floor || va >= opts.ceiling {
                            continue;
                        }
                        if vb <= opts.floor || vb >= opts.ceiling {
                            continue;
                        }
                        let (la, lb) = (tf.decode(va), tf.decode(vb));
                        if la > 0.0 && lb > 0.0 {
                            slot.push(lb.ln() - la.ln());
                        }
                    }
                }
                x += stride;
            }
            (tried, local)
        })
        .collect();

    let attempted: usize = gathered.iter().map(|(t, _)| t).sum();
    let mut logs: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for (c, dst) in logs.iter_mut().enumerate() {
        dst.reserve(gathered.iter().map(|(_, l)| l[c].len()).sum());
        for (_, l) in gathered.iter() {
            dst.extend_from_slice(&l[c]);
        }
    }

    let fits: Vec<(usize, f32, f32, bool)> = logs
        .par_iter_mut()
        .map(|ch| {
            let n = ch.len();
            if n < opts.min_samples {
                return (n, 1.0, 0.0, false);
            }
            let med = median(ch);
            // Spread about the median, in the same log units.
            let mut dev: Vec<f32> = ch.iter().map(|v| (v - med).abs()).collect();
            (n, med.exp(), median(&mut dev), true)
        })
        .collect();

    let mut gain = [1.0f32; 3];
    let mut samples = [0usize; 3];
    let mut mad = [0.0f32; 3];
    let mut measured = 0;
    for (c, (n, g, m, ok)) in fits.into_iter().enumerate() {
        samples[c] = n;
        gain[c] = g;
        mad[c] = m;
        if ok {
            measured += 1;
        }
    }

    if measured == 0 {
        return None;
    }

    // Channels that could not be measured (a blown or empty channel) borrow the
    // mean of the ones that could, rather than silently staying at 1.0 and
    // introducing a colour cast of their own.
    let mean_measured: f32 = (0..3)
        .filter(|&c| samples[c] >= opts.min_samples)
        .map(|c| gain[c])
        .sum::<f32>()
        / measured as f32;
    for c in 0..3 {
        if samples[c] < opts.min_samples {
            gain[c] = mean_measured;
        }
    }

    // Confidence: how much of the frame contributed, and how tightly the ratios
    // agreed. A MAD of 0.15 in log space is ~16% spread, which is about where a
    // pure gain stops describing the pair.
    //
    // Coverage is the fraction of *sampled positions* that yielded a usable
    // pair, so it falls both when the frames barely overlap and when most of
    // the overlap is crushed or clipped — the two ways this estimate goes thin.
    let worst_mad = mad.iter().copied().fold(0.0f32, f32::max);
    let n = samples.iter().copied().max().unwrap_or(0) as f32;
    let coverage = if attempted == 0 {
        0.0
    } else {
        (n / attempted as f32).min(1.0)
    };
    let agreement = (-worst_mad / 0.15).exp();
    let confidence = (coverage * agreement).clamp(0.0, 1.0);

    Some(GainFit {
        link: PhotoLink { gain, confidence },
        samples,
        mad,
    })
}

/// Pick the frame in `lo..=hi` whose exposure sits in the middle of the run.
///
/// Normalising a run to one exposure means correcting every other frame to it,
/// and the size of the worst correction depends entirely on which frame is
/// chosen. Over a monotonic auto-exposure ramp — the common case, and what a
/// long pan into changing light produces — anchoring at either end needs a
/// correction as large as the *whole* range of the ramp, which is where gains of
/// 30x come from. Anchoring at the middle needs at most half of it, in stops.
///
/// This is deliberately independent of the geometric anchor: where the canvas
/// sits and which exposure it is expressed in are unrelated choices, and the
/// best answer for each is different.
///
/// Returns `lo` when the run cannot be measured, which is the old behaviour.
pub fn median_exposure_reference(
    traj: &PhotoTrajectory,
    lo: FrameIx,
    hi: FrameIx,
) -> FrameIx {
    if hi <= lo {
        return lo;
    }
    // Log-exposure of each frame relative to `lo`, averaged over channels.
    let mut levels: Vec<(FrameIx, f32)> = Vec::new();
    for n in lo..=hi {
        let Some(c) = traj.chain(lo, n) else { continue };
        let mean_log = c
            .gain
            .iter()
            .map(|g| if *g > 0.0 { g.ln() } else { 0.0 })
            .sum::<f32>()
            / 3.0;
        if mean_log.is_finite() {
            levels.push((n, mean_log));
        }
    }
    if levels.is_empty() {
        return lo;
    }

    let mut vals: Vec<f32> = levels.iter().map(|(_, v)| *v).collect();
    let mid = median(&mut vals);

    levels
        .iter()
        .min_by(|a, b| {
            (a.1 - mid)
                .abs()
                .partial_cmp(&(b.1 - mid).abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map_or(lo, |(n, _)| *n)
}

fn median(v: &mut [f32]) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    let mid = v.len() / 2;
    v.select_nth_unstable_by(mid, |x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    v[mid]
}

/// Bounded cache of consecutive-frame exposure links.
///
/// Keyed the same way as [`crate::trajectory::Trajectory`]: `links[n]` is the
/// gain from frame `n` to frame `n + 1`.
pub struct PhotoTrajectory {
    links: HashMap<FrameIx, PhotoLink>,
    capacity: usize,
}

impl Default for PhotoTrajectory {
    fn default() -> Self {
        PhotoTrajectory::new(8192)
    }
}

impl PhotoTrajectory {
    pub fn new(capacity: usize) -> PhotoTrajectory {
        PhotoTrajectory {
            links: HashMap::new(),
            capacity: capacity.max(64),
        }
    }

    pub fn len(&self) -> usize {
        self.links.len()
    }

    pub fn is_empty(&self) -> bool {
        self.links.is_empty()
    }

    pub fn clear(&mut self) {
        self.links.clear();
    }

    pub fn has(&self, n: FrameIx) -> bool {
        self.links.contains_key(&n)
    }

    pub fn usable(&self, n: FrameIx) -> bool {
        self.links.get(&n).is_some_and(|l| l.confidence > 0.0)
    }

    pub fn insert(&mut self, n: FrameIx, link: PhotoLink, near: FrameIx) {
        if self.links.len() >= self.capacity && !self.links.contains_key(&n) {
            if let Some(v) = self.links.keys().copied().max_by_key(|k| (k - near).abs()) {
                self.links.remove(&v);
            }
        }
        self.links.insert(n, link);
    }

    /// Compose the gain taking frame `from`'s exposure to frame `to`'s.
    ///
    /// Returns `None` if any link on the path is missing or unusable, so the
    /// caller can decline to mix the frames rather than mixing them wrong.
    pub fn chain(&self, from: FrameIx, to: FrameIx) -> Option<PhotoChain> {
        if from == to {
            return Some(PhotoChain::IDENTITY);
        }
        let mut gain = [1.0f32; 3];
        let mut confidence = 1.0f32;
        let mut min_confidence = 1.0f32;
        let mut hops = 0u32;

        if to > from {
            for n in from..to {
                let l = self.links.get(&n).filter(|l| l.confidence > 0.0)?;
                for (g, lg) in gain.iter_mut().zip(l.gain.iter()) {
                    *g *= lg;
                }
                confidence *= l.confidence;
                min_confidence = min_confidence.min(l.confidence);
                hops += 1;
            }
        } else {
            // Walking back down the same links, inverted.
            for n in (to..from).rev() {
                let l = self.links.get(&n).filter(|l| l.confidence > 0.0)?;
                for (g, lg) in gain.iter_mut().zip(l.gain.iter()) {
                    if lg.abs() < 1e-9 {
                        return None;
                    }
                    *g /= lg;
                }
                confidence *= l.confidence;
                min_confidence = min_confidence.min(l.confidence);
                hops += 1;
            }
        }

        Some(PhotoChain {
            gain,
            confidence,
            min_confidence,
            hops,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ofx::OfxRectI;

    const W: usize = 64;
    const H: usize = 48;

    fn rect() -> OfxRectI {
        OfxRectI {
            x1: 0,
            y1: 0,
            x2: W as i32,
            y2: H as i32,
        }
    }

    fn view(d: &[f32]) -> ImageView<'_, f32> {
        unsafe { ImageView::new(d.as_ptr(), (W * 4 * 4) as isize, rect()) }.unwrap()
    }

    /// A deterministic mid-tone ramp, encoded.
    fn ramp(tf: TransferFn) -> Vec<f32> {
        let mut d = vec![0.0f32; W * H * 4];
        for y in 0..H {
            for x in 0..W {
                let o = (y * W + x) * 4;
                // Linear values spread across the usable range, per channel.
                let l = 0.05 + 0.35 * (x as f32 / W as f32) + 0.2 * (y as f32 / H as f32);
                d[o] = tf.encode(l);
                d[o + 1] = tf.encode(l * 0.8);
                d[o + 2] = tf.encode(l * 0.6);
                d[o + 3] = 1.0;
            }
        }
        d
    }

    /// Apply a linear-light gain to an encoded buffer.
    fn gained(src: &[f32], g: [f32; 3], tf: TransferFn) -> Vec<f32> {
        let mut d = src.to_vec();
        for px in d.chunks_mut(4) {
            for c in 0..3 {
                px[c] = tf.encode(tf.decode(px[c]) * g[c]);
            }
        }
        d
    }

    #[test]
    fn transfer_round_trips() {
        for tf in [TransferFn::Linear, TransferFn::Bt709, TransferFn::Srgb] {
            for v in [0.0f32, 0.01, 0.05, 0.2, 0.5, 0.9, 1.0, 1.7] {
                let r = tf.encode(tf.decode(v));
                assert!((r - v).abs() < 1e-4, "{tf:?} round trip at {v}: got {r}");
            }
        }
    }

    #[test]
    fn recovers_a_known_per_channel_gain() {
        let tf = TransferFn::Bt709;
        let a = ramp(tf);
        let truth = [1.8f32, 1.5, 1.2];
        let b = gained(&a, truth, tf);

        let fit = estimate_gain(
            &view(&a),
            &view(&b),
            Mat3::IDENTITY,
            tf,
            &GainOpts {
                min_samples: 64,
                ..Default::default()
            },
        )
        .unwrap();

        for c in 0..3 {
            assert!(
                (fit.link.gain[c] / truth[c] - 1.0).abs() < 0.02,
                "channel {c}: got {} want {}",
                fit.link.gain[c],
                truth[c]
            );
        }
        // A pure gain explains the pair exactly, so the residual is ~0.
        assert!(fit.mad.iter().all(|&m| m < 0.01), "mad {:?}", fit.mad);
        assert!(fit.link.confidence > 0.8);
    }

    #[test]
    fn estimating_on_encoded_values_would_have_been_wrong() {
        // The point of decoding to linear: the same gain measured naively on
        // encoded values lands somewhere else entirely.
        let tf = TransferFn::Bt709;
        let a = ramp(tf);
        let truth = [2.0f32, 2.0, 2.0];
        let b = gained(&a, truth, tf);

        let linear_fit =
            estimate_gain(&view(&a), &view(&b), Mat3::IDENTITY, tf, &GainOpts { min_samples: 64, ..Default::default() })
                .unwrap();
        let naive_fit = estimate_gain(
            &view(&a),
            &view(&b),
            Mat3::IDENTITY,
            TransferFn::Linear,
            &GainOpts { min_samples: 64, ..Default::default() },
        )
        .unwrap();

        assert!((linear_fit.link.gain[0] - 2.0).abs() < 0.05);
        // Treating encoded values as linear finds ~1.4x for a true 2x.
        assert!(
            naive_fit.link.gain[0] < 1.7,
            "naive gain {} should undershoot",
            naive_fit.link.gain[0]
        );
    }

    #[test]
    fn median_survives_transient_bright_objects() {
        let tf = TransferFn::Bt709;
        let a = ramp(tf);
        let truth = [1.6f32, 1.6, 1.6];
        let mut b = gained(&a, truth, tf);

        // 30% of the frame is a moving object unrelated to the exposure ratio.
        for y in 0..H {
            for x in 0..W {
                if (x * 7 + y * 13) % 10 < 3 {
                    let o = (y * W + x) * 4;
                    b[o] = 0.7;
                    b[o + 1] = 0.35;
                    b[o + 2] = 0.5;
                }
            }
        }

        let fit = estimate_gain(
            &view(&a),
            &view(&b),
            Mat3::IDENTITY,
            tf,
            &GainOpts { min_samples: 64, ..Default::default() },
        )
        .unwrap();
        assert!(
            (fit.link.gain[0] / 1.6 - 1.0).abs() < 0.05,
            "gain {} corrupted by outliers",
            fit.link.gain[0]
        );
        // The outliers do show up as spread, which is what confidence reads.
        assert!(fit.mad[0] > 0.0);
    }

    #[test]
    fn clipped_pixels_are_rejected() {
        let tf = TransferFn::Bt709;
        let a = ramp(tf);
        let truth = [3.0f32, 3.0, 3.0];
        // A 3x gain drives much of the frame into clipping; clamp like a real
        // camera would, then check the estimate is not dragged down by it.
        let mut b = gained(&a, truth, tf);
        for v in b.chunks_mut(4) {
            for c in 0..3 {
                v[c] = v[c].min(1.0);
            }
        }

        let fit = estimate_gain(
            &view(&a),
            &view(&b),
            Mat3::IDENTITY,
            tf,
            &GainOpts { min_samples: 32, ..Default::default() },
        )
        .unwrap();
        assert!(
            fit.link.gain[0] > 2.7,
            "clipping dragged the estimate to {}",
            fit.link.gain[0]
        );
    }

    #[test]
    fn apply_undoes_the_measured_gain() {
        let tf = TransferFn::Bt709;
        let a = ramp(tf);
        let truth = [1.7f32, 1.3, 0.8];
        let b = gained(&a, truth, tf);

        let fit = estimate_gain(&view(&a), &view(&b), Mat3::IDENTITY, tf, &GainOpts { min_samples: 64, ..Default::default() }).unwrap();

        // Correcting b back by the inverse chain should land on a.
        let mut traj = PhotoTrajectory::new(64);
        traj.insert(0, fit.link, 0);
        let back = traj.chain(1, 0).unwrap();

        for i in (0..a.len()).step_by(4 * 37) {
            let src = [b[i], b[i + 1], b[i + 2], b[i + 3]];
            let got = back.apply(&src, tf);
            for c in 0..3 {
                assert!(
                    (got[c] - a[i + c]).abs() < 0.01,
                    "px {i} ch {c}: corrected {} vs original {}",
                    got[c],
                    a[i + c]
                );
            }
        }
    }

    #[test]
    fn chain_composes_and_inverts() {
        let mut t = PhotoTrajectory::new(64);
        for n in 0..4 {
            t.insert(
                n,
                PhotoLink {
                    gain: [1.2, 1.1, 1.05],
                    confidence: 0.9,
                },
                0,
            );
        }
        let up = t.chain(0, 3).unwrap();
        assert!((up.gain[0] - 1.2f32.powi(3)).abs() < 1e-5);
        assert_eq!(up.hops, 3);

        let down = t.chain(3, 0).unwrap();
        assert!((down.gain[0] - 1.0 / 1.2f32.powi(3)).abs() < 1e-5);

        // Alpha is coverage, not light: it must survive untouched.
        let c = up.apply(&[0.3, 0.3, 0.3, 0.42], TransferFn::Bt709);
        assert_eq!(c[3], 0.42);
    }

    #[test]
    fn min_confidence_survives_a_long_chain_of_decent_links() {
        let mut t = PhotoTrajectory::new(64);
        for n in 0..10 {
            let conf = if n == 4 { 0.2 } else { 0.9 };
            t.insert(n, PhotoLink { gain: [1.01; 3], confidence: conf }, 0);
        }
        let c = t.chain(0, 10).unwrap();
        // The product has collapsed and is useless as a gate...
        assert!(c.confidence < 0.1, "product {}", c.confidence);
        // ...while the weakest link is still legible, and names the bad step.
        assert!((c.min_confidence - 0.2).abs() < 1e-6);
    }

    #[test]
    fn correction_none_is_a_true_noop() {
        let c = [0.3f32, 0.55, 0.9, 0.5];
        assert_eq!(Correction::NONE.apply(&c), c);
        assert!(Correction::NONE.is_noop());
    }

    #[test]
    fn median_reference_halves_the_worst_correction() {
        // A monotonic ramp: each frame is 1.4x the last, over 10 frames, so the
        // run spans 1.4^10 = ~29x end to end — the shape this footage has.
        let mut t = PhotoTrajectory::new(64);
        for n in 0..10 {
            t.insert(n, PhotoLink { gain: [1.4; 3], confidence: 0.8 }, 0);
        }

        let worst_from = |r: FrameIx| -> f32 {
            (0..=10)
                .filter_map(|n| t.chain(n, r))
                .map(|c| c.magnitude())
                .fold(1.0f32, f32::max)
        };

        let end_anchored = worst_from(0);
        let mid = median_exposure_reference(&t, 0, 10);
        let mid_anchored = worst_from(mid);

        assert_eq!(mid, 5, "median of a linear ramp is its midpoint");
        assert!(end_anchored > 28.0, "end anchored worst {end_anchored}");
        // Half the ramp, in stops: sqrt(29) is about 5.4.
        assert!(
            mid_anchored < 6.0,
            "mid anchored worst {mid_anchored} should be ~sqrt of {end_anchored}"
        );
    }

    #[test]
    fn median_reference_falls_back_when_unmeasurable() {
        let t = PhotoTrajectory::new(64);
        assert_eq!(median_exposure_reference(&t, 7, 20), 7);
        assert_eq!(median_exposure_reference(&t, 3, 3), 3);
    }

    #[test]
    fn a_dead_link_breaks_the_chain() {
        let mut t = PhotoTrajectory::new(64);
        t.insert(0, PhotoLink::IDENTITY, 0);
        t.insert(1, PhotoLink::UNKNOWN, 0);
        t.insert(2, PhotoLink::IDENTITY, 0);
        assert!(t.chain(0, 1).is_some());
        assert!(t.chain(0, 3).is_none());
        assert!(t.chain(3, 0).is_none());
    }

    #[test]
    fn no_overlap_is_not_a_measurement() {
        let tf = TransferFn::Bt709;
        let a = ramp(tf);
        let b = ramp(tf);
        // Push b entirely off the side of a.
        let far = Mat3::translation(10_000.0, 0.0);
        assert!(estimate_gain(&view(&a), &view(&b), far, tf, &GainOpts::default()).is_none());
    }
}
