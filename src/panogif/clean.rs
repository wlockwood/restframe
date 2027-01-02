use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use rayon::prelude::*;

use crate::{
    engine::pipeline::FrameBuffer,
    image::{lerp_rgba, store_rgba, Component, ImageView, Rgba, RowWriter},
    math::{v2, Vec2},
    ofx::OfxRectI,
    photometric::{Correction, PhotoChain, TransferFn},
    solver::CameraPath,
    viewer,
};

use super::{FrameRects, ProjectedPlan, NO_WRITER};

const TILE: usize = 256;
const MAX_SAMPLES: usize = 31;
const SOURCE_CACHE_BYTES: usize = 192 << 20;
/// Parts of the canvas that are in view only briefly get more samples, so that
/// a subject who stops there can be told apart from the background.
const ENOUGH_SAMPLES: usize = 5;
const MAX_EXTRA: usize = 64;
const EXTRA_CACHE_BYTES: usize = 192 << 20;
const MASK_CACHE_BYTES: usize = 96 << 20;
/// The camera has been elsewhere if nothing was seen for this many seconds.
const AWAY: f32 = 3.0;
/// Samples that can outvote one where a subject was missed.
const FEWEST_SAMPLES: usize = 3;
/// Where more of the picture than this seems to move, the camera path does not
/// fit there, and that says nothing about a subject.
const MOST_MOVING: f64 = 0.7;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CanvasMode {
    #[default]
    FirstWriter,
    Medoid,
    MotionMasked,
    Ml,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LiveCompositeMode {
    #[default]
    FullBox,
    FeatheredBox,
    SubjectCutout,
    SubjectPlusViewfinder,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Diagnostic {
    #[default]
    None,
    Tracks,
    ForegroundMatte,
    SeamDiff,
}

/// A probability mask aligned with the full source image. The grid may be lower resolution.
#[derive(Clone, Debug)]
pub struct ForegroundMask {
    w: usize,
    h: usize,
    pixels: Arc<[u8]>,
}

impl ForegroundMask {
    pub fn new(w: usize, h: usize, pixels: Vec<f32>) -> Option<Self> {
        if w == 0 || h == 0 || w.checked_mul(h)? != pixels.len() {
            return None;
        }
        Some(Self {
            w,
            h,
            pixels: pixels
                .into_iter()
                .map(|p| (255.0 * p.clamp(0.0, 1.0)).round() as u8)
                .collect(),
        })
    }

    pub(super) fn motion(bounds: OfxRectI, inliers: &[(f32, f32)], outliers: &[(f32, f32)]) -> Option<Self> {
        if outliers.is_empty() {
            return None;
        }
        let (sw, sh) = (bounds.width() as f32, bounds.height() as f32);
        let stride = (sw.max(sh) / 112.0).max(1.0);
        let (w, h) = ((sw / stride).ceil() as usize, (sh / stride).ceil() as usize);
        let grid = |(x, y): (f32, f32)| {
            (
                (x - bounds.x1 as f32) * w as f32 / sw - 0.5,
                (y - bounds.y1 as f32) * h as f32 / sh - 0.5,
            )
        };
        let splat = |points: &[(f32, f32)], radius: f32| {
            let mut data = vec![0.0f32; w * h];
            for &(x, y) in points {
                if !x.is_finite() || !y.is_finite() {
                    continue;
                }
                let (x, y) = grid((x, y));
                let x0 = ((x - radius).floor() as i32).clamp(0, w as i32);
                let y0 = ((y - radius).floor() as i32).clamp(0, h as i32);
                let x1 = ((x + radius).ceil() as i32).clamp(0, w as i32);
                let y1 = ((y + radius).ceil() as i32).clamp(0, h as i32);
                for iy in y0..y1 {
                    for ix in x0..x1 {
                        let d2 = (ix as f32 - x).powi(2) + (iy as f32 - y).powi(2);
                        let p = (1.26 * (-5.0 * d2 / radius.powi(2)).exp() - 0.1).clamp(0.0, 1.0);
                        let cell = &mut data[iy as usize * w + ix as usize];
                        *cell = cell.max(p);
                    }
                }
            }
            data
        };
        let radius = (w.max(h) as f32 * 0.085).clamp(3.0, 10.0);
        let fg = splat(outliers, radius);
        let bg = splat(inliers, radius * 0.7);
        let raw: Vec<_> = fg
            .into_iter()
            .zip(bg)
            .map(|(f, b)| f * (1.0 - 0.85 * b))
            .collect();
        let morph = |data: &[f32], dilate: bool| {
            (0..w * h)
                .map(|i| {
                    let (x, y) = (i % w, i / w);
                    let mut p = data[i];
                    for ny in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                        for nx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                            p = if dilate {
                                p.max(data[ny * w + nx])
                            } else {
                                p.min(data[ny * w + nx])
                            };
                        }
                    }
                    p
                })
                .collect::<Vec<_>>()
        };
        let expanded = morph(&raw, true);
        let closed = morph(&expanded, false);
        Self::new(w, h, morph(&closed, true))
    }

    /// Everything that either mask covers, at the resolution of this one.
    fn with(&self, other: &Self) -> Self {
        let grid = OfxRectI { x1: 0, y1: 0, x2: self.w as i32, y2: self.h as i32 };
        let pixels: Vec<_> = (0..self.w * self.h)
            .into_par_iter()
            .map(|k| {
                let p = v2((k % self.w) as f64 + 0.5, (k / self.w) as f64 + 0.5);
                self.pixels[k].max((other.at(p, grid) * 255.0).round() as u8)
            })
            .collect();
        Self { w: self.w, h: self.h, pixels: pixels.into() }
    }

    /// How much of the picture it covers.
    fn share(&self) -> f64 {
        self.pixels.iter().filter(|&&p| p >= 128).count() as f64 / self.pixels.len() as f64
    }

    fn bounded(self, pixels: usize) -> Self {
        if self.pixels.len() <= pixels {
            return self;
        }
        let scale = (pixels as f64 / self.pixels.len() as f64).sqrt();
        let w = ((self.w as f64 * scale) as usize).clamp(1, pixels);
        let h = ((self.h as f64 * scale) as usize).clamp(1, pixels / w);
        let grid = OfxRectI {
            x1: 0,
            y1: 0,
            x2: w as i32,
            y2: h as i32,
        };
        let sampled: Vec<_> = (0..w * h)
            .map(|k| {
                let x = (k % w) as f64 + 0.5;
                let y = (k / w) as f64 + 0.5;
                (self.at(Vec2 { x, y }, grid) * 255.0).round() as u8
            })
            .collect();
        Self {
            w,
            h,
            pixels: sampled.into(),
        }
    }

    #[inline]
    pub(super) fn at(&self, point: Vec2, bounds: OfxRectI) -> f32 {
        let x = ((point.x - f64::from(bounds.x1)) * self.w as f64 / f64::from(bounds.width())
            - 0.5)
            .clamp(0.0, (self.w - 1) as f64);
        let y = ((point.y - f64::from(bounds.y1)) * self.h as f64 / f64::from(bounds.height())
            - 0.5)
            .clamp(0.0, (self.h - 1) as f64);
        let (ix, iy) = (x.floor() as usize, y.floor() as usize);
        let (jx, jy) = ((ix + 1).min(self.w - 1), (iy + 1).min(self.h - 1));
        let (tx, ty) = ((x - ix as f64) as f32, (y - iy as f64) as f32);
        let a = self.pixels[iy * self.w + ix] as f32 * (1.0 - tx)
            + self.pixels[iy * self.w + jx] as f32 * tx;
        let b = self.pixels[jy * self.w + ix] as f32 * (1.0 - tx)
            + self.pixels[jy * self.w + jx] as f32 * tx;
        (a * (1.0 - ty) + b * ty) / 255.0
    }
}

pub struct PlateFrame {
    pub pixels: Arc<FrameBuffer>,
    pub matte: Option<ForegroundMask>,
}

pub struct CleanPlate {
    pub plan: ProjectedPlan,
    pub(super) color: Vec<Rgba>,
    pub(super) first_seen: Vec<u32>,
    covered: Vec<usize>,
    pub(super) photo: Vec<Correction>,
    pub(super) matte: Vec<Option<ForegroundMask>>,
    pub(super) ml_matte: Vec<bool>,
}

/// How far building a plate has come.
pub(crate) enum PlateStep {
    /// This frame was just added.
    Landed(usize),
    /// Colors are being chosen again, in this many bands.
    Cleaning { done: Arc<AtomicUsize>, total: usize },
    Cleaned,
}

/// Rows whose colors are chosen together.
const BAND: usize = 32;

#[derive(Clone, Copy)]
struct Sample {
    color: Rgba,
    p: f32,
    frame: usize,
}

/// Part of a frame that is kept for choosing colors.
pub(super) struct Kept {
    pub(super) frame: usize,
    image: Arc<FrameBuffer>,
    /// The part of the source frame that `image` holds.
    bounds: OfxRectI,
    /// The parts of the canvas that it is used for.
    areas: FrameRects,
    /// Where something hides the background, if that is known.
    hides: Option<ForegroundMask>,
}

impl Kept {
    fn new(
        frame: usize,
        image: &Arc<FrameBuffer>,
        bounds: OfxRectI,
        areas: FrameRects,
        hides: Option<ForegroundMask>,
    ) -> Self {
        let image = if bounds == image.rect() {
            Arc::clone(image)
        } else {
            let (x1, x2) = (bounds.x1 as usize * 4, bounds.x2 as usize * 4);
            let data = image.data.chunks_exact(image.width as usize * 4);
            let rows = data.skip(bounds.y1 as usize).take(bounds.height() as usize);
            let data = rows.flat_map(|row| &row[x1..x2]).copied().collect();
            Arc::new(FrameBuffer::from_rgba8_vec(bounds.width() as u32, bounds.height() as u32, data))
        };
        Self { frame, image, bounds, areas, hides }
    }

    pub(super) fn view(&self) -> ImageView<'_, u8> {
        // The image has exactly the size of `bounds`.
        unsafe { ImageView::new(self.image.data.as_ptr(), self.image.width as isize * 4, self.bounds) }
            .expect("a kept part is never empty")
    }
}

fn points(table: &[Vec<(f32, f32)>], frame: usize) -> &[(f32, f32)] {
    table.get(frame).map(Vec::as_slice).unwrap_or(&[])
}

pub(super) fn source_color(src: &ImageView<'_, u8>, p: Vec2) -> Option<Rgba> {
    src.contains_footprint(p.x, p.y, 0.0)
        .then(|| src.sample_bilinear(p.x, p.y))
        .filter(|c| c[3] > 0.0)
}

pub(super) fn motion_difference(a: Rgba, b: Rgba) -> f32 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let luma = (0.2126 * d[0] + 0.7152 * d[1] + 0.0722 * d[2]).abs();
    let chroma = (d[0] - d[1]).abs().max((d[2] - d[1]).abs());
    luma.max(0.6 * chroma)
}

fn blend(a: Rgba, b: Rgba, strength: f32) -> Rgba {
    let alpha = b[3] * strength;
    let base_alpha = a[3] * (1.0 - alpha);
    let out_alpha = alpha + base_alpha;
    if out_alpha <= 0.0 {
        return [0.0; 4];
    }
    [
        (a[0] * base_alpha + b[0] * alpha) / out_alpha,
        (a[1] * base_alpha + b[1] * alpha) / out_alpha,
        (a[2] * base_alpha + b[2] * alpha) / out_alpha,
        out_alpha,
    ]
}

/// How many of the samples, which are in order, are from the first time that the
/// camera looked here. What is close to the camera has moved when it returns,
/// and would show twice. All of them if the first time shows too little.
fn first_visit(samples: &[Sample], away: usize) -> usize {
    match samples.windows(2).position(|s| s[1].frame - s[0].frame > away) {
        Some(last) if last + 1 >= FEWEST_SAMPLES => last + 1,
        _ => samples.len(),
    }
}

fn medoid(samples: &[Sample], weighted: bool) -> Rgba {
    let mut order = [(0.0f32, 0.0f32); MAX_SAMPLES + MAX_EXTRA];
    let mut target = [0.0; 3];
    let weight = |sample: &Sample| {
        if weighted {
            (1.0 - sample.p).powi(2)
        } else {
            1.0
        }
    };
    let half = samples.iter().map(weight).sum::<f32>() * 0.5;
    for channel in 0..3 {
        for (entry, sample) in order.iter_mut().zip(samples) {
            *entry = (sample.color[channel], weight(sample));
        }
        let list = &mut order[..samples.len()];
        list.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut sum = 0.0;
        for &(v, w) in list.iter() {
            sum += w;
            if sum >= half {
                target[channel] = v;
                break;
            }
        }
    }
    let cost = |s: &Sample| {
        s.color
            .iter()
            .zip(target)
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
    };
    samples
        .iter()
        .min_by(|a, b| cost(a).total_cmp(&cost(b)))
        .unwrap()
        .color
}

impl ProjectedPlan {
    /// Select more frames where the selected ones show some part of the canvas
    /// too rarely. Each is the farthest in time from the samples already there.
    fn sample_brief_views(&self, reachable: &[usize], selected: &mut [Option<(OfxRectI, FrameRects)>]) {
        const CELLS: usize = 96;
        const MAX_FRAMES: usize = 600;
        /// Room for what `polish` may move a frame later.
        const MARGIN: f64 = 4.0;
        let step = self.w.max(self.h).div_ceil(CELLS);
        let (w, h) = (self.w.div_ceil(step), self.h.div_ceil(step));
        let stride = reachable.len().div_ceil(MAX_FRAMES).max(1);
        let frames: Vec<_> = reachable
            .iter()
            .enumerate()
            .filter(|(n, &i)| n % stride == 0 || selected[i].is_some())
            .map(|(_, &i)| i)
            .collect();
        let corner = |x: usize, y: usize| ((x * step).min(self.w - 1), (y * step).min(self.h - 1));
        let mut seen: Vec<Vec<u32>> = frames
            .par_iter()
            .map(|&i| {
                let geometry = self.frames[i].expect("only reachable frames are asked for");
                let inside = |k: &u32| {
                    let (x, y) = corner(*k as usize % w, *k as usize / w);
                    let (x, y) = ((x + step / 2).min(self.w - 1), (y + step / 2).min(self.h - 1));
                    if !geometry.rects.contains(x, y) {
                        return false;
                    }
                    let p = self.source(i, geometry, x, y);
                    let b = self.bounds;
                    p.x >= f64::from(b.x1) && p.x <= f64::from(b.x2) && p.y >= f64::from(b.y1) && p.y <= f64::from(b.y2)
                };
                (0..(w * h) as u32).filter(inside).collect()
            })
            .collect();
        // Only the first visit counts, which is what the canvas shows.
        let away = (AWAY * self.fps) as usize;
        let mut last = vec![None::<usize>; w * h];
        for (&i, cells) in frames.iter().zip(&mut seen) {
            cells.retain(|&k| {
                let last = &mut last[k as usize];
                let first = last.is_none_or(|last| i - last <= away.max(stride));
                if first {
                    *last = Some(i);
                }
                first
            });
        }
        // For each cell: how many samples it lacks, and when it has one.
        let mut lacking = vec![0usize; w * h];
        let mut times = vec![Vec::new(); w * h];
        for (&i, cells) in frames.iter().zip(&seen) {
            for &k in cells {
                lacking[k as usize] += 1;
                if selected[i].is_some() {
                    times[k as usize].push(i);
                }
            }
        }
        for (lacking, times) in lacking.iter_mut().zip(&times) {
            *lacking = (*lacking).min(ENOUGH_SAMPLES).saturating_sub(times.len());
        }
        let mut room = EXTRA_CACHE_BYTES;
        for _ in 0..MAX_EXTRA {
            let gain = |n: usize| -> u64 {
                let i = frames[n];
                if selected[i].is_some() {
                    return 0;
                }
                let wanted = seen[n].iter().filter(|&&k| lacking[k as usize] > 0);
                wanted
                    .map(|&k| times[k as usize].iter().map(|t| t.abs_diff(i)).min().unwrap_or(slots(reachable)) as u64)
                    .sum()
            };
            let best = (0..frames.len()).into_par_iter().map(|n| (gain(n), std::cmp::Reverse(n))).max();
            let Some((1.., std::cmp::Reverse(n))) = best else { break };
            let i = frames[n];
            let geometry = self.frames[i].unwrap();
            let wanted: Vec<_> = seen[n].iter().map(|&k| k as usize).filter(|&k| lacking[k] > 0).collect();
            let (mut from, mut to) = (v2(f64::INFINITY, f64::INFINITY), v2(f64::NEG_INFINITY, f64::NEG_INFINITY));
            let mut area = [i32::MAX, i32::MAX, 0, 0];
            for &k in &wanted {
                let (x, y) = (k % w, k / w);
                for (u, v) in [(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)] {
                    let (u, v) = corner(u, v);
                    let p = self.source(i, geometry, u, v);
                    if p.x.is_finite() && p.y.is_finite() {
                        from = v2(from.x.min(p.x), from.y.min(p.y));
                        to = v2(to.x.max(p.x), to.y.max(p.y));
                    }
                    area[0] = area[0].min(u as i32);
                    area[1] = area[1].min(v as i32);
                    area[2] = area[2].max(u as i32 + 1);
                    area[3] = area[3].max(v as i32 + 1);
                }
                lacking[k] -= 1;
                times[k].push(i);
            }
            let b = self.bounds;
            let part = OfxRectI {
                x1: ((from.x - MARGIN).floor() as i32).clamp(b.x1, b.x2),
                y1: ((from.y - MARGIN).floor() as i32).clamp(b.y1, b.y2),
                x2: ((to.x + MARGIN).ceil() as i32).clamp(b.x1, b.x2),
                y2: ((to.y + MARGIN).ceil() as i32).clamp(b.y1, b.y2),
            };
            let clip = OfxRectI {
                x1: area[0],
                y1: area[1],
                x2: area[2],
                y2: area[3],
            };
            let mut areas = FrameRects::default();
            for &r in geometry.rects.as_slice() {
                areas.push(r.intersect(&clip));
            }
            if part.is_empty() || areas.is_empty() {
                continue;
            }
            let bytes = part.width() as usize * part.height() as usize * 4;
            if bytes > room {
                break;
            }
            room -= bytes;
            selected[i] = Some((part, areas));
        }
    }
}

/// Longer than any time between two of these frames.
fn slots(reachable: &[usize]) -> usize {
    reachable.last().map_or(0, |last| last + 1)
}

impl CleanPlate {
    /// Read each reachable frame once. Temporal samples are evenly spaced across
    /// the selected clip, with a bounded raw-frame cache. Reveal timing and the
    /// first reliable background observation still consider all frames.
    pub fn build<E>(
        plan: ProjectedPlan,
        path: &CameraPath,
        mode: CanvasMode,
        exposure: Option<TransferFn>,
        read: impl FnMut(usize) -> Result<Option<PlateFrame>, E>,
    ) -> Result<Self, E> {
        Self::build_cancellable(plan, path, mode, exposure, &|| false, &mut |_, _| {}, read)
            .map(|plate| plate.expect("unconditional build cannot be cancelled"))
    }

    pub(crate) fn build_cancellable<E>(
        plan: ProjectedPlan,
        path: &CameraPath,
        mode: CanvasMode,
        exposure: Option<TransferFn>,
        cancelled: &(dyn Fn() -> bool + Sync),
        watch: &mut dyn FnMut(&Self, PlateStep),
        mut read: impl FnMut(usize) -> Result<Option<PlateFrame>, E>,
    ) -> Result<Option<Self>, E> {
        let slots = plan.frames.len();
        let mask_limit = (MASK_CACHE_BYTES / slots.max(1)).max(1);
        let cells = plan.w * plan.h;
        let masked = matches!(mode, CanvasMode::MotionMasked | CanvasMode::Ml);
        let frame_bytes = (plan.bounds.width() as usize)
            .saturating_mul(plan.bounds.height() as usize)
            .saturating_mul(4);
        let mut selected = vec![None; slots];
        let reachable: Vec<_> = plan
            .frames
            .iter()
            .enumerate()
            .filter_map(|(i, f)| f.map(|_| i))
            .collect();
        if mode != CanvasMode::FirstWriter {
            let limit = MAX_SAMPLES
                .min(SOURCE_CACHE_BYTES / frame_bytes.max(1))
                .min(reachable.len());
            for i in 0..limit {
                let frame = reachable[i * (reachable.len() - 1) / (limit - 1).max(1)];
                selected[frame] = plan.frames[frame].map(|f| (plan.bounds, f.rects));
            }
            plan.sample_brief_views(&reachable, &mut selected);
        }
        let mut result = Self {
            plan,
            color: vec![[0.0; 4]; cells],
            first_seen: vec![NO_WRITER; cells],
            covered: vec![0; slots],
            photo: vec![Correction::NONE; slots],
            matte: vec![None; slots],
            ml_matte: vec![false; slots],
        };
        // Temporary mask confidence of the fallback pixel. A later reliable
        // observation always replaces an early masked sample, even off schedule.
        let wants_confidence = masked || exposure.is_some();
        let mut confidence = wants_confidence.then(|| vec![u8::MAX; cells]);
        let mut cache = Vec::new();
        let mut covered = 0;
        for (i, capture) in selected.into_iter().enumerate() {
            if cancelled() {
                return Ok(None);
            }
            result.covered[i] = covered;
            let Some(mut geometry) = result.plan.frames[i] else {
                continue;
            };
            let Some(frame) = read(i)? else { continue };
            if frame.pixels.rect() != result.plan.bounds || frame.pixels.data.len() < frame_bytes {
                continue;
            }
            let src = frame.pixels.view();
            let motion = || {
                ForegroundMask::motion(
                    src.bounds,
                    points(&path.inliers, i),
                    points(&path.outliers, i),
                )
            };
            result.ml_matte[i] = mode == CanvasMode::Ml && frame.matte.is_some();
            let matte = if result.ml_matte[i] {
                frame.matte
            } else {
                motion()
            };
            // The model finds people, but not what they ride, carry or push. That
            // moves as well, so tracking has seen it.
            let whole = matte.as_ref().filter(|_| result.ml_matte[i])
                .zip(ForegroundMask::motion(src.bounds, points(&path.inliers, i), points(&path.moving, i)))
                .filter(|(_, moving)| moving.share() <= MOST_MOVING)
                .map(|(people, moving)| people.with(&moving));
            let hides = whole.as_ref().or(matte.as_ref());
            if result.plan.polish && covered > 0 {
                geometry.offset = result.polish(i, &src, hides);
                result.plan.frames[i] = Some(geometry);
            }
            let correction = exposure.map_or(Correction::NONE, |tf| {
                result.exposure_for(&src, i, hides, confidence.as_deref().unwrap(), tf)
            });
            result.photo[i] = correction;
            let lut = correction.bake_lut();
            let width = result.plan.w;
            let plan = &result.plan;
            let mut new_total = 0usize;
            for &rect in geometry.rects.as_slice() {
                let (y0, y1) = (rect.y1 as usize, rect.y2 as usize);
                let color = &mut result.color[y0 * width..y1 * width];
                let first = &mut result.first_seen[y0 * width..y1 * width];
                let update = |dy: usize,
                              color: &mut [Rgba],
                              first: &mut [u32],
                              confidence: Option<&mut [u8]>| {
                    if plan.is_separator_row(y0 + dy) {
                        return 0;
                    }
                    let mut confidence = confidence;
                    let mut new = 0;
                    for x in rect.x1 as usize..rect.x2 as usize {
                        let need_color = first[x] == NO_WRITER
                            || (masked && confidence.as_ref().is_some_and(|p| p[x] >= 128));
                        if !need_color {
                            continue;
                        }
                        let p = plan.source(i, geometry, x, y0 + dy);
                        let Some(c) = source_color(&src, p) else {
                            continue;
                        };
                        let prob = hides
                            .map_or(0, |m| (255.0 * m.at(p, src.bounds)).round() as u8);
                        if first[x] == NO_WRITER {
                            first[x] = i as u32;
                            new += 1;
                        } else if confidence.as_ref().is_some_and(|map| prob >= map[x]) {
                            continue;
                        }
                        if let Some(map) = confidence.as_deref_mut() {
                            map[x] = prob;
                        }
                        color[x] = lut.apply(&c);
                    }
                    new
                };
                new_total += if let Some(map) = confidence.as_mut() {
                    color
                        .par_chunks_mut(width)
                        .zip(first.par_chunks_mut(width))
                        .zip(map[y0 * width..y1 * width].par_chunks_mut(width))
                        .enumerate()
                        .map(|(dy, ((c, f), m))| update(dy, c, f, Some(m)))
                        .sum::<usize>()
                } else {
                    color
                        .par_chunks_mut(width)
                        .zip(first.par_chunks_mut(width))
                        .enumerate()
                        .map(|(dy, (c, f))| update(dy, c, f, None))
                        .sum::<usize>()
                };
            }
            covered += new_total;
            result.covered[i] = covered;
            if let Some((bounds, area)) = capture {
                cache.push(Kept::new(i, &frame.pixels, bounds, area, hides.cloned().map(|m| m.bounded(mask_limit))));
            }
            result.matte[i] = matte.map(|m| m.bounded(mask_limit));
            watch(&result, PlateStep::Landed(i));
        }
        if !cache.is_empty() {
            let done = Arc::new(AtomicUsize::new(0));
            let total = result.plan.h.div_ceil(BAND);
            watch(&result, PlateStep::Cleaning { done: Arc::clone(&done), total });
            result.temporal_tiles(&cache, confidence.as_deref(), masked, cancelled, &done);
            if let Some(confidence) = confidence.as_ref().filter(|_| mode == CanvasMode::Ml && !cancelled()) {
                let kept: Vec<_> = cache.iter().filter(|kept| result.ml_matte[kept.frame]).collect();
                result.fill_scraps(|k| confidence[k] >= 128, &kept);
            }
            if !cancelled() {
                watch(&result, PlateStep::Cleaned);
            }
        }
        Ok((!cancelled()).then_some(result))
    }

    /// Robust translation-only Lucas-Kanade against previously revealed color.
    /// Eliminate gain and bias by centering and normalizing the sampled overlap.
    fn polish(&self, i: usize, src: &ImageView<'_, u8>, matte: Option<&ForegroundMask>) -> Vec2 {
        use crate::math::luma;
        let mut delta = Vec2::default();
        let Some(geom) = self.plan.frames[i] else {
            return delta;
        };
        let Some(r) = geom.rects.union() else {
            return delta;
        };
        let stride = (r.width().max(r.height()) as usize / 90).max(1);
        let mut samples = Vec::new();
        let mut best = delta;
        let mut best_loss = f64::INFINITY;
        for _ in 0..=3 {
            samples.clear();
            let (mut a, mut b, mut aa, mut bb) = (0., 0., 0., 0.);
            for &rect in geom.rects.as_slice() {
            for y in (rect.y1 as usize..rect.y2 as usize).step_by(stride) {
                for x in (rect.x1 as usize..rect.x2 as usize).step_by(stride) {
                    let Some(color) = self.cell(x, y, i) else {
                        continue;
                    };
                    let mut p = self.plan.source(i, geom, x, y);
                    p.x += delta.x;
                    p.y += delta.y;
                    if !src.contains_footprint(p.x, p.y, 1.)
                        || matte.is_some_and(|m| m.at(p, src.bounds) >= 0.2)
                    {
                        continue;
                    }
                    let at = |dx, dy| luma(&src.sample_bilinear(p.x + dx, p.y + dy)) as f64;
                    let (s, t) = (at(0., 0.), luma(&color) as f64);
                    let (gx, gy) = (
                        (at(1., 0.) - at(-1., 0.)) * 0.5,
                        (at(0., 1.) - at(0., -1.)) * 0.5,
                    );
                    a += s;
                    b += t;
                    aa += s * s;
                    bb += t * t;
                    samples.push((s, t, gx, gy));
                }
            }
            }
            if samples.len() < 64 {
                break;
            }
            let n = samples.len() as f64;
            a /= n;
            b /= n;
            let (va, vb) = (aa / n - a * a, bb / n - b * b);
            if va < 1e-4 || vb < 1e-4 {
                break;
            }
            let gain = (va / vb).sqrt();
            let (mut xx, mut xy, mut yy, mut rx, mut ry, mut loss) = (0., 0., 0., 0., 0., 0.);
            for &(s, t, gx, gy) in &samples {
                let e = (t - b) * gain - (s - a);
                let weight = 0.04 / e.abs().max(0.04);
                xx += weight * gx * gx;
                xy += weight * gx * gy;
                yy += weight * gy * gy;
                rx += weight * e * gx;
                ry += weight * e * gy;
                loss += weight * e * e;
            }
            loss /= n * va;
            if loss >= best_loss {
                break;
            }
            best_loss = loss;
            best = delta;
            let det = xx * yy - xy * xy;
            if det < 1e-6 {
                break;
            }
            let dx = (yy * rx - xy * ry) / det;
            let dy = (xx * ry - xy * rx) / det;
            if dx.hypot(dy) < 0.02 {
                break;
            }
            delta.x = (delta.x + dx).clamp(-2., 2.);
            delta.y = (delta.y + dy).clamp(-2., 2.);
        }
        best
    }

    fn exposure_for(
        &self,
        src: &ImageView<'_, u8>,
        i: usize,
        mask: Option<&ForegroundMask>,
        confidence: &[u8],
        tf: TransferFn,
    ) -> Correction {
        let Some(geometry) = self.plan.frames[i] else {
            return Correction::NONE;
        };
        let Some(u) = geometry.rects.union() else {
            return Correction::NONE;
        };
        let step = (u.width().max(u.height()) as usize / 80).max(1);
        let mut ratios = [Vec::new(), Vec::new(), Vec::new()];
        for &rect in geometry.rects.as_slice() {
        for y in (rect.y1 as usize..rect.y2 as usize).step_by(step) {
            for x in (rect.x1 as usize..rect.x2 as usize).step_by(step) {
                let k = y * self.plan.w + x;
                if confidence[k] >= 51 {
                    continue;
                }
                let p = self.plan.source(i, geometry, x, y);
                let Some(c) = source_color(src, p) else {
                    continue;
                };
                if mask.is_some_and(|m| m.at(p, src.bounds) >= 0.2) {
                    continue;
                }
                for (ch, values) in ratios.iter_mut().enumerate() {
                    let a = self.color[k][ch];
                    let b = c[ch];
                    if (0.025..0.97).contains(&a) && (0.025..0.97).contains(&b) {
                        values.push((tf.decode(a) / tf.decode(b)).clamp(0.125, 8.0));
                    }
                }
            }
        }
        }
        let mut gain = [1.0; 3];
        for (values, gain) in ratios.iter_mut().zip(&mut gain) {
            if values.len() >= 12 {
                let mid = values.len() / 2;
                *gain = *values.select_nth_unstable_by(mid, f32::total_cmp).1;
            }
        }
        Correction::new(
            PhotoChain {
                gain,
                ..PhotoChain::IDENTITY
            },
            tf,
        )
    }

    fn temporal_tiles(
        &mut self,
        cache: &[Kept],
        confidence: Option<&[u8]>,
        masked: bool,
        cancelled: &(dyn Fn() -> bool + Sync),
        done: &AtomicUsize,
    ) {
        let w = self.plan.w;
        let frames = &self.plan.frames;
        let plan = &self.plan;
        let first_seen = &self.first_seen;
        let away = (AWAY * self.plan.fps) as usize;
        let candidates: Vec<_> = cache
            .iter()
            .map(|kept| {
                let n = kept.frame;
                let mut geometry = frames[n].unwrap();
                geometry.rects = kept.areas;
                (geometry, kept.view(), self.photo[n].bake_lut(), kept.hides.as_ref(), n)
            })
            .collect();
        self.color
            .par_chunks_mut(BAND * w)
            .enumerate()
            .for_each(|(tile_y, band)| {
                let y0 = tile_y * BAND;
                let y1 = y0 + band.len() / w;
                for x0 in (0..w).step_by(TILE) {
                    let x1 = (x0 + TILE).min(w);
                    let tile = OfxRectI {
                        x1: x0 as i32,
                        y1: y0 as i32,
                        x2: x1 as i32,
                        y2: y1 as i32,
                    };
                    let overlapping: Vec<_> = candidates
                        .iter()
                        .filter(|(f, ..)| f.rects.intersects(tile))
                        .collect();
                    let mut samples = Vec::with_capacity(MAX_SAMPLES + MAX_EXTRA);
                    for y in y0..y1 {
                        if cancelled() {
                            return;
                        }
                        if plan.is_separator_row(y) {
                            continue;
                        }
                        let active: Vec<_> = overlapping
                            .iter()
                            .filter(|(f, ..)| {
                                f.rects
                                    .as_slice()
                                    .iter()
                                    .any(|r| y >= r.y1 as usize && y < r.y2 as usize)
                            })
                            .collect();
                        for x in x0..x1 {
                            let k = y * w + x;
                            if first_seen[k] == NO_WRITER {
                                continue;
                            }
                            let fallback = &mut band[(y - y0) * w + x];
                            samples.clear();
                            for (geom, src, correction, matte, frame) in &active {
                                if !geom.rects.contains(x, y) {
                                    continue;
                                }
                                let p = plan.source(*frame, *geom, x, y);
                                if let Some(c) = source_color(src, p) {
                                    let prob = if masked {
                                        matte.map_or(0.0, |m| m.at(p, plan.bounds))
                                    } else {
                                        0.0
                                    };
                                    samples.push(Sample {
                                        color: correction.apply(&c),
                                        p: prob,
                                        frame: *frame,
                                    });
                                }
                            }
                            if samples.is_empty() {
                                continue;
                            }
                            if !masked {
                                *fallback = medoid(&samples, false);
                                continue;
                            }
                            let preliminary = medoid(&samples, false);
                            for sample in &mut samples {
                                // A difference supports uncertain motion at a subject's boundary.
                                let diff = motion_difference(sample.color, preliminary);
                                sample.p = (sample.p
                                    + sample.p * 0.7 * ((diff - 0.06) / 0.18).clamp(0.0, 1.0))
                                .min(1.0);
                            }
                            samples.retain(|s| s.p < 0.5);
                            samples.truncate(first_visit(&samples, away));
                            if !samples.is_empty() {
                                *fallback = medoid(&samples, true);
                            } else if confidence.is_some_and(|map| map[k] >= 128) {
                                // No background was seen. Use a real unmasked medoid instead of infilling.
                                *fallback = preliminary;
                            }
                        }
                    }
                }
                done.fetch_add(1, Ordering::Relaxed);
            });
    }

    /// A small copy of the canvas, transparent where nothing has been seen.
    pub(crate) fn picture(&self) -> viewer::Color {
        viewer::Color::sample(self.plan.w, self.plan.h, |x, y| {
            let k = y * self.plan.w + x;
            if self.first_seen[k] == NO_WRITER { [0; 4] } else { self.color[k].map(u8::from_f32) }
        })
    }

    /// The edge of a frame, in fractions of the canvas.
    pub(crate) fn outline(&self, frame: usize) -> Vec<(f32, f32)> {
        const STEPS: usize = 8;
        let Some(place) = self.plan.frames[frame] else { return Vec::new() };
        let bounds = self.plan.bounds;
        let (left, top) = (f64::from(bounds.x1), f64::from(bounds.y1));
        let (width, height) = (f64::from(bounds.width()), f64::from(bounds.height()));
        let corners = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
        (0..4 * STEPS).map(|i| {
            let ((x, y), (nx, ny)) = (corners[i / STEPS], corners[(i / STEPS + 1) % 4]);
            let t = (i % STEPS) as f64 / STEPS as f64;
            let p = place.to_canvas(&self.plan, left + (x + t * (nx - x)) * width, top + (y + t * (ny - y)) * height);
            ((p.x / self.plan.w as f64) as f32, (p.y / self.plan.h as f64) as f32)
        }).collect()
    }

    pub fn coverage(&self, frame: usize) -> f64 {
        let sep_rows = self
            .plan
            .stack
            .map_or(0, |s| (s.rows - 1) * s.sep);
        let denom = self.plan.w * self.plan.h.saturating_sub(sep_rows);
        self.covered
            .get(frame)
            .or_else(|| self.covered.last())
            .copied()
            .unwrap_or(0) as f64
            / denom.max(1) as f64
    }

    pub fn cell(&self, x: usize, y: usize, frame: usize) -> Option<Rgba> {
        if x >= self.plan.w || y >= self.plan.h {
            return None;
        }
        let k = y * self.plan.w + x;
        let first = self.first_seen[k];
        (first != NO_WRITER && first as usize <= frame).then(|| self.color[k])
    }

    /// Draw `frame` over the canvas as revealed through frame `revealed`.
    /// Pass the last frame there to show the finished canvas.
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &self,
        dst: &RowWriter<u8>,
        frame: usize,
        revealed: usize,
        live: Option<&ImageView<'_, u8>>,
        path: &CameraPath,
        mode: LiveCompositeMode,
        diagnostic: Diagnostic,
        background: Rgba,
        live_exposure_strength: f32,
    ) {
        self.render_region(
            dst,
            dst.bounds,
            frame,
            revealed,
            live,
            path,
            mode,
            diagnostic,
            background,
            live_exposure_strength,
        );
    }

    /// Like [`render`](Self::render), but only writes pixels inside `dst.bounds ∩ region`.
    #[allow(clippy::too_many_arguments)]
    pub fn render_region(
        &self,
        dst: &RowWriter<u8>,
        region: OfxRectI,
        frame: usize,
        revealed: usize,
        live: Option<&ImageView<'_, u8>>,
        path: &CameraPath,
        mode: LiveCompositeMode,
        diagnostic: Diagnostic,
        background: Rgba,
        live_exposure_strength: f32,
    ) {
        let w = self.plan.w;
        let clip = dst.bounds.intersect(&region);
        let x0 = clip.x1.max(0) as usize;
        let y0 = clip.y1.max(0) as usize;
        let x1 = (clip.x2.max(0) as usize).min(w);
        let y1 = (clip.y2.max(0) as usize).min(self.plan.h);
        if x1 <= x0 || y1 <= y0 {
            return;
        }
        let geom = self.plan.frames.get(frame).copied().flatten();
        let correction = self
            .photo
            .get(frame)
            .copied()
            .unwrap_or(Correction::NONE)
            .bake_lut();
        let mask = self.matte.get(frame).and_then(Option::as_ref);
        let ml_matte = self.ml_matte.get(frame).copied().unwrap_or(false);
        let sep_color = if background[3] == 0.0 {
            [0.0; 4]
        } else {
            [0.07, 0.08, 0.10, 1.0]
        };
        (y0..y1).into_par_iter().for_each(|y| {
            // Each task owns its output row exclusively.
            let row = unsafe { dst.row(y as i32, x0 as i32, x1 as i32) };
            if self.plan.is_separator_row(y) {
                for x in x0..x1 {
                    store_rgba(row, x - x0, &sep_color);
                }
                return;
            }
            for x in x0..x1 {
                let cell = self.cell(x, y, revealed);
                let base = cell.map_or(background, |c| blend(background, c, 1.0));
                let live_pixel = geom.zip(live).and_then(|(g, view)| {
                    if !g.rects.contains(x, y) {
                        return None;
                    }
                    let pos = self.plan.source(frame, g, x, y);
                    Some((source_color(view, pos)?, pos, *view))
                });
                let Some((raw, pos, view)) = live_pixel else {
                    store_rgba(row, x - x0, &base);
                    continue;
                };
                let adjusted = correction.apply(&raw);
                if mode == LiveCompositeMode::FullBox
                    && matches!(diagnostic, Diagnostic::None | Diagnostic::Tracks)
                    && live_exposure_strength == 1.0
                {
                    let shown = if adjusted[3] >= 1.0 {
                        adjusted
                    } else {
                        blend(base, adjusted, 1.0)
                    };
                    store_rgba(row, x - x0, &shown);
                    continue;
                }
                let diff = cell.map_or(0.0, |c| motion_difference(adjusted, c));
                let edge = view.edge_distance(pos.x, pos.y);
                let motion = mask.map_or(0.0, |m| m.at(pos, view.bounds));
                let difference = ((diff - 0.055) / 0.14).clamp(0.0, 1.0);
                let fg = if ml_matte {
                    motion
                } else {
                    // Fit a local linear matte against live luma only in the
                    // uncertain band. Strong motion and unambiguous background
                    // stay exact and do not pay for neighborhood sampling.
                    let seed = difference.max(motion);
                    let refine = matches!(
                        mode,
                        LiveCompositeMode::SubjectCutout | LiveCompositeMode::SubjectPlusViewfinder
                    ) || diagnostic == Diagnostic::ForegroundMatte;
                    if refine && seed > 0.0 && seed < 1.0 {
                        use crate::math::luma;
                        let guide = luma(&adjusted);
                        let (mut n, mut a, mut b, mut aa, mut ab) =
                            (1., guide, seed, guide * guide, guide * seed);
                        let g = geom.unwrap();
                        for (u, v) in [
                            (x.saturating_sub(1), y),
                            (x + 1, y),
                            (x, y.saturating_sub(1)),
                            (x, y + 1),
                        ] {
                            let Some(bg) = self.cell(u, v, revealed) else {
                                continue;
                            };
                            let p = self.plan.source(frame, g, u, v);
                            let Some(c) = source_color(&view, p) else {
                                continue;
                            };
                            let c = correction.apply(&c);
                            let lum = luma(&c);
                            let prob = ((motion_difference(c, bg) - 0.055) / 0.14)
                                .clamp(0., 1.)
                                .max(mask.map_or(0., |m| m.at(p, view.bounds)));
                            n += 1.;
                            a += lum;
                            b += prob;
                            aa += lum * lum;
                            ab += lum * prob;
                        }
                        let slope = (ab - a * b / n) / (aa - a * a / n + 0.002 * n);
                        smooth((b / n + slope * (guide - a / n)).clamp(0., 1.))
                    } else {
                        smooth(seed)
                    }
                };
                let alpha = match mode {
                    LiveCompositeMode::FullBox => 1.0,
                    _ if cell.is_none() => 1.0,
                    LiveCompositeMode::FeatheredBox => {
                        smooth((edge / 24.0).clamp(0.0, 1.0)).max(fg)
                    }
                    LiveCompositeMode::SubjectCutout | LiveCompositeMode::SubjectPlusViewfinder => {
                        fg
                    }
                };
                let strength = live_exposure_strength.clamp(0.0, 1.0);
                let shown = lerp_rgba(&raw, &adjusted, strength);
                let output = match diagnostic {
                    Diagnostic::ForegroundMatte => [fg, fg, fg, 1.0],
                    Diagnostic::SeamDiff => {
                        let v = (diff * 6.0).clamp(0.0, 1.0);
                        [v, v * v, 0.0, 1.0]
                    }
                    _ => {
                        let color = blend(base, shown, alpha);
                        if mode == LiveCompositeMode::SubjectPlusViewfinder {
                            let line = (1.0 - (edge - 2.0).abs() / 2.0).clamp(0.0, 1.0);
                            blend(color, [0.92, 0.96, 1.0, 1.0], 0.35 * line)
                        } else {
                            color
                        }
                    }
                };
                store_rgba(row, x - x0, &output);
            }
        });
        if diagnostic == Diagnostic::Tracks {
            if let Some(geometry) = geom {
                for (pts, color) in [
                    (points(&path.inliers, frame), [0.1, 1.0, 0.25, 1.0]),
                    (points(&path.outliers, frame), [1.0, 0.12, 0.17, 1.0]),
                ] {
                    for &(x, y) in pts {
                        let p = geometry.to_canvas(&self.plan, f64::from(x), f64::from(y));
                        if p.x >= -2.0
                            && p.x <= w as f64 + 2.0
                            && p.y >= -2.0
                            && p.y <= self.plan.h as f64 + 2.0
                        {
                            for dy in -2i32..=2 {
                                let y = p.y.floor() as i32 + dy;
                                if y < y0 as i32 || y >= y1 as i32 {
                                    continue;
                                }
                                // The parallel rows above have finished.
                                let row = unsafe { dst.row(y, x0 as i32, x1 as i32) };
                                for dx in -2i32..=2 {
                                    let x = p.x.floor() as i32 + dx;
                                    if dx * dx + dy * dy <= 5 && x >= x0 as i32 && x < x1 as i32 {
                                        store_rgba(row, x as usize - x0, &color);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

fn smooth(x: f32) -> f32 {
    x * x * (3.0 - 2.0 * x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{math::Mat3, panogif::Projection};

    fn shot(w: usize, h: usize, frames: usize) -> CameraPath {
        CameraPath::from_affine(vec![Some(Mat3::IDENTITY); frames], (w, h))
    }

    fn pixel_image(w: u32, h: u32, color: [u8; 4]) -> FrameBuffer {
        FrameBuffer::from_rgba8_vec(w, h, color.repeat((w * h) as usize))
    }

    fn fg_image(w: u32, h: u32, at: u32) -> FrameBuffer {
        let mut result = pixel_image(w, h, [36, 53, 83, 255]);
        for y in 8..16 {
            for x in at..at + 4 {
                let i = ((y * w + x) * 4) as usize;
                result.data[i..i + 4].copy_from_slice(&[230, 20, 30, 255]);
            }
        }
        result
    }

    #[test]
    fn polish_recovers_small_translation_despite_gain() {
        let (w, h) = (128, 80);
        let path = shot(w, h, 2);
        let image = |shift: f64, gain: f64| {
            let mut fb = FrameBuffer::new(w as u32, h as u32);
            for y in 0..h {
                for x in 0..w {
                    let v = ((120.
                        + 50. * ((x as f64 - shift) * 0.5).sin()
                        + 32. * (y as f64 * 0.3).sin())
                        * gain) as u8;
                    let i = (y * w + x) * 4;
                    fb.data[i..i + 4].copy_from_slice(&[v, v, v, 255]);
                }
            }
            fb
        };
        let a = image(0., 1.);
        let b = image(1.2, 0.75);
        let mut plan = ProjectedPlan::new(&path, a.rect(), Projection::Planar, w * h).unwrap();
        plan.polish = true;
        let plate = CleanPlate::build(plan, &path, CanvasMode::FirstWriter, None, |i| {
            Ok::<_, ()>(Some(PlateFrame {
                pixels: Arc::new(if i == 0 { a.clone() } else { b.clone() }),
                matte: None,
            }))
        })
        .unwrap();
        let delta = plate.plan.frames[1].unwrap().offset;
        assert!(
            (delta.x - 1.2).abs() < 0.1 && delta.y.abs() < 0.1,
            "{delta:?}"
        );
    }

    #[test]
    fn whole_shot_medoid_removes_the_first_subject_and_live_cutout_restores_it() {
        let images: Vec<_> = [2, 12, 22].map(|at| Arc::new(fg_image(32, 24, at))).into();
        let path = shot(32, 24, images.len());
        let plan = ProjectedPlan::new(&path, images[0].rect(), Projection::Auto, 10_000).unwrap();
        let mut decoded = Vec::new();
        let plate = CleanPlate::build(plan, &path, CanvasMode::Medoid, None, |i| {
            decoded.push(i);
            Ok::<_, ()>(Some(PlateFrame {
                pixels: images[i].clone(),
                matte: None,
            }))
        })
        .unwrap();
        assert_eq!(decoded, [0, 1, 2]);
        assert!((plate.cell(3, 12, 0).unwrap()[0] - 36.0 / 255.0).abs() < 1e-5);
        let mut out = pixel_image(32, 24, [0; 4]);
        plate.render(
            &out.writer(),
            0,
            0,
            Some(&images[0].view()),
            &path,
            LiveCompositeMode::SubjectCutout,
            Diagnostic::None,
            [0.0; 4],
            1.0,
        );
        assert_eq!(out.view().pixel(3, 12), images[0].view().pixel(3, 12));
        assert_eq!(out.view().pixel(29, 12), images[0].view().pixel(29, 12));
    }

    #[test]
    fn hard_mask_excludes_even_a_subject_seen_in_most_frames() {
        let path = shot(32, 24, 5);
        let fg = Arc::new(fg_image(32, 24, 12));
        let clear = Arc::new(pixel_image(32, 24, [36, 53, 83, 255]));
        let mut probabilities = vec![0.0; 32 * 24];
        for y in 7..17 {
            for x in 11..17 {
                probabilities[y * 32 + x] = 1.0;
            }
        }
        let mask = ForegroundMask::new(32, 24, probabilities).unwrap();
        let plan = ProjectedPlan::new(&path, fg.rect(), Projection::Planar, 10_000).unwrap();
        let plate = CleanPlate::build(plan, &path, CanvasMode::Ml, None, |i| {
            Ok::<_, ()>(Some(if i < 4 {
                PlateFrame {
                    pixels: fg.clone(),
                    matte: Some(mask.clone()),
                }
            } else {
                PlateFrame {
                    pixels: clear.clone(),
                    matte: None,
                }
            }))
        })
        .unwrap();
        assert_eq!(plate.cell(13, 12, 0), Some(clear.view().pixel(13, 12)));
        assert_eq!(plate.coverage(0), 1.0);
    }

    #[test]
    fn what_a_person_rides_is_left_out_with_them() {
        // The model only finds the upper half of the subject, which is in the
        // way most of the time. Tracking has points on all of it.
        let mut path = shot(32, 24, 5);
        for i in 0..4 {
            path.outliers[i] = vec![(13.5, 9.5), (14.5, 12.0), (13.5, 14.5)];
        }
        let fg = Arc::new(fg_image(32, 24, 12));
        let clear = Arc::new(pixel_image(32, 24, [36, 53, 83, 255]));
        let half = (0..32 * 24).map(|k| f32::from(u8::from(k / 32 < 12 && (11..17).contains(&(k % 32))))).collect();
        let mask = ForegroundMask::new(32, 24, half).unwrap();
        let build = |path: &CameraPath| {
            let plan = ProjectedPlan::new(path, fg.rect(), Projection::Planar, 10_000).unwrap();
            CleanPlate::build(plan, path, CanvasMode::Ml, None, |i| {
                let (pixels, matte) = if i < 4 { (&fg, Some(mask.clone())) } else { (&clear, None) };
                Ok::<_, ()>(Some(PlateFrame { pixels: pixels.clone(), matte }))
            })
            .unwrap()
        };
        let (subject, background) = (Some(fg.view().pixel(13, 14)), Some(clear.view().pixel(13, 14)));
        // Something close to the camera is off as well, but belongs there.
        assert_eq!(build(&path).cell(13, 14, 4), subject);
        path.moving = path.outliers.clone();
        let plate = build(&path);
        assert_eq!(plate.cell(13, 14, 4), background);
        // The live picture still goes by the model alone.
        assert!(plate.matte[0].as_ref().unwrap().at(v2(13.5, 14.5), fg.rect()) < 0.1);
    }

    #[test]
    fn a_later_visit_only_helps_where_the_first_shows_too_little() {
        let samples = |frames: &[usize]| -> Vec<_> {
            frames.iter().map(|&frame| Sample { color: [0.0; 4], p: 0.0, frame }).collect()
        };
        assert_eq!(first_visit(&samples(&[0, 20, 40, 300, 320, 340, 360]), 90), 3);
        assert_eq!(first_visit(&samples(&[0, 20, 300, 320, 340]), 90), 5);
        assert_eq!(first_visit(&samples(&[0, 20, 40, 60]), 90), 4);
        assert_eq!(first_visit(&samples(&[]), 90), 0);
    }

    #[test]
    fn a_place_seen_only_briefly_still_gets_enough_samples() {
        // The camera turns to a new place at the end. The subject stops there
        // right away, and the mask misses them.
        const LAST: usize = 400;
        let path = CameraPath::from_affine(
            (0..LAST).map(|i| Some(Mat3::translation(if i < LAST - 12 { 0.0 } else { 40.0 }, 0.0))).collect(),
            (32, 24),
        );
        let fg = Arc::new(fg_image(32, 24, 12));
        let clear = Arc::new(pixel_image(32, 24, [36, 53, 83, 255]));
        let plan = ProjectedPlan::new(&path, fg.rect(), Projection::Planar, 10_000).unwrap();
        let (mut kept, reachable) = (vec![None; LAST], (0..LAST).collect::<Vec<_>>());
        kept[LAST - 1] = plan.frames[LAST - 1].map(|f| (plan.bounds, f.rects));
        plan.sample_brief_views(&reachable, &mut kept);
        let late = kept[LAST - 12..].iter().flatten().count();
        assert!((ENOUGH_SAMPLES..8).contains(&late), "{late}");
        let plate = CleanPlate::build(plan, &path, CanvasMode::Ml, None, |i| {
            Ok::<_, ()>(Some(PlateFrame { pixels: if i < LAST - 3 { clear.clone() } else { fg.clone() }, matte: None }))
        })
        .unwrap();
        assert_eq!(plate.cell(40 + 13, 12, LAST), Some(clear.view().pixel(13, 12)));
    }

    #[test]
    fn a_kept_part_has_the_pixels_of_the_frame() {
        let whole = Arc::new(fg_image(32, 24, 12));
        let bounds = OfxRectI { x1: 10, y1: 6, x2: 20, y2: 14 };
        let part = Kept::new(0, &whole, bounds, FrameRects::single(bounds), None);
        assert_eq!(part.image.data.len(), 10 * 8 * 4);
        for (x, y) in [(10, 6), (13, 9), (19, 13)] {
            assert_eq!(part.view().pixel(x, y), whole.view().pixel(x, y));
        }
    }

    #[test]
    fn motion_mask_splats_outliers_without_removing_supported_background() {
        let mut path = shot(32, 24, 5);
        for i in 0..4 {
            path.outliers[i] = vec![(13.5, 11.5), (14.5, 13.5), (13.5, 14.5)];
            path.inliers[i] = vec![(4.5, 6.5), (24.5, 16.5)];
        }
        let fg = Arc::new(fg_image(32, 24, 12));
        let clear = Arc::new(pixel_image(32, 24, [36, 53, 83, 255]));
        let plan = ProjectedPlan::new(&path, fg.rect(), Projection::Planar, 10_000).unwrap();
        let plate = CleanPlate::build(plan, &path, CanvasMode::MotionMasked, None, |i| {
            Ok::<_, ()>(Some(PlateFrame {
                pixels: if i < 4 { fg.clone() } else { clear.clone() },
                matte: None,
            }))
        })
        .unwrap();
        assert_eq!(plate.cell(13, 12, 0), Some(clear.view().pixel(13, 12)));
        assert_eq!(plate.cell(21, 5, 0), Some(clear.view().pixel(21, 5)));
    }

    #[test]
    fn reveal_and_coverage_are_exact_across_skipped_frames() {
        let path = CameraPath::from_affine(
            vec![
                Some(Mat3::IDENTITY),
                None,
                Some(Mat3::translation(10.0, 0.0)),
            ],
            (20, 10),
        );
        let image = Arc::new(pixel_image(20, 10, [50, 80, 30, 255]));
        let plan = ProjectedPlan::new(&path, image.rect(), Projection::Planar, 10_000).unwrap();
        let plate = CleanPlate::build(plan, &path, CanvasMode::Medoid, None, |_| {
            Ok::<_, ()>(Some(PlateFrame {
                pixels: image.clone(),
                matte: None,
            }))
        })
        .unwrap();
        assert_eq!(plate.coverage(0), 2.0 / 3.0);
        assert_eq!(plate.coverage(1), 2.0 / 3.0);
        assert_eq!(plate.coverage(2), 1.0);
        assert!(plate.cell(25, 3, 2).is_some());
        assert!(plate.cell(25, 3, 0).is_none());
        let live = pixel_image(20, 10, [200, 10, 10, 255]);
        let draw = |frame, revealed| {
            let mut out = pixel_image(30, 10, [0; 4]);
            plate.render(
                &out.writer(),
                frame,
                revealed,
                Some(&live.view()),
                &path,
                LiveCompositeMode::FullBox,
                Diagnostic::None,
                [0.0, 0.0, 0.0, 1.0],
                1.0,
            );
            [5, 25].map(|x| out.data[(3 * 30 + x) * 4..][..4].to_vec())
        };
        let (black, seen, now) = ([0, 0, 0, 255], [50, 80, 30, 255], [200, 10, 10, 255]);
        assert_eq!(draw(0, 0), [now, black]);
        // The finished canvas surrounds the live frame from the start, and
        // also shows where tracking failed.
        assert_eq!(draw(0, 2), [now, seen]);
        assert_eq!(draw(1, 2), [seen, seen]);
        assert_eq!(draw(2, 2), [seen, now]);
    }

    #[test]
    fn exposure_samples_exclude_a_bright_dominant_subject() {
        let path = shot(32, 24, 2);
        let before = Arc::new(pixel_image(32, 24, [100, 100, 100, 255]));
        let mut after = pixel_image(32, 24, [50, 50, 50, 255]);
        let mut probabilities = vec![0.0; 32 * 24];
        for (i, p) in probabilities.iter_mut().enumerate() {
            if i % 32 < 24 {
                after.data[4 * i..4 * i + 3].copy_from_slice(&[220; 3]);
                *p = 1.0;
            }
        }
        let after = Arc::new(after);
        let mask = ForegroundMask::new(32, 24, probabilities).unwrap();
        let plan = ProjectedPlan::new(&path, before.rect(), Projection::Planar, 10_000).unwrap();
        let plate = CleanPlate::build(plan, &path, CanvasMode::Ml, Some(TransferFn::Linear), |i| {
            Ok::<_, ()>(Some(if i == 0 {
                PlateFrame {
                    pixels: before.clone(),
                    matte: None,
                }
            } else {
                PlateFrame {
                    pixels: after.clone(),
                    matte: Some(mask.clone()),
                }
            }))
        })
        .unwrap();
        assert!((plate.photo[1].chain.gain[0] - 2.0).abs() < 1e-5);
    }
}
