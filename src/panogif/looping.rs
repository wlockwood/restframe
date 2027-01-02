//! Where to cut a shot so that it loops.
//!
//! A loop jumps from its last frame straight back to its first, so the first
//! frame should look like the one that would have followed the last. The rendered
//! output is compared, not the source: on the canvas the camera motion is already
//! gone, and whatever the viewer would see jump is in the picture, whether that
//! is the subject, the frame's edge or the exposure.

use std::{ops::RangeInclusive, sync::Arc};

use rayon::prelude::*;

use super::{CleanPlate, Diagnostic, LiveCompositeMode};
use crate::{engine::pipeline::FrameBuffer, ofx::OfxRectI, solver::CameraPath, viewer::Color};

/// Most cells a thumbnail has, and the memory all of a shot's thumbnails may use.
const MAX_CELLS: usize = 8192;
const CACHE_BYTES: usize = 256 << 20;
/// Coarser copies compared too, so that a subject which is near its old place
/// scores better than one which is far from it.
const LEVELS: usize = 3;
/// The smallest frame-to-frame change told apart, on the thumbnails' scale of
/// 256 per 8-bit level.
const MIN_STEP: f32 = 1.0;

/// The frames to loop over.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoopTrim {
    pub first: usize,
    /// Inclusive.
    pub last: usize,
    /// How much the jump back changes the picture, in ordinary frame steps.
    pub seam: f32,
}

impl LoopTrim {
    pub fn frames(&self) -> usize {
        self.last + 1 - self.first
    }

    /// How well the ends match, in words.
    pub fn verdict(&self) -> &'static str {
        match self.seam {
            s if s <= 1.5 => "the ends match",
            s if s <= 4.0 => "close match",
            _ => "the jump will be visible",
        }
    }

    /// The choice, for showing to the user. Frames count from zero.
    pub fn describe(&self, fps: f32) -> String {
        let seam = self.verdict();
        let seconds = self.frames() as f32 / fps.max(1.0);
        format!("frames {}-{} ({seconds:.1} s), {seam}", self.first, self.last)
    }
}

/// A small copy of an output frame: each level's RGB values in turn.
struct Thumb {
    levels: [Vec<u16>; LEVELS],
}

impl Thumb {
    fn new(w: usize, rgb: Vec<u16>) -> Self {
        let mut levels: [Vec<u16>; LEVELS] = Default::default();
        levels[0] = rgb;
        let mut width = w;
        for k in 1..LEVELS {
            let (fine, coarse) = levels.split_at_mut(k);
            let fine = &fine[k - 1];
            let height = fine.len() / 3 / width;
            let next = width.div_ceil(4);
            coarse[0] = (0..next * height.div_ceil(4))
                .flat_map(|cell| {
                    let (cx, cy) = (cell % next * 4, cell / next * 4);
                    let mut sum = [0u32; 3];
                    let mut count = 0;
                    for y in cy..(cy + 4).min(height) {
                        for x in cx..(cx + 4).min(width) {
                            let at = (y * width + x) * 3;
                            for c in 0..3 {
                                sum[c] += u32::from(fine[at + c]);
                            }
                            count += 1;
                        }
                    }
                    sum.map(|v| (v / count) as u16)
                })
                .collect();
            width = next;
        }
        Self { levels }
    }

    /// Mean absolute difference, summed over the levels.
    fn distance(&self, other: &Self) -> f32 {
        self.levels
            .iter()
            .zip(&other.levels)
            .map(|(a, b)| {
                let sum: u64 = a.iter().zip(b).map(|(&a, &b)| u64::from(a.abs_diff(b))).sum();
                sum as f32 / a.len() as f32
            })
            .sum()
    }
}

/// Averages the output over square cells.
struct Shrink {
    area: OfxRectI,
    cell: usize,
    w: usize,
    h: usize,
}

impl Shrink {
    fn new(area: OfxRectI, frames: usize) -> Self {
        let size = (area.width() as usize, area.height() as usize);
        let cells = (CACHE_BYTES / 6 / frames.max(1)).clamp(1, MAX_CELLS);
        let mut cell = (((size.0 * size.1) as f64 / cells as f64).sqrt() as usize).max(1);
        while size.0.div_ceil(cell) * size.1.div_ceil(cell) > cells {
            cell += 1;
        }
        Self { area, cell, w: size.0.div_ceil(cell), h: size.1.div_ceil(cell) }
    }

    /// `rect` widened to whole cells and kept inside the area.
    fn snap(&self, rect: OfxRectI) -> Option<OfxRectI> {
        let a = self.area;
        let cell = self.cell as i32;
        let axis = |lo: i32, hi: i32, from: i32, to: i32| {
            let (lo, hi) = (lo.max(from), hi.min(to));
            (lo < hi).then(|| {
                let lo = from + (lo - from) / cell * cell;
                let hi = (from + (hi - from + cell - 1) / cell * cell).min(to);
                (lo, hi)
            })
        };
        let (x1, x2) = axis(rect.x1, rect.x2, a.x1, a.x2)?;
        let (y1, y2) = axis(rect.y1, rect.y2, a.y1, a.y2)?;
        Some(OfxRectI { x1, y1, x2, y2 })
    }

    /// Put the cells of `image`, which shows `rect` of the canvas, into `rgb`.
    /// `rect` must come from [`Self::snap`].
    fn paste(&self, image: &FrameBuffer, rect: OfxRectI, rgb: &mut [u16]) {
        let (w, h) = (image.width as usize, image.height as usize);
        let left = (rect.x1 - self.area.x1) as usize / self.cell;
        let top = (rect.y1 - self.area.y1) as usize / self.cell;
        for cy in 0..h.div_ceil(self.cell) {
            for cx in 0..w.div_ceil(self.cell) {
                let mut sum = [0u64; 3];
                let mut count = 0;
                for y in cy * self.cell..((cy + 1) * self.cell).min(h) {
                    let row = &image.data[y * w * 4..][..w * 4];
                    let end = ((cx + 1) * self.cell).min(w);
                    for pixel in row[cx * self.cell * 4..end * 4].as_chunks::<4>().0 {
                        for c in 0..3 {
                            sum[c] += u64::from(pixel[c]);
                        }
                        count += 1;
                    }
                }
                let at = ((top + cy) * self.w + left + cx) * 3;
                for c in 0..3 {
                    rgb[at + c] = (sum[c] * 256 / count) as u16;
                }
            }
        }
    }
}

impl CleanPlate {
    /// Part of the output at `frame`, drawn over the finished canvas.
    pub(crate) fn output(
        &self,
        path: &CameraPath,
        rect: OfxRectI,
        live: LiveCompositeMode,
        frame: usize,
        image: Option<&FrameBuffer>,
    ) -> FrameBuffer {
        let mut dst = FrameBuffer::new(rect.width() as u32, rect.height() as u32);
        let mut writer = dst.writer();
        writer.bounds = rect;
        self.render(
            &writer,
            frame,
            self.plan.frames.len() - 1,
            image.map(FrameBuffer::view).as_ref(),
            path,
            live,
            Diagnostic::None,
            [0.0, 0.0, 0.0, 1.0],
            1.0,
        );
        dst
    }

    /// Find the loop within `range`, comparing `area` of the output as it is
    /// drawn over the finished canvas. `read` returns a frame. `watch` gets each
    /// frame as it is looked at, with a way to make a picture of its output.
    /// Returns `None` if cancelled, or if no frames are far enough apart to be a
    /// loop.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn find_loop(
        &self,
        path: &CameraPath,
        area: OfxRectI,
        live: LiveCompositeMode,
        fps: f32,
        range: RangeInclusive<usize>,
        mut read: impl FnMut(usize) -> Option<Arc<FrameBuffer>>,
        watch: &dyn Fn(usize, &dyn Fn() -> Option<Color>),
        cancelled: &(dyn Fn() -> bool + Sync),
    ) -> Option<LoopTrim> {
        let (from, to) = (*range.start(), *range.end());
        let shrink = Shrink::new(area, range.count());
        let empty = self.output(path, area, live, from, None);
        let mut still = vec![0; shrink.w * shrink.h * 3];
        shrink.paste(&empty, area, &mut still);
        let backdrop = Color::of_rgba(empty.width as usize, empty.height as usize, &empty.data)?;
        drop(empty);

        let mut thumbs = Vec::with_capacity(to + 1 - from);
        for n in from..=to {
            if cancelled() {
                return None;
            }
            // A frame without a pose or pixels shows only the background, which
            // would match any other such frame perfectly.
            let thumb = self.plan.frames.get(n).copied().flatten().zip(read(n)).map(|(g, image)| {
                let mut rgb = still.clone();
                for &raw in g.rects.as_slice() {
                    if let Some(rect) = shrink.snap(raw) {
                        let drawn = self.output(path, rect, live, n, Some(&image));
                        shrink.paste(&drawn, rect, &mut rgb);
                        watch(n, &|| Some(placed(&backdrop, area, &drawn, rect)));
                    }
                }
                Thumb::new(shrink.w, rgb)
            });
            thumbs.push(thumb);
        }
        let found = search(&thumbs, fps, cancelled)?;
        Some(LoopTrim { first: found.first + from, last: found.last + from, ..found })
    }
}

/// A small picture of `area`: `drawn`, which covers `rect`, over `backdrop`.
fn placed(backdrop: &Color, area: OfxRectI, drawn: &FrameBuffer, rect: OfxRectI) -> Color {
    let (w, h) = (area.width() as usize, area.height() as usize);
    Color::sample(w, h, |x, y| {
        let (cx, cy) = (x as i32 + area.x1 - rect.x1, y as i32 + area.y1 - rect.y1);
        let inside = (0..rect.width()).contains(&cx) && (0..rect.height()).contains(&cy);
        let (pixels, at) = if inside {
            (&drawn.data, cy as usize * drawn.width as usize + cx as usize)
        } else {
            (&backdrop.rgba, y * backdrop.height / h * backdrop.width + x * backdrop.width / w)
        };
        pixels.as_chunks::<4>().0[at]
    })
}

/// Frames on each side of the seam that must also match, so that the motion
/// carries on in the same direction and at the same speed.
fn radius(fps: f32) -> usize {
    ((fps / 15.0).round() as usize).clamp(1, 8)
}

/// Pick the longest loop whose seam is least visible. The loop plays
/// `first..next`, then `first` again, so `first` is compared with `next`.
fn search(
    thumbs: &[Option<Thumb>],
    fps: f32,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Option<LoopTrim> {
    let n = thumbs.len();
    let r = radius(fps);
    // Long enough to be worth watching: a quarter of the shot, or a second.
    let second = (fps.round() as usize).max(1);
    let shortest = (n / 4).max(second.min(n / 2)).max(2);
    let longest = n.checked_sub(2 * r + 1)?;
    if longest < shortest {
        return None;
    }
    let distance = |i: usize, j: usize| Some(thumbs[i].as_ref()?.distance(thumbs[j].as_ref()?));
    let mut steps: Vec<_> = (0..n - 1)
        .into_par_iter()
        .filter_map(|i| distance(i, i + 1))
        .collect();
    if steps.is_empty() {
        return None;
    }
    let mid = steps.len() / 2;
    let step = steps.select_nth_unstable_by(mid, f32::total_cmp).1.max(MIN_STEP);
    let weights: Vec<_> = (0..=2 * r).map(|k| (r + 1 - k.abs_diff(r)) as f32).collect();
    let total: f32 = weights.iter().sum();

    // Each length is searched on its own, so only one row of differences is
    // held per thread rather than every pair of frames.
    let best = (shortest..=longest)
        .into_par_iter()
        .filter_map(|length| {
            if cancelled() {
                return None;
            }
            let row: Vec<_> = (0..n - length).map(|i| distance(i, i + length)).collect();
            row.windows(2 * r + 1)
                .enumerate()
                .filter_map(|(start, window)| {
                    let cost = window
                        .iter()
                        .zip(&weights)
                        .try_fold(0.0, |sum, (d, w)| Some(sum + (*d)? * w))?;
                    let seam = cost / total / step;
                    let score = length as f32 / (1.0 + seam * seam);
                    let first = start + r;
                    Some((score, LoopTrim { first, last: first + length - 1, seam }))
                })
                .reduce(better)
        })
        .reduce_with(better)?;
    (!cancelled()).then_some(best.1)
}

/// The higher score, then the longer loop, then the earlier one.
fn better(a: (f32, LoopTrim), b: (f32, LoopTrim)) -> (f32, LoopTrim) {
    let key = |x: &(f32, LoopTrim)| (x.1.last - x.1.first, std::cmp::Reverse(x.1.first));
    match a.0.total_cmp(&b.0).then_with(|| key(&a).cmp(&key(&b))) {
        std::cmp::Ordering::Less => b,
        _ => a,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 64;

    /// A gray frame with a bright square at `x`.
    fn thumb(x: f64) -> Option<Thumb> {
        let mut rgb = vec![20 * 256; W * 16 * 3];
        let left = x.round() as usize;
        for y in 4..12 {
            for x in left..left + 8 {
                rgb[(y * W + x) * 3..][..3].fill(220 * 256);
            }
        }
        Some(Thumb::new(W, rgb))
    }

    fn found(thumbs: &[Option<Thumb>]) -> Option<LoopTrim> {
        search(thumbs, 30.0, &|| false)
    }

    fn length(t: LoopTrim) -> usize {
        t.last + 1 - t.first
    }

    #[test]
    fn a_swing_is_cut_to_whole_periods() {
        let swing: Vec<_> = (0..170)
            .map(|i| thumb(28.0 + 24.0 * (i as f64 * std::f64::consts::TAU / 48.0).sin()))
            .collect();
        let t = found(&swing).unwrap();
        // The same place going the other way would be half a period off.
        assert_eq!(length(t) % 48, 0, "{t:?}");
        assert_eq!(length(t), 144);
        assert!(t.seam < 0.01, "{t:?}");
    }

    #[test]
    fn frames_before_a_one_way_move_are_kept() {
        let hop: Vec<_> = (0..120).map(|i| thumb(if i < 90 { 4.0 } else { 40.0 })).collect();
        let t = found(&hop).unwrap();
        assert!(t.last < 90 && length(t) > 75, "{t:?}");
        assert_eq!(t.seam, 0.0);
    }

    #[test]
    fn a_still_or_never_repeating_shot_stays_nearly_whole() {
        let still: Vec<_> = (0..90).map(|_| thumb(8.0)).collect();
        let t = found(&still).unwrap();
        assert_eq!((length(t), t.seam), (90 - 2 * radius(30.0) - 1, 0.0));

        let walk: Vec<_> = (0..56).map(|i| thumb(i as f64)).collect();
        let t = found(&walk).unwrap();
        assert!(length(t) > 40 && t.seam > 4.0, "{t:?}");
    }

    #[test]
    fn unreadable_frames_are_not_ends_and_short_shots_are_left_alone() {
        let mut shot: Vec<_> = (0..90).map(|_| thumb(8.0)).collect();
        for n in [0, 1, 2, 87, 88, 89] {
            shot[n] = None;
        }
        let t = found(&shot).unwrap();
        assert!(t.first >= 5 && t.last < 85, "{t:?}");
        assert_eq!(found(&shot[..4]), None);
        assert_eq!(found(&[]), None);
        assert_eq!(search(&shot, 30.0, &|| true), None);
    }

    #[test]
    fn wrapped_360_fuses_laps_and_finds_one_lap_loop() {
        use std::f64::consts::TAU;
        use crate::{
            engine::pipeline::FrameBuffer,
            math::Mat3,
            panogif::{CanvasMode, Layout360, PlateFrame, ProjectedPlan, Projection},
            solver::CameraPath,
        };
        let (fw, fh) = (120usize, 60usize);
        let frames_n = 36usize; // 1.5 laps at 15°/frame
        let focal = 110.0f64;
        let yaw = |a: f64| {
            let (s, c) = a.sin_cos();
            Mat3 { m: [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]] }
        };
        let mut path = CameraPath::from_affine(vec![Some(Mat3::IDENTITY); frames_n], (fw, fh));
        path.rotations = (0..frames_n).map(|i| Some(yaw(i as f64 * TAU / 24.0))).collect();
        path.focal = focal;
        path.sweep = (frames_n - 1) as f64 * TAU / 24.0;
        let images: Vec<Arc<FrameBuffer>> = (0..frames_n)
            .map(|i| {
                let mut fb = FrameBuffer::new(fw as u32, fh as u32);
                let theta0 = i as f64 * TAU / 24.0;
                for y in 0..fh {
                    for x in 0..fw {
                        let ang = theta0 + (x as f64 - fw as f64 * 0.5).atan2(focal);
                        let shade = (90.0 + 70.0 * (ang * 5.0).sin() + 40.0 * (y as f64 * 0.2).cos()) as u8;
                        let k = (y * fw + x) * 4;
                        fb.data[k..k + 4].copy_from_slice(&[shade, shade, shade, 255]);
                    }
                }
                Arc::new(fb)
            })
            .collect();
        let plan = ProjectedPlan::new_with_layout(
            &path,
            OfxRectI { x1: 0, y1: 0, x2: fw as i32, y2: fh as i32 },
            Projection::Cylindrical,
            Layout360 { wrap_360: true, seam_degrees: Some(0), ..Layout360::default() },
            200_000,
        )
        .unwrap();
        assert!(plan.wrapped_360);
        let plate = CleanPlate::build(plan, &path, CanvasMode::Medoid, None, |i| {
            Ok::<_, ()>(Some(PlateFrame { pixels: Arc::clone(&images[i]), matte: None }))
        })
        .unwrap();
        let trim = plate
            .find_loop(
                &path,
                plate.plan.rect(),
                LiveCompositeMode::FullBox,
                24.0,
                0..=frames_n - 1,
                |i| Some(Arc::clone(&images[i])),
                &|_, _| {},
                &|| false,
            )
            .unwrap();
        assert_eq!(trim.frames(), 24, "expected 1-lap (24-frame) loop, got {trim:?}");
        assert!(trim.seam < 1.0, "expected seamless 1-lap loop, got {trim:?}");
    }
}
