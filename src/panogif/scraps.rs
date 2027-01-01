//! Pieces of a subject that are left in the background.
//!
//! Where a subject was in the way every time the camera looked, the canvas can
//! only show the subject. That is fine for somebody who stays in one place, but
//! not if the rest of them was replaced by background. Such a scrap is filled
//! from its surroundings instead.

use rayon::prelude::*;

use super::{
    clean::{motion_difference, source_color, CleanPlate, Kept},
    NO_WRITER,
};
use crate::{image::Rgba, infill::diffuse_fill};

/// Blocks along the longer side of the canvas.
const BLOCKS: usize = 768;
/// A scrap is at most this much of the subject it belongs to.
const MAX_PART: f64 = 0.25;
const SUBJECT: f32 = 0.5;
/// Blocks between parts of the same subject.
const NEARBY: usize = 4;
/// What looks the same for this many seconds is not a moving subject, whatever
/// the mask says.
const STEADY: f32 = 0.5;
const SAME: f32 = 0.08;

/// Number the connected groups of set blocks from 1, and count their blocks.
fn groups(set: &[bool], w: usize) -> (Vec<u32>, Vec<usize>) {
    let mut label = vec![0u32; set.len()];
    let mut sizes = vec![0];
    let mut open = Vec::new();
    for start in 0..set.len() {
        if !set[start] || label[start] != 0 {
            continue;
        }
        let id = sizes.len() as u32;
        let mut size = 0;
        label[start] = id;
        open.push(start);
        while let Some(k) = open.pop() {
            size += 1;
            let x = k % w;
            let near = [
                (x > 0).then(|| k - 1),
                (x + 1 < w).then_some(k + 1),
                k.checked_sub(w),
                Some(k + w).filter(|&n| n < set.len()),
            ];
            for n in near.into_iter().flatten() {
                if set[n] && label[n] == 0 {
                    label[n] = id;
                    open.push(n);
                }
            }
        }
        sizes.push(size);
    }
    (label, sizes)
}

fn grown(set: &[bool], w: usize, reach: usize) -> Vec<bool> {
    let h = set.len() / w;
    let mut out = vec![false; set.len()];
    for k in (0..set.len()).filter(|&k| set[k]) {
        let (x, y) = (k % w, k / w);
        for row in y.saturating_sub(reach)..=(y + reach).min(h - 1) {
            out[row * w + x.saturating_sub(reach)..=row * w + (x + reach).min(w - 1)].fill(true);
        }
    }
    out
}

impl CleanPlate {
    /// `hidden` tells where a subject was always in the way, and `kept` are the
    /// frames to compare with, in order. Each needs a mask of the subject.
    pub(super) fn fill_scraps(&mut self, hidden: impl Fn(usize) -> bool + Sync, kept: &[&Kept]) {
        let views: Vec<_> = kept.iter().map(|k| (k.frame, k.view(), self.photo[k.frame].bake_lut())).collect();
        let (cw, ch) = (self.plan.w, self.plan.h);
        let step = cw.max(ch).div_ceil(BLOCKS);
        let (w, h) = (cw.div_ceil(step), ch.div_ceil(step));
        let cells = |k: usize| {
            let (x, y) = (k % w * step, k / w * step);
            (y..(y + step).min(ch)).flat_map(move |y| (x..(x + step).min(cw)).map(move |x| y * cw + x))
        };
        // Each hole, and whether it looks the same for a while.
        let (holes, steady): (Vec<bool>, Vec<bool>) = (0..w * h)
            .into_par_iter()
            .map(|k| {
                let mut found = cells(k).filter(|&k| self.first_seen[k] != NO_WRITER && hidden(k));
                let Some(cell) = found.next() else { return (false, false) };
                // Compare this cell over time.
                let (x, y) = (cell % cw, cell / cw);
                let (mut same, mut total) = (Vec::new(), 0);
                for (i, view, photo) in &views {
                    let Some(geometry) = self.plan.frames[*i] else { continue };
                    let Some(color) = source_color(view, self.plan.source(*i, geometry, x, y)) else { continue };
                    total += 1;
                    if motion_difference(photo.apply(&color), self.color[cell]) < SAME {
                        same.push(*i);
                    }
                }
                let time = same.last().zip(same.first()).map_or(0, |(b, a)| b - a) as f32 / self.plan.fps;
                (true, time >= STEADY && 5 * same.len() >= 3 * total)
            })
            .unzip();
        let (label, sizes) = groups(&holes, w);
        if sizes.len() == 1 {
            return;
        }
        let mut still = vec![0; sizes.len()];
        for k in (0..w * h).filter(|&k| steady[k]) {
            still[label[k] as usize] += 1;
        }
        // How large the subject is that covers each hole, in every frame where it does.
        let subjects: Vec<Vec<(usize, usize)>> = kept
            .par_iter()
            .map(|kept| {
                let i = kept.frame;
                let (Some(geometry), Some(mask)) = (self.plan.frames[i], self.matte[i].as_ref()) else {
                    return Vec::new();
                };
                let (r, b) = (geometry.rect, self.plan.bounds);
                let shown: Vec<bool> = (0..w * h)
                    .map(|k| {
                        let x = (k % w * step + step / 2).min(cw - 1);
                        let y = (k / w * step + step / 2).min(ch - 1);
                        if (x as i32) < r.x1 || x as i32 >= r.x2 || (y as i32) < r.y1 || y as i32 >= r.y2 {
                            return false;
                        }
                        let p = self.plan.source(i, geometry, x, y);
                        p.x >= f64::from(b.x1)
                            && p.x < f64::from(b.x2)
                            && p.y >= f64::from(b.y1)
                            && p.y < f64::from(b.y2)
                            && mask.at(p, b) >= SUBJECT
                    })
                    .collect();
                // The mask often breaks a subject into parts.
                let (mut subject, _) = groups(&grown(&shown, w, NEARBY), w);
                let mut areas = vec![0; w * h + 1];
                for k in 0..w * h {
                    if shown[k] {
                        areas[subject[k] as usize] += 1;
                    } else {
                        subject[k] = 0;
                    }
                }
                let mut largest = vec![0; sizes.len()];
                let mut covered = vec![0; sizes.len()];
                for k in (0..w * h).filter(|&k| label[k] != 0 && subject[k] != 0) {
                    let hole = label[k] as usize;
                    covered[hole] += 1;
                    largest[hole] = areas[subject[k] as usize].max(largest[hole]);
                }
                (1..sizes.len()).filter(|&n| 2 * covered[n] >= sizes[n]).map(|n| (n, largest[n])).collect()
            })
            .collect();
        let mut seen = vec![Vec::new(); sizes.len()];
        for (hole, area) in subjects.into_iter().flatten() {
            seen[hole].push(area);
        }
        // Background that the mask takes for a subject is also seen on its own,
        // so a low value is the safe one.
        let scrap: Vec<_> = seen
            .iter_mut()
            .zip(sizes.iter().zip(&still))
            .map(|(areas, (&size, &still))| {
                areas.sort_unstable();
                let whole = areas.get(areas.len() / 4).copied().unwrap_or(0);
                (3 * still < size && size as f64 <= whole as f64 * MAX_PART).then_some(whole)
            })
            .collect();
        for (n, whole) in scrap.iter().enumerate().skip(1) {
            let Some(whole) = *whole else { continue };
            // The edge of a subject blends into the background.
            let reach = ((whole as f64).sqrt() / 24.0).ceil() as usize;
            let own: Vec<bool> = label.iter().map(|&l| l as usize == n).collect();
            self.fill(&grown(&own, w, reach), w, step);
        }
    }

    /// Continue the surroundings into the marked blocks.
    fn fill(&mut self, marked: &[bool], w: usize, step: usize) {
        let (cw, ch) = (self.plan.w, self.plan.h);
        let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
        for k in (0..marked.len()).filter(|&k| marked[k]) {
            (x0, y0) = (x0.min(k % w), y0.min(k / w));
            (x1, y1) = (x1.max(k % w + 1), y1.max(k / w + 1));
        }
        let border = 8;
        let (x0, y0) = (x0.saturating_sub(border) * step, y0.saturating_sub(border) * step);
        let (x1, y1) = (((x1 + border) * step).min(cw), ((y1 + border) * step).min(ch));
        let inside = |x: usize, y: usize| marked[y / step * w + x / step];
        let mut color: Vec<Rgba> = Vec::with_capacity((x1 - x0) * (y1 - y0));
        let mut known = Vec::with_capacity(color.capacity());
        for y in y0..y1 {
            for x in x0..x1 {
                let k = y * cw + x;
                let good = self.first_seen[k] != NO_WRITER && !inside(x, y);
                color.push(if good { self.color[k] } else { [0.0; 4] });
                known.push(u8::from(good));
            }
        }
        if !diffuse_fill(&mut color, &known, x1 - x0, y1 - y0) {
            return;
        }
        for (n, filled) in color.into_iter().enumerate() {
            let (x, y) = (x0 + n % (x1 - x0), y0 + n / (x1 - x0));
            let k = y * cw + x;
            if inside(x, y) && self.first_seen[k] != NO_WRITER {
                self.color[k] = filled;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::{
        engine::pipeline::FrameBuffer,
        math::Mat3,
        panogif::{clean::ForegroundMask, CanvasMode, PlateFrame, ProjectedPlan, Projection},
        solver::CameraPath,
    };

    const SIZE: (usize, usize) = (80, 60);
    const FLOOR: [u8; 4] = [70, 80, 90, 255];
    const PERSON: [u8; 4] = [220, 150, 110, 255];

    /// The left edge of the background in a shot of `frames` frames. `person`
    /// and `masked` tell if a person, and their mask, is at a place in a frame.
    fn left_edge(
        frames: usize,
        person: impl Fn(usize, usize, usize) -> bool,
        masked: impl Fn(usize, usize, usize) -> bool,
    ) -> Rgba {
        let (w, h) = SIZE;
        let path = CameraPath::from_affine(vec![Some(Mat3::IDENTITY); frames], SIZE);
        let picture = |i: usize| {
            let data = (0..w * h).flat_map(|k| if person(i, k % w, k / w) { PERSON } else { FLOOR }).collect();
            PlateFrame {
                pixels: Arc::new(FrameBuffer::from_rgba8_vec(w as u32, h as u32, data)),
                matte: ForegroundMask::new(w, h, (0..w * h).map(|k| f32::from(u8::from(masked(i, k % w, k / w)))).collect()),
            }
        };
        let plan = ProjectedPlan::new(&path, picture(0).pixels.rect(), Projection::Planar, 10_000).unwrap();
        let plate = CleanPlate::build(plan, &path, CanvasMode::Ml, None, |i| Ok::<_, ()>(Some(picture(i)))).unwrap();
        plate.cell(3, 30, frames).unwrap()
    }

    fn is(color: Rgba, expected: [u8; 4]) -> bool {
        color.iter().zip(expected).all(|(a, b)| (a * 255.0 - f32::from(b)).abs() < 4.0)
    }

    #[test]
    fn a_scrap_of_a_person_becomes_background() {
        // They move, but one hand stays at the left edge.
        let person = |i: usize, x: usize, y: usize| {
            let hand = x < 8 && (20..40).contains(&y);
            hand || x < 50 && if i.is_multiple_of(2) { (2..20).contains(&y) } else { (40..58).contains(&y) }
        };
        let edge = left_edge(6, person, person);
        assert!(is(edge, FLOOR), "{edge:?}");
    }

    #[test]
    fn a_person_who_stays_is_kept() {
        let body = |_, x: usize, y: usize| x < 30 && (20..40).contains(&y);
        let edge = left_edge(6, body, body);
        assert!(is(edge, PERSON), "{edge:?}");
    }

    #[test]
    fn steady_background_is_kept_whatever_the_mask_says() {
        // For a whole second, like something that the mask takes for a person.
        let thing = |_, x: usize, y: usize| x < 8 && (20..40).contains(&y);
        let mask = |i: usize, x: usize, y: usize| thing(i, x, y) || x < 50 && (if i.is_multiple_of(2) { 2..20 } else { 40..58 }).contains(&y);
        let edge = left_edge(31, thing, mask);
        assert!(is(edge, PERSON), "{edge:?}");
    }
}
