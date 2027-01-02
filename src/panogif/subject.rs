//! Where the subject goes on the canvas, for cropping to it.
//!
//! On the canvas the scene stands still, so whatever changes there is the
//! subject. That needs no model and works for any subject, but it misses one
//! that holds still. The people mask covers that case, so both kinds of evidence
//! are collected on one coarse grid and the more credible one is used.

use rayon::prelude::*;

use super::{clean::motion_difference, clean::source_color, CleanPlate, ForegroundMask, PlateFrame};
use crate::{image::Rgba, math::v2, ofx::OfxRectI};

/// Frames examined, evenly spaced across the shot.
pub const SUBJECT_SAMPLES: usize = 48;
/// Grid cells along the longer side of a frame.
const FRAME_CELLS: usize = 160;
/// Color change that counts as motion.
const MOTION: f32 = 0.05;
/// Anything smaller, in grid cells, or seen in fewer frames is noise.
const MIN_SIZE: f64 = 4.0;
const MIN_FRAMES: usize = 3;
/// A frame that changes more than this is a flash or a tracking error.
const MAX_MOVING: f64 = 0.4;

/// The area the subject covers over the whole shot, in canvas pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubjectExtent {
    bounds: [f64; 4],
    /// Typical size of the subject in a single frame.
    size: f64,
}

/// Widen a span of `limit` pixels by one if its length is odd, where there is
/// room. Video encoders need even sides, and would add a black line.
pub(crate) fn even_span(lo: i32, hi: i32, limit: i32) -> (i32, i32) {
    match (hi - lo) % 2 {
        0 => (lo, hi),
        _ if hi < limit => (lo, hi + 1),
        _ if lo > 0 => (lo - 1, hi),
        _ => (lo, hi),
    }
}

impl SubjectExtent {
    /// Tight pixel bounds of where the subject moves across the shot, with even
    /// sides where the canvas allows.
    pub fn tight_bounds(&self, canvas: (usize, usize)) -> OfxRectI {
        self.crop(0.0, canvas)
    }

    /// Typical size of the subject in a single frame, in canvas pixels.
    pub fn size(&self) -> f64 {
        self.size
    }

    /// The area to show, with `room` times the subject's size on every side.
    /// Its sides are even where the canvas allows, as video encoders require.
    pub fn crop(&self, room: f32, canvas: (usize, usize)) -> OfxRectI {
        let room = f64::from(room.max(0.0)) * self.size;
        let side = |lo: f64, hi: f64, limit: usize| {
            let limit = limit as i32;
            let lo = ((lo - room).floor() as i32).clamp(0, limit - 1);
            let hi = ((hi + room).ceil() as i32).clamp(lo + 1, limit);
            even_span(lo, hi, limit)
        };
        let [x1, y1, x2, y2] = self.bounds;
        let (x1, x2) = side(x1, x2, canvas.0);
        let (y1, y2) = side(y1, y2, canvas.1);
        OfxRectI { x1, y1, x2, y2 }
    }
}

/// One frame's part of the grid.
struct Tile {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    color: Vec<Option<Rgba>>,
    /// Cells covered by the people mask, if there is one.
    people: Option<Vec<bool>>,
}

impl Tile {
    fn cells(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        (0..self.w * self.h).map(|k| (k, self.x + k % self.w, self.y + k / self.w))
    }
}

struct Grid {
    w: usize,
    h: usize,
}

/// Grid cells where one frame shows the subject.
type Marks = Vec<usize>;

impl CleanPlate {
    /// Find the subject. `read` returns a frame, with a people mask if one can
    /// be made. Masks the plate was built with are reused.
    pub fn find_subject(
        &self,
        mut read: impl FnMut(usize) -> Option<PlateFrame>,
    ) -> Option<SubjectExtent> {
        let reachable: Vec<_> = (0..self.plan.frames.len())
            .filter(|&i| self.plan.frames[i].is_some())
            .collect();
        let count = SUBJECT_SAMPLES.min(reachable.len());
        let side = reachable.iter().filter_map(|&i| self.plan.frames[i]).filter_map(|f| {
            let r = f.rects.union()?;
            Some(r.width().max(r.height()) as usize)
        });
        let cell = (side.min()? / FRAME_CELLS).max(1);
        let grid = Grid {
            w: self.plan.w.div_ceil(cell),
            h: self.plan.h.div_ceil(cell),
        };
        let tiles: Vec<_> = (0..count)
            .filter_map(|k| {
                let i = reachable[k * (reachable.len() - 1) / (count - 1).max(1)];
                let frame = read(i)?;
                (frame.pixels.rect() == self.plan.bounds).then(|| self.tile(i, &frame, cell))?
            })
            .collect();

        let motion = grid.motion(&tiles);
        let people: Vec<Marks> = tiles.iter().map(|tile| {
            let mask = tile.people.as_deref().unwrap_or(&[]);
            tile.cells().filter(|c| mask.get(c.0) == Some(&true))
                .map(|(_, x, y)| y * grid.w + x).collect()
        }).collect();
        let seen: Vec<_> = tiles.iter().map(|tile| tile.color.iter().flatten().count()).collect();
        let marks = if grid.trust_people(&people, &motion, &seen) { people } else { motion };
        let [x1, y1, x2, y2] = grid.extent(&marks)?;
        let kept = |k: &&usize| {
            let (x, y) = (**k % grid.w, **k / grid.w);
            (x1..=x2).contains(&x) && (y1..=y2).contains(&y)
        };
        let mut sizes: Vec<_> = marks.iter().filter_map(|marks| {
            let xs = trimmed(marks.iter().filter(kept).map(|k| k % grid.w).collect())?;
            let ys = trimmed(marks.iter().filter(kept).map(|k| k / grid.w).collect())?;
            let size = (((xs.1 - xs.0 + 1) * (ys.1 - ys.0 + 1)) as f64).sqrt();
            Some((size, marks.len()))
        }).collect();
        if sizes.iter().filter(|s| s.1 > 1).count() < MIN_FRAMES {
            return None;
        }
        // Weighted, so frames that only catch a glimpse do not set the size.
        sizes.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut left = sizes.iter().map(|s| s.1).sum::<usize>() / 2;
        let size = sizes.iter().find(|s| {
            let found = s.1 >= left;
            left = left.saturating_sub(s.1);
            found
        })?.0;
        if size < MIN_SIZE {
            return None;
        }
        let scale = cell as f64;
        Some(SubjectExtent {
            bounds: [x1 as f64 * scale, y1 as f64 * scale, (x2 + 1) as f64 * scale, (y2 + 1) as f64 * scale],
            size: size * scale,
        })
    }

    fn tile(&self, i: usize, frame: &PlateFrame, cell: usize) -> Option<Tile> {
        const TAPS: usize = 4;
        let geometry = self.plan.frames[i]?;
        let r = geometry.rects.union()?;
        let (x, y) = (r.x1 as usize / cell, r.y1 as usize / cell);
        let w = (r.x2 as usize).div_ceil(cell) - x;
        let h = (r.y2 as usize).div_ceil(cell) - y;
        let view = frame.pixels.view();
        let lut = self.photo[i].bake_lut();
        let color = (0..w * h).into_par_iter().map(|k| {
            let mut sum = [0.0; 4];
            let mut n = 0;
            for tap in 0..TAPS * TAPS {
                let at = |base: usize, tap: usize| base * cell + (2 * tap + 1) * cell / (2 * TAPS);
                let (u, v) = (at(x + k % w, tap % TAPS), at(y + k / w, tap / TAPS));
                if u >= self.plan.w || v >= self.plan.h || !geometry.rects.contains(u, v) {
                    continue;
                }
                if let Some(c) = source_color(&view, self.plan.source(i, geometry, u, v)) {
                    let c = lut.apply(&c);
                    sum.iter_mut().zip(c).for_each(|(s, c)| *s += c);
                    n += 1;
                }
            }
            // A cell the frame only partly covers is not comparable.
            (n > TAPS * TAPS / 2).then(|| sum.map(|s| s / n as f32))
        }).collect();
        let stored = self.matte[i].as_ref().filter(|_| self.ml_matte[i]);
        let people = stored.or(frame.matte.as_ref()).map(|mask: &ForegroundMask| {
            (0..w * h).map(|k| {
                let (u, v) = ((x + k % w) * cell + cell / 2, (y + k / w) * cell + cell / 2);
                if u >= self.plan.w || v >= self.plan.h {
                    return false;
                }
                let p = self.plan.source(i, geometry, u, v);
                let b = view.bounds;
                p.x >= f64::from(b.x1) && p.x < f64::from(b.x2)
                    && p.y >= f64::from(b.y1) && p.y < f64::from(b.y2)
                    && mask.at(v2(p.x, p.y), b) >= 0.5
            }).collect()
        });
        Some(Tile { x, y, w, h, color, people })
    }
}

/// The range that holds all but the outermost 1% on each side.
fn trimmed(mut values: Vec<usize>) -> Option<(usize, usize)> {
    values.sort_unstable();
    let cut = values.len() / 100;
    Some((*values.get(cut)?, values[values.len() - 1 - cut]))
}

impl Grid {
    fn around(&self, k: usize, r: usize) -> impl Iterator<Item = usize> + '_ {
        let (x, y) = (k % self.w, k / self.w);
        let xs = x.saturating_sub(r)..=(x + r).min(self.w - 1);
        (y.saturating_sub(r)..=(y + r).min(self.h - 1))
            .flat_map(move |y| xs.clone().map(move |x| y * self.w + x))
    }

    /// Cells in each frame that differ from the scene's typical color there.
    fn motion(&self, tiles: &[Tile]) -> Vec<Marks> {
        let mut seen = vec![Vec::new(); self.w * self.h];
        for tile in tiles {
            for (k, x, y) in tile.cells() {
                if let Some(c) = tile.color[k] {
                    seen[y * self.w + x].push(c);
                }
            }
        }
        let typical: Vec<Option<Rgba>> = seen.into_par_iter().map(|colors| {
            // With two views there is no telling which one shows the scene.
            (colors.len() >= 3).then(|| {
                let mut out = [0.0; 4];
                for (c, out) in out.iter_mut().enumerate() {
                    let mut values: Vec<_> = colors.iter().map(|color| color[c]).collect();
                    let mid = values.len() / 2;
                    *out = *values.select_nth_unstable_by(mid, f32::total_cmp).1;
                }
                out
            })
        }).collect();
        // Small alignment errors and parallax only bring in a neighbor's color,
        // so a color within the neighborhood's range is not motion.
        let range: Vec<_> = (0..typical.len()).into_par_iter().map(|k| {
            typical[k]?;
            let mut range = ([f32::INFINITY; 4], [f32::NEG_INFINITY; 4]);
            for color in self.around(k, 1).filter_map(|n| typical[n]) {
                for (c, &v) in color.iter().enumerate() {
                    range.0[c] = range.0[c].min(v);
                    range.1[c] = range.1[c].max(v);
                }
            }
            Some(range)
        }).collect();
        tiles.par_iter().map(|tile| {
            let mut compared = 0;
            let mut moving = vec![false; tile.w * tile.h];
            for (k, x, y) in tile.cells() {
                let Some((color, (lo, hi))) = tile.color[k].zip(range[y * self.w + x]) else {
                    continue;
                };
                compared += 1;
                let mut nearest = color;
                for c in 0..4 {
                    nearest[c] = color[c].clamp(lo[c], hi[c]);
                }
                moving[k] = motion_difference(color, nearest) > MOTION;
            }
            let marks: Marks = tile.cells().filter(|&(k, _, _)| moving[k])
                .map(|(_, x, y)| y * self.w + x).collect();
            if marks.len() as f64 > MAX_MOVING * f64::from(compared) { Vec::new() } else { marks }
        }).collect()
    }

    /// Whether the people mask marks the subject. The model always looks for a
    /// person, so its mask is arbitrary in a shot of something else. `seen` is the
    /// number of cells each frame shows.
    fn trust_people(&self, people: &[Marks], motion: &[Marks], seen: &[usize]) -> bool {
        let found = people.iter().filter(|m| !m.is_empty()).count();
        if found * 3 < people.len().max(1) {
            return false;
        }
        let (mut moving, mut explained) = (0, 0);
        // Cells in and out of the mask, and how many of them move.
        let (mut inside, mut outside) = ([0, 0], [0, 0]);
        for ((people, motion), &seen) in people.iter().zip(motion).zip(seen) {
            let mut near = vec![false; self.w * self.h];
            for &k in people {
                self.around(k, 3).for_each(|n| near[n] = true);
            }
            moving += motion.len();
            explained += motion.iter().filter(|&&k| near[k]).count();
            if !motion.is_empty() {
                let mut masked = vec![false; self.w * self.h];
                people.iter().for_each(|&k| masked[k] = true);
                let both = motion.iter().filter(|&&k| masked[k]).count();
                inside = [inside[0] + people.len(), inside[1] + both];
                outside = [outside[0] + seen.saturating_sub(people.len()), outside[1] + motion.len() - both];
            }
        }
        let area: usize = people.iter().map(Vec::len).sum();
        // Ropes, shadows, parallax and bystanders can move more than the subject
        // does in total, but not as densely as a mask that follows it.
        let share = |[cells, moving]: [usize; 2]| moving as f64 / cells.max(1) as f64;
        let follows = share(inside) >= 3.0 * share(outside)
            && (share(inside) >= 0.5 || (share(inside) >= 0.25 && explained * 4 >= moving));
        // Little motion means the person is holding still.
        moving * 10 < area || explained * 2 >= moving || follows
    }

    /// Bounds of the main region the marks cover over time, as inclusive cells.
    fn extent(&self, marks: &[Marks]) -> Option<[usize; 4]> {
        let mut heat = vec![0usize; self.w * self.h];
        marks.iter().flatten().for_each(|&k| heat[k] += 1);
        // Join marks across the gaps the subject crosses between samples.
        let link = FRAME_CELLS / 40;
        let mut joined = vec![false; heat.len()];
        for k in (0..heat.len()).filter(|&k| heat[k] > 0) {
            self.around(k, link).for_each(|n| joined[n] = true);
        }
        let mut regions: Vec<(usize, Vec<usize>)> = Vec::new();
        for start in 0..joined.len() {
            if !std::mem::take(&mut joined[start]) {
                continue;
            }
            let mut cells = vec![start];
            let mut next = 0;
            while let Some(&k) = cells.get(next) {
                next += 1;
                for n in self.around(k, 1) {
                    if std::mem::take(&mut joined[n]) {
                        cells.push(n);
                    }
                }
            }
            cells.retain(|&k| heat[k] > 0);
            regions.push((cells.iter().map(|&k| heat[k]).sum(), cells));
        }
        let most = regions.iter().map(|r| r.0).max()?;
        // A subject that pauses or is briefly hidden leaves several regions.
        regions.retain(|r| r.0 * 3 >= most);
        let spread = |axis: &dyn Fn(usize) -> usize| {
            trimmed(regions.iter().flat_map(|r| &r.1)
                .flat_map(|&k| std::iter::repeat_n(axis(k), heat[k])).collect())
        };
        let (x1, x2) = spread(&|k| k % self.w)?;
        let (y1, y2) = spread(&|k| k / self.w)?;
        Some([x1, y1, x2, y2])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::pipeline::FrameBuffer;
    use crate::math::Mat3;
    use crate::panogif::{CanvasMode, Projection};
    use crate::solver::CameraPath;
    use std::sync::Arc;

    const FRAMES: usize = 12;
    const FRAME: (usize, usize) = (160, 100);

    /// A shot panning 8 pixels a frame over a textured scene, with a red
    /// rectangle at `subject(frame)` in canvas pixels.
    fn find(
        subject: impl Fn(usize) -> Option<[usize; 4]>,
        mask: Option<[usize; 4]>,
        flash: Option<usize>,
    ) -> Option<SubjectExtent> {
        let inside = |r: [usize; 4], x, y| (r[0]..r[2]).contains(&x) && (r[1]..r[3]).contains(&y);
        let read = |i: usize| {
            let (w, h) = FRAME;
            let mut fb = FrameBuffer::new(w as u32, h as u32);
            for (k, pixel) in fb.data.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let (x, y) = (k % w + 8 * i, k / w);
                let shade = (60 + (x / 10 * 37 + y / 10 * 53) % 90) as u8;
                *pixel = match subject(i) {
                    _ if flash == Some(i) => [255; 4],
                    Some(r) if inside(r, x, y) => [230, 20, 20, 255],
                    _ => [shade, shade, shade, 255],
                };
            }
            let matte = mask.and_then(|r| {
                let on = |k: usize| f32::from(inside(r, k % w + 8 * i, k / w));
                ForegroundMask::new(w, h, (0..w * h).map(on).collect())
            });
            Some(PlateFrame { pixels: Arc::new(fb), matte })
        };
        let poses = (0..FRAMES).map(|i| Some(Mat3::translation(8.0 * i as f64, 0.0))).collect();
        let path = CameraPath::from_affine(poses, FRAME);
        let bounds = OfxRectI { x1: 0, y1: 0, x2: FRAME.0 as i32, y2: FRAME.1 as i32 };
        let plan = crate::panogif::ProjectedPlan::new(&path, bounds, Projection::Planar, 1 << 20)?;
        let plate = CleanPlate::build(plan, &path, CanvasMode::Medoid, None, |i| {
            Ok::<_, ()>(read(i))
        }).unwrap();
        plate.find_subject(read)
    }

    fn walker(i: usize) -> Option<[usize; 4]> {
        Some([40 + 10 * i, 30, 52 + 10 * i, 60])
    }

    fn assert_near(extent: SubjectExtent, expected: [f64; 4]) {
        for (a, b) in extent.bounds.into_iter().zip(expected) {
            assert!((a - b).abs() <= 4.0, "{:?} is not near {expected:?}", extent.bounds);
        }
    }

    #[test]
    fn follows_a_moving_subject_across_the_shot() {
        let extent = find(walker, None, None).unwrap();
        assert_near(extent, [40.0, 30.0, 162.0, 60.0]);
        assert!((extent.size - 360f64.sqrt()).abs() < 3.0, "{}", extent.size);
        assert_eq!(find(walker, None, Some(5)).map(|e| e.size), Some(extent.size));
    }

    #[test]
    fn a_still_scene_has_no_subject() {
        assert_eq!(find(|_| None, None, None), None);
    }

    #[test]
    fn a_people_mask_finds_someone_holding_still() {
        let person = [90, 20, 120, 80];
        let extent = find(|_| Some(person), Some(person), None).unwrap();
        assert_near(extent, [90.0, 20.0, 120.0, 80.0]);
    }

    #[test]
    fn motion_overrules_a_mask_of_something_else() {
        let extent = find(walker, Some([90, 80, 130, 98]), None).unwrap();
        assert_near(extent, [40.0, 30.0, 162.0, 60.0]);
    }

    #[test]
    fn a_mask_that_follows_the_motion_is_trusted_in_a_busy_scene() {
        let grid = Grid { w: 100, h: 100 };
        let block = |x: usize, y: usize, w: usize, h: usize| -> Marks {
            (y..y + h).flat_map(|y| (x..x + w).map(move |x| y * 100 + x)).collect()
        };
        let ropes = || (0..100).step_by(6).flat_map(|y| block(0, y, 100, 1));
        let seen = [10_000; 4];
        let person: Vec<_> = (0..4).map(|i| block(5, 10 + 20 * i, 20, 20)).collect();
        let motion: Vec<Marks> = person.iter().map(|p| {
            let mut all: Marks = p.iter().copied().chain(ropes()).collect();
            all.sort_unstable();
            all.dedup();
            all
        }).collect();
        assert!(motion[0].len() > 4 * person[0].len());
        assert!(grid.trust_people(&person, &motion, &seen));
        // The same mask on something that stands still while the rest moves.
        let motion: Vec<Marks> = (0..4).map(|_| ropes().collect()).collect();
        assert!(!grid.trust_people(&person, &motion, &seen));
    }

    #[test]
    fn crop_room_scales_with_the_subject_and_stays_on_the_canvas() {
        let extent = SubjectExtent { bounds: [100.0, 50.0, 141.0, 90.0], size: 40.0 };
        let sides = |r: OfxRectI| [r.x1, r.y1, r.x2, r.y2];
        assert_eq!(sides(extent.crop(0.0, (400, 200))), [100, 50, 142, 90]);
        assert_eq!(sides(extent.crop(0.5, (400, 200))), [80, 30, 162, 110]);
        assert_eq!(sides(extent.crop(9.0, (400, 200))), [0, 0, 400, 200]);
        assert_eq!(sides(extent.crop(9.0, (401, 201))), [0, 0, 401, 201]);
    }
}
