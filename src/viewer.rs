//! Pictures of the work in progress, for a window to show.
//!
//! The work offers pictures through [`Viewer::offer`] and never waits for them
//! to be seen. A picture is only made if somebody has looked recently and the
//! last one has been up for long enough, so a run without a window pays for
//! two atomic loads and a clock read. Every picture stands on its own, so it
//! does no harm to miss some.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::math::{v2, Mat3, Vec2};
use crate::progress::Stage;

/// How long a picture of the footage stays. Consecutive ones can be unrelated,
/// so a faster pace would flicker, badly so for fireworks.
pub const FOOTAGE: Duration = Duration::from_millis(250);
/// For pictures that change a little at a time.
pub const STEADY: Duration = Duration::from_millis(125);
/// For comparisons, which take a moment to read.
pub const COMPARISON: Duration = Duration::from_millis(500);
/// For two matched frames, which are first compared and then moved together.
pub const MATCHED: Duration = Duration::from_millis(2600);

/// How long an [announcement](Viewer::announce) waits to be seen. Older ones
/// would turn up out of nowhere.
const NEWS: Duration = Duration::from_secs(2);
/// Without a look for this long, nobody is watching.
const ATTENTION: Duration = Duration::from_secs(1);
/// The long side of pictures made from full-size frames and canvases.
pub const LONG_SIDE: usize = 640;

/// A small grey picture.
#[derive(Clone, Debug, PartialEq)]
pub struct Grey {
    pub width: usize,
    pub height: usize,
    pub luma: Vec<u8>,
}

/// A small color picture. RGBA, not premultiplied.
#[derive(Clone, Debug, PartialEq)]
pub struct Color {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
}

/// A detail that was matched between frames. Positions are fractions of the
/// frame's width and height.
#[derive(Clone, Debug, PartialEq)]
pub struct Mark {
    /// Measured positions, from the shown frame backwards.
    pub trail: Vec<(f32, f32)>,
    /// Whether it agrees with the movement of the camera.
    pub used: bool,
}

/// Two frames, and where the earlier one belongs on the later one.
#[derive(Clone, Debug)]
pub struct Pair {
    pub earlier: Arc<Grey>,
    pub later: Arc<Grey>,
    pub frames: (usize, usize),
    /// Position in the earlier frame to position in the later one, both as
    /// fractions of the frame.
    pub warp: Mat3,
}

/// How the view changed between two frames.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Movement {
    /// How far the middle of the view moved, in widths and heights of the
    /// earlier frame.
    pub right: f64,
    pub down: f64,
    /// How far the picture turned, in degrees.
    pub turn: f64,
    /// Above 1 if the later frame shows things larger.
    pub closer: f64,
}

impl Pair {
    /// Where a position in the earlier frame belongs on the later one. `None`
    /// behind the camera, where the warp would give a mirrored ghost.
    pub fn place(&self, (x, y): (f32, f32)) -> Option<(f32, f32)> {
        let p = v2(f64::from(x), f64::from(y));
        in_front(&self.warp, p).then(|| self.warp.transform_point(p)).map(|p| (p.x as f32, p.y as f32))
    }

    pub fn movement(&self) -> Movement {
        const STEP: f64 = 1e-3;
        let (w, h) = (self.later.width as f64, self.later.height as f64);
        let middle = v2(0.5, 0.5);
        let from = self.warp.inverse().transform_point(middle);
        // Around the middle, in pixels, so that a turn is a turn.
        let at = self.warp.transform_point(middle);
        let (x, y) = (
            self.warp.transform_point(v2(0.5 + STEP / w, 0.5)),
            self.warp.transform_point(v2(0.5, 0.5 + STEP / h)),
        );
        let [a, b, c, d] = [(x.x - at.x) * w, (y.x - at.x) * w, (x.y - at.y) * h, (y.y - at.y) * h].map(|v| v / STEP);
        Movement {
            right: from.x - 0.5,
            down: from.y - 0.5,
            turn: (c - b).atan2(a + d).to_degrees(),
            closer: (a * d - b * c).abs().sqrt(),
        }
    }

    /// Both pictures, with the differences in brightness taken out as in
    /// [`overlay`].
    pub fn levelled(&self) -> [Grey; 2] {
        const STEP: usize = 4;
        let back = self.warp.inverse();
        let later = &self.later;
        let places = (0..later.height).step_by(STEP)
            .flat_map(|y| (0..later.width).step_by(STEP).map(move |x| (x, y)));
        let levels = Levels::of(places.filter_map(|(x, y)| {
            let p = v2((x as f64 + 0.5) / later.width as f64, (y as f64 + 0.5) / later.height as f64);
            let earlier = in_front(&back, p).then(|| self.earlier.at(back.transform_point(p))).flatten()?;
            Some((earlier, f32::from(later.luma[y * later.width + x])))
        }));
        let change = |image: &Grey, show: &dyn Fn(f32) -> f32| {
            let table: Vec<u8> = (0..=255).map(|v: u8| show(f32::from(v)).round() as u8).collect();
            Grey { luma: image.luma.iter().map(|&v| table[usize::from(v)]).collect(), ..*image }
        };
        [change(&self.earlier, &|v| levels.earlier(v)), change(&self.later, &|v| levels.later(v))]
    }
}

/// Two matched frames, and the details that were matched.
#[derive(Clone, Debug)]
pub struct Matched {
    pub pair: Pair,
    /// Some of the details, spread over the frame.
    pub joins: Vec<Join>,
    /// How many details agree with the warp, and how many were matched.
    pub agree: (usize, usize),
}

/// One detail in two frames, in fractions of each.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Join {
    pub earlier: (f32, f32),
    pub later: (f32, f32),
    /// Whether it agrees with the warp.
    pub used: bool,
}

/// Where the camera looked, one point per frame. `None` where it is unknown.
pub type Route = Vec<Option<(f32, f32)>>;

/// How the camera path looks after one step of the optimizer.
#[derive(Clone, Debug)]
pub struct Solving {
    pub step: usize,
    pub steps: usize,
    /// This is the second attempt, with the lens distortion taken out.
    pub lens: bool,
    /// One pair of frames, placed by the current path.
    pub pair: Option<CloseUp>,
    /// Overall mismatch after each step, relative to the start of this solve.
    pub trend: Vec<f32>,
    pub start: Arc<Route>,
    pub now: Route,
    /// The outlines of some frames, in the units of the route.
    pub outlines: Vec<[(f32, f32); 4]>,
}

#[derive(Clone, Debug)]
pub struct CloseUp {
    pub pair: Pair,
    /// The part of the later frame to look at.
    pub center: (f32, f32),
    /// Median distance between matched details, in pixels of the clip, at the
    /// start and now.
    pub gap: (f32, f32),
}

#[derive(Clone, Debug)]
pub enum Painting {
    /// A frame was just added. Its outline is in fractions of the canvas.
    Landed { frame: usize, outline: Vec<(f32, f32)> },
    /// The colors of the whole canvas are being chosen again. Counts bands.
    Cleaning { done: Arc<AtomicUsize>, total: usize },
    Done,
}

#[derive(Clone, Debug)]
pub enum Scene {
    /// A frame that is being read or compared.
    Frame { image: Grey, frame: usize },
    Tracked { image: Grey, frame: usize, marks: Vec<Mark> },
    Aligned(Pair),
    /// Two frames that are further apart and were found to match.
    Matched(Box<Matched>),
    Solving(Box<Solving>),
    Canvas { image: Arc<Color>, state: Painting },
    /// The chosen loop. `ends` holds its first frame and the one that would
    /// follow its last, but names the first and the last. `seam` is from
    /// `LoopTrim`.
    Looped { ends: Pair, seam: f32 },
    /// A frame of the result.
    Finished { image: Color, frame: usize },
}

#[derive(Debug)]
pub struct Picture {
    pub stage: Stage,
    pub scene: Scene,
    /// Frames in the clip, or zero if that is not known.
    pub clip: usize,
    /// Counts up with each picture of a job.
    pub serial: u64,
}

/// Holds the latest picture of one job.
#[derive(Default)]
pub struct Viewer {
    slot: Mutex<Option<Arc<Picture>>>,
    /// An announcement that was not seen yet, and when it was made.
    news: Mutex<Option<(u64, Arc<Picture>)>>,
    /// Frames in the clip, or zero if that is not known.
    clip: AtomicUsize,
    /// Milliseconds on [`clock`], or zero if nobody ever looked.
    looked: AtomicU64,
    /// Nothing but a new stage is accepted before this time, in milliseconds.
    next: AtomicU64,
    /// Not even a new stage is accepted before this time.
    next_stage: AtomicU64,
    /// Every picture, however briefly it would have been shown.
    #[cfg(test)]
    pub record: Mutex<Option<Vec<Arc<Picture>>>>,
}

/// Milliseconds since the first call, plus one.
fn clock() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1
}

impl Viewer {
    /// The latest picture. Calling this is what keeps new ones coming.
    pub fn look(&self) -> Option<Arc<Picture>> {
        self.looked.store(clock(), Ordering::Relaxed);
        self.slot.lock().unwrap().clone()
    }

    #[cfg(test)]
    fn recording(&self) -> bool {
        self.record.lock().unwrap().is_some()
    }

    #[cfg(not(test))]
    fn recording(&self) -> bool {
        false
    }

    pub fn watched(&self) -> bool {
        if self.recording() {
            return true;
        }
        let looked = self.looked.load(Ordering::Relaxed);
        looked != 0 && clock().saturating_sub(looked) < ATTENTION.as_millis() as u64
    }

    pub fn set_clip(&self, frames: usize) {
        self.clip.store(frames, Ordering::Relaxed);
    }

    /// Show what `make` returns, unless nobody is watching or the last picture
    /// has not had its time. A new stage takes over from the last one sooner.
    pub fn offer(&self, stage: Stage, stay: Duration, make: impl FnOnce() -> Option<Scene>) {
        if self.recording() {
            return self.put(stage, stay, make);
        }
        if !self.watched() || clock() < self.next_stage.load(Ordering::Relaxed) {
            return;
        }
        let same_stage = || self.slot.lock().unwrap().as_ref().is_some_and(|picture| picture.stage == stage);
        if clock() < self.next.load(Ordering::Relaxed) && same_stage() {
            return;
        }
        self.put(stage, stay, make);
    }

    /// Like [`offer`](Self::offer), for moments that should not be missed: it
    /// does not wait for the last picture to have had its time.
    pub fn insist(&self, stage: Stage, stay: Duration, make: impl FnOnce() -> Option<Scene>) {
        if self.watched() {
            self.put(stage, stay, make);
        }
    }

    /// Like [`insist`](Self::insist), and later pictures do not replace this one
    /// until it was taken with [`take_news`](Self::take_news).
    pub fn announce(&self, stage: Stage, stay: Duration, make: impl FnOnce() -> Option<Scene>) {
        if !self.watched() {
            return;
        }
        let mut made = false;
        self.put(stage, stay, || make().inspect(|_| made = true));
        if made {
            *self.news.lock().unwrap() = self.slot.lock().unwrap().clone().map(|picture| (clock(), picture));
        }
    }

    pub fn has_news(&self) -> bool {
        let news = self.news.lock().unwrap();
        news.as_ref().is_some_and(|(made, _)| clock() - made < NEWS.as_millis() as u64)
    }

    pub fn take_news(&self) -> Option<Arc<Picture>> {
        let fresh = self.has_news();
        self.news.lock().unwrap().take().filter(|_| fresh).map(|(_, picture)| picture)
    }

    fn put(&self, stage: Stage, stay: Duration, make: impl FnOnce() -> Option<Scene>) {
        // Made outside the lock, so that the window never waits for it.
        let Some(scene) = make() else { return };
        let now = clock();
        self.next.store(now + stay.as_millis() as u64, Ordering::Relaxed);
        self.next_stage.store(now + stay.min(STEADY).as_millis() as u64, Ordering::Relaxed);
        let mut slot = self.slot.lock().unwrap();
        let serial = slot.as_ref().map_or(1, |picture| picture.serial + 1);
        let clip = self.clip.load(Ordering::Relaxed);
        let picture = Arc::new(Picture { stage, scene, clip, serial });
        #[cfg(test)]
        self.record.lock().unwrap().iter_mut().for_each(|all| all.push(Arc::clone(&picture)));
        *slot = Some(picture);
    }
}

/// The size of a `width` × `height` picture made to fit [`LONG_SIDE`].
pub fn reduced(width: usize, height: usize) -> (usize, usize) {
    let long = width.max(height).max(1);
    let fit = |side: usize| (side * LONG_SIDE.min(long) / long).max(1);
    (fit(width), fit(height))
}

impl Color {
    /// Pick pixels of a larger picture. `pixel` gets positions in that picture.
    pub fn sample(width: usize, height: usize, pixel: impl Fn(usize, usize) -> [u8; 4] + Sync) -> Self {
        use rayon::prelude::*;
        let (w, h) = reduced(width, height);
        let mut rgba = vec![0; w * h * 4];
        rgba.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
            let from = (2 * y + 1) * height / (2 * h);
            for (x, out) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                out.copy_from_slice(&pixel((2 * x + 1) * width / (2 * w), from));
            }
        });
        Self { width: w, height: h, rgba }
    }

    /// A smaller copy of 8-bit RGBA pixels without row padding.
    pub fn of_rgba(width: usize, height: usize, rgba: &[u8]) -> Option<Self> {
        (width > 0 && height > 0 && rgba.len() >= width * height * 4).then(|| {
            Self::sample(width, height, |x, y| {
                let at = (y * width + x) * 4;
                [rgba[at], rgba[at + 1], rgba[at + 2], rgba[at + 3]]
            })
        })
    }
}

impl Grey {
    pub fn of_rgba(width: usize, height: usize, rgba: &[u8]) -> Option<Self> {
        let small = Color::of_rgba(width, height, rgba)?;
        let luma = small.rgba.as_chunks::<4>().0.iter()
            .map(|p| ((54 * u32::from(p[0]) + 183 * u32::from(p[1]) + 19 * u32::from(p[2])) >> 8) as u8)
            .collect();
        Some(Self { width: small.width, height: small.height, luma })
    }

    /// Brightness at a position in fractions of the picture.
    fn at(&self, p: Vec2) -> Option<f32> {
        if !(0.0..=1.0).contains(&p.x) || !(0.0..=1.0).contains(&p.y) {
            return None;
        }
        let x = (p.x * self.width as f64 - 0.5).clamp(0.0, (self.width - 1) as f64);
        let y = (p.y * self.height as f64 - 0.5).clamp(0.0, (self.height - 1) as f64);
        let (x0, y0) = (x as usize, y as usize);
        let (x1, y1) = ((x0 + 1).min(self.width - 1), (y0 + 1).min(self.height - 1));
        let (tx, ty) = ((x - x0 as f64) as f32, (y - y0 as f64) as f32);
        let get = |x: usize, y: usize| f32::from(self.luma[y * self.width + x]);
        let top = get(x0, y0) * (1.0 - tx) + get(x1, y0) * tx;
        let bottom = get(x0, y1) * (1.0 - tx) + get(x1, y1) * tx;
        Some(top * (1.0 - ty) + bottom * ty)
    }

    /// The same picture with every position moved. `from` gives the place in
    /// this picture that belongs at a position of the new one.
    pub fn moved(&self, from: impl Fn(Vec2) -> Vec2) -> Self {
        let mut luma = Vec::with_capacity(self.luma.len());
        for y in 0..self.height {
            for x in 0..self.width {
                let p = v2((x as f64 + 0.5) / self.width as f64, (y as f64 + 0.5) / self.height as f64);
                luma.push(self.at(from(p)).unwrap_or(0.0) as u8);
            }
        }
        Self { width: self.width, height: self.height, luma }
    }
}

/// Whether a position is in front of the camera after a warp.
fn in_front(warp: &Mat3, p: Vec2) -> bool {
    let m = warp.m;
    (m[2][0] * p.x + m[2][1] * p.y + m[2][2]) / m[2][2] > 1e-6
}

/// Takes out the overall difference in brightness between two frames, and
/// brightens dark ones.
struct Levels {
    mean: [f64; 2],
    gain: f64,
    lift: f32,
}

impl Levels {
    /// From the brightness of the same places in the earlier and the later frame.
    fn of(both: impl Iterator<Item = (f32, f32)>) -> Self {
        let (mut n, mut sums, mut squares) = (0.0f64, [0.0f64; 2], [0.0f64; 2]);
        for (a, b) in both {
            n += 1.0;
            for (i, v) in [f64::from(a), f64::from(b)].into_iter().enumerate() {
                sums[i] += v;
                squares[i] += v * v;
            }
        }
        let mean = sums.map(|s| s / n.max(1.0));
        let spread = [0, 1].map(|i| (squares[i] / n.max(1.0) - mean[i] * mean[i]).max(1.0).sqrt());
        Self {
            mean,
            gain: (spread[1] / spread[0]).clamp(0.5, 2.0),
            lift: (45.0 / spread[1]).clamp(1.0, 3.0) as f32,
        }
    }

    fn later(&self, v: f32) -> f32 {
        let mean = self.mean[1] as f32;
        ((v - mean) * self.lift + mean.max(if self.lift > 1.0 { 70.0 } else { 0.0 })).clamp(0.0, 255.0)
    }

    fn earlier(&self, v: f32) -> f32 {
        self.later(((f64::from(v) - self.mean[0]) * self.gain + self.mean[1]).clamp(0.0, 255.0) as f32)
    }
}

/// Lay the earlier frame over the later one in two tints that cancel: equal
/// brightness gives neutral grey. Where only the later frame has a picture, it
/// is dark. `center` and `zoom` choose the part of the later frame to draw.
///
/// The overall difference in brightness is taken out first, as it would tint
/// everything and says nothing about how well the frames line up. Dark frames
/// are brightened, or a night shot would be too dim to compare.
pub fn overlay(pair: &Pair, center: (f32, f32), zoom: f32, size: (usize, usize)) -> Color {
    let (w, h) = (size.0.max(1), size.1.max(1));
    let back = pair.warp.inverse();
    let mut seen = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let p = v2(
                f64::from(center.0) + ((x as f64 + 0.5) / w as f64 - 0.5) / f64::from(zoom),
                f64::from(center.1) + ((y as f64 + 0.5) / h as f64 - 0.5) / f64::from(zoom),
            );
            // Behind the camera, the warp would show a mirrored ghost.
            let earlier = in_front(&back, p).then(|| pair.earlier.at(back.transform_point(p))).flatten();
            seen.push((earlier, pair.later.at(p)));
        }
    }
    let levels = Levels::of(seen.iter().filter_map(|&(a, b)| a.zip(b)));
    let mut rgba = Vec::with_capacity(w * h * 4);
    for (earlier, later) in seen {
        let color = match (earlier, later) {
            (Some(a), Some(b)) => {
                let (a, b) = (levels.earlier(a), levels.later(b));
                [a, (a + b) * 0.5, b].map(|v| v.round() as u8)
            }
            (None, Some(b)) => [(levels.later(b) * 0.35) as u8; 3],
            _ => [0; 3],
        };
        rgba.extend_from_slice(&[color[0], color[1], color[2], 255]);
    }
    Color { width: w, height: h, rgba }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texture(shift: f64, gain: f64) -> Grey {
        let (width, height) = (96, 64);
        let luma = (0..width * height)
            .map(|i| {
                let (x, y) = ((i % width) as f64 + shift, (i / width) as f64);
                ((110.0 + 50.0 * (x * 0.31).sin() + 40.0 * (y * 0.23 + x * 0.05).cos()) * gain) as u8
            })
            .collect();
        Grey { width, height, luma }
    }

    fn frame() -> Option<Scene> {
        Some(Scene::Frame { image: texture(0.0, 1.0), frame: 0 })
    }

    /// The largest difference between the channels of any overlapping pixel.
    fn tint(image: &Color) -> u8 {
        let inside = |i: &usize| (12..84).contains(&(i % 96));
        (0..image.width * image.height).filter(inside)
            .map(|i| image.rgba[i * 4].abs_diff(image.rgba[i * 4 + 2]))
            .max().unwrap()
    }

    #[test]
    fn news_waits_to_be_seen() {
        let viewer = Viewer::default();
        viewer.announce(Stage::Looping, COMPARISON, || panic!("nobody is watching"));
        assert!(viewer.look().is_none() && !viewer.has_news());
        viewer.announce(Stage::Looping, COMPARISON, || None);
        assert!(!viewer.has_news());
        viewer.announce(Stage::Looping, COMPARISON, frame);
        // The work has moved on before the next look.
        viewer.insist(Stage::Writing, FOOTAGE, frame);
        assert_eq!(viewer.look().unwrap().stage, Stage::Writing);
        assert!(viewer.has_news());
        assert_eq!(viewer.take_news().unwrap().stage, Stage::Looping);
        assert!(viewer.take_news().is_none() && !viewer.has_news());
    }

    #[test]
    fn nothing_is_made_unless_somebody_looks() {
        let viewer = Viewer::default();
        viewer.offer(Stage::Reading, STEADY, || panic!("nobody is watching"));
        viewer.insist(Stage::Reading, STEADY, || panic!("nobody is watching"));
        assert!(viewer.look().is_none());
        viewer.offer(Stage::Reading, STEADY, frame);
        assert_eq!(viewer.look().unwrap().serial, 1);
    }

    #[test]
    fn a_picture_gets_its_time_but_not_from_the_next_stage() {
        let viewer = Viewer::default();
        viewer.look();
        let long = Duration::from_secs(60);
        viewer.offer(Stage::Revisits, long, frame);
        std::thread::sleep(STEADY + Duration::from_millis(30));
        viewer.offer(Stage::Revisits, long, || panic!("too soon"));
        viewer.offer(Stage::Optimizing, long, frame);
        assert_eq!(viewer.look().unwrap().stage, Stage::Optimizing);
        viewer.offer(Stage::Panorama, long, || panic!("too soon even for a new stage"));
        viewer.insist(Stage::Panorama, long, frame);
        let picture = viewer.look().unwrap();
        assert_eq!((picture.stage, picture.serial), (Stage::Panorama, 3));
    }

    #[test]
    fn aligned_frames_cancel_to_grey_despite_exposure() {
        // The later frame shows what was 6 pixels further right.
        let pair = |warp| Pair {
            earlier: Arc::new(texture(0.0, 1.0)),
            later: Arc::new(texture(6.0, 0.7)),
            frames: (0, 1),
            warp,
        };
        let right = overlay(&pair(Mat3::translation(-6.0 / 96.0, 0.0)), (0.5, 0.5), 1.0, (96, 64));
        let wrong = overlay(&pair(Mat3::IDENTITY), (0.5, 0.5), 1.0, (96, 64));
        assert!(tint(&right) <= 6, "aligned: {}", tint(&right));
        assert!(tint(&wrong) > 60, "misaligned: {}", tint(&wrong));
    }

    #[test]
    fn a_warp_is_told_as_a_movement() {
        let still = Arc::new(texture(0.0, 1.0));
        let moved = |warp| Pair { earlier: still.clone(), later: still.clone(), frames: (0, 1), warp }.movement();
        let close = |a: Movement, b: [f64; 4]| {
            let a = [a.right, a.down, a.turn, a.closer];
            assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-3), "{a:?} instead of {b:?}");
        };
        close(moved(Mat3::IDENTITY), [0.0, 0.0, 0.0, 1.0]);
        // What was in the middle went to the left, so the camera went right.
        close(moved(Mat3::translation(-0.25, 0.1)), [0.25, -0.1, 0.0, 1.0]);
        let middle = Mat3::translation(0.5, 0.5);
        let (pixels, back) = (Mat3::scale(96.0, 64.0), Mat3::scale(1.0 / 96.0, 1.0 / 64.0));
        let turn = back * Mat3::rotation(0.2) * Mat3::scale(1.5, 1.5) * pixels;
        close(moved(middle * turn * middle.inverse()), [0.0, 0.0, 0.2f64.to_degrees(), 1.5]);
    }

    #[test]
    fn levelling_takes_out_exposure() {
        let pair = Pair {
            earlier: Arc::new(texture(0.0, 1.0)),
            later: Arc::new(texture(6.0, 0.7)),
            frames: (0, 1),
            warp: Mat3::translation(-6.0 / 96.0, 0.0),
        };
        let [earlier, later] = pair.levelled();
        for (x, y) in [(10, 10), (40, 30), (80, 60)] {
            let (a, b) = (earlier.luma[y * 96 + x + 6], later.luma[y * 96 + x]);
            assert!(a.abs_diff(b) <= 6, "{a} against {b}");
        }
    }

    #[test]
    fn zooming_in_looks_at_the_chosen_part() {
        let still = Arc::new(texture(0.0, 1.0));
        let pair = Pair { earlier: still.clone(), later: still.clone(), frames: (0, 0), warp: Mat3::IDENTITY };
        let close = overlay(&pair, (0.25, 0.75), 4.0, (24, 16));
        // The middle of the close-up, against the same place in the frame.
        let at = (8 * 24 + 12) * 4;
        assert!(close.rgba[at].abs_diff(still.luma[48 * 96 + 24]) < 6);
    }

    #[test]
    fn reduced_pictures_keep_their_shape_and_colors() {
        assert_eq!(reduced(3840, 1920), (640, 320));
        assert_eq!(reduced(300, 200), (300, 200));
        let rgba: Vec<u8> = (0..1280 * 640).flat_map(|i| if i % 1280 < 640 { [200, 0, 0, 255] } else { [0, 0, 200, 255] }).collect();
        let small = Color::of_rgba(1280, 640, &rgba).unwrap();
        assert_eq!((small.width, small.height), (640, 320));
        assert_eq!(small.rgba[..4], [200, 0, 0, 255]);
        assert_eq!(small.rgba[639 * 4..640 * 4], [0, 0, 200, 255]);
        assert!(Color::of_rgba(4, 4, &[0; 8]).is_none());
    }
}
