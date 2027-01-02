//! Example pictures for the tooltips.
//!
//! Each one is a small synthetic shot run through the real renderers, so the
//! pictures cannot drift from what the controls do. The camera path is known,
//! which skips tracking and keeps them quick to draw.

use std::f32::consts::TAU;
use std::sync::Arc;

use image::imageops::{self, FilterType};
use image::{Rgba, RgbaImage};
use restframe::engine::pipeline::{
    render_frame, FrameBuffer, FrameSource, GuiParams, PipelineScratch,
};
use restframe::math::Mat3;
use restframe::panogif::{
    CanvasMode, CleanPlate, Diagnostic, ForegroundMask, LiveCompositeMode, PlateFrame,
    ProjectedPlan, Projection,
};
use restframe::params::{FallbackFill, MotionMode};
use restframe::photometric::TransferFn;
use restframe::solver::CameraPath;
use restframe::tracking::TrackModel;
use restframe::trajectory::Link;

use crate::app::ViewMode;

/// Size of a picture on its own, and of each one in a pair.
pub const SINGLE: (u32, u32) = (320, 156);
pub const PAIR: (u32, u32) = (156, 76);

/// What a tooltip can show.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Picture {
    Panogif,
    BorderFill,
    Projection(Projection),
    Canvas(CanvasMode),
    FullCanvas,
    Crop,
    CropRoom,
    Polish,
    PanoramaExposure,
    Background(u8),
    ShowLive,
    Live(LiveCompositeMode),
    Overlay(Diagnostic),
    View(ViewMode),
    Rotation,
    Scale,
    PanX,
    PanY,
    Reach,
    SearchAhead,
    BorderExposure,
    Fallback(FallbackFill),
}

/// One picture, or one half of a comparison. Several frames make an animation.
pub struct Panel {
    pub label: Option<&'static str>,
    pub frames: Vec<RgbaImage>,
}

impl Picture {
    /// Whether this is a comparison of two pictures.
    pub fn is_pair(self) -> bool {
        match self {
            Self::BorderFill
            | Self::FullCanvas
            | Self::Crop
            | Self::CropRoom
            | Self::Polish
            | Self::PanoramaExposure
            | Self::ShowLive
            | Self::Rotation
            | Self::Scale
            | Self::PanX
            | Self::PanY
            | Self::Reach
            | Self::SearchAhead
            | Self::BorderExposure => true,
            Self::Canvas(mode) => mode != CanvasMode::FirstWriter,
            Self::View(mode) => mode == ViewMode::SideBySide,
            _ => false,
        }
    }

    /// Draw it. Takes long enough to belong on a background thread.
    pub fn draw(self) -> Option<Vec<Panel>> {
        let size = if self.is_pair() { PAIR } else { SINGLE };
        let mut panels = self.panels()?;
        for panel in &mut panels {
            for frame in &mut panel.frames {
                *frame = fit(frame, size);
            }
        }
        Some(panels)
    }

    fn panels(self) -> Option<Vec<Panel>> {
        let base = Look::default();
        // Tint the current frame, so its edges can be told from the panorama.
        // Too little to count as the subject moving.
        let tinted = Look { tint: true, ..base };
        Some(match self {
            Self::Panogif => single(panorama(tinted)?),
            Self::Projection(projection) => single(vec![turn(projection)?]),
            Self::Canvas(CanvasMode::FirstWriter) => {
                single(panorama(Look { canvas: CanvasMode::FirstWriter, ..tinted })?)
            }
            Self::Canvas(canvas) => {
                let still = Look { live: None, ..base };
                pair(
                    ("First view", last(panorama(Look { canvas: CanvasMode::FirstWriter, ..still })?)),
                    ("Clean plate", last(panorama(Look { canvas, ..still })?)),
                )
            }
            Self::FullCanvas => pair(
                ("Off", panorama(tinted)?),
                ("On", panorama(Look { full: true, ..tinted })?),
            ),
            Self::Crop => {
                let look = Look { full: true, ..base };
                pair(
                    ("Off", panorama(look)?),
                    ("On", panorama(Look { crop: Some(0.5), ..look })?),
                )
            }
            Self::CropRoom => {
                // With a people mask, which also finds the walker at the ends
                // of the shot. Motion alone needs three views of a spot.
                let look = Look { full: true, canvas: CanvasMode::Ml, ..base };
                pair(
                    ("0%", panorama(Look { crop: Some(0.0), ..look })?),
                    ("100%", panorama(Look { crop: Some(1.0), ..look })?),
                )
            }
            Self::Polish => {
                let look = Look {
                    wobble: true, subject: false, live: None,
                    canvas: CanvasMode::FirstWriter, ..base
                };
                let detail = |look| {
                    Some(last(panorama(look)?).iter().map(|image| {
                        let crop = imageops::crop_imm(image, 188, 62, 78, 38).to_image();
                        imageops::resize(&crop, 312, 152, FilterType::Nearest)
                    }).collect())
                };
                pair(("Off", detail(look)?), ("On", detail(Look { polish: true, ..look })?))
            }
            Self::PanoramaExposure => {
                let look = Look { drift: true, canvas: CanvasMode::FirstWriter, subject: false, ..base };
                pair(
                    ("Off", panorama(look)?),
                    ("On", panorama(Look { even: true, ..look })?),
                )
            }
            Self::Background(mode) => {
                // The same colors as the renderer's.
                let background = match mode {
                    1 => [0.12, 0.12, 0.14, 1.0],
                    2 => [0.0; 4],
                    _ => [0.0, 0.0, 0.0, 1.0],
                };
                single(panorama(Look { background, ..base })?)
            }
            Self::ShowLive => pair(
                ("Off", panorama(Look { live: None, ..base })?),
                ("On", panorama(tinted)?),
            ),
            Self::Live(live) => single(panorama(Look { live: Some(live), ..tinted })?),
            Self::Overlay(diagnostic) => single(panorama(Look {
                diagnostic,
                wobble: diagnostic == Diagnostic::SeamDiff,
                live: Some(LiveCompositeMode::FullBox),
                ..base
            })?),
            Self::BorderFill => {
                let tilt = Fill::new(GuiParams { rotation_degrees: 9.0, ..fill_params() });
                pair(("Gaps", vec![tilt.unfilled()?]), ("Filled", vec![tilt.frame()?]))
            }
            Self::Rotation => sweep(|t, p| p.rotation_degrees = f64::from(t) * 14.0)?,
            Self::Scale => sweep(|t, p| p.scale = 1.0 - 0.22 * f64::from(t.abs()))?,
            Self::PanX => sweep(|t, p| p.pan_x = f64::from(t) * 48.0)?,
            Self::PanY => sweep(|t, p| p.pan_y = f64::from(t) * 28.0)?,
            Self::Reach => {
                let fill = |frames| Fill::new(GuiParams {
                    temporal_window: frames, pano_span: 0, scale: 0.8,
                    fallback: FallbackFill::Transparent, ..fill_params()
                }).frame();
                pair(("2 frames", vec![fill(2)?]), ("12 frames", vec![fill(12)?]))
            }
            Self::SearchAhead => {
                let fill = |use_future| Fill {
                    // Early in the shot, where little has been seen yet.
                    index: 3,
                    ..Fill::new(GuiParams {
                        use_future, pano_span: 0, scale: 0.8,
                        fallback: FallbackFill::Transparent, ..fill_params()
                    })
                }.frame();
                pair(("Off", vec![fill(false)?]), ("On", vec![fill(true)?]))
            }
            Self::BorderExposure => {
                let fill = |match_exposure| Fill {
                    neighbor_gain: 0.72,
                    ..Fill::new(GuiParams { match_exposure, feather: 4.0, ..fill_params() })
                }.frame().map(|image| corner(&image));
                pair(("Off", vec![fill(false)?]), ("On", vec![fill(true)?]))
            }
            Self::Fallback(fallback) => single(vec![Fill::new(GuiParams {
                fallback, temporal_window: 0, pano_span: 0,
                rotation_degrees: 0.0, scale: 0.62, ..fill_params()
            }).frame()?]),
            Self::View(mode) => view(mode)?,
        })
    }
}

fn single(frames: Vec<RgbaImage>) -> Vec<Panel> {
    vec![Panel { label: None, frames }]
}

fn pair(a: (&'static str, Vec<RgbaImage>), b: (&'static str, Vec<RgbaImage>)) -> Vec<Panel> {
    [a, b].map(|(label, frames)| Panel { label: Some(label), frames }).into()
}

fn last(mut frames: Vec<RgbaImage>) -> Vec<RgbaImage> {
    frames.drain(..frames.len().saturating_sub(1));
    frames
}

/// A close-up of the top right, where a filled gap meets the frame.
fn corner(image: &RgbaImage) -> RgbaImage {
    imageops::crop_imm(image, SINGLE.0 - 156, 0, 156, 76).to_image()
}

/// Scale to fit, centered. A checkerboard shows through where it is see-through.
fn fit(image: &RgbaImage, (w, h): (u32, u32)) -> RgbaImage {
    let scale = (w as f32 / image.width() as f32).min(h as f32 / image.height() as f32);
    let side = |v: u32, limit: u32| ((v as f32 * scale).round() as u32).clamp(1, limit);
    let (iw, ih) = (side(image.width(), w), side(image.height(), h));
    let scaled = imageops::resize(image, iw, ih, FilterType::Triangle);
    let (x0, y0) = ((w - iw) / 2, (h - ih) / 2);
    RgbaImage::from_fn(w, h, |x, y| {
        let Some(p) = x.checked_sub(x0).zip(y.checked_sub(y0))
            .and_then(|(x, y)| scaled.get_pixel_checked(x, y))
        else {
            return Rgba([24, 27, 32, 255]);
        };
        let check = if (x / 6 + y / 6) % 2 == 0 { 92.0 } else { 62.0 };
        let a = f32::from(p[3]) / 255.0;
        let mix = |c: u8| (f32::from(c) * a + check * (1.0 - a)).round() as u8;
        Rgba([mix(p[0]), mix(p[1]), mix(p[2]), 255])
    })
}

// ---- The scene ----

/// The still background. Repeats sideways, so the camera cannot leave it.
fn scenery(x: f32, y: f32) -> [f32; 3] {
    let x = x.rem_euclid(320.0);
    let bump = |cycles: f32, phase: f32| (x * TAU * cycles / 320.0 + phase).sin();
    let disc = |cx: f32, cy: f32, r: f32| (x - cx).powi(2) + (y - cy).powi(2) < r * r;

    if (x - 12.0).rem_euclid(40.0) < 5.0 && (92.0..124.0).contains(&y) {
        [96.0, 70.0, 52.0]
    } else if (100.0..103.0).contains(&y) {
        [122.0, 92.0, 68.0]
    } else if disc(84.0, 64.0, 18.0) {
        [54.0, 98.0, 62.0]
    } else if (81.0..87.0).contains(&x) && (76.0..108.0).contains(&y) {
        [92.0, 68.0, 50.0]
    } else if (56.0..72.0).contains(&y) && (x - 222.0).abs() < (y - 56.0) * 1.6 {
        [158.0, 74.0, 60.0]
    } else if (202.0..242.0).contains(&x) && (72.0..108.0).contains(&y) {
        if (210.0..220.0).contains(&x) && (80.0..90.0).contains(&y) {
            [86.0, 112.0, 138.0]
        } else {
            [210.0, 190.0, 162.0]
        }
    } else if y > 108.0 {
        let stripe = ((x + 2.0 * y) / 16.0).floor().rem_euclid(2.0) * 12.0;
        [118.0 + stripe, 138.0 + stripe, 78.0 + stripe * 0.6]
    } else if y > 90.0 + 7.0 * bump(3.0, 1.0) {
        [84.0, 122.0, 88.0]
    } else if y > 68.0 + 12.0 * bump(1.0, 0.0) + 6.0 * bump(4.0, 2.0) {
        [108.0, 134.0, 152.0]
    } else if disc(150.0, 26.0, 12.0) {
        [250.0, 226.0, 152.0]
    } else {
        let t = (y / 90.0).clamp(0.0, 1.0);
        [96.0 + 86.0 * t, 150.0 + 56.0 * t, 205.0 + 14.0 * t]
    }
}

/// The person walking past, relative to where they stand.
fn person(dx: f32, dy: f32, step: f32) -> Option<[f32; 3]> {
    let leg = |side: f32| {
        let swing = side * step * 7.0 * ((dy + 22.0) / 22.0);
        (dx - side * 2.5 - swing).abs() < 3.2
    };
    if dx.powi(2) + (dy + 54.0).powi(2) < 49.0 {
        Some([238.0, 192.0, 152.0])
    } else if dx.abs() < 8.0 && (-47.0..-20.0).contains(&dy) {
        Some([214.0, 46.0, 52.0])
    } else if (-22.0..0.0).contains(&dy) && (leg(1.0) || leg(-1.0)) {
        Some([36.0, 40.0, 70.0])
    } else {
        None
    }
}

/// Sample a frame, smoothing edges.
fn photograph(size: (u32, u32), gain: f32, color: impl Fn(f32, f32) -> [f32; 3]) -> FrameBuffer {
    let mut data = Vec::with_capacity((size.0 * size.1 * 4) as usize);
    for y in 0..size.1 {
        for x in 0..size.0 {
            let mut sum = [0.0; 3];
            for (sx, sy) in [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)] {
                let c = color(x as f32 + sx, y as f32 + sy);
                for (sum, c) in sum.iter_mut().zip(c) {
                    *sum += c;
                }
            }
            data.extend(sum.map(|c| (c * 0.25 * gain).round().clamp(0.0, 255.0) as u8));
            data.push(255);
        }
    }
    FrameBuffer::from_rgba8_vec(size.0, size.1, data)
}

fn to_image(frame: FrameBuffer) -> Option<RgbaImage> {
    RgbaImage::from_raw(frame.width, frame.height, frame.data)
}

// ---- Panogif ----

/// A camera panning right after someone who is walking.
const SHOT: usize = 16;
const FRAME: (u32, u32) = (192, 128);

#[derive(Clone, Copy)]
struct Look {
    canvas: CanvasMode,
    live: Option<LiveCompositeMode>,
    full: bool,
    crop: Option<f32>,
    polish: bool,
    even: bool,
    background: [f32; 4],
    diagnostic: Diagnostic,
    subject: bool,
    /// Color the live frame.
    tint: bool,
    /// Let the camera's exposure wander.
    drift: bool,
    /// Leave small errors in the camera path.
    wobble: bool,
}

impl Default for Look {
    fn default() -> Self {
        Self {
            canvas: CanvasMode::Medoid,
            live: Some(LiveCompositeMode::FullBox),
            full: false,
            crop: None,
            polish: false,
            even: false,
            background: [0.0, 0.0, 0.0, 1.0],
            diagnostic: Diagnostic::None,
            subject: true,
            tint: false,
            drift: false,
            wobble: false,
        }
    }
}

fn camera(i: usize) -> (f32, f32) {
    let t = i as f32 / (SHOT - 1) as f32;
    ((128.0 * t).round(), (14.0 + 14.0 * (t * 5.0).sin()).round())
}

fn walker(i: usize) -> (f32, f32) {
    (48.0 + 224.0 * i as f32 / (SHOT - 1) as f32, 138.0)
}

fn shoot(i: usize, look: &Look) -> FrameBuffer {
    let (cx, cy) = camera(i);
    let slip = if look.wobble && i > 0 { [1.6, -1.5][i % 2] } else { 0.0 };
    let gain = if look.drift { 0.86 + 0.24 * (i as f32 * 0.8).cos() } else { 1.0 };
    let (px, py) = walker(i);
    photograph(FRAME, gain, |x, y| {
        let (x, y) = (x + cx, y + cy);
        look.subject.then(|| person(x - px, y - py, (i as f32 * 1.6).sin())).flatten()
            .unwrap_or_else(|| scenery(x + slip, y - slip))
    })
}

/// Tracked details, in frame pixels: some on the scene and some on the walker.
fn details(i: usize) -> [Vec<(f32, f32)>; 2] {
    let (cx, cy) = camera(i);
    let (px, py) = walker(i);
    let visible = |points: Vec<(f32, f32)>| {
        points.into_iter().map(|(x, y)| (x - cx, y - cy))
            .filter(|&(x, y)| (3.0..189.0).contains(&x) && (3.0..125.0).contains(&y)).collect()
    };
    let near = |x: f32, y: f32| (x - px).abs() < 16.0 && y > py - 66.0;
    let mut scene: Vec<_> = (0..8)
        .flat_map(|k| [(14.0 + 40.0 * k as f32, 94.0), (14.0 + 40.0 * k as f32, 122.0)])
        .collect();
    scene.extend([
        (150.0, 15.0), (150.0, 37.0), (84.0, 47.0), (68.0, 64.0), (100.0, 64.0), (222.0, 57.0),
        (200.0, 72.0), (242.0, 72.0), (211.0, 81.0), (219.0, 89.0),
    ]);
    scene.retain(|&(x, y)| !near(x, y));
    let walker = [(0.0, -58.0), (-6.0, -42.0), (6.0, -40.0), (0.0, -30.0), (-5.0, -12.0), (5.0, -10.0)];
    [visible(scene), visible(walker.map(|(x, y)| (px + x, py + y)).into())]
}

/// Every frame of the shot, as Panogif shows it.
fn panorama(look: Look) -> Option<Vec<RgbaImage>> {
    let size = (FRAME.0 as usize, FRAME.1 as usize);
    let poses = (0..SHOT).map(|i| {
        let (x, y) = camera(i);
        Some(Mat3::affine(1.0, 0.0, x.into(), 0.0, 1.0, y.into()))
    });
    let mut path = CameraPath::from_affine(poses.collect(), size);
    if look.canvas == CanvasMode::MotionMasked || look.diagnostic == Diagnostic::Tracks {
        for i in 0..SHOT {
            [path.inliers[i], path.outliers[i]] = details(i);
        }
    }
    let frames: Vec<_> = (0..SHOT).map(|i| Arc::new(shoot(i, &look))).collect();
    let mut plan = ProjectedPlan::new(&path, frames[0].rect(), Projection::Planar, 1 << 20)?;
    plan.polish = look.polish;
    let read = |i: usize| PlateFrame {
        pixels: Arc::clone(&frames[i]),
        matte: (look.canvas == CanvasMode::Ml).then(|| people_mask(i)).flatten(),
    };
    let exposure = look.even.then_some(TransferFn::Bt709);
    let plate = CleanPlate::build(plan, &path, look.canvas, exposure, |i| Ok::<_, ()>(Some(read(i)))).ok()?;
    let canvas = (plate.plan.w, plate.plan.h);
    let area = match look.crop {
        Some(room) => plate.find_subject(|i| Some(read(i)))?.crop(room, canvas),
        None => plate.plan.rect(),
    };

    (0..SHOT).map(|i| {
        let mut live = (*frames[i]).clone();
        if look.tint {
            for p in live.data.as_chunks_mut::<4>().0 {
                p[0] = p[0].saturating_add(18);
                p[2] = p[2].saturating_sub(18);
            }
        }
        let mut out = FrameBuffer::new(area.width() as u32, area.height() as u32);
        let mut writer = out.writer();
        writer.bounds = area;
        plate.render(
            &writer,
            i,
            if look.full { SHOT - 1 } else { i },
            look.live.map(|_| live.view()).as_ref(),
            &path,
            look.live.unwrap_or_default(),
            look.diagnostic,
            look.background,
            1.0,
        );
        to_image(out)
    }).collect()
}

/// What the AI model would say, drawn rather than guessed.
fn people_mask(i: usize) -> Option<ForegroundMask> {
    let ((cx, cy), (px, py)) = (camera(i), walker(i));
    let pixels = (0..FRAME.0 * FRAME.1).map(|k| {
        let (x, y) = ((k % FRAME.0) as f32 + cx - px, (k / FRAME.0) as f32 + cy - py);
        f32::from(u8::from(x.abs() < 14.0 && (-64.0..4.0).contains(&y)))
    });
    ForegroundMask::new(FRAME.0 as usize, FRAME.1 as usize, pixels.collect())
}

/// A camera turning on the spot through a wide scene.
fn turn(projection: Projection) -> Option<RgbaImage> {
    const FRAMES: usize = 9;
    let focal = 170.0f64;
    let (cx, cy) = (f64::from(FRAME.0) / 2.0, f64::from(FRAME.1) / 2.0);
    let lens = Mat3 { m: [[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]] };
    let full = matches!(projection, Projection::Stacked360 | Projection::LittlePlanet);
    let angles = [(); FRAMES].map({
        let mut i = 0;
        move |()| {
            let k = i;
            i += 1;
            if full {
                k as f64 / FRAMES as f64 * std::f64::consts::TAU
            } else {
                (k as f64 / (FRAMES - 1) as f64 - 0.5) * 1.15
            }
        }
    });
    let rotations = angles.map(|angle| {
        let (s, c) = angle.sin_cos();
        Mat3 { m: [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]] }
    });
    let mut path = CameraPath::from_affine(
        rotations.map(|r| Some(lens * r * lens.inverse())).into(),
        (FRAME.0 as usize, FRAME.1 as usize),
    );
    path.rotations = rotations.map(Some).into();
    path.focal = focal;
    path.sweep = if full { std::f64::consts::TAU } else { angles[FRAMES - 1] - angles[0] };
    let frames = rotations.map(|r| {
        Arc::new(photograph(FRAME, 1.0, |x, y| {
            let ray = [(f64::from(x) - cx) / focal, (f64::from(y) - cy) / focal, 1.0];
            let [a, b, c] = r.m.map(|m| m[0] * ray[0] + m[1] * ray[1] + m[2] * ray[2]);
            let (turn, rise) = (a.atan2(c), b / a.hypot(c));
            scenery((turn * focal) as f32 + 160.0, (rise * focal) as f32 + 72.0)
        }))
    });
    let plan = ProjectedPlan::new(&path, frames[0].rect(), projection, 1 << 20)?;
    let plate = CleanPlate::build(plan, &path, CanvasMode::Medoid, None, |i| {
        Ok::<_, ()>(Some(PlateFrame { pixels: Arc::clone(&frames[i]), matte: None }))
    }).ok()?;
    let mut out = FrameBuffer::new(plate.plan.w as u32, plate.plan.h as u32);
    plate.render(
        &out.writer(), 0, FRAMES - 1, None, &path, LiveCompositeMode::FullBox,
        Diagnostic::None, [0.0, 0.0, 0.0, 1.0], 1.0,
    );
    to_image(out)
}

// ---- Border fill ----

/// A drifting camera, so that nearby frames see past every edge.
struct Drift {
    frames: Vec<Arc<FrameBuffer>>,
}

const LOOP: usize = 25;

fn drift_at(i: usize) -> (f32, f32) {
    // A figure eight, passing through its middle at frame 12.
    let angle = TAU * (i as f32 - 12.0) / (LOOP - 1) as f32;
    ((64.0 * angle.sin()).round() + 56.0, (30.0 * (2.0 * angle).sin()).round() + 6.0)
}

impl FrameSource for Drift {
    fn get_frame(&self, index: isize) -> Option<Arc<FrameBuffer>> {
        self.frames.get(usize::try_from(index).ok()?).cloned()
    }
    fn source_len(&self) -> usize {
        self.frames.len()
    }
}

fn fill_params() -> GuiParams {
    GuiParams {
        panogif: false,
        rotation_degrees: 9.0,
        // The camera path below is keyed on these two.
        motion_mode: MotionMode::Hybrid,
        track_model: TrackModel::Raw,
        ..GuiParams::default()
    }
}

struct Fill {
    params: GuiParams,
    index: usize,
    /// Brightness of every frame but `index`.
    neighbor_gain: f32,
}

impl Fill {
    fn new(params: GuiParams) -> Self {
        Self { params, index: 12, neighbor_gain: 1.0 }
    }

    fn source(&self) -> Drift {
        let frames = (0..LOOP).map(|i| {
            let (cx, cy) = drift_at(i);
            let gain = if i == self.index { 1.0 } else { self.neighbor_gain };
            Arc::new(photograph(SINGLE, gain, |x, y| scenery(x + cx, y + cy)))
        });
        Drift { frames: frames.collect() }
    }

    fn render(&self, source: &Drift, params: &GuiParams) -> Option<RgbaImage> {
        let mut scratch = PipelineScratch::default();
        scratch.last_motion_mode = Some(params.motion_mode);
        scratch.track_effective = Some(params.track_model);
        for i in 0..LOOP - 1 {
            let ((ax, ay), (bx, by)) = (drift_at(i), drift_at(i + 1));
            let warp = Mat3::affine(1.0, 0.0, (ax - bx).into(), 0.0, 1.0, (ay - by).into());
            scratch.traj.insert(i as i64, Link { warp, confidence: 1.0 }, self.index as i64);
        }
        to_image(render_frame(self.index, source, params, &mut scratch)?)
    }

    fn frame(&self) -> Option<RgbaImage> {
        self.render(&self.source(), &self.params)
    }

    /// The same frame with its gaps left open.
    fn unfilled(&self) -> Option<RgbaImage> {
        self.render(&self.source(), &without_fill(self.params))
    }
}

fn without_fill(params: GuiParams) -> GuiParams {
    GuiParams { temporal_window: 0, pano_span: 0, fallback: FallbackFill::Transparent, ..params }
}

/// A control moved back and forth, before and after filling.
fn sweep(set: impl Fn(f32, &mut GuiParams)) -> Option<Vec<Panel>> {
    const STEPS: usize = 12;
    let fill = Fill::new(GuiParams { rotation_degrees: 0.0, ..fill_params() });
    let source = fill.source();
    let (mut before, mut after) = (Vec::new(), Vec::new());
    for step in 0..STEPS {
        let mut params = fill.params;
        set((TAU * step as f32 / STEPS as f32).sin(), &mut params);
        before.push(fill.render(&source, &without_fill(params))?);
        after.push(fill.render(&source, &params)?);
    }
    Some(pair(("Moved", before), ("Filled", after)))
}

fn view(mode: ViewMode) -> Option<Vec<Panel>> {
    let shown = Fill::new(GuiParams { debug: mode.debug_view(), pano_span: 5, temporal_window: 9, ..fill_params() });
    let source = shown.source();
    let original = || to_image((*source.frames[shown.index]).clone());
    let result = shown.render(&source, &shown.params)?;
    Some(match mode {
        ViewMode::Original => single(vec![original()?]),
        ViewMode::SideBySide => pair(("Original", vec![original()?]), ("Filled", vec![result])),
        ViewMode::WipeSplit => {
            let original = original()?;
            let frames = (0..SHOT).map(|i| {
                let t = 0.5 + 0.32 * (TAU * i as f32 / SHOT as f32).sin();
                let divider = (t * SINGLE.0 as f32) as u32;
                RgbaImage::from_fn(SINGLE.0, SINGLE.1, |x, y| match x.abs_diff(divider) {
                    0 | 1 => Rgba([255, 200, 60, 255]),
                    _ if x < divider => *original.get_pixel(x, y),
                    _ => *result.get_pixel(x, y),
                })
            });
            single(frames.collect())
        }
        _ => single(vec![result]),
    })
}

#[cfg(test)]
impl Picture {
    pub fn all() -> Vec<Self> {
        use restframe::engine::options::{CANVASES, DIAGNOSTICS, LIVE_MODES};
        let mut all = vec![
            Self::Panogif, Self::BorderFill, Self::FullCanvas, Self::Crop, Self::CropRoom,
            Self::Polish, Self::PanoramaExposure, Self::ShowLive, Self::Rotation, Self::Scale,
            Self::PanX, Self::PanY, Self::Reach, Self::SearchAhead, Self::BorderExposure,
            Self::Projection(Projection::Planar), Self::Projection(Projection::Cylindrical),
            Self::Projection(Projection::Stacked360), Self::Projection(Projection::LittlePlanet),
        ];
        all.extend(CANVASES.iter().map(|c| Self::Canvas(c.0)));
        all.extend(LIVE_MODES.iter().map(|c| Self::Live(c.0)));
        all.extend(DIAGNOSTICS[1..].iter().map(|c| Self::Overlay(c.0)));
        all.extend([0, 1, 2].map(Self::Background));
        all.extend([
            ViewMode::Result, ViewMode::Original, ViewMode::WipeSplit, ViewMode::SideBySide,
            ViewMode::DebugFillMask, ViewMode::DebugTemporalDepth, ViewMode::DebugBorderOrigin,
        ].map(Self::View));
        all.extend([
            FallbackFill::Diffuse, FallbackFill::Extend, FallbackFill::Mirror, FallbackFill::Transparent,
        ].map(Self::Fallback));
        all
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;

    /// Set RESTFRAME_THUMB_DIR to look at them.
    #[test]
    fn every_picture_draws_and_shows_what_its_option_changes() {
        let all = Picture::all();
        let drawn: Vec<_> = all.par_iter()
            .map(|p| p.draw().unwrap_or_else(|| panic!("{p:?} did not draw")))
            .collect();
        for (picture, panels) in all.iter().zip(&drawn) {
            assert_eq!(panels.len(), if picture.is_pair() { 2 } else { 1 }, "{picture:?}");
            let size = if picture.is_pair() { PAIR } else { SINGLE };
            assert!(panels.iter().flat_map(|p| &p.frames).all(|f| f.dimensions() == size), "{picture:?}");
            if let [a, b] = &panels[..] {
                assert!(a.frames != b.frames, "{picture:?} shows no difference");
            }
            if let Some(folder) = std::env::var_os("RESTFRAME_THUMB_DIR") {
                save(std::path::Path::new(&folder), *picture, panels, size);
            }
        }
        // Options of one menu must be told apart by their pictures.
        let single = |i: usize| !all[i].is_pair() && all[i] != Picture::Panogif;
        for i in (0..all.len()).filter(|&i| single(i)) {
            for j in (0..i).filter(|&j| single(j)) {
                if std::mem::discriminant(&all[i]) == std::mem::discriminant(&all[j]) {
                    assert!(drawn[i][0].frames != drawn[j][0].frames, "{:?} looks like {:?}", all[i], all[j]);
                }
            }
        }
    }

    /// Up to four moments of the animation, one row each.
    fn save(folder: &std::path::Path, picture: Picture, panels: &[Panel], size: (u32, u32)) {
        let rows = panels.iter().map(|p| p.frames.len()).max().unwrap().min(4) as u32;
        let mut sheet = RgbaImage::new((size.0 + 8) * panels.len() as u32, rows * (size.1 + 4));
        for row in 0..rows {
            for (column, panel) in (0..).zip(panels) {
                let at = row as usize * (panel.frames.len() - 1) / (rows as usize - 1).max(1);
                let (x, y) = (column * (size.0 + 8), row * (size.1 + 4));
                imageops::replace(&mut sheet, &panel.frames[at], x.into(), y.into());
            }
        }
        let name: String = format!("{picture:?}").chars().filter(|c| c.is_alphanumeric()).collect();
        sheet.save(folder.join(format!("{name}.png"))).unwrap();
    }
}
