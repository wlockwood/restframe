//! Edge-focused diagnostics against real footage, with ground truth.
//!
//! The synthetic sinewave clip can only tell us the fill is *smooth*. Real
//! footage lets us do better: crop a real frame down, make the pipeline
//! reconstruct the ring we removed from the neighbouring frames, and score the
//! reconstruction against the pixels that were actually there.
//!
//! Usage:
//!   edge_probe survey <dir> [stride]
//!   edge_probe gt <dir> <ref_frame> <window> <inset>

use std::env;
use std::path::{Path, PathBuf};

use restframe::image::{ImageView, RowWriter};
use restframe::math::{luma, v2, Mat3};
use restframe::motion::{estimate_affine, Pyramid};
use restframe::ofx::OfxRectI;
use restframe::panogif::{self, LiveFrame, PanoGif, PANOGIF_BUDGET_CELLS};
use restframe::panorama::{plan, Panorama, DEFAULT_BUDGET_CELLS};
use restframe::params::{DebugView, FallbackFill};
use restframe::tracking::{self, AutoSelect, TrackModel};
use restframe::photometric::{
    estimate_gain, median_exposure_reference, Correction, GainOpts, PhotoChain, PhotoLink,
    PhotoTrajectory, TransferFn,
};
use restframe::trajectory::{Link, Trajectory};
use restframe::stitch::{
    build_hole_list, distance_transform_with_scratch, seam_distance, Accum, DtScratch, HOLE,
};
use restframe::warp::{
    accumulate_frame, build_row_index, is_empty_pixel, mark_coverage, resolve, PanoSource,
    ResolveParams,
};

const ALIGN_W: usize = 480;
const LEVELS: usize = 4;

struct Frame {
    data: Vec<f32>,
    w: usize,
    h: usize,
}

impl Frame {
    fn load(p: &Path) -> Option<Frame> {
        let img = image::open(p).ok()?;
        let rgba = img.to_rgba32f();
        let (w, h) = (rgba.width() as usize, rgba.height() as usize);
        Some(Frame { data: rgba.into_raw(), w, h })
    }
    fn rect(&self) -> OfxRectI {
        OfxRectI { x1: 0, y1: 0, x2: self.w as i32, y2: self.h as i32 }
    }
    fn view(&self) -> ImageView<'_, f32> {
        let rb = self.w as isize * 4 * 4;
        unsafe { ImageView::new(self.data.as_ptr(), rb, self.rect()) }.unwrap()
    }
    fn px(&self, x: usize, y: usize) -> [f32; 4] {
        let o = (y * self.w + x) * 4;
        [self.data[o], self.data[o + 1], self.data[o + 2], self.data[o + 3]]
    }
    fn blank(w: usize, h: usize) -> Frame {
        Frame { data: vec![0.0; w * h * 4], w, h }
    }
    fn writer(&mut self) -> RowWriter<f32> {
        let rb = self.w as isize * 4 * 4;
        unsafe { RowWriter::new(self.data.as_mut_ptr(), rb, self.rect()) }.unwrap()
    }
    fn mean_luma(&self) -> f32 {
        let mut s = 0.0f64;
        for c in self.data.chunks(4) {
            s += luma(&[c[0], c[1], c[2], c[3]]) as f64;
        }
        (s / (self.w * self.h) as f64) as f32
    }
    fn save(&self, p: &Path) {
        let mut b = vec![0u8; self.w * self.h * 4];
        for (i, c) in self.data.chunks(4).enumerate() {
            for k in 0..4 {
                b[i * 4 + k] = (c[k].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
        }
        let _ = image::RgbaImage::from_raw(self.w as u32, self.h as u32, b).unwrap().save(p);
    }
}

/// A physical copy of a sub-rectangle, carrying canvas-space bounds so the
/// pipeline sees it exactly as it would see a smaller source image.
struct Crop {
    data: Vec<f32>,
    rect: OfxRectI,
}

impl Crop {
    fn of(f: &Frame, rect: OfxRectI) -> Crop {
        let (cw, ch) = (rect.width() as usize, rect.height() as usize);
        let mut data = vec![0.0f32; cw * ch * 4];
        for y in 0..ch {
            let sy = rect.y1 as usize + y;
            let so = (sy * f.w + rect.x1 as usize) * 4;
            let dofs = y * cw * 4;
            data[dofs..dofs + cw * 4].copy_from_slice(&f.data[so..so + cw * 4]);
        }
        Crop { data, rect }
    }
    fn view(&self) -> ImageView<'_, f32> {
        let rb = self.rect.width() as isize * 4 * 4;
        unsafe { ImageView::new(self.data.as_ptr(), rb, self.rect) }.unwrap()
    }
    /// Correct this crop into another frame's exposure, in linear light.
    fn corrected(&self, chain: &PhotoChain, tf: TransferFn) -> Crop {
        let mut data = self.data.clone();
        for c in data.chunks_mut(4) {
            let px = chain.apply(&[c[0], c[1], c[2], c[3]], tf);
            c[..4].copy_from_slice(&px);
        }
        Crop { data, rect: self.rect }
    }

    /// Uniform gain on encoded values - the cheap version, kept as a baseline.
    fn gained(&self, g: f32) -> Crop {
        let mut data = self.data.clone();
        for c in data.chunks_mut(4) {
            for k in 0..3 {
                c[k] *= g;
            }
        }
        Crop { data, rect: self.rect }
    }
}

/// Artificial luma step across the native/fill boundary: how much brighter or
/// darker the reconstruction is than the pixel it butts up against, over and
/// above the step the true image has there.
fn seam_step(out: &Frame, truth: &Frame, mask: &[u8]) -> (f64, f64) {
    let (w, h) = (out.w, out.h);
    let (mut sum, mut worst, mut n) = (0.0f64, 0.0f64, 0usize);
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let i = y * w + x;
            if mask[i] != HOLE {
                continue;
            }
            // Only pixels with a NATIVE 4-neighbour: the actual seam ring.
            for (dx, dy) in [(1i32, 0i32), (-1, 0), (0, 1), (0, -1)] {
                let (nx, ny) = ((x as i32 + dx) as usize, (y as i32 + dy) as usize);
                if mask[ny * w + nx] != HOLE {
                    let step_out = (luma(&out.px(x, y)) - luma(&out.px(nx, ny))) as f64;
                    let step_true = (luma(&truth.px(x, y)) - luma(&truth.px(nx, ny))) as f64;
                    let excess = (step_out - step_true).abs();
                    sum += excess;
                    worst = worst.max(excess);
                    n += 1;
                    break;
                }
            }
        }
    }
    (sum / n.max(1) as f64, worst)
}

fn frame_path(dir: &Path, n: usize) -> PathBuf {
    dir.join(format!("f_{:04}.png", n))
}

fn pyr_of(f: &Frame) -> Pyramid {
    let mut p = Pyramid::new();
    assert!(p.build(&f.view(), f.rect(), ALIGN_W, LEVELS));
    p.prepare_template();
    p
}

// ---------------------------------------------------------------------------

fn survey(dir: &Path, stride: usize) {
    let mut n = 1usize;
    let mut prev: Option<(usize, Pyramid, f32)> = None;
    let mut rows: Vec<(usize, f64, f64, f32, f32, f32)> = Vec::new();

    while frame_path(dir, n).exists() {
        let Some(f) = Frame::load(&frame_path(dir, n)) else { break };
        let ml = f.mean_luma();
        let py = pyr_of(&f);
        if let Some((pn, pp, pl)) = prev.take() {
            let a = estimate_affine(&pp, &py, Mat3::IDENTITY);
            let c = v2(f.w as f64 / 2.0, f.h as f64 / 2.0);
            let q = a.warp.transform_point(c);
            let (dx, dy) = (q.x - c.x, q.y - c.y);
            let rot = a.warp.m[1][0].atan2(a.warp.m[0][0]).to_degrees();
            rows.push((pn, (dx * dx + dy * dy).sqrt(), rot, a.inlier_ratio, a.rms, ml - pl));
        }
        prev = Some((n, py, ml));
        n += stride;
    }

    let mut worst: Vec<_> = rows.clone();
    worst.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    println!("--- top 20 motion frames (of {} pairs) ---", rows.len());
    for r in worst.iter().take(20) {
        println!(
            "frame {:4}: shift {:7.2}px rot {:+.3}deg inliers {:.3} rms {:.4}",
            r.0, r.1, r.2, r.3, r.4
        );
    }
    let mean: f64 = rows.iter().map(|r| r.1).sum::<f64>() / rows.len().max(1) as f64;
    println!("\nmean inter-frame shift {:.2}px", mean);
    let bad: Vec<_> = rows.iter().filter(|r| r.3 < 0.9).collect();
    println!("pairs with inlier ratio < 0.90: {}", bad.len());
    for r in bad.iter().take(15) {
        println!("  frame {:4}: inliers {:.3} rms {:.4} shift {:.2}px", r.0, r.3, r.4, r.1);
    }
    println!(
        "\nexposure: total |d_meanluma| {:.5}, max single-frame step {:.5}",
        rows.iter().map(|r| r.5.abs()).sum::<f32>(),
        rows.iter().map(|r| r.5.abs()).fold(0.0f32, f32::max)
    );
}

// ---------------------------------------------------------------------------

struct Score {
    mae: f64,
    psnr: f64,
    worst: f64,
    n: usize,
}

fn score_ring(out: &Frame, truth: &Frame, mask: &[u8]) -> Score {
    let (w, h) = (out.w, out.h);
    let (mut se, mut ae, mut worst, mut n) = (0.0f64, 0.0f64, 0.0f64, 0usize);
    for y in 0..h {
        for x in 0..w {
            if mask[y * w + x] != HOLE {
                continue;
            }
            let a = out.px(x, y);
            let b = truth.px(x, y);
            for c in 0..3 {
                let d = (a[c] - b[c]) as f64;
                se += d * d;
                ae += d.abs();
                worst = worst.max(d.abs());
            }
            n += 1;
        }
    }
    let m = (n * 3).max(1) as f64;
    Score { mae: ae / m, psnr: 10.0 * (1.0 / (se / m).max(1e-12)).log10(), worst, n }
}

/// Mean abs error bucketed by distance from the native boundary.
fn profile(out: &Frame, truth: &Frame, mask: &[u8], off: &[[i16; 2]]) -> Vec<(u32, f64, usize)> {
    let w = out.w;
    let mut acc: Vec<(f64, usize)> = vec![(0.0, 0); 400];
    for y in 0..out.h {
        for x in 0..w {
            let i = y * w + x;
            if mask[i] != HOLE {
                continue;
            }
            let d = seam_distance(off[i]).round() as usize;
            if d >= acc.len() {
                continue;
            }
            let (a, b) = (out.px(x, y), truth.px(x, y));
            let e = (0..3).map(|c| (a[c] - b[c]).abs() as f64).sum::<f64>() / 3.0;
            acc[d].0 += e;
            acc[d].1 += 1;
        }
    }
    acc.iter()
        .enumerate()
        .filter(|(_, v)| v.1 > 0)
        .map(|(d, v)| (d as u32, v.0 / v.1 as f64, v.1))
        .collect()
}

struct Case<'a> {
    label: &'a str,
    /// Measure and correct inside `accumulate_frame`, exactly as `render.rs`
    /// now does, instead of pre-correcting the source.
    in_kernel_photo: bool,
    /// Let `resolve` consult the panorama, as the real pipeline does.
    use_pano: bool,
    /// Fill each hole from the temporally nearest frame that actually saw it,
    /// instead of averaging every frame in the window.
    nearest_wins: bool,
    /// Value handed to the shipped kernel's nearest-frame priority.
    priority: f32,
    fallback: FallbackFill,
    use_temporal: bool,
    ghost: f32,
    feather: f32,
    reject_empty: bool,
    save_to: Option<PathBuf>,
}

#[allow(clippy::too_many_arguments)]
fn run_case(
    c: &Case,
    refn: usize,
    crops: &[(usize, Crop)],
    warps: &[(usize, Mat3)],
    truth: &Frame,
    canvas: OfxRectI,
    pano: Option<&Panorama>,
) -> (Score, Vec<(u32, f64, usize)>, f64) {
    let (w, h) = (canvas.width() as usize, canvas.height() as usize);
    let refc = &crops.iter().find(|x| x.0 == refn).unwrap().1;

    let mut mask = vec![0u8; w * h];
    mark_coverage(&refc.view(), Mat3::IDENTITY, canvas, &mut mask);
    let mut holes = Vec::new();
    build_hole_list(&mask, &mut holes);
    let mut off = vec![[0i16; 2]; w * h];
    let mut sc = DtScratch::default();
    assert!(distance_transform_with_scratch(&mask, w, h, &mut off, &mut sc));
    let mut row_start = Vec::new();
    build_row_index(&holes, w, h, &mut row_start);

    let mut accum = vec![Accum::EMPTY; holes.len()];
    let mut photo_time = std::time::Duration::ZERO;

    if c.use_temporal && c.nearest_wins {
        // Each output frame builds its own little panogif in its own canvas
        // space: walk the neighbours nearest-first and let the first frame that
        // genuinely saw a pixel own it. No averaging, so nothing is blended with
        // a frame that saw something else.
        //
        // Two passes, because a contributor that only just reaches a pixel is a
        // poor owner of it: the first pass claims only where the sample sits at
        // least `feather` inside the contributing frame, and the second lets
        // whatever is left be claimed from the edges.
        let mut owner: Vec<i64> = vec![i64::MIN; holes.len()];
        for pass in 0..2 {
            let margin = if pass == 0 { c.feather as f64 } else { 0.0 };
            for (n, wm) in warps.iter() {
                let cr = &crops.iter().find(|x| x.0 == *n).unwrap().1;
                let view = cr.view();
                let photo = if c.in_kernel_photo {
                    let opts = GainOpts { stride: 8, ..Default::default() };
                    match estimate_gain(&view, &refc.view(), wm.inverse(), TransferFn::Bt709, &opts)
                    {
                        Some(fit) if fit.link.confidence > 0.0 => {
                            let ch = PhotoChain {
                                gain: fit.link.gain,
                                confidence: fit.link.confidence,
                                min_confidence: fit.link.confidence,
                                hops: 1,
                            };
                            if ch.magnitude() <= 16.0 {
                                Correction::new(ch, TransferFn::Bt709)
                            } else {
                                Correction::NONE
                            }
                        }
                        _ => Correction::NONE,
                    }
                } else {
                    Correction::NONE
                };

                for (k, &idx) in holes.iter().enumerate() {
                    if owner[k] != i64::MIN {
                        continue;
                    }
                    let y = idx as usize / w;
                    let x = idx as usize % w;
                    let p = wm.transform_point(v2(x as f64 + 0.5, y as f64 + 0.5));
                    if !view.contains_footprint(p.x, p.y, 0.0) {
                        continue;
                    }
                    if (view.edge_distance(p.x, p.y) as f64) < margin {
                        continue;
                    }
                    let col = view.sample_bilinear(p.x, p.y);
                    if is_empty_pixel(&col, 0.004) {
                        continue;
                    }
                    let col = if photo.is_noop() { col } else { photo.apply(&col) };
                    accum[k].sum = [col[0], col[1], col[2], col[3]];
                    accum[k].weight = 1.0;
                    accum[k].anchor = luma(&col);
                    accum[k].layers = 1;
                    owner[k] = *n as i64;
                }
            }
        }
    } else if c.use_temporal {
        for (n, wm) in warps.iter() {
            let cr = &crops.iter().find(|x| x.0 == *n).unwrap().1;
            // Mirrors render.rs: measure the exact pair being combined, over
            // their overlap, then hand the correction to the kernel.
            let t_photo = std::time::Instant::now();
            let photo = if c.in_kernel_photo {
                let opts = GainOpts { stride: 8, ..Default::default() };
                match estimate_gain(
                    &cr.view(),
                    &refc.view(),
                    wm.inverse(),
                    TransferFn::Bt709,
                    &opts,
                ) {
                    Some(fit) if fit.link.confidence > 0.0 => {
                        let ch = PhotoChain {
                            gain: fit.link.gain,
                            confidence: fit.link.confidence,
                            min_confidence: fit.link.confidence,
                            hops: 1,
                        };
                        if ch.magnitude() <= 16.0 {
                            Correction::new(ch, TransferFn::Bt709)
                        } else {
                            Correction::NONE
                        }
                    }
                    _ => Correction::NONE,
                }
            } else {
                Correction::NONE
            };
            photo_time += t_photo.elapsed();
            accumulate_frame(
                &cr.view(),
                *wm,
                canvas,
                &holes,
                &mut accum,
                c.feather,
                1.0,
                c.ghost,
                c.reject_empty,
                0.004,
                &photo,
                c.priority,
            );
        }
    }

    let mut dst = Frame::blank(w, h);
    let pano_src = if c.use_pano {
        pano.and_then(|pg| {
            pg.canvas_to_cells(Mat3::IDENTITY, Mat3::IDENTITY)
                .map(|canvas_to_cells| PanoSource {
                    pano: pg,
                    canvas_to_cells,
                })
        })
    } else {
        None
    };

    // Who could actually answer each hole: the streaming window, the panorama,
    // both, or nobody.
    let (mut only_stream, mut only_pano, mut both, mut neither) = (0usize, 0usize, 0usize, 0usize);
    for (k, &idx) in holes.iter().enumerate() {
        let sy = idx as usize / w;
        let sx = idx as usize % w;
        let s_ok = accum[k].is_filled();
        let p_ok = pano_src.is_some_and(|ps| {
            let q = ps
                .canvas_to_cells
                .transform_point(v2(sx as f64 + 0.5, sy as f64 + 0.5));
            ps.pano.sample(q.x, q.y).is_some()
        });
        match (s_ok, p_ok) {
            (true, true) => both += 1,
            (true, false) => only_stream += 1,
            (false, true) => only_pano += 1,
            (false, false) => neither += 1,
        }
    }

    let rp = ResolveParams {
        feather: c.feather,
        fallback: c.fallback,
        debug: DebugView::Off,
        max_layers: 16,
        pano: pano_src,
        border_source: 0.0,
    };
    let mut residual = Vec::new();
    resolve(
        &dst.writer(),
        &refc.view(),
        Mat3::IDENTITY,
        canvas,
        &mask,
        &off,
        &holes,
        &accum,
        &row_start,
        &rp,
        &mut residual,
    );
    restframe::infill::diffuse_into(&dst.writer(), canvas, &residual, &mut Vec::new());

    let s = score_ring(&dst, truth, &mask);
    let prof = profile(&dst, truth, &mask, &off);
    let coverage = accum.iter().filter(|a| a.is_filled()).count() as f64 / holes.len().max(1) as f64;
    let (step, step_worst) = seam_step(&dst, truth, &mask);

    if let Some(p) = &c.save_to {
        dst.save(p);
    }
    let nh = holes.len().max(1) as f64;
    println!(
        "  {:<38} MAE {:.5}  PSNR {:6.2} dB  stream {:4.1}%  pano {:4.1}%  BOTH {:4.1}%  NEITHER {:4.1}%  seam {:.4}{}",
        c.label,
        s.mae,
        s.psnr,
        only_stream as f64 / nh * 100.0,
        only_pano as f64 / nh * 100.0,
        both as f64 / nh * 100.0,
        neither as f64 / nh * 100.0,
        step,
        if c.in_kernel_photo {
            format!("  exposure {:.1} ms", photo_time.as_secs_f64() * 1000.0)
        } else {
            String::new()
        }
    );
    let _ = step_worst;
    (s, prof, coverage)
}

fn simple(label: &str, temporal: bool, ghost: f32, feather: f32, reject: bool) -> Case<'_> {
    Case {
        label,
        in_kernel_photo: false,
        use_pano: true,
        nearest_wins: false,
        priority: 0.7,
        fallback: FallbackFill::Extend,
        use_temporal: temporal,
        ghost,
        feather,
        reject_empty: reject,
        save_to: None,
    }
}

fn gt(dir: &Path, refn: usize, window: usize, inset: i32) {
    let lo = refn.saturating_sub(window).max(1);
    let hi = refn + window;
    println!("Loading frames {}..={} (reference {}) ...", lo, hi, refn);

    let mut frames: Vec<(usize, Frame)> = Vec::new();
    for n in lo..=hi {
        if let Some(f) = Frame::load(&frame_path(dir, n)) {
            frames.push((n, f));
        }
    }
    assert!(!frames.is_empty());
    let (w, h) = (frames[0].1.w, frames[0].1.h);
    let canvas = OfxRectI { x1: 0, y1: 0, x2: w as i32, y2: h as i32 };
    let crect = OfxRectI { x1: inset, y1: inset, x2: w as i32 - inset, y2: h as i32 - inset };
    println!(
        "canvas {}x{}, crop {}x{}, ring depth {} px",
        w,
        h,
        crect.width(),
        crect.height(),
        inset
    );

    let mut pyrs: Vec<(usize, Pyramid)> = Vec::new();
    for (n, f) in frames.iter() {
        pyrs.push((*n, pyr_of(f)));
    }
    let mut links: Vec<(usize, Mat3, f32)> = Vec::new();
    for i in 0..pyrs.len() - 1 {
        let a = estimate_affine(&pyrs[i].1, &pyrs[i + 1].1, Mat3::IDENTITY);
        links.push((pyrs[i].0, a.warp, a.inlier_ratio));
    }
    drop(pyrs);

    // W(ref -> n), composed the way render.rs does it.
    let chain_to = |n: usize| -> Mat3 {
        let mut m = Mat3::IDENTITY;
        if n > refn {
            for k in refn..n {
                m = links.iter().find(|l| l.0 == k).unwrap().1 * m;
            }
        } else {
            for k in (n..refn).rev() {
                m = links.iter().find(|l| l.0 == k).unwrap().1.inverse() * m;
            }
        }
        m
    };

    let mut warps: Vec<(usize, Mat3)> = Vec::new();
    for (n, _) in frames.iter() {
        if *n != refn {
            warps.push((*n, chain_to(*n)));
        }
    }
    // Nearest-first, as the render driver walks outward from the current frame.
    warps.sort_by_key(|(n, _)| (*n as i64 - refn as i64).abs());

    let crops: Vec<(usize, Crop)> = frames.iter().map(|(n, f)| (*n, Crop::of(f, crect))).collect();
    let truth = &frames.iter().find(|f| f.0 == refn).unwrap().1;

    let out = PathBuf::from("scratch/edge_probe");
    std::fs::create_dir_all(&out).ok();
    truth.save(&out.join("truth.png"));

    // The panorama: the same frames, folded once into a stationary canvas that
    // reaches the whole loaded run rather than the streaming window. This is
    // what should be answering the deep border, and leaving it out of the
    // harness made every residual number below meaningless.
    let mut traj = Trajectory::new(4096);
    for (k, wm, conf) in links.iter() {
        traj.insert(
            *k as i64,
            Link { warp: *wm, confidence: *conf },
            refn as i64,
        );
    }
    let pano: Option<Panorama> = plan(
        &traj,
        refn as i64,
        lo as i64,
        hi as i64,
        crect,
        DEFAULT_BUDGET_CELLS,
        window as i32,
    )
    .map(|pp| {
        let mut pg = Panorama::new();
        pg.reset_to(pp);
        for n in pg.fold_order() {
            let Some(ch) = traj.chain(n, refn as i64) else { continue };
            let Some(cr) = crops.iter().find(|x| x.0 == n as usize) else { continue };
            pg.fold(n, &cr.1.view(), ch.warp, 1.0, 12.0, 0.25, false, 0.004, 0.0, &Correction::NONE);
        }
        println!(
            "panorama: {}x{}, frames {}..={}, {} contributors",
            pp.w, pp.h, pp.lo, pp.hi, pg.contributors()
        );
        pg
    });
    if pano.is_none() {
        println!("panorama: none");
    }

    println!("\n--- reconstruction quality on the removed ring ---");
    let base = run_case(
        &Case {
            label: "Extend fallback (no temporal)",
            in_kernel_photo: false,
            use_pano: true,
            nearest_wins: false,
            priority: 0.7,
            fallback: FallbackFill::Extend,
            use_temporal: false,
            ghost: 0.25,
            feather: 12.0,
            reject_empty: false,
            save_to: Some(out.join("extend.png")),
        },
        refn, &crops, &warps, truth, canvas, pano.as_ref(),
    );
    let diffuse = run_case(
        &Case {
            label: "Diffuse fallback (no temporal)",
            in_kernel_photo: false,
            use_pano: true,
            nearest_wins: false,
            priority: 0.7,
            fallback: FallbackFill::Diffuse,
            use_temporal: false,
            ghost: 0.25,
            feather: 12.0,
            reject_empty: false,
            save_to: Some(out.join("diffuse.png")),
        },
        refn, &crops, &warps, truth, canvas, pano.as_ref(),
    );
    let mirror = run_case(
        &Case {
            label: "Mirror fallback (no temporal)",
            in_kernel_photo: false,
            use_pano: true,
            nearest_wins: false,
            priority: 0.7,
            fallback: FallbackFill::Mirror,
            use_temporal: false,
            ghost: 0.25,
            feather: 12.0,
            reject_empty: false,
            save_to: Some(out.join("mirror.png")),
        },
        refn, &crops, &warps, truth, canvas, pano.as_ref(),
    );
    let temporal = run_case(
        &Case {
            label: "Temporal fill (ghost 0.25, feather 12)",
            in_kernel_photo: false,
            use_pano: true,
            nearest_wins: false,
            priority: 0.7,
            fallback: FallbackFill::Extend,
            use_temporal: true,
            ghost: 0.25,
            feather: 12.0,
            reject_empty: false,
            save_to: Some(out.join("temporal.png")),
        },
        refn, &crops, &warps, truth, canvas, pano.as_ref(),
    );

    // Sanity check on my own harness: if the chain direction were backwards the
    // fill would get worse, not better, so this must lose.
    // The real configuration: the streaming path searches a narrow window
    // (temporal_window defaults to 8) while the panorama spans far more
    // (pano_span defaults to 48). Giving both the same frames, as this harness
    // did until now, hides the entire reason the panorama exists.
    println!("\n--- streaming window vs panorama reach ---");
    for sw in [4i64, 8, 12] {
        let near: Vec<(usize, Mat3)> = warps
            .iter()
            .filter(|(n, _)| (*n as i64 - refn as i64).abs() <= sw)
            .cloned()
            .collect();
        let label = format!("window +/-{:<2} + panorama", sw);
        run_case(
            &simple(&label, true, 0.25, 12.0, false),
            refn, &crops, &near, truth, canvas, pano.as_ref(),
        );
        let label = format!("window +/-{:<2} alone", sw);
        run_case(
            &Case { use_pano: false, ..simple(&label, true, 0.25, 12.0, false) },
            refn, &crops, &near, truth, canvas, None,
        );
    }

    println!("\n--- chain direction sanity check ---");
    let inverted: Vec<(usize, Mat3)> = warps.iter().map(|(n, m)| (*n, m.inverse())).collect();
    run_case(
        &simple("W(ref->n)  [render.rs direction]", true, 0.25, 12.0, false),
        refn, &crops, &warps, truth, canvas, pano.as_ref(),
    );
    run_case(
        &simple("W(n->ref)  [inverted]", true, 0.25, 12.0, false),
        refn, &crops, &inverted, truth, canvas, pano.as_ref(),
    );

    // Does the auto-exposure ramp explain the border mismatch? Normalise each
    // historical frame's gain to the reference and re-run.
    println!("\n--- exposure compensation experiment ---");
    let ref_l = truth.mean_luma();
    let gained: Vec<(usize, Crop)> = crops
        .iter()
        .map(|(n, c)| {
            let fl = frames.iter().find(|f| f.0 == *n).unwrap().1.mean_luma();
            (*n, if *n == refn { c.gained(1.0) } else { c.gained(ref_l / fl.max(1e-6)) })
        })
        .collect();
    run_case(
        &simple("no exposure comp (as shipped)", true, 0.25, 12.0, false),
        refn, &crops, &warps, truth, canvas, pano.as_ref(),
    );
    run_case(
        &simple("global gain matched to reference", true, 0.25, 12.0, false),
        refn, &gained, &warps, truth, canvas, pano.as_ref(),
    );
    run_case(
        &simple("gain matched + tight ghost 0.05", true, 0.05, 12.0, false),
        refn, &gained, &warps, truth, canvas, pano.as_ref(),
    );

    // Chain confidence is the product of the per-link inlier ratios, exactly as
    // Trajectory::chain computes it. Nothing in render.rs thresholds it, so
    // this measures what a threshold would be worth.
    println!("\n--- chain-confidence gate (nothing in render.rs applies one) ---");
    let chain_conf = |n: usize| -> f32 {
        let mut c = 1.0f32;
        let (a, b) = if n > refn { (refn, n) } else { (n, refn) };
        for k in a..b {
            c *= links.iter().find(|l| l.0 == k).unwrap().2;
        }
        c
    };
    let min_link = |n: usize| -> f32 {
        let mut c = 1.0f32;
        let (a, b) = if n > refn { (refn, n) } else { (n, refn) };
        for k in a..b {
            c = c.min(links.iter().find(|l| l.0 == k).unwrap().2);
        }
        c
    };
    println!("   frame  hops  chain_conf  min_link_inliers");
    for (n, _) in warps.iter().take(8) {
        println!(
            "  {:5}  {:4}  {:10.4}  {:10.4}",
            n,
            (*n as i64 - refn as i64).abs(),
            chain_conf(*n),
            min_link(*n)
        );
    }
    for t in [0.0f32, 0.5, 0.7, 0.9] {
        let kept: Vec<(usize, Mat3)> =
            warps.iter().filter(|(n, _)| min_link(*n) >= t).cloned().collect();
        let label = format!("drop frames with any link < {:.2}  ({:2} kept)", t, kept.len());
        run_case(&simple(&label, true, 0.25, 12.0, false), refn, &crops, &kept, truth, canvas, pano.as_ref());
    }

    // What a validation gate could actually measure: warp each historical crop
    // by the chain and compare it to the reference crop where they overlap.
    // Cheap, and unlike the inlier ratio it sees motion blur and exposure.
    println!("\n--- overlap residual: agreement where ref and historical frames DO overlap ---");
    println!("   frame  hops  mean|dLuma|  gain(ref/hist)  residual after gain");
    let refc = &crops.iter().find(|x| x.0 == refn).unwrap().1;
    let rv = refc.view();
    for (n, wm) in warps.iter().take(10) {
        let hv = crops.iter().find(|x| x.0 == *n).unwrap().1.view();
        let (mut raw, mut cnt, mut sr, mut sh) = (0.0f64, 0usize, 0.0f64, 0.0f64);
        let mut y = crect.y1 + 2;
        while y < crect.y2 - 2 {
            let mut x = crect.x1 + 2;
            while x < crect.x2 - 2 {
                let p = wm.transform_point(v2(x as f64 + 0.5, y as f64 + 0.5));
                if hv.contains_footprint(p.x, p.y, 0.0) {
                    let a = luma(&rv.sample_bilinear(x as f64 + 0.5, y as f64 + 0.5)) as f64;
                    let b = luma(&hv.sample_bilinear(p.x, p.y)) as f64;
                    raw += (a - b).abs();
                    sr += a;
                    sh += b;
                    cnt += 1;
                }
                x += 3;
            }
            y += 3;
        }
        let g = if sh > 0.0 { sr / sh } else { 1.0 };
        let (mut post, mut c2) = (0.0f64, 0usize);
        let mut y = crect.y1 + 2;
        while y < crect.y2 - 2 {
            let mut x = crect.x1 + 2;
            while x < crect.x2 - 2 {
                let p = wm.transform_point(v2(x as f64 + 0.5, y as f64 + 0.5));
                if hv.contains_footprint(p.x, p.y, 0.0) {
                    let a = luma(&rv.sample_bilinear(x as f64 + 0.5, y as f64 + 0.5)) as f64;
                    let b = luma(&hv.sample_bilinear(p.x, p.y)) as f64 * g;
                    post += (a - b).abs();
                    c2 += 1;
                }
                x += 3;
            }
            y += 3;
        }
        println!(
            "  {:5}  {:4}  {:11.5}  {:14.4}  {:12.5}",
            n,
            (*n as i64 - refn as i64).abs(),
            raw / cnt.max(1) as f64,
            g,
            post / c2.max(1) as f64
        );
    }

    // ---- photometric alignment -------------------------------------------
    println!("\n--- photometric links: does a per-channel linear-light gain explain it? ---");
    let tf = TransferFn::Bt709;
    let mut photo = PhotoTrajectory::new(4096);
    let gopts = GainOpts::default();
    for (k, wm, _) in links.iter() {
        let a = &frames.iter().find(|f| f.0 == *k).unwrap().1;
        let b = &frames.iter().find(|f| f.0 == *k + 1).unwrap().1;
        let link = match estimate_gain(&a.view(), &b.view(), *wm, tf, &gopts) {
            Some(fit) => fit.link,
            None => PhotoLink::UNKNOWN,
        };
        photo.insert(*k as i64, link, refn as i64);
    }

    println!("   frame  hops   gain R    gain G    gain B   conf   chain-vs-direct");
    for (n, wm) in warps.iter().take(8) {
        let Some(ch) = photo.chain(*n as i64, refn as i64) else {
            println!("  {:5}  chain broken", n);
            continue;
        };
        // A direct solve over the same baseline, to see how far the chain drifts.
        let hv = &frames.iter().find(|f| f.0 == *n).unwrap().1;
        let direct = estimate_gain(&truth.view(), &hv.view(), *wm, tf, &gopts).map(|f| f.link.gain);
        let drift = direct
            .map(|d| {
                // chain(n -> ref) should invert direct(ref -> n).
                (0..3)
                    .map(|c| (ch.gain[c] * d[c] - 1.0).abs())
                    .fold(0.0f32, f32::max)
            })
            .unwrap_or(f32::NAN);
        println!(
            "  {:5}  {:4}  {:7.4}  {:7.4}  {:7.4}  {:5.3}   {:+6.1}%",
            n, ch.hops, ch.gain[0], ch.gain[1], ch.gain[2], ch.confidence, drift * 100.0
        );
    }

    println!("\n--- overlap residual before and after correction ---");
    println!("   frame  hops      raw   global-mean gain   photometric");
    let refv = crops.iter().find(|x| x.0 == refn).unwrap().1.view();
    for (n, wm) in warps.iter().take(8) {
        let hc = &crops.iter().find(|x| x.0 == *n).unwrap().1;
        let ch = photo.chain(*n as i64, refn as i64).unwrap_or(PhotoChain::IDENTITY);
        let fl = frames.iter().find(|f| f.0 == *n).unwrap().1.mean_luma();
        let naive = hc.gained(truth.mean_luma() / fl.max(1e-6));
        let photoc = hc.corrected(&ch, tf);

        let resid = |v: &ImageView<'_, f32>| -> f64 {
            let (mut acc, mut cnt) = (0.0f64, 0usize);
            let mut y = crect.y1 + 2;
            while y < crect.y2 - 2 {
                let mut x = crect.x1 + 2;
                while x < crect.x2 - 2 {
                    let q = wm.transform_point(v2(x as f64 + 0.5, y as f64 + 0.5));
                    if v.contains_footprint(q.x, q.y, 0.0) {
                        let a = luma(&refv.sample_bilinear(x as f64 + 0.5, y as f64 + 0.5)) as f64;
                        let b = luma(&v.sample_bilinear(q.x, q.y)) as f64;
                        acc += (a - b).abs();
                        cnt += 1;
                    }
                    x += 3;
                }
                y += 3;
            }
            acc / cnt.max(1) as f64
        };

        println!(
            "  {:5}  {:4}  {:.5}            {:.5}       {:.5}",
            n,
            (*n as i64 - refn as i64).abs(),
            resid(&hc.view()),
            resid(&naive.view()),
            resid(&photoc.view())
        );
    }

    println!("\n--- ring reconstruction with photometric correction ---");
    let photo_crops: Vec<(usize, Crop)> = crops
        .iter()
        .map(|(n, c)| {
            let ch = photo.chain(*n as i64, refn as i64).unwrap_or(PhotoChain::IDENTITY);
            (*n, c.corrected(&ch, tf))
        })
        .collect();
    run_case(&simple("none (as shipped)", true, 0.25, 12.0, false), refn, &crops, &warps, truth, canvas, pano.as_ref());
    run_case(&simple("global mean gain (encoded)", true, 0.25, 12.0, false), refn, &gained, &warps, truth, canvas, pano.as_ref());
    run_case(&simple("photometric chain (linear, per-ch)", true, 0.25, 12.0, false), refn, &photo_crops, &warps, truth, canvas, pano.as_ref());
    run_case(&simple("photometric + tight ghost 0.05", true, 0.05, 12.0, false), refn, &photo_crops, &warps, truth, canvas, pano.as_ref());
    run_case(
        &Case { in_kernel_photo: true, ..simple("SHIPPED: in-kernel, ghost 0.25", true, 0.25, 12.0, false) },
        refn, &crops, &warps, truth, canvas, pano.as_ref(),
    );
    run_case(
        &Case { in_kernel_photo: true, ..simple("SHIPPED: in-kernel, ghost 0.05", true, 0.05, 12.0, false) },
        refn, &crops, &warps, truth, canvas, pano.as_ref(),
    );

    println!("\n--- nearest-frame priority sweep (the shipped kernel) ---");
    for pr in [0.0f32, 0.3, 0.7, 1.0] {
        let label = format!("priority {:.1}", pr);
        run_case(
            &Case { in_kernel_photo: true, priority: pr, ..simple(&label, true, 0.25, 12.0, false) },
            refn, &crops, &warps, truth, canvas, pano.as_ref(),
        );
    }

    println!("\n--- per-frame canvas (nearest frame wins) vs averaging ---");
    run_case(
        &Case { in_kernel_photo: true, ..simple("averaging (as shipped)", true, 0.25, 12.0, false) },
        refn, &crops, &warps, truth, canvas, pano.as_ref(),
    );
    run_case(
        &Case {
            in_kernel_photo: true,
            nearest_wins: true,
            ..simple("per-frame canvas, nearest wins", true, 0.25, 12.0, false)
        },
        refn, &crops, &warps, truth, canvas, pano.as_ref(),
    );
    run_case(
        &Case {
            in_kernel_photo: true,
            nearest_wins: true,
            use_pano: false,
            ..simple("per-frame canvas, no panorama", true, 0.25, 12.0, false)
        },
        refn, &crops, &warps, truth, canvas, None,
    );

    println!("\n--- feather sweep (temporal) ---");
    for f in [0.0f32, 2.0, 6.0, 12.0, 24.0, 48.0] {
        let label = format!("feather {:>4.0}", f);
        run_case(&simple(&label, true, 0.25, f, false), refn, &crops, &warps, truth, canvas, pano.as_ref());
    }

    println!("\n--- ghost threshold sweep (temporal, feather 12) ---");
    for g in [0.02f32, 0.05, 0.10, 0.25, 0.50, 1.00] {
        let label = format!("ghost {:.2}", g);
        run_case(&simple(&label, true, g, 12.0, false), refn, &crops, &warps, truth, canvas, pano.as_ref());
    }

    println!("\n--- reject_empty_source on real dark pixels ---");
    run_case(&simple("reject_empty = false", true, 0.25, 12.0, false), refn, &crops, &warps, truth, canvas, pano.as_ref());
    run_case(&simple("reject_empty = true", true, 0.25, 12.0, true), refn, &crops, &warps, truth, canvas, pano.as_ref());

    println!("\n--- error vs distance from the native boundary ---");
    println!("   dist  temporal MAE   extend MAE      px");
    let pb = &base.1;
    for (d, e, n) in temporal.1.iter() {
        if *d % 8 != 0 && *d > 2 {
            continue;
        }
        let be = pb.iter().find(|p| p.0 == *d).map(|p| p.1).unwrap_or(f64::NAN);
        println!("  {:5}      {:.5}       {:.5}  {:8}", d, e, be, n);
    }

    println!(
        "\nsummary: extend PSNR {:.2}  mirror PSNR {:.2}  temporal PSNR {:.2}  (higher is better)",
        base.0.psnr, mirror.0.psnr, temporal.0.psnr
    );

    println!("\n--- real-pixel darkness census (is_empty_pixel) ---");
    for eps in [0.004f32, 0.01, 0.02, 0.04] {
        let mut n_empty = 0usize;
        for c in truth.data.chunks(4) {
            if is_empty_pixel(&[c[0], c[1], c[2], c[3]], eps) {
                n_empty += 1;
            }
        }
        println!(
            "  eps {:.3}: {:7} px ({:5.2}%) of a real frame classified 'empty'",
            eps,
            n_empty,
            n_empty as f64 / (w * h) as f64 * 100.0
        );
    }
    let mut maxch: Vec<f32> = truth.data.chunks(4).map(|c| c[0].max(c[1]).max(c[2])).collect();
    maxch.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "  max-channel percentiles: p0.1 {:.4}  p1 {:.4}  p5 {:.4}  p50 {:.4}",
        maxch[maxch.len() / 1000],
        maxch[maxch.len() / 100],
        maxch[maxch.len() / 20],
        maxch[maxch.len() / 2]
    );

    println!("\n--- exposure drift across the fill window ---");
    let rl = truth.mean_luma();
    for (n, f) in frames.iter() {
        if (*n as i64 - refn as i64).abs() % 4 == 0 {
            let d = f.mean_luma() - rl;
            println!(
                "  frame {:4}: mean luma {:.5} ({:+.5} vs ref, {:+.2}%)",
                n,
                f.mean_luma(),
                d,
                d / rl * 100.0
            );
        }
    }

    println!("\nimages -> {:?}", out);
}

/// Mirror of the GUI's panogif render path, frame by frame, to disk.
fn panogif_run(dir: &Path, first: usize, count: usize, out: &Path, exposure: bool) {
    const MIN_LINK_INLIERS: f32 = 0.35;
    std::fs::create_dir_all(out).ok();

    // Consecutive links across the requested range, gated the way the GUI gates.
    let mut traj = Trajectory::new(8192);
    let mut prev: Option<Pyramid> = None;
    let mut rect = OfxRectI { x1: 0, y1: 0, x2: 0, y2: 0 };
    for n in first..first + count {
        let Some(f) = Frame::load(&frame_path(dir, n)) else { break };
        rect = f.rect();
        let py = pyr_of(&f);
        if let Some(pp) = prev.take() {
            let a = estimate_affine(&pp, &py, Mat3::IDENTITY);
            let link = if a.inlier_ratio >= MIN_LINK_INLIERS {
                Link { warp: a.warp, confidence: a.inlier_ratio.min(1.0) }
            } else {
                Link::UNKNOWN
            };
            traj.insert(n as i64 - 1, link, first as i64);
        }
        prev = Some(py);
    }

    let (run_lo, run_hi) = traj.reach(first as i64);
    let run_lo = run_lo.max(first as i64);
    let run_hi = run_hi.min((first + count - 1) as i64).max(run_lo);
    println!("tracked run containing frame {}: {}..={}", first, run_lo, run_hi);

    let Some(plan) = panogif::plan_all(&traj, run_lo, run_lo, run_hi, rect, PANOGIF_BUDGET_CELLS)
    else {
        println!("no plan");
        return;
    };
    println!(
        "canvas {}x{} (source {}x{}), scale {:.3}, anchor {}",
        plan.w, plan.h, rect.width(), rect.height(), plan.scale, plan.anchor
    );

    // Exposure ratios between consecutive frames, measured on their overlap.
    let mut photo = PhotoTrajectory::new(4096);
    if exposure {
        for n in run_lo..run_hi {
            let Some(link) = traj.chain(n, n + 1) else {
                photo.insert(n, PhotoLink::UNKNOWN, run_lo);
                continue;
            };
            let (Some(a), Some(b)) = (
                Frame::load(&frame_path(dir, n as usize)),
                Frame::load(&frame_path(dir, n as usize + 1)),
            ) else {
                photo.insert(n, PhotoLink::UNKNOWN, run_lo);
                continue;
            };
            let fit = estimate_gain(
                &a.view(),
                &b.view(),
                link.warp,
                TransferFn::Bt709,
                &GainOpts::default(),
            );
            photo.insert(n, fit.map_or(PhotoLink::UNKNOWN, |f| f.link), run_lo);
        }
    }
    let photo_ref = if exposure {
        median_exposure_reference(&photo, run_lo, run_hi)
    } else {
        run_lo
    };
    println!("exposure reference frame: {} (geometric anchor {})", photo_ref, plan.anchor);
    let correction = |n: i64| -> Correction {
        if !exposure {
            return Correction::NONE;
        }
        match photo.chain(n, photo_ref) {
            Some(c) if c.min_confidence > 0.0 && c.magnitude() <= 12.0 => {
                Correction::new(c, TransferFn::Bt709)
            }
            _ => Correction::NONE,
        }
    };

    let mut canvas = PanoGif::new();
    canvas.reset_to(plan);

    for t in run_lo..=run_hi {
        let start = canvas.through().map_or(plan.lo, |x| x + 1);
        for n in start..=t {
            let Some(chain) = traj.chain(n, plan.anchor) else { continue };
            let Some(f) = Frame::load(&frame_path(dir, n as usize)) else { continue };
            canvas.fold_under(n, &f.view(), chain.warp, 0.5, &correction(n));
        }

        let Some(live_f) = Frame::load(&frame_path(dir, t as usize)) else { continue };
        let live_view = live_f.view();
        let live = traj.chain(plan.anchor, t).map(|c| LiveFrame {
            view: &live_view,
            canvas_to_src: c.warp * plan.to_anchor(),
            photo: correction(t),
        });

        let mut dst = Frame::blank(plan.w, plan.h);
        panogif::render(&dst.writer(), plan.rect(), &canvas, live, [0.0, 0.0, 0.0, 1.0]);
        dst.save(&out.join(format!("pg_{:04}.png", t)));

        if (t - run_lo) % 10 == 0 || t == run_hi {
            let g = correction(t).chain.gain;
            let raw = photo.chain(t, photo_ref);
            println!(
                "  frame {:4}: coverage {:5.1}%  applied [{:.3} {:.3} {:.3}]  raw {:?} mag {:.2} minconf {:.3}",
                t,
                canvas.coverage() * 100.0,
                g[0], g[1], g[2],
                raw.map(|c| c.gain.map(|v| (v * 100.0).round() / 100.0)),
                raw.map_or(f32::NAN, |c| c.magnitude()),
                raw.map_or(f32::NAN, |c| c.min_confidence),
            );
        }
    }
    println!("wrote {} frames to {:?}", run_hi - run_lo + 1, out);
}

/// How far a panogif/panorama run reaches around each frame, under the two
/// policies for a failed link.
fn reach_probe(dir: &Path, count: usize) {
    const MIN_LINK_INLIERS: f32 = 0.35;

    // Solve every consecutive pair once.
    let mut inliers: Vec<(i64, Mat3, f32)> = Vec::new();
    let mut prev: Option<Pyramid> = None;
    for n in 1..=count {
        let Some(f) = Frame::load(&frame_path(dir, n)) else { break };
        let py = pyr_of(&f);
        if let Some(pp) = prev.take() {
            let a = estimate_affine(&pp, &py, Mat3::IDENTITY);
            inliers.push((n as i64 - 1, a.warp, a.inlier_ratio));
        }
        prev = Some(py);
    }
    let breaks: Vec<i64> = inliers
        .iter()
        .filter(|(_, _, r)| *r < MIN_LINK_INLIERS)
        .map(|(k, _, _)| *k)
        .collect();
    println!("solved {} links; {} below the {:.2} gate: {:?}",
        inliers.len(), breaks.len(), MIN_LINK_INLIERS, breaks);

    let build = |anchor: i64, poison_range: bool| -> Trajectory {
        let mut t = Trajectory::new(8192);
        // Walk outward from the anchor exactly as ensure_pipeline_links does.
        for dir in [1i64, -1] {
            let mut n = if dir > 0 { anchor } else { anchor - 1 };
            loop {
                let Some((k, wm, r)) = inliers.iter().find(|(k, _, _)| *k == n).copied() else {
                    break;
                };
                if r < MIN_LINK_INLIERS {
                    if poison_range {
                        // The old behaviour: everything onward is declared dead.
                        let mut m = n;
                        while inliers.iter().any(|(kk, _, _)| *kk == m) {
                            t.insert(m, Link::UNKNOWN, anchor);
                            m += dir;
                        }
                    } else {
                        t.insert(k, Link::UNKNOWN, anchor);
                    }
                    break;
                }
                t.insert(k, Link { warp: wm, confidence: r.min(1.0) }, anchor);
                n += dir;
            }
        }
        t
    };

    // What panogif actually did: solve anchored at the FIRST frame, then ask for
    // the run around the playhead. (Frames here are 1-indexed, so the first
    // frame is 1 — anchoring at 0 would just build nothing and prove nothing.)
    let first = inliers.first().map_or(1, |(k, _, _)| *k);
    let from_first_poison = build(first, true);
    let from_first_clean = build(first, false);
    println!("\n--- link solving anchored at the first frame, as panogif did ---");
    println!(" frame |  poison onward (shipped)  |  only the bad link");
    for probe in [100i64, 250, 300, 315, 400] {
        if probe as usize >= count {
            continue;
        }
        let (al, ah) = from_first_poison.reach(probe);
        let (bl, bh) = from_first_clean.reach(probe);
        println!(
            "  {:4}  |  {:4}..={:<4} ({:3} frames)  |  {:4}..={:<4} ({:3} frames)",
            probe, al, ah, ah - al + 1, bl, bh, bh - bl + 1
        );
    }

    // And the case the poisoning alone breaks: view a frame past a break, which
    // marks links dead on the far side, then scrub back to before it.
    println!("\n--- scrub to 315, then back to 100 (both anchored at the playhead) ---");
    for poison in [true, false] {
        let mut t = build(315, poison);
        // Re-solving from the new playhead only fills links still absent; a
        // link already marked UNKNOWN is never revisited.
        for (k, wm, r) in inliers.iter() {
            if t.has(*k) || *r < MIN_LINK_INLIERS {
                continue;
            }
            let reachable_from_100 = (*k - 100).abs() < 250;
            if reachable_from_100 {
                t.insert(*k, Link { warp: *wm, confidence: r.min(1.0) }, 100);
            }
        }
        let (l, h) = t.reach(100);
        println!(
            "  {:26}  frame 100 run = {:4}..={:<4} ({:3} frames)",
            if poison { "poison onward (shipped)" } else { "only the bad link (fixed)" },
            l, h, h - l + 1
        );
    }

    println!("\n--- anchored at the playhead (the fix) ---");
    println!(" frame |  old policy (poison onward)  |  new policy (only the bad link)");
    for probe in [100i64, 240, 250, 300, 315, 340, 400] {
        if probe as usize >= count {
            continue;
        }
        let old = build(probe, true);
        let new = build(probe, false);
        let (ol, oh) = old.reach(probe);
        let (nl, nh) = new.reach(probe);
        println!(
            "  {:4}  |  {:4}..={:<4} ({:3} frames)     |  {:4}..={:<4} ({:3} frames)",
            probe, ol, oh, oh - ol + 1, nl, nh, nh - nl + 1
        );
    }
}

/// Separable box blur over a scalar plane, via row/column prefix sums.
fn box_blur(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    let mut tmp = vec![0.0f32; w * h];
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        let mut acc = 0.0f64;
        let mut pre = vec![0.0f64; w + 1];
        for x in 0..w {
            acc += row[x] as f64;
            pre[x + 1] = acc;
        }
        for x in 0..w {
            let a = x.saturating_sub(r);
            let b = (x + r + 1).min(w);
            tmp[y * w + x] = ((pre[b] - pre[a]) / (b - a) as f64) as f32;
        }
    }
    for x in 0..w {
        let mut pre = vec![0.0f64; h + 1];
        let mut acc = 0.0f64;
        for y in 0..h {
            acc += tmp[y * w + x] as f64;
            pre[y + 1] = acc;
        }
        for y in 0..h {
            let a = y.saturating_sub(r);
            let b = (y + r + 1).min(h);
            out[y * w + x] = ((pre[b] - pre[a]) / (b - a) as f64) as f32;
        }
    }
    out
}

/// Wrap a scalar plane back into an RGBA frame so `Pyramid::build` sees it as luma.
fn plane_to_frame(plane: &[f32], w: usize, h: usize) -> Frame {
    let mut f = Frame::blank(w, h);
    for (i, v) in plane.iter().enumerate() {
        let o = i * 4;
        f.data[o] = *v;
        f.data[o + 1] = *v;
        f.data[o + 2] = *v;
        f.data[o + 3] = 1.0;
    }
    f
}

fn luma_plane(f: &Frame) -> Vec<f32> {
    f.data
        .chunks(4)
        .map(|c| luma(&[c[0], c[1], c[2], c[3]]))
        .collect()
}

/// The candidate tracking representations.
fn tracking_variants(f: &Frame) -> Vec<(&'static str, Frame)> {
    let (w, h) = (f.w, f.h);
    let l = luma_plane(f);
    let n = (w * h) as f64;

    // 1. Raw luma, as shipped.
    let raw = plane_to_frame(&l, w, h);

    // 2. Global contrast normalisation: one mean and one deviation per frame.
    let mean = l.iter().map(|v| *v as f64).sum::<f64>() / n;
    let var = l.iter().map(|v| (*v as f64 - mean).powi(2)).sum::<f64>() / n;
    let sd = var.sqrt().max(1e-4);
    let gnorm: Vec<f32> = l
        .iter()
        .map(|v| (0.5 + 0.18 * ((*v as f64 - mean) / sd)).clamp(0.0, 1.0) as f32)
        .collect();
    let gnorm = plane_to_frame(&gnorm, w, h);

    // 3. Local contrast normalisation: mean and deviation over a 31px window.
    let r = 15;
    let m = box_blur(&l, w, h, r);
    let sq: Vec<f32> = l.iter().map(|v| v * v).collect();
    let m2 = box_blur(&sq, w, h, r);
    let lnorm_plane: Vec<f32> = (0..w * h)
        .map(|i| {
            let v = (m2[i] - m[i] * m[i]).max(0.0).sqrt().max(2e-3);
            (0.5 + 0.35 * ((l[i] - m[i]) / (3.0 * v))).clamp(0.0, 1.0)
        })
        .collect();
    let lnorm = plane_to_frame(&lnorm_plane, w, h);

    // 4. Local normalisation with the burning region removed first: anything
    //    near clipping, dilated, is diffused away so it contributes no gradient
    //    and no artificial edge of its own.
    let mut known: Vec<u8> = l.iter().map(|v| u8::from(*v < 0.65)).collect();
    let bright = box_blur(
        &known.iter().map(|k| f32::from(*k == 0)).collect::<Vec<f32>>(),
        w,
        h,
        6,
    );
    for i in 0..w * h {
        if bright[i] > 0.02 {
            known[i] = 0;
        }
    }
    let masked_frac = known.iter().filter(|k| **k == 0).count() as f64 / n;
    let mut rgba: Vec<[f32; 4]> = l.iter().map(|v| [*v, *v, *v, 1.0]).collect();
    restframe::infill::diffuse_fill(&mut rgba, &known, w, h);
    let deburn: Vec<f32> = rgba.iter().map(|p| p[0]).collect();
    let m = box_blur(&deburn, w, h, r);
    let sq: Vec<f32> = deburn.iter().map(|v| v * v).collect();
    let m2 = box_blur(&sq, w, h, r);
    let both: Vec<f32> = (0..w * h)
        .map(|i| {
            let v = (m2[i] - m[i] * m[i]).max(0.0).sqrt().max(2e-3);
            (0.5 + 0.35 * ((deburn[i] - m[i]) / (3.0 * v))).clamp(0.0, 1.0)
        })
        .collect();
    let both = plane_to_frame(&both, w, h);
    let _ = masked_frac;

    vec![
        ("raw", raw),
        ("global-norm", gnorm),
        ("local-norm", lnorm),
        ("local+deburn", both),
    ]
}

/// Compare tracking representations across a run, pair by pair.
fn track_probe(dir: &Path, first: usize, count: usize) {
    let mut prev: Option<Vec<(&'static str, Pyramid)>> = None;
    let names = ["raw", "global-norm", "local-norm", "local+deburn"];

    println!(
        "frame  clip%  meanL   {}",
        names
            .iter()
            .map(|n| format!("{:>22}", n))
            .collect::<Vec<_>>()
            .join("")
    );
    println!(
        "                      {}",
        names
            .iter()
            .map(|_| format!("{:>10}{:>12}", "shift", "inliers"))
            .collect::<Vec<_>>()
            .join("")
    );

    let mut rows: Vec<(usize, Vec<f64>)> = Vec::new();

    for n in first..first + count {
        let Some(f) = Frame::load(&frame_path(dir, n)) else { break };
        let l = luma_plane(&f);
        let clip = l.iter().filter(|v| **v > 0.9).count() as f64 / l.len() as f64 * 100.0;
        let meanl = f.mean_luma();

        let variants = tracking_variants(&f);
        let pyrs: Vec<(&'static str, Pyramid)> = variants
            .iter()
            .map(|(name, fr)| (*name, pyr_of(fr)))
            .collect();

        if let Some(pp) = prev.take() {
            let mut cells = String::new();
            let mut shifts = Vec::new();
            for ((_, a), (_, b)) in pp.iter().zip(pyrs.iter()) {
                let al = estimate_affine(a, b, Mat3::IDENTITY);
                let c = v2(f.w as f64 / 2.0, f.h as f64 / 2.0);
                let q = al.warp.transform_point(c);
                let d = (q.x - c.x).hypot(q.y - c.y);
                shifts.push(d);
                cells.push_str(&format!("{:>10.2}{:>12.3}", d, al.inlier_ratio));
            }
            println!("{:5}  {:5.2}  {:.4}  {}", n - 1, clip, meanl, cells);
            rows.push((n - 1, shifts));
        }
        prev = Some(pyrs);
    }

    // A handheld camera moves smoothly; a one-frame spike against its own
    // neighbours is the estimator losing the scene, not the operator.
    println!("\n--- spikes (|shift| more than 4x the median of its neighbours) ---");
    for (vi, name) in names.iter().enumerate() {
        let mut spikes = Vec::new();
        for i in 1..rows.len().saturating_sub(1) {
            let a = rows[i - 1].1[vi];
            let b = rows[i].1[vi];
            let c = rows[i + 1].1[vi];
            let neigh = (a + c) / 2.0;
            if b > 4.0 * neigh.max(0.3) && b > 3.0 {
                spikes.push((rows[i].0, b));
            }
        }
        println!(
            "  {:<14} {} spikes  {}",
            name,
            spikes.len(),
            spikes
                .iter()
                .take(8)
                .map(|(f, d)| format!("{}:{:.0}px", f, d))
                .collect::<Vec<_>>()
                .join(" ")
        );
    }
}

/// Static-scene weight at level-0 pyramid resolution: how much each pixel of
/// `f` agrees with the panorama's consensus background.
fn static_weight(
    f: &Frame,
    pano: &Panorama,
    canvas_to_cells: Mat3,
    w0: usize,
    h0: usize,
) -> Vec<f32> {
    let decim = f.w as f64 / w0 as f64;
    let mut out = vec![1.0f32; w0 * h0];
    for jy in 0..h0 {
        for jx in 0..w0 {
            let fx = (jx as f64 + 0.5) * decim;
            let fy = (jy as f64 + 0.5) * decim;
            let c = canvas_to_cells.transform_point(v2(fx, fy));
            let Some(bg) = pano.sample(c.x, c.y) else {
                // Nothing observed here, so nothing to disagree with.
                continue;
            };
            let px = f.px((fx as usize).min(f.w - 1), (fy as usize).min(f.h - 1));
            let d = (luma(&px) - luma(&bg)).abs();
            // Agreeing pixels vote fully; a pixel well away from the consensus
            // is something transient and is nearly silenced.
            out[jy * w0 + jx] = (1.0 - ((d - 0.05) / 0.20).clamp(0.0, 1.0) * 0.95).max(0.05);
        }
    }
    out
}

/// Run every tracking model over a run and let the selector choose.
fn select_probe(dir: &Path, first: usize, count: usize) {
    let tf = TransferFn::Bt709;
    println!("loading frames {}..{} ...", first, first + count - 1);
    let mut frames: Vec<(usize, Frame)> = Vec::new();
    for n in first..first + count {
        if let Some(f) = Frame::load(&frame_path(dir, n)) {
            frames.push((n, f));
        }
    }
    if frames.len() < 3 {
        println!("not enough frames");
        return;
    }
    let rect = frames[0].1.rect();
    let refn = frames[frames.len() / 2].0 as i64;

    // Pass 1: a raw trajectory, purely so a panorama exists for the static prior.
    let mut traj = Trajectory::new(4096);
    for i in 0..frames.len() - 1 {
        let a = pyr_of(&frames[i].1);
        let b = pyr_of(&frames[i + 1].1);
        let al = estimate_affine(&a, &b, Mat3::IDENTITY);
        traj.insert(
            frames[i].0 as i64,
            Link { warp: al.warp, confidence: al.inlier_ratio.max(0.01) },
            refn,
        );
    }
    let pano = plan(
        &traj,
        refn,
        frames[0].0 as i64,
        frames[frames.len() - 1].0 as i64,
        rect,
        DEFAULT_BUDGET_CELLS,
        count as i32,
    )
    .map(|pp| {
        let mut pg = Panorama::new();
        pg.reset_to(pp);
        for n in pg.fold_order() {
            let Some(ch) = traj.chain(n, refn) else { continue };
            let Some(fr) = frames.iter().find(|x| x.0 == n as usize) else { continue };
            pg.fold(n, &fr.1.view(), ch.warp, 1.0, 12.0, 0.25, false, 0.004, 0.0, &Correction::NONE);
        }
        pg
    });
    println!(
        "panorama for the static prior: {}",
        pano.as_ref().map_or("none".to_string(), |p| format!("{} contributors", p.contributors()))
    );

    let mut auto = AutoSelect::new();
    println!("\nframe   {}", TrackModel::CANDIDATES.iter()
        .map(|m| format!("{:>18}", m.name()))
        .collect::<Vec<_>>().join(""));
    println!("        {}", TrackModel::CANDIDATES.iter()
        .map(|_| format!("{:>9}{:>9}", "resid", "shift"))
        .collect::<Vec<_>>().join(""));

    for i in 0..frames.len() - 1 {
        let (na, fa) = (&frames[i].0, &frames[i].1);
        let fb = &frames[i + 1].1;
        let mut cells = String::new();

        for model in TrackModel::CANDIDATES {
            let mut t = Pyramid::new();
            assert!(t.build(&fa.view(), rect, ALIGN_W, LEVELS));
            let mut ip = Pyramid::new();
            assert!(ip.build(&fb.view(), rect, ALIGN_W, LEVELS));

            let weight = if model.wants_weight() {
                pano.as_ref().and_then(|pg| {
                    let to_ref = traj.chain(*na as i64, refn)?.warp;
                    let c2c = pg.canvas_to_cells(Mat3::IDENTITY, to_ref)?;
                    Some(static_weight(fa, pg, c2c, t.levels[0].w, t.levels[0].h))
                })
            } else {
                None
            };

            tracking::prepare(&mut t, model, &fa.view(), weight.as_deref());
            tracking::prepare(&mut ip, model, &fb.view(), None);
            t.prepare_template();
            ip.prepare_template();

            let got = tracking::solve_and_score(
                model, &t, &ip, Mat3::IDENTITY, &fa.view(), &fb.view(), rect, tf, true,
            );
            match got {
                Some((warp, _inl, sc)) => {
                    let c = v2(fa.w as f64 / 2.0, fa.h as f64 / 2.0);
                    let q = warp.transform_point(c);
                    let d = (q.x - c.x).hypot(q.y - c.y);
                    cells.push_str(&format!("{:>9.4}{:>9.2}", sc.residual, d));
                    auto.record(model, Some(sc));
                }
                None => {
                    cells.push_str(&format!("{:>9}{:>9}", "-", "-"));
                    auto.record(model, None);
                }
            }
        }
        auto.finish_pair();
        println!("{:5}   {}", na, cells);
    }

    println!("\n--- ranking (mean score + failures, worst pair) ---");
    for (m, mean, worst, pairs) in auto.ranking() {
        println!("  {:<16} mean {:.4}   worst {:.4}   ({} pairs)", m.name(), mean, worst, pairs);
    }
    let choice = auto.chosen().unwrap_or_else(|| auto.commit());
    println!("\nAuto would use: {}", choice.name());
}

/// Time the real frame-load path: decode plus the f32 RGBA conversion.
fn loadbench(dir: &Path, count: usize) {
    let t0 = std::time::Instant::now();
    let mut n_ok = 0usize;
    let mut px = 0usize;
    for n in 1..=count {
        if let Some(f) = Frame::load(&frame_path(dir, n)) {
            px = f.w * f.h;
            n_ok += 1;
        }
    }
    let el = t0.elapsed().as_secs_f64();
    println!(
        "loaded {} frames of {} px in {:.2}s = {:.1} ms/frame ({:.1} MB/frame f32 RGBA)",
        n_ok, px, el, el * 1000.0 / n_ok.max(1) as f64,
        px as f64 * 16.0 / 1048576.0
    );
    let t1 = std::time::Instant::now();
    let mut built = 0usize;
    for n in 1..=count.min(30) {
        if let Some(f) = Frame::load(&frame_path(dir, n)) {
            let _p = pyr_of(&f);
            built += 1;
        }
    }
    let e1 = t1.elapsed().as_secs_f64();
    println!(
        "load+pyramid {} frames in {:.2}s = {:.1} ms/frame",
        built, e1, e1 * 1000.0 / built.max(1) as f64
    );
}

/// Split one link solve into its parts: decode, pyramid, template prep, solve.
fn solvebench(dir: &Path, count: usize) {
    use std::time::Instant;
    let mut frames = Vec::new();
    let t_dec = Instant::now();
    for n in 1..=count {
        if let Some(f) = Frame::load(&frame_path(dir, n)) {
            frames.push(f);
        }
    }
    let dec = t_dec.elapsed().as_secs_f64() / frames.len().max(1) as f64 * 1000.0;
    if frames.len() < 2 {
        println!("not enough frames");
        return;
    }
    let rect = frames[0].rect();
    println!("{}x{}: decode+f32 {:.2} ms/frame", frames[0].w, frames[0].h, dec);

    let t_b = Instant::now();
    let mut pyrs = Vec::new();
    for f in frames.iter() {
        let mut p = Pyramid::new();
        p.build(&f.view(), rect, ALIGN_W, LEVELS);
        pyrs.push(p);
    }
    let build = t_b.elapsed().as_secs_f64() / pyrs.len() as f64 * 1000.0;

    let t_p = Instant::now();
    for p in pyrs.iter_mut() {
        p.prepare_template();
    }
    let prep = t_p.elapsed().as_secs_f64() / pyrs.len() as f64 * 1000.0;

    let t_s = Instant::now();
    let mut n_solve = 0;
    for i in 0..pyrs.len() - 1 {
        let _ = estimate_affine(&pyrs[i], &pyrs[i + 1], Mat3::IDENTITY);
        n_solve += 1;
    }
    let solve = t_s.elapsed().as_secs_f64() / n_solve.max(1) as f64 * 1000.0;

    println!(
        "  pyramid build {:.2} ms | prepare_template {:.2} ms | LK solve {:.2} ms",
        build, prep, solve
    );
    println!(
        "  => per link ~{:.1} ms, of which decode is {:.0}%",
        dec + build + prep + solve,
        dec / (dec + build + prep + solve) * 100.0
    );
}

/// Does solving on the downscaled tracking copy and lifting agree with solving
/// at full resolution? This is the check that the conjugation is right end to
/// end, not just in the unit test.
fn liftcheck(full_dir: &Path, track_dir: &Path, count: usize, scale: f64) {
    let mut worst = 0.0f64;
    let mut sum = 0.0f64;
    let mut n = 0usize;
    println!("pair   full shift   lifted shift   corner disagreement");
    for i in 1..count {
        let (Some(fa), Some(fb)) = (
            Frame::load(&frame_path(full_dir, i)),
            Frame::load(&frame_path(full_dir, i + 1)),
        ) else { break };
        let (Some(ta), Some(tb)) = (
            Frame::load(&frame_path(track_dir, i)),
            Frame::load(&frame_path(track_dir, i + 1)),
        ) else { break };

        let w_full = estimate_affine(&pyr_of(&fa), &pyr_of(&fb), Mat3::IDENTITY).warp;
        let w_small = estimate_affine(&pyr_of(&ta), &pyr_of(&tb), Mat3::IDENTITY).warp;
        let w_lift = restframe::tracking::track_to_full(w_small, scale);

        let rect = fa.rect();
        let mut d = 0.0f64;
        for c in [
            v2(rect.x1 as f64, rect.y1 as f64),
            v2(rect.x2 as f64, rect.y1 as f64),
            v2(rect.x1 as f64, rect.y2 as f64),
            v2(rect.x2 as f64, rect.y2 as f64),
        ] {
            let a = w_full.transform_point(c);
            let b = w_lift.transform_point(c);
            d = d.max((a.x - b.x).hypot(a.y - b.y));
        }
        let ctr = v2(fa.w as f64 / 2.0, fa.h as f64 / 2.0);
        let sf = w_full.transform_point(ctr);
        let sl = w_lift.transform_point(ctr);
        if i <= 8 {
            println!(
                "{:4}   {:9.2}   {:12.2}   {:.3} px",
                i,
                (sf.x - ctr.x).hypot(sf.y - ctr.y),
                (sl.x - ctr.x).hypot(sl.y - ctr.y),
                d
            );
        }
        worst = worst.max(d);
        sum += d;
        n += 1;
    }
    println!(
        "
{} pairs: mean corner disagreement {:.3} px, worst {:.3} px",
        n, sum / n.max(1) as f64, worst
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: edge_probe survey <dir> [stride] | edge_probe gt <dir> <ref> <window> <inset>");
        return;
    }
    match args[1].as_str() {
        "survey" => survey(
            Path::new(&args[2]),
            args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1),
        ),
        "gt" => gt(
            Path::new(&args[2]),
            args[3].parse().unwrap(),
            args[4].parse().unwrap(),
            args[5].parse().unwrap(),
        ),
        "select" => select_probe(
            Path::new(&args[2]),
            args[3].parse().unwrap(),
            args[4].parse().unwrap(),
        ),
        "track" => track_probe(
            Path::new(&args[2]),
            args[3].parse().unwrap(),
            args[4].parse().unwrap(),
        ),
        "liftcheck" => liftcheck(Path::new(&args[2]), Path::new(&args[3]), args[4].parse().unwrap(), args[5].parse().unwrap()),
        "solvebench" => solvebench(Path::new(&args[2]), args[3].parse().unwrap()),
        "loadbench" => loadbench(Path::new(&args[2]), args[3].parse().unwrap()),
        "reach" => reach_probe(Path::new(&args[2]), args[3].parse().unwrap()),
        "panogif" => panogif_run(
            Path::new(&args[2]),
            args[3].parse().unwrap(),
            args[4].parse().unwrap(),
            Path::new(&args[5]),
            args.get(6).map_or(true, |v| v != "0"),
        ),
        other => eprintln!("unknown mode {other}"),
    }
}
