//! Deep diagnostic test harness for real-world video footage (PXL_20260705_051300432.mp4).
//!
//! Tests LK alignment, edge coverage, seam feathering, empty detection,
//! ghost rejection, panorama accumulation, and resolve fallback modes against real frames.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use restframe::image::{ImageView, RowWriter};
use restframe::math::{luma, v2, Mat3};
use restframe::motion::{estimate_affine, Pyramid};
use restframe::ofx::OfxRectI;
use restframe::photometric::Correction;
use restframe::panorama::{plan, Panorama, DEFAULT_BUDGET_CELLS};
use restframe::params::{DebugView, FallbackFill};
use restframe::stitch::{build_hole_list, distance_transform_with_scratch, Accum, DtScratch, HOLE};
use restframe::trajectory::{Link, Trajectory};
use restframe::warp::{
    accumulate_frame, build_row_index, is_empty_pixel, mark_coverage, resolve,
    PanoSource, ResolveParams,
};

struct Frame {
    data: Vec<f32>,
    w: usize,
    h: usize,
}

impl Frame {
    fn bounds(&self) -> OfxRectI {
        OfxRectI {
            x1: 0,
            y1: 0,
            x2: self.w as i32,
            y2: self.h as i32,
        }
    }

    fn row_bytes(&self) -> isize {
        self.w as isize * 4 * std::mem::size_of::<f32>() as isize
    }

    fn view(&self) -> ImageView<'_, f32> {
        unsafe { ImageView::new(self.data.as_ptr(), self.row_bytes(), self.bounds()) }.unwrap()
    }

    fn blank(w: usize, h: usize) -> Self {
        Self {
            data: vec![0.0; w * h * 4],
            w,
            h,
        }
    }

    fn writer(&mut self) -> RowWriter<f32> {
        unsafe { RowWriter::new(self.data.as_mut_ptr(), self.row_bytes(), self.bounds()) }.unwrap()
    }

    fn px(&self, x: usize, y: usize) -> [f32; 4] {
        let o = (y * self.w + x) * 4;
        [self.data[o], self.data[o + 1], self.data[o + 2], self.data[o + 3]]
    }

    fn save_png(&self, path: &Path) {
        let mut u8_data = vec![0u8; self.w * self.h * 4];
        for (i, p) in self.data.chunks(4).enumerate() {
            let o = i * 4;
            u8_data[o] = (p[0].clamp(0.0, 1.0) * 255.0) as u8;
            u8_data[o + 1] = (p[1].clamp(0.0, 1.0) * 255.0) as u8;
            u8_data[o + 2] = (p[2].clamp(0.0, 1.0) * 255.0) as u8;
            u8_data[o + 3] = (p[3].clamp(0.0, 1.0) * 255.0) as u8;
        }
        let img = image::RgbaImage::from_raw(self.w as u32, self.h as u32, u8_data).unwrap();
        let _ = img.save(path);
    }
}

fn extract_video_frames(video_path: &Path, out_dir: &Path, count: usize) -> Vec<Frame> {
    fs::create_dir_all(out_dir).unwrap();
    let pattern = out_dir.join("frame_%04d.png");

    println!("Extracting first {count} frames from {:?}...", video_path);
    let status = Command::new("ffmpeg")
        .arg("-y")
        .arg("-i")
        .arg(video_path)
        .arg("-vframes")
        .arg(count.to_string())
        .arg(&pattern)
        .output()
        .expect("Failed to execute ffmpeg");

    assert!(status.status.success(), "FFmpeg extraction failed");

    let mut frames = Vec::new();
    for i in 1..=count {
        let frame_path = out_dir.join(format!("frame_{:04}.png", i));
        if let Ok(img) = image::open(&frame_path) {
            let rgba = img.to_rgba32f();
            let (w, h) = (rgba.width() as usize, rgba.height() as usize);
            let data = rgba.into_raw();
            frames.push(Frame { data, w, h });
        }
    }
    println!("Successfully loaded {} frames ({}x{})", frames.len(), frames[0].w, frames[0].h);
    frames
}

fn main() {
    let video_path = Path::new("PXL_20260705_051300432.mp4");
    if !video_path.exists() {
        eprintln!("Video file {:?} not found!", video_path);
        return;
    }

    let out_dir = PathBuf::from("scratch/diag_frames");
    let diag_out = PathBuf::from("scratch/diag_results");
    fs::create_dir_all(&diag_out).unwrap();

    let frames = extract_video_frames(video_path, &out_dir, 60);
    assert!(!frames.is_empty(), "No frames extracted");

    let w = frames[0].w;
    let h = frames[0].h;
    let b = frames[0].bounds();

    println!("\n============================================================");
    println!("1. MOTION ESTIMATION & PYRAMID LK ON REAL FOOTAGE");
    println!("============================================================");

    let mut pyramids = Vec::new();
    for (_i, f) in frames.iter().enumerate().take(30) {
        let mut pyr = Pyramid::new();
        assert!(pyr.build(&f.view(), b, 480, 4));
        pyr.prepare_template();
        pyramids.push(pyr);
    }

    let mut traj = Trajectory::new(256);
    println!("\nConsecutive Frame Alignment (1-frame baseline):");
    for n in 0..29 {
        let a = estimate_affine(&pyramids[n], &pyramids[n + 1], Mat3::IDENTITY);
        let center = v2(w as f64 / 2.0, h as f64 / 2.0);
        let moved = a.warp.transform_point(center);
        let dx = moved.x - center.x;
        let dy = moved.y - center.y;
        println!(
            "  Frame {:2} -> {:2}: inliers={:.3}, rms={:.4}, shift=({:+6.2}, {:+6.2})px",
            n, n + 1, a.inlier_ratio, a.rms, dx, dy
        );
        traj.insert(n as i64, Link { warp: a.warp, confidence: a.inlier_ratio }, 0);
    }

    println!("\nMulti-Hop Trajectory Chaining vs Direct Solve:");
    for span in [2, 4, 8, 16] {
        let chain = traj.chain(0, span).expect("chain must exist");
        let direct = estimate_affine(&pyramids[0], &pyramids[span as usize], Mat3::IDENTITY);

        let center = v2(w as f64 / 2.0, h as f64 / 2.0);
        let q_chain = chain.warp.transform_point(center);
        let q_direct = direct.warp.transform_point(center);
        let diff = (q_chain.x - q_direct.x).hypot(q_chain.y - q_direct.y);

        println!(
            "  0 -> {:2}: chain_conf={:.3}, direct_inliers={:.3}, pos_diff={:.2}px, agrees={}",
            span, chain.confidence, direct.inlier_ratio, diff, chain.agrees_with(&direct.warp, b, 6.0)
        );
    }

    println!("\n============================================================");
    println!("2. EDGE & CORNER COVERAGE ANALYSIS (contains_footprint)");
    println!("============================================================");

    for deg in [1.0, 3.0, 5.0, 10.0, 20.0, 30.0] {
        let m = Mat3::similarity(
            v2(w as f64 / 2.0, h as f64 / 2.0),
            (deg as f64).to_radians(),
            1.0,
            v2(0.0, 0.0),
        );
        let c2s = m.inverse();
        let mut mask = vec![0u8; w * h];
        let holes = mark_coverage(&frames[0].view(), c2s, b, &mut mask);
        let frac = holes as f64 / (w * h) as f64 * 100.0;

        // Check 0-degree identity coverage
        let mut id_mask = vec![0u8; w * h];
        let id_holes = mark_coverage(&frames[0].view(), Mat3::IDENTITY, b, &mut id_mask);

        println!(
            "  Rotation {:4.1} deg: holes={:7} ({:5.2}%) | Identity holes={}",
            deg, holes, frac, id_holes
        );
    }

    println!("\n============================================================");
    println!("3. EMPTY / BLACK PIXEL DETECTION (is_empty_pixel / detect_empty)");
    println!("============================================================");

    for (idx, f) in frames.iter().enumerate().take(5) {
        let mut empty_count = 0usize;
        let mut true_black_count = 0usize;
        for c in f.data.chunks(4) {
            let rgb = [c[0], c[1], c[2], c[3]];
            if is_empty_pixel(&rgb, 0.004) {
                empty_count += 1;
            }
            if c[0] == 0.0 && c[1] == 0.0 && c[2] == 0.0 {
                true_black_count += 1;
            }
        }
        let empty_pct = empty_count as f64 / (w * h) as f64 * 100.0;
        println!(
            "  Frame {:2}: empty_detect (eps=0.004) flagged {:6} pixels ({:.2}%), exactly black={}",
            idx, empty_count, empty_pct, true_black_count
        );
    }

    println!("\n============================================================");
    println!("4. GHOST REJECTION & CONSENSUS ON REAL PIXELS");
    println!("============================================================");

    let deg = 8.0f64;
    let m = Mat3::similarity(
        v2(w as f64 / 2.0, h as f64 / 2.0),
        deg.to_radians(),
        1.0,
        v2(0.0, 0.0),
    );
    let c2s = m.inverse();
    let mut mask = vec![0u8; w * h];
    mark_coverage(&frames[0].view(), c2s, b, &mut mask);
    let mut holes = Vec::new();
    build_hole_list(&mask, &mut holes);

    for ghost_thresh in [0.05, 0.15, 0.25, 0.40, 1.00] {
        let mut accum = vec![Accum::EMPTY; holes.len()];
        let mut accepted_frames = 0usize;

        for n in 1..=10 {
            let chain = traj.chain(n, 0).unwrap();
            let filled = accumulate_frame(
                &frames[n as usize].view(),
                chain.warp,
                b,
                &holes,
                &mut accum,
                12.0,
                1.0,
                ghost_thresh,
                false,
                0.004,
            &Correction::NONE,
            1.0,
        );
            if filled > 0 {
                accepted_frames += 1;
            }
        }
        let total_filled = accum.iter().filter(|a| a.is_filled()).count();
        let fill_pct = total_filled as f64 / holes.len() as f64 * 100.0;
        let avg_layers: f64 = accum
            .iter()
            .filter(|a| a.is_filled())
            .map(|a| a.layers as f64)
            .sum::<f64>()
            / total_filled.max(1) as f64;

        println!(
            "  Ghost threshold {:.2}: filled {:5}/{} ({:5.1}%), avg layers={:.2}",
            ghost_thresh, total_filled, holes.len(), fill_pct, avg_layers
        );
    }

    println!("\n============================================================");
    println!("5. PANORAMA ACCUMULATION & RESOLVE ON REAL FOOTAGE");
    println!("============================================================");

    let span = 12i64;
    let plan = plan(&traj, 0, 0, span, b, DEFAULT_BUDGET_CELLS, span as i32).expect("plan must fit");
    println!(
        "  Panorama plan: span 0..{}, size {}x{}, reference 0",
        plan.hi, plan.w, plan.h
    );

    let mut pano = Panorama::new();
    pano.reset_to(plan);
    for n in pano.fold_order() {
        let chain = traj.chain(n, 0).expect("chain must exist");
        let hits = pano.fold(n, &frames[n as usize].view(), chain.warp, 1.0, 12.0, 0.25, false, 0.004, 0.0, &Correction::NONE);
        println!("    Folded frame {:2}: {} cells accepted", n, hits);
    }
    println!("  Total panorama contributors: {}", pano.contributors());

    println!("\n============================================================");
    println!("6. SEAM & BORDER CONTINUITY INSPECTION");
    println!("============================================================");

    let mut off = vec![[0i16; 2]; w * h];
    let mut dt_scratch = DtScratch::default();
    distance_transform_with_scratch(&mask, w, h, &mut off, &mut dt_scratch);
    let mut row_start = Vec::new();
    build_row_index(&holes, w, h, &mut row_start);

    let mut accum = vec![Accum::EMPTY; holes.len()];
    for n in 1..=12 {
        let chain = traj.chain(n, 0).unwrap();
        accumulate_frame(
            &frames[n as usize].view(),
            chain.warp,
            b,
            &holes,
            &mut accum,
            12.0,
            1.0,
            0.25,
            false,
            0.004,
        &Correction::NONE,
            1.0,
    );
    }

    let canvas_to_cells = pano.canvas_to_cells(c2s, Mat3::IDENTITY).unwrap();

    for fallback in [FallbackFill::Extend, FallbackFill::Mirror, FallbackFill::Transparent] {
        let mut dst = Frame::blank(w, h);
        let rp = ResolveParams {
            feather: 12.0,
            fallback,
            debug: DebugView::Off,
            max_layers: 16,
            pano: Some(PanoSource {
                pano: &pano,
                canvas_to_cells,
            }),
            border_source: 0.5,
        };

        resolve(
            &dst.writer(),
            &frames[0].view(),
            c2s,
            b,
            &mask,
            &off,
            &holes,
            &accum,
            &row_start,
            &rp,
        &mut Vec::new(),
    );

        // Measure seam color jump across border
        let mut seam_samples = 0usize;
        let mut max_seam_delta = 0.0f32;
        let mut avg_seam_delta = 0.0f32;

        for (i, &m) in mask.iter().enumerate() {
            if m == HOLE {
                let x = i % w;
                let y = i / w;
                let d = (off[i][0] as f32).hypot(off[i][1] as f32);
                if (d - 1.0).abs() < 0.5 {
                    // Border adjacent pixel
                    let nx = (x as i32 + off[i][0] as i32).clamp(0, w as i32 - 1) as usize;
                    let ny = (y as i32 + off[i][1] as i32).clamp(0, h as i32 - 1) as usize;
                    let c_hole = dst.px(x, y);
                    let c_nat = dst.px(nx, ny);
                    let l_hole = luma(&c_hole);
                    let l_nat = luma(&c_nat);
                    let delta = (l_hole - l_nat).abs();
                    max_seam_delta = max_seam_delta.max(delta);
                    avg_seam_delta += delta;
                    seam_samples += 1;
                }
            }
        }
        avg_seam_delta /= seam_samples.max(1) as f32;

        let name = format!("result_{:?}.png", fallback);
        dst.save_png(&diag_out.join(&name));

        println!(
            "  Fallback {:11?}: seam_samples={:5}, avg_luma_delta={:.4}, max_luma_delta={:.4} -> saved {:?}",
            fallback, seam_samples, avg_seam_delta, max_seam_delta, name
        );
    }

    println!("\nDiagnostic run complete. Results saved to {:?}", diag_out);
}
