//! Micro-benchmark of the render-window kernels at 1080p and 4K.
//!
//! Run with: cargo run --release --example bench

use std::time::Instant;

use restframe::image::{ImageView, RowWriter};
use restframe::math::{v2, Mat3};
use restframe::ofx::OfxRectI;
use restframe::photometric::Correction;
use restframe::params::{DebugView, FallbackFill};
use restframe::stitch::{build_hole_list, distance_transform_with_scratch, Accum, DtScratch};
use restframe::warp::{
    accumulate_frame, build_row_index, mark_coverage, resolve, ResolveParams,
};

fn rect(x1: i32, y1: i32, x2: i32, y2: i32) -> OfxRectI {
    OfxRectI { x1, y1, x2, y2 }
}

fn make(bounds: OfxRectI) -> Vec<f32> {
    let (w, h) = (bounds.width() as usize, bounds.height() as usize);
    let mut d = vec![0.0f32; w * h * 4];
    for j in 0..h {
        for i in 0..w {
            let o = (j * w + i) * 4;
            let v = 0.5 + 0.3 * ((i as f32) * 0.03).sin() * ((j as f32) * 0.027).cos();
            d[o] = v;
            d[o + 1] = v * 0.8;
            d[o + 2] = 1.0 - v;
            d[o + 3] = 1.0;
        }
    }
    d
}

fn bench(label: &str, w: i32, h: i32, degrees: f64, frames: usize) {
    let canvas = rect(0, 0, w, h);
    let big = rect(-w / 2, -h / 2, w + w / 2, h + h / 2);
    let sd = make(canvas);
    let hd = make(big);
    let mut od = vec![0.0f32; canvas.area() * 4];

    let rb = |r: OfxRectI| r.width() as isize * 4 * 4;
    let src = unsafe { ImageView::<f32>::new(sd.as_ptr(), rb(canvas), canvas) }.unwrap();
    let hist = unsafe { ImageView::<f32>::new(hd.as_ptr(), rb(big), big) }.unwrap();
    let dst = unsafe { RowWriter::<f32>::new(od.as_mut_ptr(), rb(canvas), canvas) }.unwrap();

    let m = Mat3::similarity(
        v2(w as f64 / 2.0, h as f64 / 2.0),
        degrees.to_radians(),
        1.0,
        v2(0.0, 0.0),
    );
    let c2s = m.inverse();
    let (wu, hu) = (w as usize, h as usize);

    let mut mask = vec![0u8; wu * hu];
    let mut off = vec![[0i16; 2]; wu * hu];
    let mut holes = Vec::new();
    let mut row_start = Vec::new();
    let mut dt_scratch = DtScratch::default();
    dt_scratch.ensure(wu, hu);

    // Warm up allocations so we time the steady state, not the first frame.
    for _ in 0..2 {
        mark_coverage(&src, c2s, canvas, &mut mask);
        build_hole_list(&mask, &mut holes);
        let _ = distance_transform_with_scratch(&mask, wu, hu, &mut off, &mut dt_scratch);
        build_row_index(&holes, wu, hu, &mut row_start);
    }
    let n = holes.len();
    let mut accum = vec![Accum::EMPTY; n];

    let reps = 20;

    let t = Instant::now();
    for _ in 0..reps {
        mark_coverage(&src, c2s, canvas, &mut mask);
    }
    let t_cov = t.elapsed().as_secs_f64() / reps as f64;

    let t = Instant::now();
    for _ in 0..reps {
        let _ = distance_transform_with_scratch(&mask, wu, hu, &mut off, &mut dt_scratch);
    }
    let t_dt = t.elapsed().as_secs_f64() / reps as f64;

    let t = Instant::now();
    for _ in 0..reps {
        build_hole_list(&mask, &mut holes);
    }
    let t_list = t.elapsed().as_secs_f64() / reps as f64;

    let t = Instant::now();
    for _ in 0..reps {
        accum.fill(Accum::EMPTY);
        for _ in 0..frames {
            accumulate_frame(
                &hist, Mat3::IDENTITY, canvas, &holes, &mut accum, 12.0, 1.0, 1.0, false,
                0.004,
            &Correction::NONE,
            1.0,
        );
        }
    }
    let t_acc = t.elapsed().as_secs_f64() / reps as f64;

    let rp = ResolveParams {
        feather: 12.0,
        fallback: FallbackFill::Extend,
        debug: DebugView::Off,
        max_layers: frames as u32,
        pano: None,
        border_source: 0.0,
    };
    let t = Instant::now();
    for _ in 0..reps {
        resolve(
            &dst, &src, c2s, canvas, &mask, &off, &holes, &accum, &row_start, &rp,
        &mut Vec::new(),
    );
    }
    let t_res = t.elapsed().as_secs_f64() / reps as f64;

    let ms = |v: f64| v * 1000.0;
    let total = t_cov + t_dt + t_list + t_acc + t_res;
    println!(
        "{label}: {}x{} @ {degrees} deg, {frames} frames, holes {:.1}%",
        w,
        h,
        100.0 * n as f64 / (wu * hu) as f64
    );
    println!("  mark_coverage     {:7.2} ms", ms(t_cov));
    println!("  distance_transform{:7.2} ms   (parallel EDT)", ms(t_dt));
    println!("  build_hole_list   {:7.2} ms   (parallel)", ms(t_list));
    println!("  accumulate x{frames:<2}    {:7.2} ms", ms(t_acc));
    println!("  resolve           {:7.2} ms", ms(t_res));
    println!("  TOTAL             {:7.2} ms  ({:.1} fps)", ms(total), 1.0 / total);
    println!();
}

/// The estimator is not part of `bench()` above, but it runs once per historical
/// frame in Hybrid/Estimated mode, so it is a per-frame multiplier on the whole
/// render — worth its own number.
fn bench_align(label: &str, w: i32, h: i32, frames: usize) {
    for base in [480usize, 320, 240] {
        bench_align_at(label, w, h, frames, base);
    }
}

fn bench_align_at(label: &str, w: i32, h: i32, frames: usize, base: usize) {
    use restframe::motion::{estimate_affine, Pyramid};
    let (target_width, max_levels) = (base, 4);

    let canvas = rect(0, 0, w, h);
    let a = make(canvas);
    let b = make(canvas);
    let rb = canvas.width() as isize * 4 * 4;
    let va = unsafe { ImageView::<f32>::new(a.as_ptr(), rb, canvas) }.unwrap();
    let vb = unsafe { ImageView::<f32>::new(b.as_ptr(), rb, canvas) }.unwrap();

    let mut tpl = Pyramid::new();
    let mut probe = Pyramid::new();
    // Warm the allocations.
    tpl.build(&va, canvas, target_width, max_levels);
    tpl.prepare_template();
    probe.build(&vb, canvas, target_width, max_levels);

    let reps = 10;

    let t = Instant::now();
    for _ in 0..reps {
        tpl.build(&va, canvas, target_width, max_levels);
        tpl.prepare_template();
    }
    let t_tpl = t.elapsed().as_secs_f64() / reps as f64;

    let t = Instant::now();
    for _ in 0..reps {
        for _ in 0..frames {
            probe.build(&vb, canvas, target_width, max_levels);
        }
    }
    let t_probe = t.elapsed().as_secs_f64() / reps as f64;

    let t = Instant::now();
    for _ in 0..reps {
        for _ in 0..frames {
            let _ = estimate_affine(&tpl, &probe, Mat3::IDENTITY);
        }
    }
    let t_lk = t.elapsed().as_secs_f64() / reps as f64;
    let t_align = t_probe + t_lk;

    let lv: Vec<String> = tpl
        .levels
        .iter()
        .map(|l| format!("{}x{}", l.w, l.h))
        .collect();
    println!("{label} (base {base}): {w}x{h}, pyramid [{}]", lv.join(", "));
    println!("  template build+prep {:7.2} ms  (once per render)", t_tpl * 1000.0);
    println!(
        "  probe pyramid  x{frames:<2}  {:7.2} ms  ({:.2} ms/frame)",
        t_probe * 1000.0,
        t_probe * 1000.0 / frames as f64
    );
    println!(
        "  LK solve       x{frames:<2}  {:7.2} ms  ({:.2} ms/frame)",
        t_lk * 1000.0,
        t_lk * 1000.0 / frames as f64
    );
    println!(
        "  alignment total     {:7.2} ms  ({:.2} ms per historical frame)",
        t_align * 1000.0,
        t_align * 1000.0 / frames as f64
    );
    println!();
}

fn main() {
    println!("threads: {}\n", rayon::current_num_threads());
    bench("1080p / gentle levelling", 1920, 1080, 5.0, 8);
    bench("1080p / heavy dutch", 1920, 1080, 25.0, 16);
    bench("UHD / heavy dutch", 3840, 2160, 25.0, 16);
    println!("--- motion estimation (Hybrid/Estimated modes only) ---\n");
    bench_align("1080p alignment", 1920, 1080, 8);
    bench_align("UHD alignment", 3840, 2160, 16);
}
