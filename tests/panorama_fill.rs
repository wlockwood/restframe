//! Proof that the panorama path fills what the per-frame search cannot.
//!
//! These run the real estimator over real (synthetic) pixels — no hand-written
//! matrices standing in for a solve — because the bug they pin was precisely
//! that the estimator returned a confident wrong answer.

use restframe::image::{ImageView, RowWriter};
use restframe::math::{v2, Mat3};
use restframe::motion::{estimate_affine, Pyramid};
use restframe::ofx::OfxRectI;
use restframe::photometric::Correction;
use restframe::panorama::{plan, Panorama, DEFAULT_BUDGET_CELLS};
use restframe::params::{DebugView, FallbackFill};
use restframe::stitch::{build_hole_list, distance_transform, Accum, HOLE};
use restframe::trajectory::{Link, Trajectory};
use restframe::warp::{build_row_index, mark_coverage, resolve, PanoSource, ResolveParams};

/// Aperiodic, gradient-rich texture. Deliberately *not* a sum of a few sines:
/// a periodic pattern lets Lucas-Kanade lock onto the wrong cycle, which would
/// make these tests measure the texture rather than the code.
fn texture(x: f64, y: f64) -> f32 {
    let a = (x * 0.037 + (y * 0.019).sin() * 2.1).sin();
    let b = (y * 0.041 + (x * 0.023).cos() * 1.7).sin();
    let c = ((x * 0.011 + y * 0.017) * 1.3).sin();
    let d = ((x * 0.0071).sin() * (y * 0.0089).cos()) * 1.4;
    (0.5 + 0.16 * a + 0.16 * b + 0.10 * c + 0.06 * d) as f32
}

fn rgba_at(x: f64, y: f64) -> [f32; 4] {
    let v = texture(x, y);
    [v, v * 0.83 + 0.05, 1.0 - v, 1.0]
}

fn rect(x1: i32, y1: i32, x2: i32, y2: i32) -> OfxRectI {
    OfxRectI { x1, y1, x2, y2 }
}

struct Buf {
    data: Vec<f32>,
    bounds: OfxRectI,
}

impl Buf {
    /// Frame whose pixel `(i, j)` shows the world at `(i + ox, j + oy)`.
    fn frame(bounds: OfxRectI, ox: f64, oy: f64) -> Buf {
        let (w, h) = (bounds.width() as usize, bounds.height() as usize);
        let mut data = vec![0.0f32; w * h * 4];
        for j in 0..h {
            for i in 0..w {
                let px = rgba_at(
                    bounds.x1 as f64 + i as f64 + 0.5 + ox,
                    bounds.y1 as f64 + j as f64 + 0.5 + oy,
                );
                data[(j * w + i) * 4..(j * w + i) * 4 + 4].copy_from_slice(&px);
            }
        }
        Buf { data, bounds }
    }

    fn blank(bounds: OfxRectI) -> Buf {
        Buf {
            data: vec![0.0; bounds.area() * 4],
            bounds,
        }
    }

    fn row_bytes(&self) -> isize {
        self.bounds.width() as isize * 4 * std::mem::size_of::<f32>() as isize
    }

    fn view(&self) -> ImageView<'_, f32> {
        unsafe { ImageView::new(self.data.as_ptr(), self.row_bytes(), self.bounds) }.unwrap()
    }

    fn writer(&mut self) -> RowWriter<f32> {
        unsafe { RowWriter::new(self.data.as_mut_ptr(), self.row_bytes(), self.bounds) }.unwrap()
    }

    fn px(&self, x: i32, y: i32) -> [f32; 4] {
        let w = self.bounds.width() as usize;
        let o = ((y - self.bounds.y1) as usize * w + (x - self.bounds.x1) as usize) * 4;
        [self.data[o], self.data[o + 1], self.data[o + 2], self.data[o + 3]]
    }
}

fn pyramid(b: &Buf, prepare: bool) -> Pyramid {
    let mut p = Pyramid::new();
    assert!(p.build(&b.view(), b.bounds, 480, 4));
    if prepare {
        p.prepare_template();
    }
    p
}

// ---------------------------------------------------------------------------

/// The bug, pinned.
///
/// A direct solve across an 8-frame baseline lands in the wrong minimum while
/// still reporting a high inlier ratio — so a gate on inliers alone cannot
/// reject it. Composing consecutive links reaches the same baseline exactly.
#[test]
fn chaining_reaches_a_baseline_where_a_direct_solve_fails() {
    let b = rect(0, 0, 640, 480);
    const PAN: f64 = 20.0;
    const K: i64 = 8;

    let frames: Vec<Buf> = (0..=K).map(|n| Buf::frame(b, n as f64 * PAN, 0.0)).collect();

    // Truth: a feature at source(0) coord u sits at u - PAN*k in source(k).
    let truth = -PAN * K as f64;

    // --- Direct: align frame 0 against frame 8 in one step.
    let t0 = pyramid(&frames[0], true);
    let p8 = pyramid(&frames[K as usize], false);
    let direct = estimate_affine(&t0, &p8, Mat3::IDENTITY);
    let dq = direct.warp.transform_point(v2(320.0, 240.0));
    let direct_err = (dq.x - (320.0 + truth)).abs();

    // --- Chained: eight consecutive one-frame solves, composed.
    let mut traj = Trajectory::new(256);
    for n in 0..K {
        let tpl = pyramid(&frames[n as usize], true);
        let prb = pyramid(&frames[n as usize + 1], false);
        let a = estimate_affine(&tpl, &prb, Mat3::IDENTITY);
        assert!(
            a.inlier_ratio > 0.5,
            "a one-frame baseline must lock; got {} at n={n}",
            a.inlier_ratio
        );
        traj.insert(n, Link { warp: a.warp, confidence: a.inlier_ratio }, 0);
    }
    let chain = traj.chain(0, K).expect("every link was inserted");
    let cq = chain.warp.transform_point(v2(320.0, 240.0));
    let chain_err = (cq.x - (320.0 + truth)).abs();

    assert!(
        chain_err < 1.5,
        "chained solve should be near-exact, got {chain_err:.2}px (direct was {direct_err:.2}px)"
    );
    assert!(
        chain_err < direct_err,
        "chaining must beat the direct solve: chained {chain_err:.2}px vs direct {direct_err:.2}px"
    );

    // And the agreement gate must reject the direct answer when it is the one
    // that wandered — this is what the inlier ratio could not do.
    if direct_err > 20.0 {
        assert!(
            !chain.agrees_with(&direct.warp, b, 6.0),
            "the gate should reject a solve {direct_err:.0}px from the prediction \
             (it reported {:.2} inliers)",
            direct.inlier_ratio
        );
    }
}

/// End to end: a rotated frame whose corners no neighbouring frame covers, and
/// a panorama that fills them with the correct scene content.
#[test]
fn panorama_fills_a_rotated_border_with_the_right_pixels() {
    let b = rect(0, 0, 320, 240);
    const PAN_X: f64 = 12.0;
    const PAN_Y: f64 = 7.0;
    const SPAN: i64 = 12;
    let feather = 2.0f32;

    // Frame n shows the world offset by n*(PAN_X, PAN_Y).
    let frames: Vec<Buf> = (-SPAN..=SPAN)
        .map(|n| Buf::frame(b, n as f64 * PAN_X, n as f64 * PAN_Y))
        .collect();
    let at = |n: i64| -> &Buf { &frames[(n + SPAN) as usize] };

    // --- Trajectory from consecutive solves over real pixels.
    let mut traj = Trajectory::new(1024);
    for n in -SPAN..SPAN {
        let tpl = pyramid(at(n), true);
        let prb = pyramid(at(n + 1), false);
        let a = estimate_affine(&tpl, &prb, Mat3::IDENTITY);
        assert!(a.inlier_ratio > 0.5, "link {n} failed to lock: {}", a.inlier_ratio);
        traj.insert(n, Link { warp: a.warp, confidence: a.inlier_ratio }, 0);
    }

    // --- Panorama anchored on frame 0.
    let plan = plan(&traj, 0, -SPAN, SPAN, b, DEFAULT_BUDGET_CELLS, SPAN as i32).expect("plan must fit");
    assert!(
        plan.lo == -SPAN && plan.hi == SPAN,
        "the whole span should fit this budget, got {}..{}",
        plan.lo,
        plan.hi
    );
    let mut pano = Panorama::new();
    pano.reset_to(plan);
    for n in pano.fold_order() {
        let chain = traj.chain(n, 0).expect("contiguous trajectory");
        pano.fold(n, &at(n).view(), chain.warp, 1.0, feather, 0.25, false, 0.004, 0.0, &Correction::NONE);
    }
    assert_eq!(pano.contributors() as i64, 2 * SPAN + 1);

    // --- Render frame 0 with a 20-degree rotation.
    let src = at(0);
    let m = Mat3::similarity(v2(160.0, 120.0), 20f64.to_radians(), 1.0, v2(0.0, 0.0));
    let canvas_to_src = m.inverse();

    let mut mask = vec![0u8; b.area()];
    let n_holes = mark_coverage(&src.view(), canvas_to_src, b, &mut mask);
    assert!(n_holes > 0, "a 20-degree rotation must uncover corners");

    let mut holes = Vec::new();
    build_hole_list(&mask, &mut holes);
    let mut off = vec![[0i16; 2]; b.area()];
    assert!(distance_transform(&mask, 320, 240, &mut off));
    let mut row_start = Vec::new();
    build_row_index(&holes, 320, 240, &mut row_start);

    // No streaming contribution at all: every border pixel must come from the
    // panorama, which is what makes this a test of the panorama.
    let accum = vec![Accum::EMPTY; holes.len()];

    let canvas_to_cells = pano
        .canvas_to_cells(canvas_to_src, Mat3::IDENTITY)
        .expect("panorama is built");

    let mut dst = Buf::blank(b);
    resolve(
        &dst.writer(),
        &src.view(),
        canvas_to_src,
        b,
        &mask,
        &off,
        &holes,
        &accum,
        &row_start,
        &ResolveParams {
            feather,
            fallback: FallbackFill::Transparent,
            debug: DebugView::Off,
            max_layers: pano.contributors() as u32,
            pano: Some(PanoSource {
                pano: &pano,
                canvas_to_cells,
            }),
            border_source: 1.0,
        },
        &mut Vec::new(),
    );

    // --- Every hole deep enough to be past the seam feather must be filled,
    // and filled with the scene content that actually belongs there.
    let mut checked = 0usize;
    let mut filled = 0usize;
    let mut worst = 0.0f32;
    for &idx in &holes {
        let i = idx as usize;
        let (x, y) = ((i % 320) as i32, (i / 320) as i32);
        let d = (off[i][0] as f32).hypot(off[i][1] as f32);
        if d <= feather + 1.0 {
            continue; // inside the cross-fade; blended with native by design
        }
        checked += 1;

        let s = canvas_to_src.transform_point(v2(x as f64 + 0.5, y as f64 + 0.5));
        // Frame 0's source space *is* world space here.
        let expect = rgba_at(s.x, s.y);
        let got = dst.px(x, y);
        if got[3] <= 0.0 {
            continue; // genuinely outside the swept region
        }
        filled += 1;
        for c in 0..3 {
            worst = worst.max((got[c] - expect[c]).abs());
        }
    }

    assert!(checked > 500, "not enough deep holes to be a real test: {checked}");
    let coverage = filled as f64 / checked as f64;
    eprintln!(
        "deep holes {checked}, filled {filled} ({:.1}%), worst channel error {worst:.4}, \
         panorama {}x{} from {} frames",
        coverage * 100.0,
        plan.w,
        plan.h,
        pano.contributors()
    );
    assert!(
        coverage > 0.90,
        "panorama should cover almost every deep hole on a diagonal pan; got {:.1}% of {checked}",
        coverage * 100.0
    );
    assert!(
        worst < 0.05,
        "reconstructed border must match the real scene; worst channel error {worst:.4}"
    );
}

/// Without a panorama and without any streaming contribution the same frame is
/// unfillable — the contrast that makes the previous test meaningful.
#[test]
fn the_same_border_is_empty_with_no_panorama_and_no_neighbours() {
    let b = rect(0, 0, 320, 240);
    let src = Buf::frame(b, 0.0, 0.0);
    let m = Mat3::similarity(v2(160.0, 120.0), 20f64.to_radians(), 1.0, v2(0.0, 0.0));
    let canvas_to_src = m.inverse();

    let mut mask = vec![0u8; b.area()];
    mark_coverage(&src.view(), canvas_to_src, b, &mut mask);
    let mut holes = Vec::new();
    build_hole_list(&mask, &mut holes);
    let mut off = vec![[0i16; 2]; b.area()];
    let _ = distance_transform(&mask, 320, 240, &mut off);
    let mut row_start = Vec::new();
    build_row_index(&holes, 320, 240, &mut row_start);
    let accum = vec![Accum::EMPTY; holes.len()];

    let mut dst = Buf::blank(b);
    resolve(
        &dst.writer(),
        &src.view(),
        canvas_to_src,
        b,
        &mask,
        &off,
        &holes,
        &accum,
        &row_start,
        &ResolveParams {
            feather: 2.0,
            fallback: FallbackFill::Transparent,
            debug: DebugView::Off,
            max_layers: 1,
            pano: None,
            border_source: 1.0,
        },
        &mut Vec::new(),
    );

    let unfilled = holes
        .iter()
        .filter(|&&idx| {
            let i = idx as usize;
            dst.px((i % 320) as i32, (i / 320) as i32)[3] <= 0.0
        })
        .count();
    assert_eq!(
        unfilled,
        holes.len(),
        "with no panorama and no accumulated frames every hole must stay transparent"
    );
    assert_eq!(mask.iter().filter(|m| **m == HOLE).count(), holes.len());
}
