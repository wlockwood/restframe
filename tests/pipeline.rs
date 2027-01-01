//! End-to-end exercises of the geometry chain against synthetic buffers.
//!
//! These are the tests that would have caught a sign error in the inverse warp,
//! a row-stride mistake on a negative-origin buffer, or an off-by-one in the
//! hole-list / accumulator pairing — none of which a unit test of the maths
//! alone can see.

use restframe::image::{Component, ImageView, RowWriter};
use restframe::math::{v2, Mat3};
use restframe::motion::{estimate_affine, Pyramid};
use restframe::ofx::OfxRectI;
use restframe::photometric::Correction;
use restframe::params::{DebugView, FallbackFill};
use restframe::stitch::{build_hole_list, distance_transform, Accum, HOLE, NATIVE};
use restframe::warp::{accumulate_frame, build_row_index, mark_coverage, resolve, ResolveParams};

/// Band-limited, non-self-similar texture with gradient everywhere — the thing
/// Lucas-Kanade needs and a flat gradient ramp does not provide.
fn texture(x: f64, y: f64) -> f32 {
    (0.5 + 0.22 * (x * 0.11).sin()
        + 0.22 * (y * 0.13).sin()
        + 0.14 * ((x + y) * 0.071).sin()
        + 0.10 * ((x - 2.0 * y) * 0.053).sin()) as f32
}

struct Buf {
    data: Vec<f32>,
    bounds: OfxRectI,
}

impl Buf {
    /// Fill with `texture` evaluated at each pixel centre, offset by `(ox, oy)`
    /// in texture space.
    fn textured(bounds: OfxRectI, ox: f64, oy: f64) -> Buf {
        let (w, h) = (bounds.width() as usize, bounds.height() as usize);
        let mut data = vec![0.0f32; w * h * 4];
        for j in 0..h {
            for i in 0..w {
                let x = bounds.x1 as f64 + i as f64 + 0.5;
                let y = bounds.y1 as f64 + j as f64 + 0.5;
                let v = texture(x - ox, y - oy);
                let o = (j * w + i) * 4;
                data[o] = v;
                data[o + 1] = v * 0.8;
                data[o + 2] = 1.0 - v;
                data[o + 3] = 1.0;
            }
        }
        Buf { data, bounds }
    }

    fn blank(bounds: OfxRectI) -> Buf {
        let n = bounds.area() * 4;
        Buf {
            data: vec![0.0; n],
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
        [
            self.data[o],
            self.data[o + 1],
            self.data[o + 2],
            self.data[o + 3],
        ]
    }
}

fn rect(x1: i32, y1: i32, x2: i32, y2: i32) -> OfxRectI {
    OfxRectI { x1, y1, x2, y2 }
}

// ---------------------------------------------------------------------------

#[test]
fn rotation_leaves_corner_holes_and_covers_the_centre() {
    let bounds = rect(0, 0, 128, 128);
    let src = Buf::textured(bounds, 0.0, 0.0);
    let m = Mat3::similarity(v2(64.0, 64.0), 25f64.to_radians(), 1.0, v2(0.0, 0.0));

    let mut mask = vec![0u8; bounds.area()];
    let holes = mark_coverage(&src.view(), m.inverse(), bounds, &mut mask);

    assert!(holes > 0, "a 25-degree rotation must uncover the corners");

    // Closed form: rotating a unit square about its centre by t (0 < t < 45deg)
    // cuts each corner with a single edge of the rotated square, leaving four
    // congruent right triangles with legs
    //     l1 = 1/2 - (1 - cos t) / (2 sin t)
    //     l2 = 1/2 - (1 - sin t) / (2 cos t)
    // so the uncovered fraction is 4 * l1 * l2 / 2.
    let t = 25f64.to_radians();
    let l1 = 0.5 - (1.0 - t.cos()) / (2.0 * t.sin());
    let l2 = 0.5 - (1.0 - t.sin()) / (2.0 * t.cos());
    let expected = 2.0 * l1 * l2;

    let frac = holes as f64 / bounds.area() as f64;
    // The measured value sits slightly above the continuous one: coverage
    // requires a complete bilinear footprint, which insets the covered region by
    // half a pixel (~0.008 of a 128px frame).
    assert!(
        frac >= expected && frac <= expected + 0.015,
        "hole fraction {frac} outside [{expected}, {}] for 25 degrees",
        expected + 0.015
    );

    assert_eq!(mask[64 * 128 + 64], NATIVE, "centre is always covered");
    assert_eq!(mask[0], HOLE, "bottom-left corner must be uncovered");
    assert_eq!(mask[127], HOLE, "bottom-right corner must be uncovered");
}

#[test]
fn temporal_fill_reproduces_the_historical_frame_exactly() {
    // Canvas and current frame are 128x128; the "historical" frame is a larger
    // buffer with a NEGATIVE origin, which is what a host hands you for an image
    // whose region of definition extends past the project rectangle. Getting the
    // stride/origin arithmetic wrong here is silent corruption, so the test
    // deliberately uses one.
    let canvas = rect(0, 0, 128, 128);
    let src = Buf::textured(canvas, 0.0, 0.0);
    let hist = Buf::textured(rect(-64, -64, 192, 192), 0.0, 0.0);
    let mut dst = Buf::blank(canvas);

    let m = Mat3::similarity(v2(64.0, 64.0), 25f64.to_radians(), 1.0, v2(0.0, 0.0));
    let canvas_to_src = m.inverse();

    let (w, h) = (128usize, 128usize);
    let mut mask = vec![0u8; w * h];
    mark_coverage(&src.view(), canvas_to_src, canvas, &mut mask);

    let mut holes = Vec::new();
    build_hole_list(&mask, &mut holes);
    let n = holes.len();
    assert!(n > 0);

    let mut off = vec![[0i16; 2]; w * h];
    assert!(distance_transform(&mask, w, h, &mut off));
    let mut row_start = Vec::new();
    build_row_index(&holes, w, h, &mut row_start);
    assert_eq!(row_start[h] as usize, n, "row index must cover every hole");

    let mut accum = vec![Accum::EMPTY; n];

    // Identity: this historical frame is already in canvas space.
    let filled = accumulate_frame(
        &hist.view(),
        Mat3::IDENTITY,
        canvas,
        &holes,
        &mut accum,
        0.0, // no feather -> uniform weight, exact reproduction
        1.0,
        1.0, // accept everything
        false,
        0.004,
    &Correction::NONE,
            1.0,
);
    assert_eq!(filled, n, "the oversized frame covers every hole");

    resolve(
        &dst.writer(),
        &src.view(),
        canvas_to_src,
        canvas,
        &mask,
        &off,
        &holes,
        &accum,
        &row_start,
        &ResolveParams {
            feather: 0.0,
            fallback: FallbackFill::Extend,
            debug: DebugView::Off,
            max_layers: 1,
            pano: None,
            border_source: 0.0,
        },
        &mut Vec::new(),
    );

    // Every hole pixel must equal the historical frame at the same canvas
    // position; every native pixel must equal the back-projected current frame.
    let sv = src.view();
    for (i, m) in mask.iter().enumerate() {
        let (x, y) = ((i % w) as i32, (i / w) as i32);
        let got = dst.px(x, y);
        let want = if *m == HOLE {
            hist.px(x, y)
        } else {
            let p = canvas_to_src.transform_point(v2(x as f64 + 0.5, y as f64 + 0.5));
            sv.sample_bilinear(p.x, p.y)
        };
        for c in 0..4 {
            assert!(
                (got[c] - want[c]).abs() < 1e-5,
                "pixel ({x},{y}) ch{c}: got {} want {} (mask {m})",
                got[c],
                want[c]
            );
        }
    }
}

#[test]
fn reconstruction_is_used_all_the_way_to_the_seam() {
    // A historical frame that is a constant colour. Every hole pixel it covers
    // must come out as that colour, including the ones touching the native
    // footage.
    //
    // This used to assert the opposite. `resolve` cross-faded the fill toward
    // `native_at(nearest native pixel)` across `feather`, which sounds like a
    // seam treatment but is not: the nearest native pixel is the *same* pixel
    // for every hole along a ray out of the boundary, so the cross-fade laid a
    // band of radial streaks around the whole border on every frame, no matter
    // how good the reconstruction underneath it was. The band is gone; what is
    // reconstructed is delivered.
    let canvas = rect(0, 0, 128, 128);
    let src = Buf::textured(canvas, 0.0, 0.0);
    let mut hist = Buf::blank(rect(-64, -64, 192, 192));
    for p in hist.data.chunks_mut(4) {
        p.copy_from_slice(&[1.0, 0.0, 0.0, 1.0]);
    }
    let mut dst = Buf::blank(canvas);

    let m = Mat3::similarity(v2(64.0, 64.0), 25f64.to_radians(), 1.0, v2(0.0, 0.0));
    let canvas_to_src = m.inverse();
    let (w, h) = (128usize, 128usize);

    let mut mask = vec![0u8; w * h];
    mark_coverage(&src.view(), canvas_to_src, canvas, &mut mask);
    let mut holes = Vec::new();
    build_hole_list(&mask, &mut holes);
    let n = holes.len();
    let mut off = vec![[0i16; 2]; w * h];
    assert!(distance_transform(&mask, w, h, &mut off));
    let mut row_start = Vec::new();
    build_row_index(&holes, w, h, &mut row_start);
    let mut accum = vec![Accum::EMPTY; n];

    accumulate_frame(
        &hist.view(),
        Mat3::IDENTITY,
        canvas,
        &holes,
        &mut accum,
        0.0,
        1.0,
        1.0,
        false,
        0.004,
        &Correction::NONE,
            1.0,
    );

    let feather = 16.0f32;
    resolve(
        &dst.writer(),
        &src.view(),
        canvas_to_src,
        canvas,
        &mask,
        &off,
        &holes,
        &accum,
        &row_start,
        &ResolveParams {
            feather,
            fallback: FallbackFill::Diffuse,
            debug: DebugView::Off,
            max_layers: 1,
            pano: None,
            border_source: 0.0,
        },
        &mut Vec::new(),
    );

    let mut near = Vec::new();
    let mut far = Vec::new();
    for (i, m) in mask.iter().enumerate() {
        if *m != HOLE {
            continue;
        }
        let d = restframe::stitch::seam_distance(off[i]);
        let r = dst.px((i % w) as i32, (i / w) as i32)[0];
        if d < 1.5 {
            near.push(r);
        } else if d > feather + 4.0 {
            far.push(r);
        }
    }
    assert!(!near.is_empty() && !far.is_empty());
    let mean = |v: &Vec<f32>| v.iter().sum::<f32>() / v.len() as f32;
    assert!(
        mean(&far) > 0.97,
        "deep fill must be the historical colour, got {}",
        mean(&far)
    );
    assert!(
        mean(&near) > 0.97,
        "fill touching the seam must still be the reconstruction, not the \
         nearest native pixel stretched outward, got {}",
        mean(&near)
    );
}

// ---------------------------------------------------------------------------
// Motion estimation
// ---------------------------------------------------------------------------

fn pyramids(template: &Buf, probe: &Buf) -> (Pyramid, Pyramid) {
    let mut t = Pyramid::new();
    t.build(&template.view(), template.bounds, 480, 4);
    t.prepare_template();
    let mut p = Pyramid::new();
    p.build(&probe.view(), probe.bounds, 480, 4);
    (t, p)
}

#[test]
fn lk_recovers_a_pure_translation() {
    let b = rect(0, 0, 256, 256);
    let t = Buf::textured(b, 0.0, 0.0);
    // The historical frame shows the same scene shifted by (+11, -7): a feature
    // at template coordinate u appears there at u + (11, -7).
    let p = Buf::textured(b, 11.0, -7.0);
    let (tp, pp) = pyramids(&t, &p);

    let a = estimate_affine(&tp, &pp, Mat3::IDENTITY);
    assert!(a.inlier_ratio > 0.5, "inliers {}", a.inlier_ratio);

    let q = a.warp.transform_point(v2(128.0, 128.0));
    assert!(
        (q.x - 139.0).abs() < 0.3 && (q.y - 121.0).abs() < 0.3,
        "recovered {q:?}, expected (139, 121); rms {}",
        a.rms
    );
}

#[test]
fn lk_recovers_a_rotation_from_an_identity_seed() {
    let b = rect(0, 0, 256, 256);
    let centre = v2(128.0, 128.0);
    let angle = 4f64.to_radians();
    let truth = Mat3::similarity(centre, angle, 1.0, v2(0.0, 0.0));

    // Build the probe by resampling the texture through `truth^-1`, so the probe
    // really is the template rotated by `truth`.
    let t = Buf::textured(b, 0.0, 0.0);
    let mut p = Buf::blank(b);
    let inv = truth.inverse();
    for y in 0..256 {
        for x in 0..256 {
            let s = inv.transform_point(v2(x as f64 + 0.5, y as f64 + 0.5));
            let v = texture(s.x - 0.5, s.y - 0.5);
            let o = (y * 256 + x) * 4;
            p.data[o] = v;
            p.data[o + 1] = v * 0.8;
            p.data[o + 2] = 1.0 - v;
            p.data[o + 3] = 1.0;
        }
    }

    let (tp, pp) = pyramids(&t, &p);
    let a = estimate_affine(&tp, &pp, Mat3::IDENTITY);
    assert!(a.inlier_ratio > 0.5, "inliers {}", a.inlier_ratio);

    for probe in [v2(40.0, 40.0), v2(200.0, 60.0), v2(128.0, 210.0)] {
        let want = truth.transform_point(probe);
        let got = a.warp.transform_point(probe);
        assert!(
            (got.x - want.x).abs() < 1.0 && (got.y - want.y).abs() < 1.0,
            "at {probe:?}: got {got:?} want {want:?} (rms {})",
            a.rms
        );
    }
}

#[test]
fn analytic_seed_beats_identity_on_a_large_baseline() {
    // A 30-pixel shift is beyond the capture range of the finest level alone;
    // this is the case Hybrid mode exists for.
    let b = rect(0, 0, 256, 256);
    let t = Buf::textured(b, 0.0, 0.0);
    let p = Buf::textured(b, 30.0, 18.0);
    let (tp, pp) = pyramids(&t, &p);

    let seeded = estimate_affine(&tp, &pp, Mat3::translation(28.0, 16.0));
    let q = seeded.warp.transform_point(v2(128.0, 128.0));
    assert!(
        (q.x - 158.0).abs() < 0.5 && (q.y - 146.0).abs() < 0.5,
        "seeded solve landed at {q:?}, expected (158, 146)"
    );
}

#[test]
fn lk_accuracy_at_high_res_decimations() {
    let b = rect(0, 0, 1920, 1080);
    let (w, h) = (1920usize, 1080usize);
    let mut td = vec![0.0f32; w * h * 4];
    let mut pd = vec![0.0f32; w * h * 4];
    for j in 0..h {
        for i in 0..w {
            let x = i as f64 + 0.5;
            let y = j as f64 + 0.5;
            let vt = (0.5 + 0.25 * (x * 0.015).sin() * (y * 0.012).cos() + 0.20 * ((x + y) * 0.01).sin()) as f32;
            let vp = (0.5 + 0.25 * ((x - 12.0) * 0.015).sin() * ((y + 8.0) * 0.012).cos() + 0.20 * (((x - 12.0) + (y + 8.0)) * 0.01).sin()) as f32;
            let o = (j * w + i) * 4;
            td[o] = vt;
            td[o + 1] = vt * 0.8;
            td[o + 2] = 1.0 - vt;
            td[o + 3] = 1.0;
            pd[o] = vp;
            pd[o + 1] = vp * 0.8;
            pd[o + 2] = 1.0 - vp;
            pd[o + 3] = 1.0;
        }
    }
    let rb = w as isize * 4 * 4;
    let tv = unsafe { ImageView::<f32>::new(td.as_ptr(), rb, b) }.unwrap();
    let pv = unsafe { ImageView::<f32>::new(pd.as_ptr(), rb, b) }.unwrap();

    for base in [480, 320, 240] {
        let mut tp = Pyramid::new();
        let mut pp = Pyramid::new();
        assert!(tp.build(&tv, b, base, 4));
        tp.prepare_template();
        assert!(pp.build(&pv, b, base, 4));

        let est = estimate_affine(&tp, &pp, Mat3::IDENTITY);
        assert!(est.inlier_ratio > 0.80, "base {base} failed inlier check: {}", est.inlier_ratio);
        let q = est.warp.transform_point(v2(960.0, 540.0));
        assert!(
            (q.x - (960.0 + 12.0)).abs() < 0.25 && (q.y - (540.0 - 8.0)).abs() < 0.25,
            "base {base} estimated {q:?}, expected (972, 532)"
        );
    }
}

#[test]
fn component_conversions_round_trip() {
    for v in [0u8, 1, 127, 128, 254, 255] {
        assert_eq!(u8::from_f32(v.to_f32()), v);
    }
    for v in [0u16, 1, 32767, 65535] {
        assert_eq!(u16::from_f32(v.to_f32()), v);
    }
    // Out-of-range float input must clamp, not wrap.
    assert_eq!(u8::from_f32(-3.0), 0);
    assert_eq!(u8::from_f32(9.0), 255);
    assert_eq!(u8::from_f32(f32::NAN), 0);
}

struct BufU8 {
    data: Vec<u8>,
    bounds: OfxRectI,
}

impl BufU8 {
    fn textured(bounds: OfxRectI, ox: f64, oy: f64) -> BufU8 {
        let (w, h) = (bounds.width() as usize, bounds.height() as usize);
        let mut data = vec![0u8; w * h * 4];
        for j in 0..h {
            for i in 0..w {
                let x = bounds.x1 as f64 + i as f64 + 0.5;
                let y = bounds.y1 as f64 + j as f64 + 0.5;
                let v = texture(x - ox, y - oy);
                let o = (j * w + i) * 4;
                data[o] = (v * 255.0).clamp(0.0, 255.0) as u8;
                data[o + 1] = (v * 0.8 * 255.0).clamp(0.0, 255.0) as u8;
                data[o + 2] = ((1.0 - v) * 255.0).clamp(0.0, 255.0) as u8;
                data[o + 3] = 255;
            }
        }
        BufU8 { data, bounds }
    }

    fn blank(bounds: OfxRectI) -> BufU8 {
        let n = bounds.area() * 4;
        BufU8 {
            data: vec![0; n],
            bounds,
        }
    }

    fn row_bytes(&self) -> isize {
        self.bounds.width() as isize * 4 * std::mem::size_of::<u8>() as isize
    }

    fn view(&self) -> ImageView<'_, u8> {
        unsafe { ImageView::new(self.data.as_ptr(), self.row_bytes(), self.bounds) }.unwrap()
    }

    fn writer(&mut self) -> RowWriter<u8> {
        unsafe { RowWriter::new(self.data.as_mut_ptr(), self.row_bytes(), self.bounds) }.unwrap()
    }

    fn px(&self, x: i32, y: i32) -> [u8; 4] {
        let w = self.bounds.width() as usize;
        let o = ((y - self.bounds.y1) as usize * w + (x - self.bounds.x1) as usize) * 4;
        [
            self.data[o],
            self.data[o + 1],
            self.data[o + 2],
            self.data[o + 3],
        ]
    }
}

#[test]
fn temporal_fill_works_on_u8_buffers() {
    let canvas = rect(0, 0, 128, 128);
    let src = BufU8::textured(canvas, 0.0, 0.0);
    let hist = BufU8::textured(rect(-64, -64, 192, 192), 0.0, 0.0);
    let mut dst = BufU8::blank(canvas);

    let m = Mat3::similarity(v2(64.0, 64.0), 25f64.to_radians(), 1.0, v2(0.0, 0.0));
    let canvas_to_src = m.inverse();

    let (w, h) = (128usize, 128usize);
    let mut mask = vec![0u8; w * h];
    mark_coverage(&src.view(), canvas_to_src, canvas, &mut mask);

    let mut holes = Vec::new();
    build_hole_list(&mask, &mut holes);
    let n = holes.len();
    assert!(n > 0);

    let mut off = vec![[0i16; 2]; w * h];
    assert!(distance_transform(&mask, w, h, &mut off));
    let mut row_start = Vec::new();
    build_row_index(&holes, w, h, &mut row_start);

    let mut accum = vec![Accum::EMPTY; n];

    let filled = accumulate_frame(
        &hist.view(),
        Mat3::IDENTITY,
        canvas,
        &holes,
        &mut accum,
        0.0,
        1.0,
        1.0,
        false,
        0.004,
    &Correction::NONE,
            1.0,
);
    assert_eq!(filled, n);

    resolve(
        &dst.writer(),
        &src.view(),
        canvas_to_src,
        canvas,
        &mask,
        &off,
        &holes,
        &accum,
        &row_start,
        &ResolveParams {
            feather: 0.0,
            fallback: FallbackFill::Extend,
            debug: DebugView::Off,
            max_layers: 1,
            pano: None,
            border_source: 0.0,
        },
        &mut Vec::new(),
    );

    let sv = src.view();
    for (i, m) in mask.iter().enumerate() {
        let (x, y) = ((i % w) as i32, (i / w) as i32);
        let got = dst.px(x, y);
        let want = if *m == HOLE {
            hist.px(x, y)
        } else {
            let p = canvas_to_src.transform_point(v2(x as f64 + 0.5, y as f64 + 0.5));
            let s = sv.sample_bilinear(p.x, p.y);
            [
                u8::from_f32(s[0]),
                u8::from_f32(s[1]),
                u8::from_f32(s[2]),
                u8::from_f32(s[3]),
            ]
        };
        for c in 0..4 {
            assert!(
                (got[c] as i32 - want[c] as i32).abs() <= 1,
                "u8 pixel ({x},{y}) ch{c}: got {} want {}",
                got[c],
                want[c]
            );
        }
    }
}

/// The search stops fetching once every hole is covered, and it counts coverage
/// from this return value. A decayed frame that saw every hole properly has to
/// count, or the early exit can never fire.
#[test]
fn a_decayed_frame_still_counts_as_coverage() {
    let bounds = OfxRectI { x1: 0, y1: 0, x2: 32, y2: 32 };
    let data = vec![0.5f32; 32 * 32 * 4];
    let hist = unsafe { ImageView::<f32>::new(data.as_ptr(), 32 * 16, bounds) }.unwrap();
    let holes: Vec<u32> = (8..24u32).flat_map(|y| (8..24u32).map(move |x| y * 32 + x)).collect();
    let mut accum = vec![Accum::EMPTY; holes.len()];
    let covered = accumulate_frame(
        &hist,
        Mat3::IDENTITY,
        bounds,
        &holes,
        &mut accum,
        4.0,
        0.85,
        1.0,
        false,
        0.004,
        &Correction::NONE,
        1.0,
    );
    assert_eq!(covered, holes.len());
}
