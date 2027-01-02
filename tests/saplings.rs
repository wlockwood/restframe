//! Local camera regression. Set RESTFRAME_SAPLINGS to PXL_20260330_230853927.mp4.
//! cargo test --release --test saplings -- --ignored --nocapture
#![cfg(feature = "cli")]
use restframe::{
    engine::pipeline::TrackFrame,
    solver::{solve_camera_path, TrackSolver},
};
use std::{process::Command, sync::Arc};

#[test]
#[ignore = "requires the original 861-frame sapling clip and FFmpeg"]
fn repeated_sapling_passes() {
    let clip = std::env::var_os("RESTFRAME_SAPLINGS").expect("set RESTFRAME_SAPLINGS");
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(clip)
        .args([
            "-vf",
            "scale=480:-1,format=gray",
            "-vsync",
            "0",
            "-f",
            "rawvideo",
            "pipe:1",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(output.stdout.len(), 861 * 480 * 270);
    let frames: Vec<_> = output
        .stdout
        .chunks_exact(480 * 270)
        .map(|data| {
            Some(Arc::new(TrackFrame {
                width: 480,
                height: 270,
                scale: 4.,
                luma: data.to_vec(),
            }))
        })
        .collect();
    let models = std::env::var_os("RESTFRAME_TEST_MODELS").map(std::path::PathBuf::from);
    let path = solve_camera_path(
        &frames,
        (1920, 1080),
        TrackSolver::AdaptiveBa,
        models.as_deref(),
        &|| false,
        &Default::default(),
    )
    .unwrap();
    let r: Vec<_> = path
        .rotations
        .iter()
        .map(|p| p.expect("missing pose"))
        .collect();
    let max_step = r
        .windows(2)
        .map(|p| {
            let trace: f64 = p[0]
                .m
                .iter()
                .flatten()
                .zip(p[1].m.iter().flatten())
                .map(|(x, y)| x * y)
                .sum();
            ((trace - 1.) / 2.).clamp(-1., 1.).acos().to_degrees()
        })
        .fold(0., f64::max);
    // The porch returns at frame 560. Check the same trunk at mid-height on both passes.
    let heading = |i: usize, x: f64| {
        let dx = (x - 200.) * 4.8 / (path.focal * path.zoom[i]);
        let m = r[i].m;
        (m[0][0] * dx + m[0][2])
            .atan2(m[2][0] * dx + m[2][2])
            .to_degrees()
    };
    let diff = |a: f64, b: f64| ((a - b + 180.).rem_euclid(360.) - 180.).abs();
    let house = diff(heading(560, 200.), heading(0, 200.));
    let trunk = diff(heading(242, 180.), heading(787, 220.));
    // Source and destination offsets of stationary detail on the porch,
    // house and trampoline, in 480 x 270 pixel coordinates around the center.
    let mut errors = [
        (-185., -95., -25., 15.),
        (-155., -45., -18., 14.),
        (-5., -70., 6., 9.),
        (25., -70., 6., 8.),
        (25., -45., 6., 9.),
        (55., -70., 7., 7.),
        (85., -70., 9., 6.),
        (85., -45., 9., 7.),
        (115., -95., 12., 5.),
        (115., -45., 11., 6.),
        (145., -95., 14., 9.),
        (145., -70., 14., 5.),
        (145., -45., 12., 6.),
        (175., -95., 15., 3.),
        (175., -70., 15., 4.),
        (175., -45., 13., 5.),
    ]
    .map(|(x, y, dx, dy)| {
        let m = (r[560].inverse() * r[0]).m;
        let [u, v, z] =
            m.map(|row| row[0] * x + row[1] * y + row[2] * path.focal * path.zoom[0] / 4.);
        assert!(z > 0.);
        let scale = path.focal * path.zoom[560] / (4. * z);
        (u * scale - x - dx).hypot(v * scale - y - dy)
    });
    errors.sort_by(f64::total_cmp);
    let porch = (errors[7] + errors[8]) / 2.;
    eprintln!("porch {porch:.1}px");
    eprintln!(
        "max step {max_step:.2}°, house {house:.2}°, trunk {trunk:.2}°, closure {:?}",
        path.closure
    );
    if let Some(dir) = std::env::var_os("RESTFRAME_TEST_PREVIEWS") {
        preview(&path, &frames, std::path::Path::new(&dir));
    }
    assert!(porch < 18. && max_step < 5. && house < 3. && trunk < 3.);
    assert!((600.0..680.0).contains(&path.sweep.to_degrees()));
    assert!(path.closure.verified());
}

// Optional tracking-resolution proof sheets using the same luma as the solver.
fn preview(
    path: &restframe::solver::CameraPath,
    frames: &[Option<Arc<TrackFrame>>],
    dir: &std::path::Path,
) {
    use restframe::{engine::pipeline::FrameBuffer, panogif::*, solver::CameraPath};
    let mut scaled = CameraPath::from_affine(path.to_anchor.clone(), (480, 270));
    scaled.rotations = path.rotations.clone();
    scaled.zoom = path.zoom.clone();
    scaled.level = path.level;
    scaled.closure = path.closure;
    scaled.sweep = path.sweep;
    scaled.focal = path.focal / 4.;
    for (src, dst) in [
        (&path.inliers, &mut scaled.inliers),
        (&path.outliers, &mut scaled.outliers),
    ] {
        for (points, out) in src.iter().zip(dst) {
            out.extend(points.iter().map(|&(x, y)| (x / 4., y / 4.)));
        }
    }
    let frame = |i: usize| {
        FrameBuffer::from_rgba8_vec(
            480,
            270,
            frames[i]
                .as_ref()
                .unwrap()
                .luma
                .iter()
                .flat_map(|&v| [v, v, v, 255])
                .collect(),
        )
    };
    std::fs::create_dir_all(dir).unwrap();
    for (name, projection) in [
        ("wrap", Projection::Auto),
        ("stack", Projection::Stacked360),
    ] {
        let plan = ProjectedPlan::new_with_layout(
            &scaled,
            frame(0).rect(),
            projection,
            Layout360 {
                stack_rows: 2,
                stack_mirror: true,
                ..Default::default()
            },
            850_000,
        )
        .unwrap();
        let plate = CleanPlate::build(plan, &scaled, CanvasMode::MotionMasked, None, |i| {
            Ok::<_, ()>(Some(PlateFrame {
                pixels: Arc::new(frame(i)),
                matte: None,
            }))
        })
        .unwrap();
        let mut out = FrameBuffer::new(plate.plan.w as u32, plate.plan.h as u32);
        for i in [242, 787] {
            plate.render(
                &out.writer(),
                i,
                frames.len() - 1,
                Some(&frame(i).view()),
                &scaled,
                LiveCompositeMode::FullBox,
                Diagnostic::None,
                [0., 0., 0., 1.],
                0.,
            );
            image::save_buffer(
                dir.join(format!("{name}-{i}.png")),
                &out.data,
                out.width,
                out.height,
                image::ColorType::Rgba8,
            )
            .unwrap();
        }
    }
}
