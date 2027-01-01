//! Endpoint-warp probe for tools/tracker_lab/native_paths.py.

fn main() -> std::io::Result<()> {
    use std::io::{self, Read, Write};
    use std::sync::Arc;
    use restframe::engine::pipeline::TrackFrame;
    use restframe::solver::{solve_camera_path, TrackSolver};

    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    let mut dims = [0; 8];
    input.read_exact(&mut dims)?;
    let width = u32::from_le_bytes(dims[..4].try_into().unwrap());
    let height = u32::from_le_bytes(dims[4..].try_into().unwrap());
    if !(8..=640).contains(&width) || !(8..=640).contains(&height) {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    let mut model = [0];
    while input.read(&mut model)? > 0 {
        let solver = match model[0] {
            1 => TrackSolver::KltRotationBa,
            2 => TrackSolver::DisKeyframeBa,
            3 => TrackSolver::SiftRotationBa,
            _ => return Err(io::ErrorKind::InvalidInput.into()),
        };
        let frames = (0..31)
            .map(|_| {
                let mut luma = vec![0; (width * height) as usize];
                input.read_exact(&mut luma)?;
                Ok(Some(Arc::new(TrackFrame {
                    width,
                    height,
                    luma,
                    scale: 1.0,
                })))
            })
            .collect::<io::Result<Vec<_>>>()?;
        let now = std::time::Instant::now();
        let path = solve_camera_path(
            &frames,
            (width as usize, height as usize),
            solver,
            None,
            &|| false,
            &Default::default(),
        );
        let elapsed = now.elapsed().as_secs_f64() * 1000.0;
        let mut result = [f64::NAN; 15];
        result[9] = elapsed;
        if let Some(path) = path {
            result[10] = path.to_anchor.iter().flatten().count() as f64;
            result[11] = if path.rotations[0].is_some() {
                1.0
            } else {
                0.0
            };
            result[12] = path.inliers[30].len() as f64;
            result[13] = path.outliers[30].len() as f64;
            result[14] = path.residuals[30];
            if let Some(matrix) = path.to_anchor[30] {
                for (dest, value) in result
                    .iter_mut()
                    .zip(matrix.inverse().m.into_iter().flatten())
                {
                    *dest = value;
                }
            }
        }
        for value in result {
            output.write_all(&value.to_le_bytes())?;
        }
        output.flush()?;
    }
    Ok(())
}
