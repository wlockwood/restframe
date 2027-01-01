//! Binary pipe for tools/tracker_lab. Each request contains a model byte,
//! two little-endian u32 dimensions, nine row-major f64 values and two gray8 frames.
use std::io::{self, Read, Write};
use restframe::{
    image::ImageView,
    math::Mat3,
    motion::{estimate_affine_with, Pyramid},
    ofx::OfxRectI,
    tracking::{self, TrackModel},
};

fn main() -> io::Result<()> {
    let mut input = io::stdin().lock();
    let mut out = io::stdout().lock();
    let mut model = [0];
    while input.read(&mut model)? == 1 {
        let mut dim = [0; 4];
        input.read_exact(&mut dim)?;
        let w = u32::from_le_bytes(dim);
        input.read_exact(&mut dim)?;
        let h = u32::from_le_bytes(dim);
        if !(8..=4096).contains(&w) || !(8..=4096).contains(&h) {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let rect = OfxRectI {
            x1: 0,
            y1: 0,
            x2: w as i32,
            y2: h as i32,
        };
        let mut seed = Mat3::IDENTITY;
        for v in seed.m.iter_mut().flatten() {
            let mut buf = [0; 8];
            input.read_exact(&mut buf)?;
            *v = f64::from_le_bytes(buf);
        }
        let mode = match model[0] {
            0 => TrackModel::Raw,
            1 => TrackModel::LocalContrast,
            _ => TrackModel::GainBias,
        };
        let mut gray = vec![0; (w * h) as usize];
        let mut pair = [Pyramid::new(), Pyramid::new()];
        for pyr in &mut pair {
            input.read_exact(&mut gray)?;
            let rgba: Vec<u8> = gray.iter().flat_map(|&p| [p, p, p, 255]).collect();
            // SAFETY: tightly packed RGBA storage covers rect and outlives view.
            let view = unsafe { ImageView::new(rgba.as_ptr(), w as isize * 4, rect) }.unwrap();
            assert!(pyr.build(&view, rect, 480, 4));
            tracking::prepare(pyr, mode, &view, None);
        }
        pair[0].prepare_template();
        let a = estimate_affine_with(&pair[0], &pair[1], seed, mode.align_opts());
        for x in a
            .warp
            .m
            .iter()
            .flatten()
            .copied()
            .chain([a.inlier_ratio as f64])
        {
            out.write_all(&x.to_le_bytes())?;
        }
        out.flush()?;
    }
    Ok(())
}
