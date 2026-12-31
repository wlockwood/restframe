//! Dynamic ONNX inference for separate SuperPoint, LightGlue and MODNet graphs.
//! The model file and tensor contracts are documented in README.md.
use crate::{
    engine::pipeline::{FrameBuffer, TrackFrame},
    panogif::ForegroundMask,
};
use ort::{session::Session, value::Tensor};
use std::{collections::VecDeque, path::Path, sync::OnceLock};

fn session(path: &Path) -> Option<Session> {
    if !path.is_file() {
        return None;
    }
    // Explicit initialization is fallible, unlike implicit runtime loading.
    static READY: OnceLock<bool> = OnceLock::new();
    if !*READY.get_or_init(|| {
        let lib = std::env::var_os("ORT_DYLIB_PATH").unwrap_or_else(|| {
            format!(
                "{}onnxruntime{}",
                std::env::consts::DLL_PREFIX,
                std::env::consts::DLL_SUFFIX
            )
            .into()
        });
        match ort::init_from(lib) {
            Ok(env) => {
                env.commit();
                true
            }
            Err(e) => {
                eprintln!("ONNX Runtime unavailable, using classical tracking and masking ({e})");
                false
            }
        }
    }) {
        return None;
    }
    Session::builder()
        .ok()?
        .with_intra_threads(2)
        .ok()?
        .commit_from_file(path)
        .map_err(|e| eprintln!("Could not open {} ({e})", path.display()))
        .ok()
}

struct Features {
    points: Vec<f32>,
    normalized: Vec<f32>,
    desc: Vec<f32>,
}

impl Features {
    fn extract(net: &mut Session, frame: &TrackFrame) -> Option<Self> {
        let (w, h) = (frame.width as usize, frame.height as usize);
        let (pw, ph) = (w.next_multiple_of(8), h.next_multiple_of(8));
        let mut data = vec![0f32; pw * ph];
        for (src, dst) in frame.luma.chunks_exact(w).zip(data.chunks_exact_mut(pw)) {
            for (v, &g) in dst.iter_mut().zip(src) {
                *v = g as f32 / 255.;
            }
        }
        let input = Tensor::from_array(([1, 1, ph, pw], data)).ok()?;
        let out = net.run(ort::inputs![input]).ok()?;
        let k = out.get("keypoints")?;
        let points = if let Ok((_, p)) = k.try_extract_tensor::<f32>() {
            p.to_vec()
        } else {
            k.try_extract_tensor::<i64>()
                .ok()?
                .1
                .iter()
                .map(|&v| v as f32)
                .collect()
        };
        let (shape, desc) = out.get("descriptors")?.try_extract_tensor::<f32>().ok()?;
        if points.is_empty()
            || points.len() % 2 != 0
            || shape.last() != Some(&256)
            || desc.len() != points.len() / 2 * 256
        {
            return None;
        }
        let normalized = points
            .chunks_exact(2)
            .flat_map(|p| {
                [
                    (2. * p[0] - pw as f32) / pw.max(ph) as f32,
                    (2. * p[1] - ph as f32) / pw.max(ph) as f32,
                ]
            })
            .collect();
        Some(Self {
            points,
            normalized,
            desc: desc.to_vec(),
        })
    }

    fn point(&self, i: i64) -> Option<(f64, f64)> {
        let offset = usize::try_from(i).ok()?.checked_mul(2)?;
        Some((
            *self.points.get(offset)? as f64,
            *self.points.get(offset + 1)? as f64,
        ))
    }
}

pub(super) struct Matcher {
    detector: Session,
    glue: Session,
    cache: VecDeque<(usize, Features)>,
}

impl Matcher {
    pub(super) fn new(dir: &Path) -> Option<Self> {
        Some(Self {
            detector: session(&dir.join("superpoint.onnx"))?,
            glue: session(&dir.join("lightglue_sp.onnx"))?,
            cache: VecDeque::new(),
        })
    }

    pub(super) fn matches(
        &mut self,
        src: usize,
        dst: usize,
        a: &TrackFrame,
        b: &TrackFrame,
    ) -> Option<Vec<super::Match>> {
        for (i, frame) in [(src, a), (dst, b)] {
            let entry = if let Some(pos) = self.cache.iter().position(|v| v.0 == i) {
                self.cache.remove(pos)?
            } else {
                (i, Features::extract(&mut self.detector, frame)?)
            };
            self.cache.push_front(entry);
            self.cache.truncate(16);
        }
        let (a, b) = (&self.cache.get(1)?.1, &self.cache.front()?.1);
        let tensor =
            |data: &[f32], d| Tensor::from_array(([1, data.len() / d, d], data.to_vec())).ok();
        let out = self
            .glue
            .run(ort::inputs![
                "kpts0"=>tensor(&a.normalized,2)?, "kpts1"=>tensor(&b.normalized,2)?,
                "desc0"=>tensor(&a.desc,256)?, "desc1"=>tensor(&b.desc,256)?
            ])
            .ok()?;
        let (dims, indices) = out.get("matches")?.try_extract_tensor::<i64>().ok()?;
        let columns = *dims.last()? as usize;
        if !matches!(columns, 2 | 3) {
            return None;
        }
        let scores = out
            .get("mscores")
            .or_else(|| out.get("scores"))?
            .try_extract_tensor::<f32>()
            .ok()?
            .1;
        Some(
            indices
                .chunks_exact(columns)
                .zip(scores)
                .filter_map(|(row, &s)| {
                    let (x, y) = a.point(row[columns - 2])?;
                    let (u, v) = b.point(row[columns - 1])?;
                    Some((x, y, u, v, s))
                })
                .collect(),
        )
    }
}

pub(crate) struct Matting(Session);
impl Matting {
    pub(crate) fn new(dir: &Path) -> Option<Self> {
        Some(Self(session(&dir.join("modnet.onnx"))?))
    }
    pub(crate) fn mask(&mut self, frame: &FrameBuffer) -> Option<ForegroundMask> {
        const SIDE: usize = 512;
        let mut data = vec![0f32; 3 * SIDE * SIDE];
        for y in 0..SIDE {
            for x in 0..SIDE {
                let w = frame.width as usize;
                let idx = (y * frame.height as usize / SIDE * w + x * w / SIDE) * 4;
                for c in 0..3 {
                    data[c * SIDE * SIDE + y * SIDE + x] = frame.data[idx + c] as f32 / 127.5 - 1.;
                }
            }
        }
        let input = Tensor::from_array(([1, 3, SIDE, SIDE], data)).ok()?;
        let out = self.0.run(ort::inputs![input]).ok()?;
        let value = out.values().next()?;
        let (_, mask) = value.try_extract_tensor::<f32>().ok()?;
        ForegroundMask::new(SIDE, SIDE, mask.to_vec())
    }
}

#[test]
fn missing_weights_do_not_initialize_runtime() {
    let dir = std::path::Path::new("nonexistent_model_dir");
    assert!(Matcher::new(dir).is_none());
    assert!(Matting::new(dir).is_none());
}
