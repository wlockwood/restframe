//! Choosing how to track: three photometric models, and a way to tell which one
//! this footage needs.
//!
//! ## Why there is a choice at all
//!
//! Lucas-Kanade assumes a pixel keeps its value from one frame to the next. Real
//! cameras break that assumption in ways that differ by shot, and the right
//! defence differs with them:
//!
//! * **[`TrackModel::LocalContrast`]** rewrites the tracking signal as local
//!   contrast, so any gain and offset constant over the window — including a
//!   burst lighting one side of the scene — disappears before the solve sees it.
//!   Costs contrast in genuinely flat regions, where it amplifies noise instead.
//! * **[`TrackModel::GainBias`]** keeps the original texture and instead fits a
//!   gain and offset each iteration, dividing them out of the residual. Better
//!   where the frame is flat and clean, and it cannot describe a photometric
//!   change that varies across the frame.
//! * **[`TrackModel::StaticPrior`]** leaves the signal alone and instead decides
//!   *which pixels get a vote*, using the panorama's consensus background to
//!   down-weight whatever is moving. Orthogonal to the other two, and useless
//!   until a panorama exists.
//!
//! None of them wins everywhere, which is why [`TrackModel::Auto`] exists.
//!
//! ## Judging a warp without ground truth
//!
//! The selector cannot ask which warp is *correct*, only which is best
//! supported. Two signals, neither of which can be gamed by the model that
//! produced them:
//!
//! 1. **Photometric residual spread.** Warp the pair into correspondence and fit
//!    a single gain across the overlap; the median absolute deviation of the
//!    per-pixel log ratios is how much of the pair that gain fails to explain.
//!    A wrong warp puts unrelated pixels in correspondence and the spread
//!    explodes. Crucially this is measured on the *original* frames, so a model
//!    that changes the tracking signal cannot flatter itself — every candidate
//!    is scored in the same space.
//! 2. **Cycle consistency.** Solve the pair forwards and backwards and compose.
//!    The result should be the identity; how far it is from one, in pixels, is
//!    an error measure that needs no reference at all. This catches the failure
//!    residual alone would miss — a warp that lands on a plausible-looking but
//!    wrong alignment, which tends not to be self-inverse.

use std::collections::HashMap;

use crate::image::{Component, ImageView};
use crate::math::{v2, Mat3};
use crate::motion::{estimate_affine_with, AlignOpts, Pyramid};
use crate::ofx::OfxRectI;
use crate::photometric::{estimate_gain, GainOpts, TransferFn};

/// Window radius for [`TrackModel::LocalContrast`], in level-0 pixels.
///
/// Level 0 is decimated to roughly 480 px wide, so 8 is a ~17 px window there
/// and a proportionally wider one on every coarser level — small enough to
/// follow a photometric change across the frame, wide enough to still contain
/// structure to align to.
pub const LOCAL_CONTRAST_RADIUS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TrackModel {
    /// Raw luma, as the estimator has always used.
    Raw = 0,
    /// Local contrast normalisation of the tracking pyramid.
    LocalContrast = 1,
    /// Gain and offset fitted inside the solve.
    GainBias = 2,
    /// Panorama consensus down-weights moving pixels.
    StaticPrior = 3,
    /// Measure the others on this footage and use the winner.
    Auto = 4,
}

impl TrackModel {
    pub fn from_index(i: i32) -> TrackModel {
        match i {
            0 => TrackModel::Raw,
            1 => TrackModel::LocalContrast,
            2 => TrackModel::GainBias,
            3 => TrackModel::StaticPrior,
            _ => TrackModel::Auto,
        }
    }

    /// The models `Auto` chooses between, in the order they are probed.
    pub const CANDIDATES: [TrackModel; 4] = [
        TrackModel::Raw,
        TrackModel::LocalContrast,
        TrackModel::GainBias,
        TrackModel::StaticPrior,
    ];

    pub fn name(self) -> &'static str {
        match self {
            TrackModel::Raw => "raw luma",
            TrackModel::LocalContrast => "local contrast",
            TrackModel::GainBias => "gain + bias",
            TrackModel::StaticPrior => "static prior",
            TrackModel::Auto => "auto",
        }
    }

    /// Whether this model wants the pyramid signal rewritten before use.
    pub fn normalizes(self) -> bool {
        self == TrackModel::LocalContrast
    }

    pub fn align_opts(self) -> AlignOpts {
        AlignOpts {
            gain_bias: self == TrackModel::GainBias,
        }
    }

    /// Whether this model needs a static-scene weight plane to do anything.
    pub fn wants_weight(self) -> bool {
        self == TrackModel::StaticPrior
    }
}

/// Prepare a pyramid for one model. Call after `build`, before use as template.
pub fn prepare<C: Component>(
    pyr: &mut Pyramid,
    model: TrackModel,
    _view: &ImageView<'_, C>,
    weight: Option<&[f32]>,
) {
    if model.normalizes() {
        pyr.normalize_local(LOCAL_CONTRAST_RADIUS);
    }
    match (model.wants_weight(), weight) {
        (true, Some(w)) => pyr.set_weight(w),
        _ => pyr.clear_weight(),
    }
}

/// Lift a warp solved on a downscaled tracking copy into full-resolution
/// source coordinates.
///
/// `scale` is full-resolution pixels per tracking pixel. A downscale is a linear
/// change of coordinates, `p_small = p_full / scale`, so a warp expressed in the
/// small space becomes `S * W * S^-1` in the large one — a conjugation, not a
/// multiplication. Getting this wrong is silent: translation would come out
/// right at `scale = 1` and wrong everywhere else, while rotation and shear
/// would look correct at every scale because they are unaffected by it.
#[inline]
pub fn track_to_full(w_small: Mat3, scale: f64) -> Mat3 {
    if scale == 1.0 || scale <= 0.0 || !scale.is_finite() {
        return w_small;
    }
    Mat3::scale(scale, scale) * w_small * Mat3::scale(1.0 / scale, 1.0 / scale)
}

/// Inverse of [`track_to_full`], for expressing a full-resolution prediction in
/// the tracking copy's coordinates.
#[inline]
pub fn full_to_track(w_full: Mat3, scale: f64) -> Mat3 {
    if scale == 1.0 || scale <= 0.0 || !scale.is_finite() {
        return w_full;
    }
    Mat3::scale(1.0 / scale, 1.0 / scale) * w_full * Mat3::scale(scale, scale)
}

// ---------------------------------------------------------------------------
// Scoring
// ---------------------------------------------------------------------------

/// How well a candidate warp is supported by the pair it claims to align.
#[derive(Clone, Copy, Debug)]
pub struct WarpScore {
    /// Median absolute deviation of the log intensity ratios over the overlap,
    /// after a single gain is fitted. Lower is better.
    pub residual: f64,
    /// Displacement, in source pixels, left over after composing the forward and
    /// backward solves. Lower is better. `None` when not measured.
    pub cycle_px: Option<f64>,
}

impl WarpScore {
    /// One number, so candidates can be ordered.
    ///
    /// The residual carries the decision; the cycle term is a modest additive
    /// penalty that only separates candidates the residual finds comparable.
    pub fn total(&self) -> f64 {
        self.residual + 0.02 * self.cycle_px.unwrap_or(0.0)
    }
}

/// Score a candidate warp on the *original* frames, in a space no candidate
/// controls.
///
/// Returns `None` when the pair cannot be measured at all, which is not the same
/// as scoring badly and must not be treated as a win.
pub fn score_warp<C: Component>(
    a: &ImageView<'_, C>,
    b: &ImageView<'_, C>,
    a_to_b: Mat3,
    tf: TransferFn,
) -> Option<WarpScore> {
    let opts = GainOpts {
        stride: 8,
        ..Default::default()
    };
    let fit = estimate_gain(a, b, a_to_b, tf, &opts)?;
    let residual = fit.mad.iter().copied().fold(0.0f32, f32::max) as f64;
    if !residual.is_finite() {
        return None;
    }
    Some(WarpScore {
        residual,
        cycle_px: None,
    })
}

/// Displacement left after composing a forward and a backward solve.
///
/// Evaluated at the frame corners, so a rotation or scale error shows up rather
/// than cancelling at the centre.
pub fn cycle_error(forward: Mat3, backward: Mat3, rect: OfxRectI) -> f64 {
    let round_trip = backward * forward;
    let mut worst = 0.0f64;
    for c in [
        v2(rect.x1 as f64, rect.y1 as f64),
        v2(rect.x2 as f64, rect.y1 as f64),
        v2(rect.x1 as f64, rect.y2 as f64),
        v2(rect.x2 as f64, rect.y2 as f64),
    ] {
        let q = round_trip.transform_point(c);
        worst = worst.max((q.x - c.x).hypot(q.y - c.y));
    }
    worst
}

/// Solve one pair under one model, and score the result.
///
/// `template` and `input` must already be built and prepared for `model`.
#[allow(clippy::too_many_arguments)]
pub fn solve_and_score<C: Component>(
    model: TrackModel,
    template: &Pyramid,
    input: &Pyramid,
    seed: Mat3,
    raw_a: &ImageView<'_, C>,
    raw_b: &ImageView<'_, C>,
    rect: OfxRectI,
    tf: TransferFn,
    with_cycle: bool,
) -> Option<(Mat3, f32, WarpScore)> {
    let fwd = estimate_affine_with(template, input, seed, model.align_opts());
    let mut score = score_warp(raw_a, raw_b, fwd.warp, tf)?;
    if with_cycle {
        let back = estimate_affine_with(input, template, Mat3::IDENTITY, model.align_opts());
        score.cycle_px = Some(cycle_error(fwd.warp, back.warp, rect));
    }
    Some((fwd.warp, fwd.inlier_ratio, score))
}

// ---------------------------------------------------------------------------
// Auto-select
// ---------------------------------------------------------------------------

/// How many pairs are measured before the choice is locked in.
///
/// The interesting pairs are the hard ones, and they are rare — a clip can run
/// hundreds of frames before hitting the burst that separates the models. Too
/// few probes and the choice is made entirely on easy pairs where everything
/// ties; this is enough to catch a hard pair without paying four solves for
/// long.
pub const PROBE_PAIRS: usize = 16;

#[derive(Clone, Copy, Debug, Default)]
struct Tally {
    total: f64,
    worst: f64,
    pairs: usize,
    failures: usize,
}

/// Runs every candidate over the first few pairs, then commits.
#[derive(Default)]
pub struct AutoSelect {
    tallies: HashMap<TrackModel, Tally>,
    probed: usize,
    chosen: Option<TrackModel>,
}

impl AutoSelect {
    pub fn new() -> AutoSelect {
        AutoSelect::default()
    }

    pub fn reset(&mut self) {
        self.tallies.clear();
        self.probed = 0;
        self.chosen = None;
    }

    /// The model to use right now, or `None` while still probing.
    pub fn chosen(&self) -> Option<TrackModel> {
        self.chosen
    }

    pub fn is_probing(&self) -> bool {
        self.chosen.is_none()
    }

    pub fn probed_pairs(&self) -> usize {
        self.probed
    }

    /// Record one model's score on one pair.
    pub fn record(&mut self, model: TrackModel, score: Option<WarpScore>) {
        let t = self.tallies.entry(model).or_default();
        match score {
            Some(s) => {
                let v = s.total();
                t.total += v;
                t.worst = t.worst.max(v);
                t.pairs += 1;
            }
            // An unmeasurable pair is a mark against the model, not a free pass.
            None => t.failures += 1,
        }
    }

    /// Call once per probed pair, after recording every candidate.
    pub fn finish_pair(&mut self) {
        self.probed += 1;
        if self.probed >= PROBE_PAIRS {
            self.chosen = Some(self.decide());
        }
    }

    /// Rank the candidates on what has been measured so far.
    ///
    /// Mean residual says which model is usually better; the worst pair says
    /// which one falls over. Border fill is judged by its worst frame, not its
    /// average, so the worst case is weighted alongside the mean rather than
    /// being a tiebreak.
    pub fn ranking(&self) -> Vec<(TrackModel, f64, f64, usize)> {
        let mut out: Vec<(TrackModel, f64, f64, usize)> = self
            .tallies
            .iter()
            .filter(|(_, t)| t.pairs > 0)
            .map(|(m, t)| {
                let mean = t.total / t.pairs as f64;
                let penalty = t.failures as f64 * 0.5;
                (*m, mean + penalty, t.worst, t.pairs)
            })
            .collect();
        out.sort_by(|a, b| {
            let ka = a.1 + 0.5 * a.2;
            let kb = b.1 + 0.5 * b.2;
            ka.partial_cmp(&kb).unwrap_or(std::cmp::Ordering::Equal)
        });
        out
    }

    fn decide(&self) -> TrackModel {
        let ranked = self.ranking();
        let Some(&(best, best_mean, best_worst, _)) = ranked.first() else {
            return TrackModel::Raw;
        };
        // Prefer the cheapest model that is not meaningfully worse than the
        // winner: a 2% difference is noise, and Raw costs nothing while
        // LocalContrast costs two blurs and GainBias an extra pass per iteration.
        let best_key = best_mean + 0.5 * best_worst;
        for cheap in [TrackModel::Raw, TrackModel::LocalContrast] {
            if let Some(&(m, mean, worst, _)) = ranked.iter().find(|(m, ..)| *m == cheap) {
                if mean + 0.5 * worst <= best_key * 1.02 {
                    return m;
                }
            }
        }
        best
    }

    /// Force a decision with whatever has been measured.
    pub fn commit(&mut self) -> TrackModel {
        let m = self.decide();
        self.chosen = Some(m);
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn score(residual: f64) -> Option<WarpScore> {
        Some(WarpScore {
            residual,
            cycle_px: Some(0.0),
        })
    }

    #[test]
    fn a_translation_scales_with_the_copy() {
        // 10 px of motion measured on a half-size copy is 20 px of real motion.
        let small = Mat3::translation(10.0, -4.0);
        let full = track_to_full(small, 2.0);
        let q = full.transform_point(v2(0.0, 0.0));
        assert!((q.x - 20.0).abs() < 1e-9, "x {}", q.x);
        assert!((q.y + 8.0).abs() < 1e-9, "y {}", q.y);
    }

    #[test]
    fn a_rotation_keeps_its_angle_and_moves_its_pivot() {
        // Rotation is scale-invariant, but the point it turns about is not.
        let small = Mat3::similarity(v2(270.0, 480.0), 0.3, 1.0, v2(0.0, 0.0));
        let full = track_to_full(small, 2.0);
        // The pivot in the small copy maps to the pivot in the full frame.
        let pivot_full = v2(540.0, 960.0);
        let q = full.transform_point(pivot_full);
        assert!((q.x - pivot_full.x).abs() < 1e-6, "pivot moved: {:?}", q);
        assert!((q.y - pivot_full.y).abs() < 1e-6, "pivot moved: {:?}", q);
        // And the angle is unchanged.
        let a_small = small.m[1][0].atan2(small.m[0][0]);
        let a_full = full.m[1][0].atan2(full.m[0][0]);
        assert!((a_small - a_full).abs() < 1e-12);
    }

    #[test]
    fn scale_one_changes_nothing() {
        let w = Mat3::similarity(v2(11.0, 7.0), 0.2, 1.3, v2(3.0, -2.0));
        let lifted = track_to_full(w, 1.0);
        for i in 0..3 {
            for j in 0..3 {
                assert!((lifted.m[i][j] - w.m[i][j]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn lifting_round_trips() {
        let w = Mat3::similarity(v2(120.0, 80.0), -0.4, 0.92, v2(6.5, -3.25));
        for s in [1.0f64, 2.0, 4.0, 2.25] {
            let back = full_to_track(track_to_full(w, s), s);
            for i in 0..3 {
                for j in 0..3 {
                    assert!(
                        (back.m[i][j] - w.m[i][j]).abs() < 1e-9,
                        "scale {s} element ({i},{j})"
                    );
                }
            }
        }
    }

    /// The failure this conjugation exists to prevent: naively reusing the small
    /// warp would under-report motion by exactly the scale factor.
    #[test]
    fn the_naive_reuse_would_be_wrong_by_the_scale() {
        let small = Mat3::translation(12.0, 0.0);
        let naive = small.transform_point(v2(0.0, 0.0));
        let correct = track_to_full(small, 4.0).transform_point(v2(0.0, 0.0));
        assert!((naive.x - 12.0).abs() < 1e-9);
        assert!((correct.x - 48.0).abs() < 1e-9);
    }

    #[test]
    fn cycle_error_is_zero_for_a_true_inverse() {
        let rect = OfxRectI {
            x1: 0,
            y1: 0,
            x2: 100,
            y2: 80,
        };
        let f = Mat3::similarity(v2(50.0, 40.0), 0.2, 1.1, v2(7.0, -3.0));
        assert!(cycle_error(f, f.inverse(), rect) < 1e-6);
    }

    #[test]
    fn cycle_error_grows_with_disagreement() {
        let rect = OfxRectI {
            x1: 0,
            y1: 0,
            x2: 100,
            y2: 80,
        };
        let f = Mat3::translation(10.0, 0.0);
        // Backward solve says 6px instead of 10: 4px unaccounted for.
        let b = Mat3::translation(-6.0, 0.0);
        assert!((cycle_error(f, b, rect) - 4.0).abs() < 1e-6);
    }

    #[test]
    fn a_clearly_better_model_wins() {
        let mut a = AutoSelect::new();
        for _ in 0..PROBE_PAIRS {
            a.record(TrackModel::Raw, score(0.40));
            a.record(TrackModel::LocalContrast, score(0.05));
            a.record(TrackModel::GainBias, score(0.30));
            a.finish_pair();
        }
        assert_eq!(a.chosen(), Some(TrackModel::LocalContrast));
        assert!(!a.is_probing());
    }

    #[test]
    fn a_tie_goes_to_the_cheaper_model() {
        let mut a = AutoSelect::new();
        for _ in 0..PROBE_PAIRS {
            a.record(TrackModel::Raw, score(0.100));
            // Marginally better, well inside the noise band.
            a.record(TrackModel::LocalContrast, score(0.099));
            a.finish_pair();
        }
        assert_eq!(a.chosen(), Some(TrackModel::Raw));
    }

    #[test]
    fn one_catastrophic_pair_loses_despite_a_good_average() {
        let mut a = AutoSelect::new();
        for n in 0..PROBE_PAIRS {
            // Raw is slightly better on every easy pair...
            a.record(TrackModel::Raw, score(if n == 3 { 2.5 } else { 0.05 }));
            a.record(TrackModel::LocalContrast, score(0.08));
            a.finish_pair();
        }
        // ...but falls over on one, which is the frame the viewer will notice.
        assert_eq!(a.chosen(), Some(TrackModel::LocalContrast));
    }

    #[test]
    fn unmeasurable_pairs_count_against_a_model() {
        let mut a = AutoSelect::new();
        for n in 0..PROBE_PAIRS {
            a.record(TrackModel::Raw, if n % 2 == 0 { None } else { score(0.05) });
            a.record(TrackModel::LocalContrast, score(0.09));
            a.finish_pair();
        }
        assert_eq!(a.chosen(), Some(TrackModel::LocalContrast));
    }

    #[test]
    fn it_does_not_decide_early() {
        let mut a = AutoSelect::new();
        for _ in 0..PROBE_PAIRS - 1 {
            a.record(TrackModel::Raw, score(0.5));
            a.record(TrackModel::LocalContrast, score(0.05));
            a.finish_pair();
        }
        assert!(a.is_probing());
        assert_eq!(a.chosen(), None);
        // ...but can be forced when the clip is shorter than the probe run.
        assert_eq!(a.commit(), TrackModel::LocalContrast);
    }

    #[test]
    fn no_measurements_at_all_falls_back_to_raw() {
        let mut a = AutoSelect::new();
        assert_eq!(a.commit(), TrackModel::Raw);
    }

    #[test]
    fn model_indices_round_trip() {
        for m in TrackModel::CANDIDATES {
            assert_eq!(TrackModel::from_index(m as i32), m);
        }
        assert_eq!(TrackModel::from_index(4), TrackModel::Auto);
        assert_eq!(TrackModel::from_index(99), TrackModel::Auto);
    }
}
