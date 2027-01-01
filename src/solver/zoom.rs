//! Matches across a zoom that is too fast to follow.
//!
//! Matching looks for details of about the same size. Where a shot falls apart
//! because the camera zoomed by a lot from one frame to the next, the frames on
//! both sides are matched again at several sizes.

use crate::engine::pipeline::TrackFrame;
use crate::progress::{Progress, Stage};
use crate::viewer::MATCHED;

use super::{watch, Graph, Matcher, Method};

/// How much the second frame may be zoomed in compared with the first.
const ZOOMS: [f64; 8] = [2.0, 0.5, 2.8, 0.36, 1.5, 0.67, 4.0, 0.25];
/// A zoom shows up at one of the first few of these, even if it is not quite that
/// one. If nothing at all matches there, as at a cut or a flash, it is no zoom.
const FIRST_LOOK: usize = 4;
/// How far before and after the gap to look, as those frames can be blurred.
const REACH: [(usize, usize); 4] = [(2, 2), (0, 0), (0, 5), (5, 0)];
/// Matches needed to join two parts of a shot, and to stop looking for more.
const ENOUGH: usize = 20;
const PLENTY: usize = 60;
/// A shot with more gaps than this has cuts rather than zooms.
const MAX_GAPS: usize = 12;

/// The middle of a frame, enlarged to fill it.
pub(super) fn enlarged(frame: &TrackFrame, by: f64) -> TrackFrame {
    let (w, h) = (frame.width as usize, frame.height as usize);
    let at = |i: usize, side: usize| {
        let middle = side as f64 / 2.0;
        let x = ((i as f64 + 0.5 - middle) / by + middle - 0.5).clamp(0.0, (side - 1) as f64);
        let low = (x as usize).min(side.saturating_sub(2));
        (low, (low + 1).min(side - 1), x - low as f64)
    };
    let columns: Vec<_> = (0..w).map(|x| at(x, w)).collect();
    let luma = (0..h).flat_map(|y| {
        let (top, bottom, v) = at(y, h);
        let pixel = move |x: usize, y: usize| f64::from(frame.luma[y * w + x]);
        columns.iter().map(move |&(left, right, u)| {
            let across = |y| pixel(left, y) * (1.0 - u) + pixel(right, y) * u;
            (across(top) * (1.0 - v) + across(bottom) * v).round() as u8
        })
    }).collect();
    TrackFrame { luma, ..*frame }
}

#[test]
fn enlarging_keeps_the_middle_in_place() {
    let (width, height) = (40, 30);
    let luma = (0..width * height).map(|i| (i % width * 6) as u8).collect();
    let frame = TrackFrame { width, height, luma, scale: 2.0 };
    let twice = enlarged(&frame, 2.0);
    assert_eq!((twice.width, twice.height, twice.scale), (width, height, 2.0));
    for x in 0..width as usize {
        // The value tells where a pixel came from.
        let from = f64::from(twice.luma[15 * width as usize + x]) / 6.0;
        assert!((from - (19.5 + (x as f64 - 19.5) / 2.0)).abs() < 0.1, "{x} {from}");
    }
}

/// Join the parts of a shot that nothing links yet.
pub(super) fn bridge_gaps(
    graph: &mut Graph,
    matcher: &mut Matcher<'_>,
    method: Method,
    cancel: &dyn Fn() -> bool,
    progress: &Progress,
) {
    let frames = matcher.frames;
    let mut parts = graph.parts(frames.len());
    let gaps: Vec<_> = (1..frames.len())
        .filter(|&i| frames[i - 1].is_some() && frames[i].is_some() && !parts.joined(i - 1, i))
        .collect();
    if gaps.len() > MAX_GAPS {
        return;
    }
    for (done, &gap) in gaps.iter().enumerate() {
        progress.set(Stage::Revisits, done, gaps.len());
        let mut best: Option<(usize, usize, usize, f64, Vec<super::Match>)> = None;
        let (mut tried, mut any) = (0, false);
        'search: for (before, after) in REACH {
            let (Some(a), b) = ((gap - 1).checked_sub(before), gap + after) else { continue };
            if b >= frames.len() || frames[a].is_none() || frames[b].is_none() {
                continue;
            }
            for zoom in ZOOMS {
                if cancel() {
                    return;
                }
                let points = matcher.pair_at(a, b, method, graph.coords, zoom);
                let found = graph.fit_at(&points, 0.25, zoom).map_or(0, |fit| fit.indices.len());
                if found >= ENOUGH && best.as_ref().is_none_or(|&(most, ..)| found > most) {
                    best = Some((found, a, b, zoom, points));
                }
                (tried, any) = (tried + 1, any || found > 0);
                if found >= PLENTY || (tried == FIRST_LOOK && !any) {
                    break 'search;
                }
            }
        }
        if let Some((_, a, b, zoom, points)) = best {
            if graph.add_at(a, b, points, 0.25, zoom) {
                progress.viewer().offer(Stage::Revisits, MATCHED, || watch::matched(graph, frames, a, b));
            }
        }
    }
}
