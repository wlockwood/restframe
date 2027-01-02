//! Short runs of frames that follow a large subject while those around them
//! follow the scene.
//!
//! Each link is chosen on its own, so where a subject fills much of the picture
//! the choice can go wrong for a few frames. The camera hardly ever stops for so
//! short a time, so such links stand out from their neighbors. They are replaced
//! only if the picture supports the motion that the neighbors predict.
//!
//! A link that follows the scene can still go wrong later, when its matches are
//! fitted again as a rotation, and one with few matches gives way first when
//! laps are made to meet. So the scene's matches are made to prevail there.
use super::*;
use crate::{math::Vec2, motion::Pyramid};
use rayon::prelude::*;

/// Links on each side that predict the motion between two frames.
const REACH: usize = 8;
/// Links in a row that may slip, and are passed over to find others to go by.
const RUN: usize = 12;
/// Frames from a rescued one within which links are checked.
const NEAR: usize = 4;
/// A repaired link changes what its neighbors predict.
const PASSES: usize = 3;
/// The neighbors are only a few pixels off, so a few levels are enough.
const SEARCH_LEVELS: usize = 3;
/// Matches that follow the scene, below which more are looked for.
const FEW: usize = 60;

fn median(mut values: Vec<f64>) -> f64 {
    let mid = values.len() / 2;
    *values.select_nth_unstable_by(mid, f64::total_cmp).1
}

/// What the links around one between two frames predict for it.
struct Expected {
    h: Mat3,
    /// How far from `h` is still like them.
    limit: f64,
    /// Whether the link itself is further off.
    slipped: bool,
}

/// None unless there are links on both sides of the one from `a` to the next
/// frame that agree with each other. The nearest that do count.
fn expected(graph: &Graph, a: usize) -> Option<Expected> {
    (0..=RUN).find_map(|run| (0..=run).find_map(|skip| expected_past(graph, a, (skip, run - skip))))
}

/// The same, going by the links beyond those that are this close on each side.
fn expected_past(graph: &Graph, a: usize, skip: (usize, usize)) -> Option<Expected> {
    let motion = |i: usize| {
        let link = &graph.links[*graph.accepted.get(&(i, i + 1))?];
        let h = link.h.as_ref()?.matrix;
        Some((h, project(h, 0.0, 0.0)?))
    };
    let (_, own) = motion(a)?;
    let before: Vec<_> = (a.saturating_sub(skip.0 + REACH)..a.saturating_sub(skip.0)).filter_map(motion).collect();
    let after: Vec<_> = (a + 1 + skip.1..=a + skip.1 + REACH).filter_map(motion).collect();
    // At either end of a move there is nothing to tell a slip from a stop.
    if before.len() < 2 || after.len() < 2 {
        return None;
    }
    let usual = |side: &[(Mat3, Vec2)]| {
        (median(side.iter().map(|m| m.1.x).collect()), median(side.iter().map(|m| m.1.y).collect()))
    };
    let all: Vec<_> = before.iter().chain(&after).copied().collect();
    let (x, y) = usual(&all);
    // Hands shake a camera that is held still, and every frame may differ.
    let size = x.hypot(y);
    if size < 3.0 * graph.coords.threshold {
        return None;
    }
    let limit = (3.0 * graph.coords.threshold).max(0.35 * size);
    let far = |(u, v): (f64, f64)| (u - x).hypot(v - y) > limit;
    if far(usual(&before)) || far(usual(&after)) {
        return None;
    }
    all.into_iter()
        .min_by(|a, b| (a.1.x - x).hypot(a.1.y - y).total_cmp(&(b.1.x - x).hypot(b.1.y - y)))
        .map(|(h, _)| Expected { h, limit, slipped: far((own.x, own.y)) })
}

/// Fit the matches that move as `h` does, to within `limit`.
fn fit_near(points: &[Match], h: Mat3, limit: f64, coords: Coordinates) -> Option<Consensus> {
    let mut matrix = h;
    let mut found = None;
    for slack in [5.0, 2.0, 1.0, 1.0] {
        let cutoff = (coords.threshold * slack).powi(2);
        let inverse = matrix.inverse();
        let errors: Vec<_> = points.iter().map(|&p| ransac::error2(matrix, inverse, p)).collect();
        let indices: Vec<_> = (0..points.len()).filter(|&i| errors[i] <= cutoff).collect();
        if indices.len() < 12
            || [false, true].iter().any(|&end| ransac::spread(points, &indices, coords.extent, end) < 4)
        {
            return None;
        }
        let rms = (indices.iter().map(|&i| errors[i]).sum::<f64>() / indices.len() as f64).sqrt();
        let next = ransac::homography(points, &indices)?;
        found = Some(Consensus { matrix, zoom: 1.0, indices, rms });
        if !geometry::safe_quad(next, coords.extent, true) {
            return None;
        }
        matrix = next;
    }
    found.filter(|fit| gap(fit.matrix, h) <= limit)
}

/// Look for the scene where it should be if it moves as `h` does. Dense flow
/// loses it where a subject leaves only a little of it in view.
fn search(first: &TrackFrame, second: &TrackFrame, h: Mat3, coords: Coordinates) -> Vec<Match> {
    let (mut from, mut to) = (Pyramid::new(), Pyramid::new());
    patch::build(&mut from, first, SEARCH_LEVELS);
    patch::build(&mut to, second, SEARCH_LEVELS);
    let (w, h_px) = (first.width as usize, first.height as usize);
    let step = (w.min(h_px) / 32).max(4);
    let grid: Vec<_> = (step..h_px.saturating_sub(step))
        .step_by(step)
        .flat_map(|y| (step..w.saturating_sub(step)).step_by(step).map(move |x| (x, y)))
        .collect();
    let size = |frame: &TrackFrame| (f64::from(frame.width), f64::from(frame.height));
    let ((aw, ah), (bw, bh)) = (size(first), size(second));
    let found = grid
        .into_par_iter()
        .filter_map(|(x, y)| {
            let (x, y) = (x as f64 + 0.5, y as f64 + 0.5);
            let p = project(h, (x / aw - 0.5) * coords.extent.0, (y / ah - 0.5) * coords.extent.1)?;
            let seed = [((p.x / coords.extent.0 + 0.5) * bw) as f32, ((p.y / coords.extent.1 + 0.5) * bh) as f32];
            let (q, quality) = klt::align(&from, &to, [x as f32, y as f32], seed)?;
            Some((x - 0.5, y - 0.5, f64::from(q[0]) - 0.5, f64::from(q[1]) - 0.5, quality))
        })
        .collect();
    coords.convert(found, first, second)
}

/// Leave so few of the other matches that fitting these again, as for a lens,
/// finds the same motion. The rest still show where the subject is.
fn favor(points: &[Match], mut fit: Consensus) -> (Vec<Match>, Consensus) {
    let mut kept: Vec<_> = fit.indices.iter().map(|&i| points[i]).collect();
    let others: Vec<_> = (0..points.len()).filter(|i| fit.indices.binary_search(i).is_err()).collect();
    let step = others.len().div_ceil((kept.len() / 2).max(1)).max(1);
    fit.indices = (0..kept.len()).collect();
    kept.extend(others.into_iter().step_by(step).map(|i| points[i]));
    (kept, fit)
}

/// Keep the matches that are on the scene in both frames, going by what moves
/// with it from each frame to the next. What the camera follows looks the same
/// on every lap, so it would match very well.
pub(super) fn on_scene(graph: &Graph, a: usize, b: usize, points: &mut Vec<Match>) {
    let seen = |i: usize| -> Option<Vec<(f64, f64, bool)>> {
        let index = graph.accepted.get(&(i, i + 1)).or_else(|| graph.accepted.get(&(i.checked_sub(1)?, i)))?;
        let link = &graph.links[*index];
        let mut moves = vec![false; link.points.len()];
        for &k in &link.h.as_ref()?.indices {
            moves[k] = true;
        }
        let place = |p: &Match| if link.src == i { (p.0, p.1) } else { (p.2, p.3) };
        Some(link.points.iter().zip(moves).map(|(p, moves)| (place(p).0, place(p).1, moves)).collect())
    };
    let (Some(from), Some(to)) = (seen(a), seen(b)) else {
        points.clear();
        return;
    };
    let moves = |seen: &[(f64, f64, bool)], x: f64, y: f64| {
        let far = |p: &(f64, f64, bool)| (p.0 - x).hypot(p.1 - y);
        seen.iter().min_by(|p, q| far(p).total_cmp(&far(q))).is_some_and(|p| p.2)
    };
    points.retain(|p| moves(&from, p.0, p.1) && moves(&to, p.2, p.3));
}

/// Replace links that slipped near the frames in `rescued`, where tracking was
/// difficult, and mark their frames too. Make the others there hold on to the
/// scene. Longer links that stayed on the subject
/// then contradict these, and `remove_inconsistent_skips` drops them.
pub(super) fn repair(
    graph: &mut Graph,
    matcher: &mut Matcher<'_>,
    rescued: &mut [bool],
    cancel: &dyn Fn() -> bool,
) {
    let mut matches = HashMap::new();
    for _ in 0..PASSES {
        let mut changed = false;
        for a in 0..rescued.len().saturating_sub(1) {
            if cancel() {
                return;
            }
            let b = a + 1;
            if !rescued[a.saturating_sub(NEAR)..(b + NEAR + 1).min(rescued.len())].contains(&true) {
                continue;
            }
            let Some(Expected { h, limit, slipped }) = expected(graph, a) else { continue };
            let link = &graph.links[graph.accepted[&(a, b)]];
            let own = link.h.as_ref().expect("it has a motion");
            if !slipped && own.indices.len() >= FEW {
                if link.points.len() - own.indices.len() > own.indices.len() / 2 {
                    let (points, fit) = favor(&link.points, own.clone());
                    let ratio = link.min_ratio;
                    graph.replace(a, b, points, ratio, fit);
                }
                continue;
            }
            let (own, few) = (own.matrix, own.indices.len());
            let (Some(first), Some(second)) = (&matcher.frames[a], &matcher.frames[b]) else { continue };
            let mut points = search(first, second, h, graph.coords);
            points.extend(matches.entry(a).or_insert_with(|| matcher.pair(a, b, Method::Dis, graph.coords)).iter());
            let points = &points;
            let Some(fit) = fit_near(points, h, limit, graph.coords) else { continue };
            let support = |h| {
                ransac::weighted_flow_coverage(points, h, graph.coords.extent, graph.coords.threshold)
            };
            let better = if slipped {
                gap(own, fit.matrix) > graph.coords.threshold * 1.5 && support(fit.matrix) >= 0.8 * support(own)
            } else {
                fit.indices.len() >= 2 * few.max(FEW)
            };
            if !better {
                continue;
            }
            let (points, fit) = favor(points, fit);
            graph.replace(a, b, points, 0.20, fit);
            if std::env::var_os("RESTFRAME_SOLVER_STATS").is_some() {
                let why = if slipped { "followed a subject" } else { "had few matches" };
                eprintln!("Link {a} -> {b} {why}");
            }
            rescued[b] |= slipped;
            changed = true;
        }
        if !changed {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCENE: f64 = 0.05;

    /// Matches between two frames: the scene moves by `SCENE`, and a large
    /// subject in the middle, with many more matches, stays where it is.
    fn view() -> Vec<Match> {
        let mut points = Vec::new();
        for i in 0..24 {
            for j in 0..14 {
                let (x, y) = ((i as f64 + 0.5) / 24.0 - 0.5, ((j as f64 + 0.5) / 14.0 - 0.5) * 0.6);
                if x.abs() > 0.26 || y.abs() > 0.2 {
                    points.push((x, y, x + SCENE, y, 1.0));
                }
            }
        }
        for i in 0..30 {
            for j in 0..20 {
                let (x, y) = ((i as f64 / 29.0 - 0.5) * 0.5, (j as f64 / 19.0 - 0.5) * 0.38);
                points.push((x, y, x, y, 1.0));
            }
        }
        points
    }

    /// Links between consecutive frames that move by these distances.
    fn graph(steps: &[f64]) -> Graph {
        let mut graph =
            Graph { coords: Coordinates::new((640, 384), 1.0), links: Vec::new(), accepted: HashMap::new() };
        for (a, &step) in steps.iter().enumerate() {
            let fit = Consensus { matrix: Mat3::translation(step, 0.0), zoom: 1.0, indices: Vec::new(), rms: 0.0 };
            graph.replace(a, a + 1, Vec::new(), 0.2, fit);
        }
        graph
    }

    #[test]
    fn a_link_that_stops_among_moving_ones_is_a_slip() {
        let mut steps = [SCENE; 24];
        for slip in [9, 11, 12] {
            steps[slip] = 0.0;
        }
        let graph = graph(&steps);
        for a in 2..22 {
            let found = expected(&graph, a).unwrap();
            assert_eq!(project(found.h, 0.0, 0.0).unwrap().x, SCENE, "{a}");
            assert_eq!(found.slipped, [9, 11, 12].contains(&a), "{a}");
        }
    }

    #[test]
    fn a_run_of_links_can_slip() {
        let mut steps = [SCENE; 36];
        steps[13..23].fill(0.0);
        let graph = graph(&steps);
        for a in 2..34 {
            let found = expected(&graph, a).unwrap();
            assert_eq!(project(found.h, 0.0, 0.0).unwrap().x, SCENE, "{a}");
            assert_eq!(found.slipped, (13..23).contains(&a), "{a}");
        }
    }

    #[test]
    fn a_camera_that_stops_or_speeds_up_has_not_slipped() {
        let stops: Vec<_> = (0..30).map(|i| if i < 15 { SCENE } else { 0.0 }).collect();
        let speeds_up: Vec<_> = (0..30).map(|i| 0.01 + 0.003 * i as f64).collect();
        for steps in [stops, speeds_up, vec![0.0; 30]] {
            let graph = graph(&steps);
            assert!((0..30).all(|a| expected(&graph, a).is_none_or(|e| !e.slipped)));
        }
    }

    #[test]
    fn fitting_again_as_a_rotation_stays_with_the_scene() {
        const FAR: f64 = 4.0;
        let points = view();
        let mut graph = graph(&[SCENE; 12]);
        for a in 0..12 {
            let fit = fit_near(&points, Mat3::translation(SCENE, 0.0), 0.02, graph.coords).unwrap();
            graph.replace(a, a + 1, points.clone(), 0.2, fit);
        }
        let turn = |graph: &mut Graph| {
            // From far enough away, turning looks like sliding.
            graph.fit_rotations(FAR, None, &|| false);
            let fit = graph.links[graph.accepted[&(5, 6)]].r.as_ref().unwrap();
            project(between(fit.matrix, FAR, FAR), 0.0, 0.0).unwrap().x
        };
        assert!(turn(&mut graph).abs() < 0.01, "the subject should win at first");
        let frames = vec![None; 13];
        repair(&mut graph, &mut Matcher::new(&frames, None), &mut [true; 13], &|| false);
        assert!((turn(&mut graph) - SCENE).abs() < 0.01);
    }

    #[test]
    fn a_subject_does_not_match_between_laps() {
        let points = view();
        let mut graph = graph(&[SCENE; 12]);
        for a in [2, 8] {
            let fit = fit_near(&points, Mat3::translation(SCENE, 0.0), 0.02, graph.coords).unwrap();
            graph.replace(a, a + 1, points.clone(), 0.2, fit);
        }
        // Both frames show everything in the same place.
        let mut matches: Vec<_> = points.iter().map(|p| (p.0, p.1, p.0, p.1, 1.0)).collect();
        let (on_subject, all) = (30 * 20, matches.len());
        on_scene(&graph, 2, 8, &mut matches);
        assert_eq!(matches.len(), all - on_subject);
    }

    #[test]
    fn the_scene_is_found_behind_a_larger_subject_and_stays_found() {
        let points = view();
        let graph = graph(&[]);
        let free = graph.fit_at(&points, 0.2, 1.0).unwrap();
        assert!(project(free.matrix, 0.0, 0.0).unwrap().x.abs() < 0.01, "the subject should win at first");

        // The neighbors are only about right.
        let fit = fit_near(&points, Mat3::translation(SCENE + 0.006, 0.002), 0.02, graph.coords).unwrap();
        let moves = |h| project(h, 0.0, 0.0).unwrap().x;
        assert!((moves(fit.matrix) - SCENE).abs() < 1e-3);
        let scene = fit.indices.len();
        let (kept, fit) = favor(&points, fit);
        assert_eq!(fit.indices.len(), scene);
        assert!(kept.len() > scene, "the subject should still show");
        let again = graph.fit_at(&kept, 0.2, 1.0).unwrap();
        assert!((moves(again.matrix) - SCENE).abs() < 1e-3);
        // Nothing moves like this.
        assert!(fit_near(&points, Mat3::translation(-0.2, 0.0), 0.02, graph.coords).is_none());
    }
}
