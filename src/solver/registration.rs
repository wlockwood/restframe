//! Check repeated scenery independently of local tracking. Keep the first solve
//! until the same distributed landmarks support a second one.
use super::*;
use std::f64::consts::TAU;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Closure {
    pub pairs: usize,
    /// Median of per-pair errors as a fraction of the longer image dimension.
    pub error: Option<f64>,
}

impl Closure {
    pub fn verified(self) -> bool {
        self.pairs >= 2 && self.error.is_some_and(|e| e <= 0.025)
    }

    pub fn summary(self) -> String {
        match self.error {
            Some(e) => format!(
                "Lap alignment {:.1}% error across {} pairs",
                e * 100.,
                self.pairs
            ),
            None => "Lap alignment unverified".into(),
        }
    }
}

fn median(mut v: Vec<f64>) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(f64::total_cmp);
    Some((v[v.len() / 2] + v[(v.len() - 1) / 2]) * 0.5)
}

fn wide(y: &[Option<f64>], a: usize, b: usize) -> bool {
    b - a > 30
        && y[a]
            .zip(y[b])
            .is_some_and(|(x, z)| (x - z).abs() >= 240_f64.to_radians())
}

fn distributed(edge: &Link, coords: Coordinates) -> bool {
    let Some(h) = &edge.h else { return false };
    [false, true]
        .iter()
        .all(|&dst| ransac::spread(&edge.points, &h.indices, coords.extent, dst) >= 4)
}

// A nearby, independently matched pair must tell the same story. Compare
// motion around the four sides of the loop, not just the time between laps.
fn corroborated(links: &[Link], state: &State) -> Vec<usize> {
    links
        .iter()
        .enumerate()
        .filter_map(|(i, l)| {
            let (a, b) = (l.src, l.dst);
            let h = l.h.as_ref()?.matrix;
            links
                .iter()
                .any(|k| {
                    let (c, d) = (k.src, k.dst);
                    if a == c
                        || b == d
                        || a.abs_diff(c) > 40
                        || b.abs_diff(d) > 40
                        || (a < c) != (b < d)
                    {
                        return false;
                    }
                    let (Some(ac), Some(db), Some(other)) =
                        (state.relative(a, c), state.relative(d, b), &k.h)
                    else {
                        return false;
                    };
                    gap(h, db * other.matrix * ac) < 0.06
                })
                .then_some(i)
        })
        .collect()
}

fn measure(links: &[Link], state: &State) -> Closure {
    let errors: Vec<_> = links
        .iter()
        .filter_map(|l| {
            let h = state.relative(l.src, l.dst)?;
            if h.m[2][2] <= 0. {
                return Some(1.);
            }
            median(
                l.h.as_ref()?
                    .indices
                    .iter()
                    .map(|&idx| {
                        let (x, y, u, v, _) = l.points[idx];
                        project(h, x, y).map_or(1., |p| (p.x - u).hypot(p.y - v))
                    })
                    .collect(),
            )
        })
        .collect();
    Closure {
        pairs: errors.len(),
        error: median(errors),
    }
}

pub(super) fn measure_graph(graph: &Graph, state: &State) -> Closure {
    if !state.rotational {
        return Closure::default();
    }
    let y = unwrapped_yaws(state);
    let links: Vec<_> = graph
        .links
        .iter()
        .filter(|l| wide(&y, l.src, l.dst) && distributed(l, graph.coords))
        .cloned()
        .collect();
    let valid = corroborated(&links, state);
    measure(
        &valid
            .into_iter()
            .map(|i| links[i].clone())
            .collect::<Vec<_>>(),
        state,
    )
}

fn worst(state: &State) -> f64 {
    state
        .poses
        .windows(2)
        .filter_map(|w| Some(angular_distance(w[0]?, w[1]?)))
        .fold(0., f64::max)
}

fn suspect(state: &State, rescued: &[bool]) -> Vec<bool> {
    let mut marked = vec![false; rescued.len()];
    for i in 1..rescued.len() {
        let abrupt = state.poses[i - 1]
            .zip(state.poses[i])
            .is_some_and(|(a, b)| angular_distance(a, b) > 12_f64.to_radians());
        let recent = &rescued[i.saturating_sub(10)..(i + 11).min(rescued.len())];
        if abrupt || (rescued[i] && recent.iter().filter(|&&x| x).count() >= 5) {
            marked[i.saturating_sub(12)..(i + 13).min(rescued.len())].fill(true);
        }
    }
    marked
}

fn background(
    graph: &Graph,
    matcher: &mut Matcher<'_>,
    state: &State,
    hot: &[bool],
    cancel: &dyn Fn() -> bool,
) -> Vec<Link> {
    let y = unwrapped_yaws(state);
    let n = y.len();
    let mut candidates = Graph {
        coords: graph.coords,
        links: Vec::new(),
        accepted: HashMap::new(),
    };
    let mut spans = Vec::new();
    for l in &graph.links {
        if wide(&y, l.src, l.dst) && !hot[l.src] && !hot[l.dst] && distributed(l, graph.coords) {
            let turns = ((y[l.dst].unwrap() - y[l.src].unwrap()).abs() / TAU)
                .round()
                .max(1.);
            spans.push((l.dst - l.src) as f64 / turns);
            // Dense flow across laps can agree on the moving subject.
            // Use the first solve only for timing, then re-match the periphery.
        }
    }
    // Search around one observed lap duration. This also finds the first
    // frame again when accumulated angular drift exceeds the field of view.
    let lag = median(spans)
        .map(|s| s.round() as usize)
        .or_else(|| (1..n).find(|&i| y[0].zip(y[i]).is_some_and(|(a, b)| (a - b).abs() >= TAU)));
    if let Some(lag) = lag {
        let radius = (lag / 10).clamp(10, 60).min(lag);
        let stride = (radius / 5).clamp(2, 10);
        for a in (0..n.saturating_sub(lag - radius)).step_by(20.max(n / 100)) {
            if hot[a] {
                continue;
            }
            for b in ((a + lag - radius) / stride * stride..(a + lag + radius + 1).min(n))
                .step_by(stride)
            {
                if cancel() {
                    return vec![];
                }
                if b <= a || hot[b] || !wide(&y, a, b) {
                    continue;
                }
                let mut pts = matcher.pair(a, b, Method::Sift, graph.coords);
                let (w, h) = graph.coords.extent;
                // Prefer distant scenery above the subject. Near ground at
                // the bottom can be very textured but shifts with parallax.
                // Cap votes per tile so a single tree cannot own the fit.
                let mut counts = [0u8; 48];
                pts.retain(|&(x, y, u, v, _)| {
                    let background =
                        |x: f64, y: f64| y < -0.12 * h || (x.abs() > 0.27 * w && y < 0.18 * h);
                    if !background(x, y) || !background(u, v) {
                        return false;
                    }
                    let col = ((x / w + 0.5) * 8.).clamp(0., 7.) as usize;
                    let row = ((y / h + 0.5) * 6.).clamp(0., 5.) as usize;
                    let count = &mut counts[8 * row + col];
                    if *count >= 8 {
                        return false;
                    }
                    *count += 1;
                    true
                });
                candidates.add(a, b, pts, 0.4);
            }
        }
    }
    candidates.links.retain(|l| distributed(l, graph.coords));
    let valid = corroborated(&candidates.links, state);
    // A slow part of a lap offers many almost identical views. Keep the
    // best supported overlaps, so that one patch of scenery cannot dominate.
    let mut keep = Vec::new();
    for group in candidates.links.chunk_by(|l, r| l.src == r.src) {
        let mut ranked: Vec<_> = group.iter().collect();
        ranked.sort_by_key(|l| std::cmp::Reverse(l.h.as_ref().unwrap().indices.len()));
        for &link in ranked.iter().take(2) {
            if valid.iter().any(|&i| {
                candidates.links[i].src == link.src && candidates.links[i].dst == link.dst
            }) {
                keep.push(link.clone());
            }
        }
    }
    let valid = corroborated(&keep, state);
    valid.into_iter().map(|i| keep[i].clone()).collect()
}

// A rigid two-view fit can discard the whole background on a revisit
// with a small viewpoint change. Once adjacent pairs corroborate it,
// retain the distributed 2D support for a robust global refinement.
// The local links constrain every intermediate frame, including the
// ones between revisit keyframes.
fn refine(
    state: &mut State,
    graph: &mut Graph,
    checks: &[Link],
    anchor: usize,
    cancel: &dyn Fn() -> bool,
) {
    if checks.len() < 2 {
        return;
    }
    let pairs: HashSet<_> = checks.iter().map(|l| (l.src, l.dst)).collect();
    for edge in &mut graph.links {
        if !pairs.contains(&(edge.src, edge.dst)) {
            continue;
        }
        let Some(h) = edge.h.as_ref() else { continue };
        let (Some(a), Some(b)) = (state.poses[edge.src], state.poses[edge.dst]) else {
            continue;
        };
        let Some(rotation) = ransac::rotation(
            &edge.points,
            &h.indices,
            (state.focal_of(edge.src), state.focal_of(edge.dst)),
        ) else {
            continue;
        };
        if angular_distance(transpose(b) * a, rotation) > 12_f64.to_radians() {
            continue;
        }
        edge.r = Some(Consensus {
            matrix: rotation,
            zoom: 1.,
            indices: h.indices.clone(),
            rms: h.rms,
        });
    }
    let mut candidate = state.clone();
    let cutoff = graph.coords.threshold * 0.85;
    ba::optimize::<3>(
        &mut candidate,
        &graph.links,
        anchor,
        cutoff,
        cancel,
        |_, _, _| {},
    );
    if worst(&candidate) <= worst(state).max(5_f64.to_radians())
        && measure(checks, &candidate).error < measure(checks, state).error
    {
        *state = candidate;
    }
    // Keep the original lens model when the fixed-focal fit is already
    // accurate. Otherwise local parallax can masquerade as zoom.
    if measure(checks, state).verified() || cancel() {
        return;
    }
    // Repeated views can differ slightly in scale even with the same
    // camera setting. Test a free-zoom fit but reject large zoom drift.
    let mut zoomed = state.clone();
    ba::optimize::<4>(
        &mut zoomed,
        &graph.links,
        anchor,
        cutoff,
        cancel,
        |_, _, _| {},
    );
    if zoomed
        .zoom
        .iter()
        .zip(&state.zoom)
        .all(|(a, b)| (0.85..1.18).contains(&(a / b)))
        && worst(&zoomed) <= worst(state).max(5_f64.to_radians())
        && measure(checks, &zoomed).error < measure(checks, state).error
    {
        *state = zoomed;
    }
}

pub(super) fn review(
    graph: &mut Graph,
    state: &mut State,
    matcher: &mut Matcher<'_>,
    rescued: &[bool],
    adaptive: bool,
    cancel: &dyn Fn() -> bool,
    progress: &dyn Fn(f64),
) -> Closure {
    if !state.rotational {
        return Closure::default();
    }
    let y = unwrapped_yaws(state);
    let (low, high) = y
        .iter()
        .flatten()
        .fold((0f64, 0f64), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    let looped = high - low >= 300_f64.to_radians();
    if !adaptive {
        return measure_graph(graph, state);
    }
    let abrupt = worst(state) > 12_f64.to_radians();
    if !looped && !abrupt {
        return Closure::default();
    }
    let hot = suspect(state, rescued);
    let checks = if looped {
        background(graph, matcher, state, &hot, cancel)
    } else {
        vec![]
    };
    progress(0.2);
    let before = measure(&checks, state);
    if cancel() || (!abrupt && (before.verified() || checks.is_empty())) {
        return before;
    }
    let n = y.len();
    let mut trial = Graph {
        coords: graph.coords,
        links: Vec::new(),
        accepted: HashMap::new(),
    };
    for l in &graph.links {
        if (!checks.is_empty() && wide(&y, l.src, l.dst))
            || (l.dst - l.src <= 30 && hot[l.src] && hot[l.dst])
        {
            continue;
        }
        trial.accepted.insert((l.src, l.dst), trial.links.len());
        trial.links.push(l.clone());
    }
    for l in &checks {
        trial.replace(
            l.src,
            l.dst,
            l.points.clone(),
            l.min_ratio,
            l.h.clone().unwrap(),
        );
    }
    for a in 0..n - 1 {
        if a % 10 == 0 {
            progress(0.2 + 0.55 * a as f64 / n as f64);
        }
        if cancel() {
            return before;
        }
        if !hot[a] || !hot[a + 1] {
            continue;
        }
        if !matcher.attempt(&mut trial, a, a + 1, Method::Dis) {
            if let Some(l) = graph.links.iter().find(|l| l.src == a && l.dst == a + 1) {
                trial.replace(
                    a,
                    a + 1,
                    l.points.clone(),
                    l.min_ratio,
                    l.h.clone().unwrap(),
                );
            }
        }
        if a % 5 == 0 {
            for step in [5, 10, 15, 30] {
                if a + step < n && hot[a..=a + step].iter().all(|&x| x) {
                    bridge(&mut trial, matcher, a, a + step, cancel);
                }
            }
        }
    }
    let anchor = state.poses.iter().position(Option::is_some).unwrap_or(0);
    let mut next = fit_path(&mut trial, n, anchor, cancel, &mut |i, _, _, _, _| {
        progress(0.75 + 0.24 * i as f64 / OPTIMIZATION_STEPS as f64)
    });
    if cancel()
        || !next.rotational
        || state
            .poses
            .iter()
            .zip(&next.poses)
            .any(|(a, b)| a.is_some() && b.is_none())
    {
        return before;
    }
    refine(&mut next, &mut trial, &checks, anchor, cancel);
    let after = measure(&checks, &next);
    let improved = after.error.unwrap_or(1.) < before.error.unwrap_or(1.);
    let smoother = worst(&next) < worst(state) * 0.8;
    if std::env::var_os("RESTFRAME_SOLVER_STATS").is_some() {
        for l in &checks {
            eprintln!(
                "Match {} -> {}: {:?}",
                l.src,
                l.dst,
                measure(std::slice::from_ref(l), &next).error
            );
        }
        eprintln!(
            "Repair {} frames, closure {:?} -> {:?}, max step {:.2} -> {:.2}",
            hot.iter().filter(|&&v| v).count(),
            before,
            after,
            worst(state).to_degrees(),
            worst(&next).to_degrees()
        );
    }
    if (improved && worst(&next) <= worst(state).max(5_f64.to_radians()))
        || (abrupt && smoother && after.error.unwrap_or(1.) <= before.error.unwrap_or(1.))
    {
        *graph = trial;
        *state = next;
        after
    } else {
        before
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordinary_pan_and_optical_zoom_are_left_alone() {
        let frames = vec![None; 90];
        let mut matcher = Matcher::new(&frames, None);
        for zoom in [0.0, 0.01] {
            let mut state = State {
                poses: (0..frames.len())
                    .map(|i| Some(geometry::rotate([0., i as f64 * 0.025, 0.])))
                    .collect(),
                zoom: (0..frames.len()).map(|i| 1. + i as f64 * zoom).collect(),
                focal: 0.9,
                rotational: true,
            };
            let mut graph = Graph {
                coords: Coordinates::new((640, 360), 1.),
                links: vec![],
                accepted: HashMap::new(),
            };
            let before = state.clone();
            let result = review(
                &mut graph,
                &mut state,
                &mut matcher,
                &vec![true; frames.len()],
                true,
                &|| false,
                &|_| panic!("unnecessary repair"),
            );
            assert_eq!(result, Closure::default());
            assert_eq!(state.poses, before.poses);
            assert_eq!(state.zoom, before.zoom);
        }
    }

    #[test]
    fn sustained_rescues_repair_a_whole_interval() {
        let state = State {
            poses: vec![Some(Mat3::IDENTITY); 100],
            zoom: vec![1.; 100],
            focal: 1.,
            rotational: true,
        };
        let mut rescued = vec![false; 100];
        for i in [4, 40, 42, 44, 46, 48, 50, 99] {
            rescued[i] = true;
        }
        let marked = suspect(&state, &rescued);
        assert!(marked[30..60].iter().all(|&x| x));
        assert!(!marked[4] && !marked[99]);
    }
}
