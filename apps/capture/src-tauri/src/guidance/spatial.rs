//! Local, scale-free visual/inertial map for the standard rear camera.
//! Android fuses gyro + acceleration into attitude. Translation comes from image
//! bearings, never from twice integrating a phone accelerometer. Units are the
//! initial stereo baseline. Nothing here is a metric pose or an export prior.
use super::{
    percentile_f64, track_keypoints_bidirectional, zncc, GrayFrame, PreviewRuntimeFlags,
    TrackSummary,
};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

type Pixel = (usize, usize);
type V = [f64; 3];
const SIDE: usize = 120;
const LIMIT: usize = 144;
fn add(a: V, b: V) -> V {
    std::array::from_fn(|i| a[i] + b[i])
}
fn sub(a: V, b: V) -> V {
    std::array::from_fn(|i| a[i] - b[i])
}
fn mul(a: V, f: f64) -> V {
    a.map(|v| v * f)
}
fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn norm(a: V) -> f64 {
    dot(a, a).sqrt()
}
fn unit(a: V) -> V {
    mul(a, 1. / norm(a).max(1e-10))
}
fn distance(a: Pixel, b: Pixel) -> usize {
    a.0.abs_diff(b.0).pow(2) + a.1.abs_diff(b.1).pow(2)
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct LocalCamera {
    intrinsics: [f64; 4],
    rotation: [f64; 4],
    width: u32,
    height: u32,
    sensor: i32,
    image: i32,
    budget: u8,
    synchronized: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Default)]
#[serde(rename_all = "camelCase")]
pub struct LocalView {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    sweep: Option<DepthSweep>,
    state: String,
    // [u, v, independent saved directions, potential depth boundary]
    points: Vec<[u8; 4]>,
    path: Vec<[f32; 2]>,
    position: Option<[f32; 2]>,
    forward: Option<[f32; 2]>,
    suggestion: Option<String>,
    tier: u8,
    revisited: bool,
}

/// Low-resolution stereo pair for WebGL. Plane transfer is
/// refPixel ~ H * currentPixel + T / currentDepth in homogeneous pixel coordinates.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
struct DepthSweep {
    current: Vec<u8>,
    reference: Vec<u8>,
    transform: [V; 4],
    inverse: [f64; 2],
    support: Vec<[u8; 4]>,
}

fn sweep(
    last: &Anchor,
    cam: Camera,
    center: V,
    frame: &GrayFrame,
    hits: &[Hit],
) -> Option<DepthSweep> {
    if hits.len() < 16 {
        return None;
    }
    let depths: Vec<_> = hits
        .iter()
        .map(|h| dot(sub(h.point.xyz, center), cam.z))
        .collect();
    let median = percentile_f64(depths.clone(), 0.5);
    let offset = sub(center, last.center);
    if !(0.04..0.28).contains(&(norm(offset) / median)) {
        return None;
    }
    let lo = 0.85 / percentile_f64(depths.clone(), 0.9);
    let hi = 1.15 / percentile_f64(depths.clone(), 0.1);
    if !(lo > 0. && hi > lo && hi.is_finite()) {
        return None;
    }
    let support = hits
        .iter()
        .zip(depths)
        .filter_map(|(h, d)| {
            let level = (1. / d - lo) / (hi - lo);
            (0.0..=1.0).contains(&level).then_some([
                h.px.0 as u8,
                h.px.1 as u8,
                (level * 255.).round() as u8,
                h.point.views.len() as u8,
            ])
        })
        .collect();
    let project = |v| {
        let a = last.cam;
        let z = dot(v, a.z);
        [
            dot(v, a.x) * a.k[0] + z * a.k[2],
            dot(v, a.y) * a.k[1] + z * a.k[3],
            z,
        ]
    };
    let x = mul(cam.x, 1. / cam.k[0]);
    let y = mul(cam.y, 1. / cam.k[1]);
    let axis = sub(sub(cam.z, mul(x, cam.k[2])), mul(y, cam.k[3]));
    Some(DepthSweep {
        current: frame.luma.clone(),
        reference: last.image.luma.clone(),
        transform: [project(x), project(y), project(axis), project(offset)],
        inverse: [lo, hi],
        support,
    })
}

#[derive(Clone, Copy, Debug)]
struct Camera {
    x: V,
    y: V,
    z: V,
    k: [f64; 4],
}
impl Camera {
    fn from(input: &LocalCamera) -> Option<Self> {
        let LocalCamera {
            width,
            height,
            sensor,
            image,
            rotation: [x, y, z, w],
            intrinsics: [fx, fy, cx, cy],
            ..
        } = *input;
        if !(0.98..=1.02).contains(&(x * x + y * y + z * z + w * w))
            || width < 120
            || height < 120
            || !matches!(sensor, 0 | 90 | 180 | 270)
            || !matches!(image, 0 | 90 | 180 | 270)
        {
            return None;
        }
        // Undo the central crop and clockwise buffer rotation used by CameraLuma.
        let scale = SIDE as f64 / width.min(height) as f64;
        let (u, v) = (
            (cx - width as f64 / 2.) * scale,
            (cy - height as f64 / 2.) * scale,
        );
        let (fx, fy) = (fx * scale, fy * scale);
        if ![fx, fy].iter().all(|f| (25.0..=720.).contains(f)) || !(u.abs() < 30. && v.abs() < 30.)
        {
            return None;
        }
        let k = match image {
            90 => [fy, fx, 59.5 - v, 59.5 + u],
            180 => [fx, fy, 59.5 - u, 59.5 - v],
            270 => [fy, fx, 59.5 + v, 59.5 - u],
            _ => [fx, fy, 59.5 + u, 59.5 + v],
        };
        // Device -> world (east-like, north-like, up). Game yaw is arbitrary.
        let q = [x, y, z];
        let rotate = |a| unit(add(a, mul(cross(q, add(cross(q, a), mul(a, w))), 2.)));
        let (s, c) = ((sensor - image) as f64).to_radians().sin_cos();
        Some(Self {
            x: rotate([c, s, 0.]),
            y: rotate([s, -c, 0.]),
            z: rotate([0., 0., -1.]),
            k,
        })
    }
    fn ray(self, p: Pixel) -> V {
        let [fx, fy, cx, cy] = self.k;
        unit(add(
            self.z,
            add(
                mul(self.x, (p.0 as f64 - cx) / fx),
                mul(self.y, (p.1 as f64 - cy) / fy),
            ),
        ))
    }
    fn project(self, a: V) -> Option<[f64; 2]> {
        let z = dot(self.z, a);
        if z <= 1e-6 {
            return None;
        }
        Some([
            self.k[2] + self.k[0] * dot(self.x, a) / z,
            self.k[3] + self.k[1] * dot(self.y, a) / z,
        ])
    }
    fn error(self, a: V, p: Pixel) -> f64 {
        self.project(a).map_or(f64::INFINITY, |[x, y]| {
            (x - p.0 as f64).hypot(y - p.1 as f64)
        })
    }
}

#[derive(Clone)]
struct Landmark {
    xyz: V,
    views: Vec<V>,
}
impl Landmark {
    fn record(&mut self, center: V) {
        let dir = unit(sub(center, self.xyz));
        if self.views.len() < 3 && self.views.iter().all(|v| dot(*v, dir) < 0.99756) {
            self.views.push(dir);
        }
    }
}
#[derive(Clone)]
struct Hit {
    px: Pixel,
    point: Landmark,
}
struct Anchor {
    cam: Camera,
    center: V,
    hits: Vec<Hit>,
    image: GrayFrame,
}
struct Estimate {
    stamp: u64,
    cam: Camera,
    center: V,
    hits: Vec<Hit>,
    restart: bool,
}
#[derive(Default)]
pub(super) struct LocalMap {
    anchors: VecDeque<Anchor>,
    path: VecDeque<V>,
    estimate: Option<Estimate>,
    shutter: Option<Estimate>,
    pub(super) view: Option<LocalView>,
    tick: usize,
    throttle: u8,
}
#[derive(Clone, Copy)]
struct Pair {
    source: Pixel,
    target: Pixel,
    a: V,
    b: V,
}
fn pairs(a: Camera, b: Camera, t: &TrackSummary) -> Vec<Pair> {
    t.origins
        .iter()
        .zip(&t.points)
        .map(|(&source, &target)| Pair {
            source,
            target,
            a: a.ray(source),
            b: b.ray(target),
        })
        .collect()
}

// Closest points on rays p + u*s and q + v*t. Reject near-parallel bearings.
fn intersect(p: V, u: V, q: V, v: V) -> Option<(V, f64, f64)> {
    let cos = dot(u, v);
    let den = 1. - cos * cos;
    if den < 0.00025 {
        return None;
    }
    let d = sub(q, p);
    let s = (dot(d, u) - cos * dot(d, v)) / den;
    let t = cos * s - dot(d, v);
    Some((mul(add(add(p, mul(u, s)), add(q, mul(v, t))), 0.5), s, t))
}
fn triangulate(a: &Anchor, b: Camera, pos: V, p: Pair) -> Option<Hit> {
    let (xyz, s, t) = intersect(a.center, p.a, pos, p.b)?;
    if s <= 0.
        || t <= 0.
        || a.cam.error(sub(xyz, a.center), p.source) > 1.35
        || b.error(sub(xyz, pos), p.target) > 1.35
    {
        return None;
    }
    let mut point = Landmark { xyz, views: vec![] };
    point.record(a.center);
    Some(Hit {
        px: p.target,
        point,
    })
}

fn distributed(pixels: impl Iterator<Item = Pixel>) -> bool {
    let cells = pixels.fold(0u16, |bits, (x, y)| bits | (1 << ((y / 30) * 4 + x / 30)));
    cells.count_ones() >= 3
}

// With measured attitude each match constrains translation to an epipolar
// plane. Intersect two planes, vote on geometric agreement and check cheirality.
fn bootstrap(a: &Anchor, b: Camera, data: &[Pair]) -> Option<V> {
    let normals: Vec<_> = data
        .iter()
        .map(|p| cross(p.a, p.b))
        .filter(|v| norm(*v) > 0.022)
        .map(unit)
        .collect();
    if normals.len() < 8 {
        return None;
    }
    let mut best = (0, 0., [0.; 3]);
    for (i, &u) in normals.iter().enumerate() {
        for &v in &normals[i + 1..] {
            let d = cross(u, v);
            if norm(d) < 0.12 {
                continue;
            }
            let dir = unit(d);
            let mut count = 0;
            let mut loss = 0.;
            for p in data {
                let n = cross(dir, p.a);
                let err = dot(n, p.b).abs() * b.k[0] / norm(n).max(1e-6);
                if err < 1.45 {
                    count += 1
                }
                loss += err.min(1.45);
            }
            if count > best.0 || count == best.0 && loss < best.1 {
                best = (count, loss, dir)
            }
        }
    }
    if best.0 * 5 < data.len() * 3 {
        return None;
    }
    for sign in [1., -1.] {
        let center = add(a.center, mul(best.2, sign));
        let valid: Vec<_> = data
            .iter()
            .filter_map(|&p| triangulate(a, b, center, p))
            .collect();
        if valid.len() >= 8
            && 5 * valid.len() >= 3 * data.len()
            && distributed(valid.iter().map(|h| h.px))
        {
            return Some(center);
        }
    }
    None
}

fn correspondences<'a>(anchor: &'a Anchor, data: &[Pair]) -> Vec<(&'a Landmark, Pair)> {
    let mut linked = Vec::new();
    for &p in data {
        if let Some(h) = anchor.hits.iter().find(|h| h.px == p.source) {
            linked.push((&h.point, p))
        }
    }
    linked
}

// Known attitude PnP: intersect back-projected landmark rays with two-point
// consensus, then minimize orthogonal distance over the inliers.
fn locate(camera: Camera, known: &[(&Landmark, Pair)]) -> Option<(V, usize)> {
    if known.len() < 5 {
        return None;
    }
    let mut best = (0, f64::INFINITY, [0.; 3]);
    for (i, (pt, u)) in known.iter().enumerate() {
        for (other, v) in &known[i + 1..] {
            if distance(u.target, v.target) < 225 {
                continue;
            }
            let Some((c, s, t)) = intersect(pt.xyz, mul(u.b, -1.), other.xyz, mul(v.b, -1.)) else {
                continue;
            };
            if s <= 0. || t <= 0. {
                continue;
            }
            let mut votes = 0;
            let mut loss = 0.;
            for (lm, p) in known {
                let e = camera.error(sub(lm.xyz, c), p.target);
                if e < 2.1 {
                    votes += 1
                }
                loss += e.min(2.1);
            }
            if votes > best.0 || votes == best.0 && loss < best.1 {
                best = (votes, loss, c)
            }
        }
    }
    if best.0 < 5 || best.0 * 2 < known.len() {
        return None;
    }
    let mut c = best.2;
    for _ in 0..2 {
        let mut rows = [[0.; 3]; 3];
        let mut rhs = [0.; 3];
        for (lm, p) in known {
            let d = sub(lm.xyz, c);
            if camera.error(d, p.target) > 2.1 {
                continue;
            }
            let weight = 1. / dot(d, d).max(0.01);
            for i in 0..3 {
                let mut axis = [0.; 3];
                axis[i] = 1.;
                let row = mul(sub(axis, mul(p.b, p.b[i])), weight);
                rows[i] = add(rows[i], row);
                rhs[i] += dot(row, lm.xyz);
            }
        }
        let det = dot(rows[0], cross(rows[1], rows[2]));
        if det.abs() < 1e-14 {
            return None;
        }
        c = std::array::from_fn(|i| dot(rhs, cross(rows[(i + 1) % 3], rows[(i + 2) % 3])) / det);
    }
    let inliers: Vec<_> = known
        .iter()
        .filter(|(lm, p)| camera.error(sub(lm.xyz, c), p.target) < 2.1)
        .collect();
    (inliers.len() >= 5
        && inliers.len() * 2 >= known.len()
        && distributed(inliers.iter().map(|(_, p)| p.target)))
    .then_some((c, inliers.len()))
}

// Search along the epipolar segment in inverse depth, not the full image.
// Repetitive patterns and inconsistent reverse matches must stay unpainted.
fn stereo(
    a: &GrayFrame,
    b: &GrayFrame,
    ca: Camera,
    cb: Camera,
    baseline: V,
    p: Pixel,
    range: [f64; 2],
) -> Option<Pixel> {
    let r = ca.ray(p);
    let near = cb.project(sub(mul(r, range[0]), baseline))?;
    let far = cb.project(sub(mul(r, range[1]), baseline))?;
    let n = ((near[0] - far[0]).hypot(near[1] - far[1]) * 1.4)
        .ceil()
        .min(52.) as usize;
    if n < 3 {
        return None;
    }
    let mut scores = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let f = i as f64 / n as f64;
        let x = (near[0] + (far[0] - near[0]) * f).round() as usize;
        let y = (near[1] + (far[1] - near[1]) * f).round() as usize;
        if !(4..116).contains(&x)
            || !(4..116).contains(&y)
            || scores.last().is_some_and(|&(p, _)| p == (x, y))
        {
            continue;
        }
        scores.push(((x, y), zncc(a, p.0, p.1, b, x, y)));
    }
    let &(q, score) = scores.iter().max_by(|a, b| a.1.total_cmp(&b.1))?;
    if score < 0.82
        || scores
            .iter()
            .any(|&(other, v)| distance(q, other) > 4 && score - v < 0.07)
    {
        return None;
    }
    Some(q)
}
fn fill_depth(
    a: &Anchor,
    cam: Camera,
    center: V,
    frame: &GrayFrame,
    hits: &mut Vec<Hit>,
    tier: u8,
) {
    if tier < 2 || hits.len() < 8 {
        return;
    }
    let baseline = sub(center, a.center);
    let depths: Vec<_> = hits
        .iter()
        .map(|h| norm(sub(h.point.xyz, a.center)))
        .collect();
    let med = percentile_f64(depths.clone(), 0.5);
    let near = percentile_f64(depths.clone(), 0.1) * 0.62;
    let far = percentile_f64(depths, 0.9) * 1.6;
    if norm(baseline) < med * 0.035 || norm(baseline) > med * 0.32 {
        return;
    }
    let stride = if tier == 2 { 10 } else { 6 };
    for y in (6..115).step_by(stride) {
        for x in (6..115).step_by(stride) {
            let source = (x, y);
            let Some(target) = stereo(&a.image, frame, a.cam, cam, baseline, source, [near, far])
            else {
                continue;
            };
            if hits.iter().any(|h| distance(h.px, target) < 9) {
                continue;
            }
            let Some(back) = stereo(
                frame,
                &a.image,
                cam,
                a.cam,
                mul(baseline, -1.),
                target,
                [near * 0.7, far * 1.3],
            ) else {
                continue;
            };
            if distance(back, source) > 1 {
                continue;
            }
            let pair = Pair {
                source,
                target,
                a: a.cam.ray(source),
                b: cam.ray(target),
            };
            if let Some(h) = triangulate(a, cam, center, pair) {
                hits.push(h)
            }
        }
    }
}

// A depth discontinuity is only evidence for a possible occluder. Never infer
// that an unseen surface exists or that a step is physically safe.
fn recommend(view: &mut LocalView, hits: &[Hit], cam: Camera, pos: V) {
    if hits.is_empty() {
        return;
    }
    let depths: Vec<_> = hits
        .iter()
        .map(|h| dot(sub(h.point.xyz, pos), cam.z))
        .collect();
    let typical = percentile_f64(depths.clone(), 0.5);
    let directions = [cam.x, mul(cam.x, -1.), mul(cam.y, -1.), cam.y];
    let mut scores = [0.; 4];
    let mut edges = [0usize; 4];
    for (idx, h) in hits.iter().enumerate() {
        let mut boundary = [0; 4];
        for (j, other) in hits.iter().enumerate() {
            let d = distance(h.px, other.px);
            if !(9..=18 * 18).contains(&d) || depths[j] < depths[idx] * 1.5 {
                continue;
            }
            let dx = other.px.0 as i32 - h.px.0 as i32;
            let dy = other.px.1 as i32 - h.px.1 as i32;
            let k = if dx.abs() > dy.abs() {
                if dx > 0 {
                    0
                } else {
                    1
                }
            } else if dy < 0 {
                2
            } else {
                3
            };
            boundary[k] += 1;
        }
        let views = h.point.views.len();
        view.points.push([
            h.px.0 as u8,
            h.px.1 as u8,
            views as u8,
            u8::from(boundary.iter().any(|&n| n >= 2)),
        ]);
        for (i, d) in directions.iter().enumerate() {
            let c = add(pos, mul(*d, typical * 0.09));
            let Some([x, y]) = cam.project(sub(h.point.xyz, c)) else {
                continue;
            };
            if !(4.0..116.).contains(&x) || !(4.0..116.).contains(&y) {
                scores[i] -= 0.45;
                continue;
            }
            let dir = unit(sub(c, h.point.xyz));
            let separation = h
                .point
                .views
                .iter()
                .map(|&v| norm(sub(v, dir)))
                .fold(1., f64::min);
            if views < 3 {
                scores[i] += (separation / 0.095).min(1.) * (3 - views) as f64
            }
            if boundary[i] >= 2 {
                scores[i] += 2.;
                edges[i] += 1
            }
        }
    }
    let best = (0..4)
        .max_by(|&i, &j| scores[i].total_cmp(&scores[j]))
        .unwrap();
    let cue = if edges[best] >= 2 {
        [
            "边缘可能有遮挡，向右换个角度看",
            "边缘可能有遮挡，向左换个角度看",
            "上方可能有遮挡，抬高手机看一看",
            "下方可能有遮挡，降低手机看一看",
        ][best]
    } else if hits.iter().filter(|h| h.point.views.len() >= 3).count() * 4 >= hits.len() * 3 {
        "这里已有多个视角，绕到物体另一侧看看"
    } else if scores[best] > 0. {
        [
            "向右小幅侧移，保留共同细节",
            "向左小幅侧移，保留共同细节",
            "抬高手机，保持同一片细节入镜",
            "降低手机，保持同一片细节入镜",
        ][best]
    } else {
        "缓慢侧移，保持前后景同时入镜"
    };
    view.suggestion = Some(cue.into());
}

fn xy(v: V) -> [f32; 2] {
    [v[0] as f32, -v[1] as f32]
}

// Match projected landmarks against the actual current image. In particular,
// do not paint through an occluder just because an old point projects here.
fn extend_tracks(last: &Anchor, frame: &GrayFrame, cam: Camera, center: V, hits: &mut Vec<Hit>) {
    let mut used = [false; SIDE * SIDE];
    for h in hits.iter() {
        used[h.px.1 * SIDE + h.px.0] = true
    }
    for h in &last.hits {
        let Some([u, v]) = cam.project(sub(h.point.xyz, center)) else {
            continue;
        };
        if !(6.0..114.).contains(&u) || !(6.0..114.).contains(&v) {
            continue;
        }
        let (x, y) = (u.round() as usize, v.round() as usize);
        if used[y * SIDE + x] {
            continue;
        }
        let mut best = (0.86, (x, y));
        let mut second = 0.;
        for j in y - 1..=y + 1 {
            for i in x - 1..=x + 1 {
                let score = zncc(&last.image, h.px.0, h.px.1, frame, i, j);
                if score > best.0 {
                    second = best.0;
                    best = (score, (i, j))
                } else if score > second {
                    second = score
                }
            }
        }
        let (i, j) = best.1;
        if best.0 > 0.86 && best.0 - second > 0.025 && !used[j * SIDE + i] {
            used[j * SIDE + i] = true;
            hits.push(Hit {
                px: (i, j),
                point: h.point.clone(),
            });
        }
        if hits.len() >= 360 {
            break;
        }
    }
}
fn relocate(anchors: &VecDeque<Anchor>, cam: Camera, image: &GrayFrame) -> Option<(V, Vec<Hit>)> {
    // A small appearance shortlist followed by bidirectional matching and PnP.
    // Never close a loop on attitude / resemblance alone.
    let old = anchors
        .iter()
        .rev()
        .skip(4)
        .filter(|k| dot(k.cam.z, cam.z) > 0.98 && dot(k.cam.x, cam.x) > 0.98 && k.hits.len() >= 10)
        .min_by_key(|k| {
            k.image
                .luma
                .iter()
                .zip(&image.luma)
                .step_by(43)
                .map(|(&x, &y)| x.abs_diff(y) as u32)
                .sum::<u32>()
        })?;
    let keys: Vec<_> = old.hits.iter().take(28).map(|h| h.px).collect();
    let track = track_keypoints_bidirectional(&old.image, &keys, image);
    let pairs = pairs(old.cam, cam, &track);
    let known = correspondences(old, &pairs);
    let (pos, n) = locate(cam, &known)?;
    if n < 10 || n * 4 < keys.len() * 3 {
        return None;
    }
    let hits = known
        .iter()
        .filter(|(lm, p)| cam.error(sub(lm.xyz, pos), p.target) < 1.6)
        .map(|(lm, p)| Hit {
            px: p.target,
            point: (*lm).clone(),
        })
        .collect::<Vec<_>>();
    (hits.len() >= 10).then_some((pos, hits))
}

impl LocalMap {
    pub(super) fn begin(&mut self) {
        self.view = None;
        self.estimate = None;
    }
    pub(super) fn reserve(&mut self) {
        self.shutter = self.estimate.take()
    }
    pub(super) fn discard(&mut self) {
        self.shutter = None
    }
    fn input(&mut self, frame: &GrayFrame, flags: &PreviewRuntimeFlags) -> Option<(Camera, u8)> {
        let data = flags.local_camera.as_ref()?;
        if flags.spatial_tracking.is_some()
            || data.budget == 0
            || frame.width != SIDE
            || frame.height != SIDE
        {
            return None;
        }
        let cam = Camera::from(data)?;
        if flags.analysis_elapsed_ms.is_some_and(|ms| ms > 115.) {
            self.throttle = 12
        }
        self.tick = self.tick.wrapping_add(1);
        let tier = if self.throttle > 0 {
            self.throttle -= 1;
            1
        } else {
            data.budget.min(3)
        };
        if !data.synchronized && flags.angular_speed_rad_s.is_some_and(|v| v > 0.22) {
            return None;
        }
        Some((cam, tier))
    }
    fn seed(&mut self, frame: &GrayFrame, cam: Camera, tier: u8, state: &str) {
        self.view = Some(LocalView {
            state: state.into(),
            tier,
            ..Default::default()
        });
        self.estimate = Some(Estimate {
            stamp: frame.t_us,
            cam,
            center: [0.; 3],
            hits: vec![],
            restart: true,
        });
    }
    pub(super) fn start(&mut self, frame: &GrayFrame, flags: &PreviewRuntimeFlags) {
        if let Some((cam, tier)) = self.input(frame, flags) {
            self.seed(frame, cam, tier, "starting")
        }
    }
    pub(super) fn observe(
        &mut self,
        reference: &GrayFrame,
        frame: &GrayFrame,
        t: &TrackSummary,
        flags: &PreviewRuntimeFlags,
    ) -> bool {
        let Some((cam, tier)) = self.input(frame, flags) else {
            return false;
        };
        let Some(last) = self
            .anchors
            .back()
            .filter(|a| a.image.t_us == reference.t_us)
        else {
            self.seed(frame, cam, tier, "starting");
            return false;
        };
        let data = pairs(last.cam, cam, t);
        let derotated: Vec<_> = data.iter().map(|p| cam.error(p.a, p.target)).collect();
        let still = data.len() >= 8 && percentile_f64(derotated, 0.7) < 1.8;
        let known = correspondences(last, &data);
        let measured = locate(cam, &known).map(|x| x.0);
        let loop_match =
            if !flags.preview_only && (measured.is_none() || tier > 1 && self.tick % 4 == 0) {
                relocate(&self.anchors, cam, frame)
            } else {
                None
            };
        let revisited = loop_match.is_some();
        let pos = loop_match.as_ref().map(|x| x.0).or(measured).or_else(|| {
            if still {
                Some(last.center)
            } else if last.hits.is_empty() {
                bootstrap(last, cam, &data)
            } else {
                None
            }
        });
        let Some(center) = pos else {
            self.seed(
                frame,
                cam,
                tier,
                if last.hits.is_empty() && t.matched_count >= 6 {
                    "baseline"
                } else {
                    "lost"
                },
            );
            return false;
        };
        let mut hits = loop_match.map(|x| x.1).unwrap_or_default();
        for (point, p) in known {
            if cam.error(sub(point.xyz, center), p.target) < 2.1
                && !hits.iter().any(|h| distance(h.px, p.target) < 4)
            {
                hits.push(Hit {
                    px: p.target,
                    point: point.clone(),
                });
            }
        }
        if tier > 1 && !revisited {
            extend_tracks(last, frame, cam, center, &mut hits)
        }
        if !still && !revisited {
            for p in data {
                if hits.iter().any(|h| distance(h.px, p.target) < 4) {
                    continue;
                }
                if let Some(hit) = triangulate(last, cam, center, p) {
                    hits.push(hit)
                }
            }
            if !flags.preview_only {
                fill_depth(last, cam, center, frame, &mut hits, tier)
            }
        }
        if hits.len() < 5 {
            self.seed(frame, cam, tier, if still { "baseline" } else { "lost" });
            return still;
        }
        hits.truncate(360);
        // Only display independently verified observations as saved views.
        let mut view = LocalView {
            state: "tracking".into(),
            path: self.path.iter().copied().map(xy).collect(),
            position: Some(xy(center)),
            forward: Some(xy(cam.z)),
            tier,
            revisited,
            ..Default::default()
        };
        if tier >= 3 && !flags.preview_only && !revisited && !still {
            view.sweep = sweep(last, cam, center, frame, &hits);
        }
        recommend(&mut view, &hits, cam, center);
        self.view = Some(view);
        self.estimate = Some(Estimate {
            stamp: frame.t_us,
            cam,
            center,
            hits,
            restart: false,
        });
        still
    }
    pub(super) fn commit(&mut self, image: &GrayFrame, keys: &mut Vec<Pixel>) {
        let Some(mut selected) = self
            .shutter
            .take()
            .filter(|s| s.stamp == image.t_us && image.width == SIDE && image.height == SIDE)
        else {
            self.anchors.clear();
            self.path.clear();
            return;
        };
        if selected.restart {
            self.anchors.clear();
            self.path.clear()
        }
        // Keep tracked landmarks in the next reference, plus fresh corners for
        // areas that just entered view. Spread tracks over the image.
        let mut cells = [0; 16];
        let mut retained = Vec::new();
        for h in &mut selected.hits {
            h.point.record(selected.center);
            let (x, y) = h.px;
            let cell = (y / 30) * 4 + x / 30;
            if cells[cell] < 2 && (5..115).contains(&x) && (5..115).contains(&y) {
                cells[cell] += 1;
                retained.push(h.px);
            }
        }
        for &px in keys.iter() {
            if retained.len() >= 48 {
                break;
            }
            let cell = (px.1 / 30) * 4 + px.0 / 30;
            if cells[cell] < 3 && retained.iter().all(|&p| distance(p, px) >= 16) {
                cells[cell] += 1;
                retained.push(px)
            }
        }
        *keys = retained;
        self.anchors.push_back(Anchor {
            cam: selected.cam,
            center: selected.center,
            hits: selected.hits,
            image: image.clone(),
        });
        self.path.push_back(selected.center);
        if self.path.len() > LIMIT {
            self.path.pop_front();
        }
        if self.anchors.len() > 32 {
            self.anchors.pop_front();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{extract_grid_keypoints, tests::synthetic_scene, CaptureGuidanceEngine};
    use super::*;

    fn flags() -> PreviewRuntimeFlags {
        PreviewRuntimeFlags {
            local_camera: Some(LocalCamera {
                width: 120,
                height: 120,
                sensor: 90,
                image: 90,
                intrinsics: [100., 100., 60., 60.],
                rotation: [0., 0., 0., 1.],
                budget: 3,
                synchronized: true,
            }),
            ..Default::default()
        }
    }
    fn scene(i: isize) -> GrayFrame {
        let mut f = synthetic_scene(120, 120, -5 * i, -10 * i);
        f.t_us = ((i + 1) * 1_000_000) as u64;
        f
    }

    #[test]
    fn coordinate_roundtrip_and_rotation_compensation() {
        let mut input = flags().local_camera.unwrap();
        input.width = 4000;
        input.height = 3000;
        input.intrinsics = [3200., 3100., 2010., 1480.];
        for degrees in [0, 90, 180, 270] {
            input.image = degrees;
            let cam = Camera::from(&input).unwrap();
            assert!(cam.error(cam.ray((35, 67)), (35, 67)) < 1e-6);
            assert!(dot(cross(cam.x, cam.y), cam.z) > 0.999);
        }
        input.rotation = [0.; 4];
        assert!(Camera::from(&input).is_none());
    }
    #[test]
    fn rotation_with_translation_and_outliers_uses_the_correct_baseline() {
        let mut input = flags().local_camera.unwrap();
        let a = Camera::from(&input).unwrap();
        let angle = 0.055f64;
        input.rotation = [0., angle.sin(), 0., angle.cos()];
        let b = Camera::from(&input).unwrap();
        let anchor = Anchor {
            cam: a,
            center: [0.; 3],
            hits: vec![],
            image: scene(0),
        };
        let mut data = Vec::new();
        for x in (20..100).step_by(12) {
            for y in (16..108).step_by(16) {
                let source = (x, y);
                let depth = 8. + ((x + y) % 11) as f64;
                let world = mul(a.ray(source), depth);
                let [u, v] = b.project(sub(world, [1., 0., 0.])).unwrap();
                let target = if data.len() % 7 == 0 {
                    (x, 110 - y)
                } else {
                    (u.round() as usize, v.round() as usize)
                };
                data.push(Pair {
                    source,
                    target,
                    a: a.ray(source),
                    b: b.ray(target),
                });
            }
        }
        let center = bootstrap(&anchor, b, &data).unwrap();
        assert!(center[0] > 0.97, "{center:?}");
    }

    #[test]
    fn unsupported_cameras_and_ar_do_not_enable_the_local_map() {
        let f = scene(0);
        let mut e = CaptureGuidanceEngine::default();
        let mut flags = flags();
        flags.spatial_tracking = Some(true);
        assert!(e.analyze_frame(f.clone(), &flags).local_view.is_none());
        flags.spatial_tracking = None;
        flags.local_camera.as_mut().unwrap().intrinsics = [0.; 4];
        assert!(e.analyze_frame(f, &flags).local_view.is_none());
    }

    #[test]
    fn relative_trajectory_recovers_depth_edges_and_counts_only_verified_angles() {
        let mut engine = CaptureGuidanceEngine::default();
        let flags = flags();
        let mut last = None;
        for i in 0..=3 {
            let f = scene(i);
            let advice = engine.analyze_frame(f.clone(), &flags);
            let view = advice.local_view.unwrap();
            if i > 0 {
                assert_eq!(view.state, "tracking", "frame {i}");
                assert!((f64::from(view.position.unwrap()[0]) - i as f64).abs() < 0.15);
                assert!(view.points.iter().all(|h| h[2] <= i as u8));
                assert_eq!(view.path.len(), i as usize);
                assert!(view.suggestion.is_some());
                if i == 1 {
                    let dense = view.sweep.as_ref().unwrap();
                    assert_eq!(dense.current.len(), 120 * 120);
                    assert!(dense.support.len() > 48);
                    let [x, y, z, offset] = dense.transform;
                    let projected = add(add(mul(x, 50.), mul(y, 60.)), add(z, mul(offset, 0.05)));
                    assert!((projected[0] / projected[2] - 55.).abs() < 0.1);
                    assert!(view.points.len() > 48);
                    assert!(view.points.iter().any(|p| p[3] == 1));
                }
            }
            engine.on_shutter_started();
            engine.on_shutter_finished(Some(f.t_us));
            engine.on_capture_committed(i.to_string(), f);
            last = Some(view);
        }
        assert!(last.unwrap().points.iter().any(|p| p[2] == 3));
        engine.on_pause_or_background();
        assert!(engine.local.anchors.is_empty());
    }
    #[test]
    fn stale_or_failed_shutters_and_missing_sensors_never_add_points() {
        let f = scene(0);
        let mut e = CaptureGuidanceEngine::default();
        assert!(e
            .analyze_frame(f.clone(), &PreviewRuntimeFlags::default())
            .local_view
            .is_none());
        e.analyze_frame(f.clone(), &flags());
        e.on_shutter_started();
        e.on_capture_failed("cancel");
        assert!(e.local.shutter.is_none());
        assert!(e.local.anchors.is_empty());
        e.analyze_frame(f, &flags());
        e.on_shutter_started();
        e.on_capture_committed("different".into(), scene(1));
        assert!(e.local.anchors.is_empty());
    }
    #[test]
    fn static_camera_cannot_seed_a_depth_map_and_latency_limits_stereo() {
        let mut map = LocalMap::default();
        let f = scene(0);
        let mut keys = extract_grid_keypoints(&f);
        let mut flags = flags();
        map.start(&f, &flags);
        map.reserve();
        map.commit(&f, &mut keys);
        flags.analysis_elapsed_ms = Some(135.);
        let track = track_keypoints_bidirectional(&f, &keys, &f);
        assert!(map.observe(&f, &f, &track, &flags));
        let view = map.view.unwrap();
        assert_eq!(view.tier, 1);
        assert_eq!(view.state, "baseline");
        assert!(view.points.is_empty() && view.position.is_none());
    }
    #[test]
    fn loop_requires_verified_landmarks_and_geometric_consensus() {
        let cam = Camera::from(flags().local_camera.as_ref().unwrap()).unwrap();
        let image = scene(1);
        let mut anchors = VecDeque::new();
        for _ in 0..6 {
            let hits = extract_grid_keypoints(&image)
                .iter()
                .map(|&px| Hit {
                    px,
                    point: Landmark {
                        xyz: mul(cam.ray(px), 8.),
                        views: vec![],
                    },
                })
                .collect();
            anchors.push_back(Anchor {
                cam,
                center: [0.; 3],
                hits,
                image: image.clone(),
            });
        }
        let (pos, hits) = relocate(&anchors, cam, &image).unwrap();
        assert!(norm(pos) < 1e-5 && hits.len() >= 10);
        let mut blank = image;
        blank.luma.fill(125);
        assert!(relocate(&anchors, cam, &blank).is_none());
    }
}
