//! Rust port of incoai/splash runtime/model/{VerifyBudget,StepCosts} at 2589261.
//! The Windows path uses the 4/6/8-row Ada graph classes, one lane, no forced lookup
//! rows. A draft guess affects scheduling only. The target always verifies its token.
//! Apache-2.0. See LICENSE-Splash and NOTICE.md.
use serde_json::{Value, json};
use std::{collections::VecDeque, ffi::c_void};
// Splash stores both its prior and the fit between updates in float. Carrying
// extra precision through a cap can change the active constraints at the next
// damped Newton iteration. Use f64 only inside each fit, as upstream does.
const PRIOR: [f64; 8] = [
    0.7f32 as f64,
    0.,
    -0.35f32 as f64,
    -0.8f32 as f64,
    -0.75,
    -0.75,
    -0.85f32 as f64,
    -0.45f32 as f64,
];
const LABELS: usize = 4096;
const REFIT: u64 = 64;
const PRECISION: [f64; 8] = [50., 4., 4., 4., 4., 4., 4., 4.];
#[repr(C)]
#[derive(Default)]
pub struct Round {
    rows: i32,
    emitted: i32,
    sample: i32,
    parent: [i32; 8],
    tokens: [i32; 8],
    choices: [i32; 8],
    probability: [f32; 8],
    cap: [f32; 8],
    chance: [f32; 8],
    milliseconds: f64,
}
#[repr(C)]
pub struct Fit {
    pub theta: [f32; 8],
    pub rows: i32,
    pub enabled: i32,
    pub min_current: i32,
    pub floor: f32,
    // Per-class prices for 2, 4, 6, 8 rows, or zero for CostLine's threshold.
    pub prices: [f32; 4],
}
#[derive(Clone, Copy)]
struct Label {
    b: usize,
    x: f64,
    hit: bool,
    limit: f64,
}
fn odds(p: f64) -> f64 {
    let p = p.clamp(1e-6, 1. - 1e-6);
    (p / (1. - p)).ln()
}
struct Acceptance {
    theta: [f64; 8],
    data: VecDeque<Label>,
}
impl Default for Acceptance {
    fn default() -> Self {
        Self {
            theta: PRIOR,
            data: VecDeque::with_capacity(LABELS),
        }
    }
}
impl Acceptance {
    fn record(&mut self, r: &Round) {
        // Label only siblings whose parent lies on the actual target walk.
        let mut place = [usize::MAX; 8];
        place[0] = 0;
        for i in 1..r.rows as usize {
            let parent = r.parent[i] as usize;
            if parent >= i {
                continue;
            }
            let depth = place[parent];
            if depth >= r.emitted as usize || depth >= 7 {
                continue;
            }
            let hit = r.tokens[i] == r.choices[depth];
            if hit {
                place[i] = depth + 1;
            }
            let (prob, cap) = (r.probability[i] as f64, r.cap[i] as f64);
            if !(0.0..=1.0).contains(&prob) || !(0.0..=1.0).contains(&cap) {
                continue;
            }
            if self.data.len() == LABELS {
                self.data.pop_front();
            }
            self.data.push_back(Label {
                b: depth + 1,
                x: odds(prob) as f32 as f64,
                hit,
                limit: if cap < 1. { odds(cap) } else { f64::INFINITY },
            });
        }
    }
    fn loss(&self, a: &[f64; 8]) -> f64 {
        let mut v = 0.;
        for l in &self.data {
            let score = (a[0] * l.x + a[l.b]).min(l.limit);
            let z = if l.hit { -score } else { score };
            v += z.max(0.) + (-z.abs()).exp().ln_1p();
        }
        for i in 0..8 {
            v += 0.5 * PRECISION[i] * (a[i] - PRIOR[i]).powi(2);
        }
        v
    }
    fn refit(&mut self) {
        if self.data.is_empty() {
            return;
        }
        let mut a = self.theta;
        let mut loss = self.loss(&a);
        for _ in 0..16 {
            // The only non-diagonal terms couple the slope to the seven intercepts.
            // Solve the same positive-definite Newton system by Schur complement.
            let mut diag = PRECISION;
            let mut cross = [0.; 8];
            let mut g: [f64; 8] = std::array::from_fn(|i| PRECISION[i] * (a[i] - PRIOR[i]));
            for l in &self.data {
                let z = a[0] * l.x + a[l.b];
                if z > l.limit {
                    continue;
                }
                let p = 1. / (1. + (-z).exp());
                let w = p * (1. - p);
                let d = p - f64::from(l.hit);
                g[0] += d * l.x;
                g[l.b] += d;
                diag[0] += w * l.x * l.x;
                diag[l.b] += w;
                cross[l.b] += w * l.x;
            }
            for j in 1..8 {
                g[0] -= cross[j] * g[j] / diag[j];
                diag[0] -= cross[j] * cross[j] / diag[j];
            }
            let slope = g[0] / diag[0];
            let step: [f64; 8] = std::array::from_fn(|i| (g[i] - cross[i] * slope) / diag[i]);
            let mut scale = 1.;
            let mut moved = false;
            for _ in 0..30 {
                let next = std::array::from_fn(|i| a[i] - step[i] * scale);
                let value = self.loss(&next);
                if value <= loss {
                    a = next;
                    loss = value;
                    moved = true;
                    break;
                }
                scale *= 0.5;
            }
            if !moved || step.iter().all(|d| d.abs() * scale < 1e-9) {
                break;
            }
        }
        self.theta = a.map(|x| x as f32 as f64);
    }
}
#[derive(Default)]
struct Cost {
    weight: f64,
    rows: f64,
    rows2: f64,
    ms: f64,
    cross: f64,
    tokens: f64,
    count: u64,
    class_weight: [f64; 4],
    class_ms: [f64; 4],
}
impl Cost {
    fn seed(rows: f64) -> f64 {
        if rows <= 2. {
            0.60 + (rows - 1.) * 0.09
        } else if rows <= 4. {
            0.69 + (rows - 2.) * 0.08
        } else {
            0.85 + (rows - 4.) * 0.0375
        }
    }
    fn line(&self) -> (f64, f64) {
        let r = self.rows / self.weight;
        let t = self.ms / self.weight;
        let spread = (self.rows2 / self.weight - r * r).max(0.);
        let cov = self.cross / self.weight - r * t;
        let prior = (0.4 / 7.) * t / Self::seed(r.round());
        let slope = ((self.weight * cov + 5. * prior) / (self.weight * spread + 5.)).max(0.);
        (t - slope * r, slope)
    }
    fn observe(&mut self, r: &Round) {
        let n = r.rows as f64;
        let mut ms = r.milliseconds;
        if self.weight > 0. {
            let (a, b) = self.line();
            ms = ms.min(2. * (a + b * n).max(self.ms / self.weight));
        }
        for i in 0..4 {
            self.class_weight[i] *= 0.97;
            self.class_ms[i] *= 0.97;
        }
        if r.rows % 2 == 0 {
            let index = r.rows as usize / 2 - 1;
            self.class_weight[index] += 1.;
            self.class_ms[index] += ms;
        }
        self.weight = self.weight * 0.97 + 1.;
        self.rows = self.rows * 0.97 + n;
        self.rows2 = self.rows2 * 0.97 + n * n;
        self.ms = self.ms * 0.97 + ms;
        self.cross = self.cross * 0.97 + n * ms;
        self.tokens = self.tokens * 0.97 + r.emitted as f64;
        self.count += 1;
    }
    // Single-lane adaptation of StepCosts::price. A class starts on the
    // regularised CostLine. Give real observations increasing weight, and
    // let them expire when the history length or the workload changes.
    fn prices(&self, scale: f32) -> [f32; 4] {
        if self.weight == 0. {
            return [0.; 4];
        }
        let (a, b) = self.line();
        let mean = self.ms / self.weight;
        let mut result = [0.; 4];
        let mut last = 0.;
        for (i, price) in result.iter_mut().enumerate() {
            let predicted = (a + b * 2. * (i + 1) as f64).max(0.3 * mean);
            let estimate = (self.class_ms[i] + 8. * predicted) / (self.class_weight[i] + 8.);
            let adjusted = (mean + (estimate - mean) * scale as f64).max(0.2 * mean);
            *price = adjusted.max(last) as f32;
            last = *price as f64;
        }
        result
    }
    fn floor(&self) -> f64 {
        if self.count % 32 == 31 {
            return 0.;
        }
        if self.weight == 0. {
            return (0.4 / 7.) / 0.60;
        }
        self.line().1.min(self.ms / self.rows) * self.tokens / self.ms
    }
}
pub struct Budget {
    lanes: [Acceptance; 2],
    last_rows: [i32; 2],
    observed: [u64; 2],
    emitted: u64,
    dirty: [bool; 2],
    cost: Cost,
    hist: [u64; 9],
    enabled: bool,
    min: i32,
    current: bool,
    table: bool,
    scale: f32,
    refits: u64,
}
impl Budget {
    pub fn new(enabled: bool, min: i32, current: bool, scale: f32, table: bool) -> Self {
        Self {
            lanes: Default::default(),
            last_rows: [8; 2],
            observed: [0; 2],
            emitted: 0,
            dirty: [false; 2],
            cost: Cost::default(),
            hist: [0; 9],
            enabled,
            min,
            current,
            table,
            scale,
            refits: 0,
        }
    }
    pub fn initial(&self) -> Fit {
        Fit {
            theta: PRIOR.map(|v| v as f32),
            rows: 8,
            enabled: self.enabled as i32,
            min_current: if self.current { self.min } else { 0 },
            floor: self.cost.floor() as f32 * self.scale,
            prices: [0.; 4],
        }
    }
    fn observe(&mut self, r: &Round, next: &mut Fit) {
        let sampler = usize::from(r.sample != 0);
        // A sampled draw cannot select its own verification budget. Greedy
        // proposals may use their calibrated scores immediately.
        next.min_current = if self.current && sampler == 0 {
            self.min
        } else {
            0
        };
        if r.rows == 0 {
            next.theta = self.lanes[sampler].theta.map(|v| v as f32);
            next.rows = self.last_rows[sampler];
            return;
        }
        if !(2..=8).contains(&r.rows)
            || !(1..=r.rows).contains(&r.emitted)
            || !r.milliseconds.is_finite()
            || r.milliseconds <= 0.
        {
            return;
        }
        self.hist[r.rows as usize] += 1;
        self.cost.observe(r);
        self.emitted += r.emitted as u64;
        self.observed[sampler] += 1;
        self.lanes[sampler].record(r);
        self.dirty[sampler] = true;
        if self.cost.count.is_multiple_of(REFIT) {
            for (l, dirty) in self.lanes.iter_mut().zip(&mut self.dirty) {
                if *dirty {
                    l.refit();
                    *dirty = false;
                }
            }
            self.refits += 1;
        }
        next.theta = self.lanes[sampler].theta.map(|v| v as f32);
        let floor = self.cost.floor() as f32 * self.scale;
        next.floor = floor;
        if self.table {
            next.prices = self.cost.prices(self.scale);
        }
        let passed = 1 + r.chance[1..r.rows as usize]
            .iter()
            .filter(|&&p| p >= floor)
            .count() as i32;
        // Keep the CUDA graph hot within a class. Explore the full draft when
        // every offered row has positive value, and periodically on poor runs.
        next.rows = if floor <= 0. || passed == r.rows {
            8
        } else if passed <= 4 {
            4
        } else if passed <= 6 {
            6
        } else {
            8
        };
        next.rows = next.rows.max(self.min);
        self.last_rows[sampler] = next.rows;
    }
    pub fn stats(&self) -> Value {
        json!({"enabled":self.enabled,"cycles":self.cost.count,"refits":self.refits,"histogram":self.hist,
        "floor":self.cost.floor(),"greedy":self.lanes[0].theta,"sampled":self.lanes[1].theta,
        "per_mode":self.observed,"emitted_on_paths":self.emitted,"lagged_rows":self.last_rows,
        "decision":if self.table{"step_table"}else if self.current{"current"}else{"lagged"},
        "sampled_decision":"lagged","minimum":self.min,"scale":self.scale,
        "class_ms":self.cost.prices(1.),
        "step_cost_ms": (self.cost.weight>0.).then(|| self.cost.line()),
        "labels":[self.lanes[0].data.len(),self.lanes[1].data.len()]})
    }
}
pub unsafe extern "C" fn observe(ptr: *mut c_void, r: *const Round, fit: *mut Fit) {
    // SAFETY: synchronous calls on the same worker; the Box outlives splash_close.
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        (&mut *ptr.cast::<Budget>()).observe(&*r, &mut *fit)
    }));
}
#[cfg(test)]
mod tests {
    use super::*;
    fn sample() -> Round {
        Round {
            rows: 4,
            emitted: 2,
            probability: [1., 0.6, 0.4, 0.8, 0., 0., 0., 0.],
            cap: [1.; 8],
            tokens: [10, 8, 7, 6, 0, 0, 0, 0],
            parent: [-1, 0, 0, 2, 0, 0, 0, 0],
            choices: [8, 4, 0, 0, 0, 0, 0, 0],
            milliseconds: 5.,
            ..Default::default()
        }
    }
    #[test]
    fn branches() {
        let mut a = Acceptance::default();
        a.record(&sample());
        assert_eq!(a.data.len(), 2);
        assert!(a.data[0].hit);
        assert!(!a.data[1].hit);
    }
    #[test]
    fn map_descends() {
        let mut a = Acceptance::default();
        for _ in 0..80 {
            a.record(&sample())
        }
        let before = a.loss(&PRIOR);
        a.refit();
        assert!(a.loss(&a.theta) < before);
        assert!(a.theta[0] > PRIOR[0]);
    }
    #[test]
    fn exploration() {
        let mut b = Budget::new(true, 4, false, 1.0, false);
        let mut f = b.initial();
        for _ in 0..31 {
            b.observe(&sample(), &mut f);
        }
        assert_eq!(f.rows, 8);
        for _ in 31..64 {
            b.observe(&sample(), &mut f);
        }
        assert_eq!(b.refits, 1);
        assert_eq!(b.lanes[1].theta, PRIOR);
    }
    #[test]
    fn matches_unmodified_splash_reference() {
        // Reference values from the original Splash C++ implementation.
        let mut b = Budget::new(true, 4, true, 1.0, true);
        let mut next = b.initial();
        for n in 0..192 {
            let rows = 4 + 2 * (n % 3);
            b.observe(
                &Round {
                    rows,
                    emitted: 1 + n % rows,
                    sample: (n % 4 == 1) as i32,
                    milliseconds: if n % 47 == 12 {
                        100.
                    } else {
                        3. + f64::from(rows) * 0.51 + 0.02 * f64::from(n % 4)
                    },
                    tokens: [7, 11, 19, 23, 29, 31, 37, 41],
                    parent: [-1, 0, 0, 1, 1, 2, 3, 6],
                    choices: [
                        if n % 5 == 0 { 19 } else { 11 },
                        if n % 7 == 0 { 31 } else { 23 },
                        37,
                        41,
                        9,
                        0,
                        0,
                        0,
                    ],
                    cap: [1., 1., 0.25, 1., 0.25, 1., 1., 1.],
                    probability: std::array::from_fn(|i| {
                        (((n * 3 + i as i32 * 5) % 31) + 1) as f32 / 32.
                    }),
                    ..Default::default()
                },
                &mut next,
            );
        }
        for (lane, (labels, expected)) in b.lanes.iter().zip([
            (
                523,
                [
                    0.1658902913,
                    1.201115727,
                    0.9529435039,
                    1.060521483,
                    0.9486694932,
                    -0.75,
                    -0.85,
                    -0.45,
                ],
            ),
            (
                176,
                [
                    0.4095830619,
                    0.979880929,
                    0.6485011578,
                    -0.1554563344,
                    -0.2128827572,
                    -0.75,
                    -0.85,
                    -0.45,
                ],
            ),
        ]) {
            assert_eq!(lane.data.len(), labels);
            for (actual, target) in lane.theta.iter().zip(expected) {
                assert!((actual - target).abs() < 2e-6, "{actual} vs {target}");
            }
        }
        let (a, c) = b.cost.line();
        assert!((a - 3.45013699858906).abs() < 1e-10);
        assert!((c - 0.455079359349243).abs() < 1e-10);
        assert!((b.cost.floor() - 0.266011197004959).abs() < 1e-10);
    }
    #[test]
    fn sampler_and_classes() {
        assert_eq!(std::mem::size_of::<Fit>(), 64);
        assert_eq!(std::mem::size_of::<Round>(), 216);
        let mut b = Budget::new(true, 4, true, 1., true);
        let mut f = b.initial();
        for i in 0..128 {
            let n = 2 + 2 * (i % 4);
            b.observe(
                &Round {
                    rows: n,
                    emitted: 1,
                    milliseconds: 3. + 0.5 * n as f64,
                    ..Default::default()
                },
                &mut f,
            );
        }
        for (i, v) in f.prices.iter().enumerate() {
            assert!((*v - (i as f32 + 4.)).abs() < 0.1);
        }
        b.observe(
            &Round {
                sample: 1,
                ..Default::default()
            },
            &mut f,
        );
        assert_eq!(f.min_current, 0);
        b.observe(&Round::default(), &mut f);
        assert_eq!(f.min_current, 4);
    }
    #[test]
    fn saturated_ring() {
        let mut a = Acceptance::default();
        for _ in 0..3000 {
            a.record(&sample());
        }
        assert_eq!(a.data.len(), 4096);
    }
}
