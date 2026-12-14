/// Self-similar solution of u_t = (|u_x|^(p-2) u_x)_x, u(t, 0) = h, u(0, x) = 0 on x > 0.
#[derive(Clone, Debug)]
pub struct SelfSimilar {
    pub p: f64,
    pub h: f64,
    pub c: f64,
    shape: Shape,
}

impl SelfSimilar {
    pub fn new(p: f64, h: f64) -> Self {
        let shape = Shape::new(p);
        Self { p, h, c: shape.front_constant(), shape }
    }

    /// Returns the front ζ(t) = c_p h^((p-2)/p) t^(1/p).
    pub fn front(&self, t: f64) -> f64 {
        self.c * self.h.powf((self.p - 2.0) / self.p) * t.powf(1.0 / self.p)
    }

    /// Returns the time at which the front reaches `zeta`.
    pub fn time_of_front(&self, zeta: f64) -> f64 {
        (zeta / (self.c * self.h.powf((self.p - 2.0) / self.p))).powf(self.p)
    }

    /// Returns u(t, x) at the given positions.
    pub fn profile(&self, t: f64, x: &[f64]) -> Vec<f64> {
        if t <= 0.0 {
            return x.iter().map(|&x| if x <= 0.0 { self.h } else { 0.0 }).collect();
        }
        let zeta = self.front(t);
        x.iter().map(|x| self.h * self.shape.value(x / zeta)).collect()
    }
}

/// Returns the front constant c_p of the self-similar solution.
pub fn front_constant(p: f64) -> f64 {
    Shape::new(p).front_constant()
}

const SEGMENTS: usize = 2048;

#[derive(Clone, Debug)]
pub struct Shape {
    upper: f64,
    c: f64,
    table: Vec<[f64; 3]>,
}

impl Shape {
    pub fn new(p: f64) -> Self {
        assert!(p.is_finite() && p > 2.0);
        let r = 1.0 / (p - 2.0);
        let upper = (8.0 / r.sqrt()).min(1.0);
        let step = 1.0 / SEGMENTS as f64;
        let density = |t: f64| {
            let x = upper * (1.0 - t.powi(4));
            4.0 * t.powi(3) * (r * (-x * x).ln_1p()).exp()
        };
        let mut table = Vec::with_capacity(SEGMENTS + 1);
        table.push([0.0; 3]);
        let mut area = 0.0;
        for i in 1..=SEGMENTS {
            let t = i as f64 * step;
            let mid = t - step * 0.5;
            let d = step * (0.6_f64).sqrt() * 0.5;
            area += step / 18.0 * (5.0 * (density(mid - d) + density(mid + d)) + 8.0 * density(mid));
            let x = upper * (1.0 - t.powi(4));
            let first = density(t);
            let second = first * (3.0 / t + 8.0 * r * upper * t.powi(3) * x / (1.0 - x * x));
            table.push([area, first, second]);
        }
        let norm = upper * area;
        let c = (((2.0 * ((p - 1.0) * r)).ln() + p.ln()) / p - (p - 2.0) / p * norm.ln()).exp();
        Self { upper, c, table }
    }

    pub fn front_constant(&self) -> f64 {
        self.c
    }

    pub fn value(&self, eta: f64) -> f64 {
        if eta <= 0.0 {
            return 1.0;
        }
        if eta >= self.upper {
            return 0.0;
        }
        let s = (1.0 - eta / self.upper).sqrt().sqrt();
        self.area(s) / self.table[SEGMENTS][0]
    }

    fn area(&self, s: f64) -> f64 {
        let step = 1.0 / SEGMENTS as f64;
        let k = ((s / step) as usize).min(SEGMENTS - 1);
        let t = s / step - k as f64;
        let ([f0, d0, a0], [f1, d1, a1]) = (self.table[k], self.table[k + 1]);
        let (t2, t3) = (t * t, t * t * t);
        let (t4, t5) = (t3 * t, t3 * t2);
        f0 * (1.0 - 10.0 * t3 + 15.0 * t4 - 6.0 * t5)
            + step * d0 * (t - 6.0 * t3 + 8.0 * t4 - 3.0 * t5)
            + step * step * a0 * 0.5 * (t2 - 3.0 * t3 + 3.0 * t4 - t5)
            + step * step * a1 * 0.5 * (t3 - 2.0 * t4 + t5)
            + step * d1 * (-4.0 * t3 + 7.0 * t4 - 3.0 * t5)
            + f1 * (10.0 * t3 - 15.0 * t4 + 6.0 * t5)
    }
}
