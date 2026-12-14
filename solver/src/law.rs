const NEWTON_ITERATIONS: usize = 60;

/// Flux laws of all grid intervals.
#[derive(Clone, Debug)]
pub struct Laws {
    pub pm2: Vec<f64>,
    pub series: Vec<(usize, Series)>,
}

/// Returns the derivative (p-1) |s|^(p-2) of the power flux.
#[inline]
pub fn power_slope(s: f64, pm2: f64) -> f64 {
    (pm2 + 1.0) * s.abs().powf(pm2)
}

/// Interval law whose flux F solves sum_k w_k |F|^(1/(p_k-1)) = |s|.
#[derive(Clone, Debug, PartialEq)]
pub struct Series {
    w: Vec<f64>,
    q: Vec<f64>,
    q_mean: f64,
    linear: bool,
}

impl Series {
    /// Builds the law from (weight, exponent) pairs; weights are normalized.
    pub fn new(parts: &[(f64, f64)]) -> Self {
        let total: f64 = parts.iter().map(|part| part.0).sum();
        let w: Vec<f64> = parts.iter().map(|part| part.0 / total).collect();
        let q: Vec<f64> = parts.iter().map(|part| 1.0 / (part.1 - 1.0)).collect();
        let q_mean = w.iter().zip(&q).map(|(w, q)| w * q).sum();
        let linear = w.iter().zip(&q).all(|(&w, &q)| w == 0.0 || q == 1.0);
        Self { w, q, q_mean, linear }
    }

    /// Returns the flux F(s) and its derivative dF/ds.
    pub fn flux(&self, s: f64) -> (f64, f64) {
        if self.linear {
            return (s, 1.0);
        }
        if s == 0.0 {
            return (0.0, 0.0);
        }
        let y = self.log_magnitude(s.abs());
        let ds_df: f64 = self.w.iter().zip(&self.q).map(|(w, q)| w * q * ((q - 1.0) * y).exp()).sum();
        (y.exp().copysign(s), 1.0 / ds_df)
    }

    pub(crate) fn log_magnitude(&self, a: f64) -> f64 {
        let ln_a = a.ln();
        if self.linear || a == 0.0 {
            return ln_a;
        }
        let mut y = ln_a / self.q_mean;
        for _ in 0..NEWTON_ITERATIONS {
            let (mut g, mut dg) = (0.0, 0.0);
            let shift = if y.abs() > 650.0 {
                self.q.iter().map(|q| q * y).fold(f64::NEG_INFINITY, f64::max)
            } else {
                0.0
            };
            for (w, q) in self.w.iter().zip(&self.q) {
                let term = w * (q * y - shift).exp();
                g += term;
                dg += q * term;
            }
            let step = (g.ln() + shift - ln_a) * (g / dg);
            y -= step;
            if step.abs() <= 4.0 * f64::EPSILON * y.abs().max(1.0) {
                break;
            }
        }
        y
    }
}
