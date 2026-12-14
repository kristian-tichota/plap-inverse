use crate::exponent::Exponent;
use crate::law::Series;

/// Returns the flux magnitude C and the stationary solution with u(0) = h, u(1) = 0 at `x`.
pub fn steady_state(exponent: &Exponent, h: f64, x: &[f64]) -> (f64, Vec<f64>) {
    let pieces = exponent.pieces();
    let law = Series::new(&pieces);
    let log_c = law.log_magnitude(h);
    let u = x
        .iter()
        .map(|&x| {
            if x >= 1.0 {
                return 0.0;
            }
            let mut drop = 0.0;
            let mut start = 0.0;
            for &(length, p) in &pieces {
                if start >= x {
                    break;
                }
                drop += ((start + length).min(x) - start) * (log_c / (p - 1.0)).exp();
                start += length;
            }
            h - drop
        })
        .collect();
    (log_c.exp(), u)
}
