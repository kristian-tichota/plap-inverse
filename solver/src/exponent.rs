use crate::law::{Laws, Series};

const SNAP: f64 = 1e-12;

/// Exponent field p(x) on (0, 1).
#[derive(Clone, Debug, PartialEq)]
pub enum Exponent {
    Constant(f64),
    /// Value `values[k]` on the k-th piece between consecutive `breaks`.
    Piecewise { breaks: Vec<f64>, values: Vec<f64> },
    /// One value per grid interval.
    Cells(Vec<f64>),
}

impl Exponent {
    /// Checks p >= 2 everywhere and the consistency with a grid of `cells` intervals.
    pub fn validate(&self, cells: usize) -> Result<(), String> {
        let values: &[f64] = match self {
            Exponent::Constant(p) => std::slice::from_ref(p),
            Exponent::Piecewise { breaks, values } => {
                if values.len() != breaks.len() + 1 {
                    return Err(format!("{} breaks need {} values", breaks.len(), breaks.len() + 1));
                }
                let mut previous = 0.0;
                for &b in breaks {
                    if !(b > previous && b < 1.0) {
                        return Err(format!("breaks must increase strictly inside (0, 1): {breaks:?}"));
                    }
                    previous = b;
                }
                values
            }
            Exponent::Cells(values) => {
                if values.is_empty() {
                    return Err("at least one cell exponent is needed".into());
                }
                if values.len() != cells {
                    return Err(format!("{} cell exponents for {cells} cells", values.len()));
                }
                values
            }
        };
        match values.iter().find(|p| !(p.is_finite() && **p >= 2.0)) {
            Some(p) => Err(format!("exponent {p} is not finite and at least 2")),
            None => Ok(()),
        }
    }

    pub fn at_origin(&self) -> f64 {
        match self {
            Exponent::Constant(p) => *p,
            Exponent::Piecewise { values, .. } | Exponent::Cells(values) => values[0],
        }
    }

    pub fn at(&self, x: f64) -> f64 {
        match self {
            Exponent::Constant(p) => *p,
            Exponent::Piecewise { breaks, values } => values[breaks.partition_point(|&b| b <= x)],
            Exponent::Cells(values) => {
                let n = values.len();
                let k = ((x * n as f64) as usize).min(n - 1);
                if k > 0 && x < k as f64 / n as f64 {
                    values[k - 1]
                } else if k + 1 < n && x >= (k + 1) as f64 / n as f64 {
                    values[k + 1]
                } else {
                    values[k]
                }
            }
        }
    }

    /// Returns the largest x such that p is constant on (0, x).
    pub fn uniform_until(&self) -> f64 {
        match self {
            Exponent::Constant(_) => 1.0,
            Exponent::Piecewise { breaks, values } => values
                .iter()
                .position(|&p| p != values[0])
                .map_or(1.0, |k| breaks[k - 1]),
            Exponent::Cells(values) => values
                .iter()
                .position(|&p| p != values[0])
                .map_or(1.0, |k| k as f64 / values.len() as f64),
        }
    }

    /// Returns the pieces of constant p as (length, p), from x = 0 to x = 1.
    pub fn pieces(&self) -> Vec<(f64, f64)> {
        match self {
            Exponent::Constant(p) => vec![(1.0, *p)],
            Exponent::Piecewise { breaks, values } => {
                let edges = piece_edges(breaks);
                values.iter().enumerate().map(|(k, &p)| (edges[k + 1] - edges[k], p)).collect()
            }
            Exponent::Cells(values) => {
                let dx = 1.0 / values.len() as f64;
                values.iter().map(|&p| (dx, p)).collect()
            }
        }
    }

    /// Returns the flux law of each of `cells` uniform intervals.
    pub fn laws(&self, cells: usize) -> Laws {
        match self {
            Exponent::Constant(p) => Laws { pm2: vec![p - 2.0; cells], series: Vec::new() },
            Exponent::Cells(values) => Laws { pm2: values.iter().map(|p| p - 2.0).collect(), series: Vec::new() },
            Exponent::Piecewise { breaks, values } => piecewise_laws(breaks, values, cells),
        }
    }
}

fn piece_edges(breaks: &[f64]) -> Vec<f64> {
    std::iter::once(0.0).chain(breaks.iter().copied()).chain(std::iter::once(1.0)).collect()
}

fn piecewise_laws(breaks: &[f64], values: &[f64], cells: usize) -> Laws {
    let edges = piece_edges(breaks);
    let n = cells as f64;
    let mut pm2 = Vec::with_capacity(cells);
    let mut series = Vec::new();
    let mut first = 0;
    for j in 0..cells {
        let (a, b) = (j as f64 / n, (j + 1) as f64 / n);
        while edges[first + 1] <= a {
            first += 1;
        }
        let mut parts: Vec<(f64, f64)> = Vec::new();
        let mut k = first;
        while k < values.len() && edges[k] < b {
            let weight = (b.min(edges[k + 1]) - a.max(edges[k])) * n;
            if weight > SNAP {
                match parts.last_mut() {
                    Some(last) if last.1 == values[k] => last.0 += weight,
                    _ => parts.push((weight, values[k])),
                }
            }
            k += 1;
        }
        pm2.push(parts[0].1 - 2.0);
        if parts.len() > 1 {
            series.push((j, Series::new(&parts)));
        }
    }
    Laws { pm2, series }
}
