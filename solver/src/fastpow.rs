const LN2_HI: f64 = 0.693_147_180_369_123_8;
const LN2_LO: f64 = 1.908_214_929_270_587_7e-10;
const LOG2_E: f64 = std::f64::consts::LOG2_E;
const ROUND: f64 = 6_755_399_441_055_744.0;
const TWO52: f64 = 4_503_599_627_370_496.0;
const SQRT2: f64 = std::f64::consts::SQRT_2;

/// Returns a^e for a >= 0 and e >= 0 without branches, to about 1e-15 relative error.
#[inline(always)]
pub fn pow(a: f64, e: f64) -> f64 {
    let scaled = a < f64::MIN_POSITIVE;
    let bits = if scaled { a * TWO52 } else { a }.to_bits();
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    let high = m > SQRT2;
    m = if high { 0.5 * m } else { m };
    let k = f64::from_bits(TWO52.to_bits() | (bits >> 52)) - (TWO52 + if scaled { 1075.0 } else { 1023.0 }) + if high { 1.0 } else { 0.0 };
    let f = (m - 1.0) / (m + 1.0);
    let f2 = f * f;
    let mut series = 1.0 / 21.0;
    for d in [19.0, 17.0, 15.0, 13.0, 11.0, 9.0, 7.0, 5.0, 3.0, 1.0] {
        series = series * f2 + 1.0 / d;
    }
    let ln_m = 2.0 * f * series;
    let z = e * (k * LN2_HI + (ln_m + k * LN2_LO));
    let zc = z.clamp(-746.0, 709.8);
    let rounded = zc * LOG2_E + ROUND;
    let n = rounded - ROUND;
    let r = (zc - n * LN2_HI) - n * LN2_LO;
    let mut poly = 1.0 / 6_227_020_800.0;
    for d in [479_001_600.0, 39_916_800.0, 3_628_800.0, 362_880.0, 40_320.0, 5_040.0, 720.0, 120.0, 24.0, 6.0, 2.0, 1.0, 1.0] {
        poly = poly * r + 1.0 / d;
    }
    let ni = rounded.to_bits() as i64 - ROUND.to_bits() as i64;
    let half = ni >> 1;
    let scale_a = f64::from_bits(((half + 1023) as u64) << 52);
    let scale_b = f64::from_bits(((ni - half + 1023) as u64) << 52);
    let value = poly * scale_a * scale_b;
    let value = if z > 709.782_712_893_384 { f64::INFINITY } else { value };
    if a == 0.0 {
        if e == 0.0 { 1.0 } else { 0.0 }
    } else {
        value
    }
}

#[inline(always)]
fn fluxes_generic(y: &[f64], pm2: &[f64], inv_dx: f64, flux: &mut [f64]) {
    for ((f, w), &e) in flux.iter_mut().zip(y.windows(2)).zip(pm2) {
        let s = (w[1] - w[0]) * inv_dx;
        *f = pow(s.abs(), e) * s;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn fluxes_avx512(y: &[f64], pm2: &[f64], inv_dx: f64, flux: &mut [f64]) {
    fluxes_generic(y, pm2, inv_dx, flux)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fluxes_avx2(y: &[f64], pm2: &[f64], inv_dx: f64, flux: &mut [f64]) {
    fluxes_generic(y, pm2, inv_dx, flux)
}

/// Writes flux[j] = |s_j|^pm2[j] s_j with s_j = (y[j+1] - y[j]) inv_dx.
pub fn fluxes(y: &[f64], pm2: &[f64], inv_dx: f64, flux: &mut [f64]) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if std::is_x86_feature_detected!("avx512dq") && std::is_x86_feature_detected!("avx512vl") {
            return fluxes_avx512(y, pm2, inv_dx, flux);
        }
        if std::is_x86_feature_detected!("avx2") {
            return fluxes_avx2(y, pm2, inv_dx, flux);
        }
    }
    fluxes_generic(y, pm2, inv_dx, flux)
}
