use plap::exponent::Exponent;
use plap::fastpow;
use plap::law::Series;
use plap::similarity::{front_constant, Shape};
use plap::steady::steady_state;

#[test]
fn front_constants_match_references() {
    assert!((front_constant(3.0) - 18f64.cbrt()).abs() < 1e-12);
    for (p, c) in [(2.5, 3.350), (4.0, 2.100), (6.0, 1.718)] {
        assert!((front_constant(p) - c).abs() < 5e-4, "p = {p}");
    }
}

#[test]
fn shape_matches_closed_form_for_p3() {
    let shape = Shape::new(3.0);
    for k in 0..=2000 {
        let e = k as f64 / 1600.0;
        let g = shape.value(e);
        let exact = if e < 1.0 { (1.0 - e).powi(2) * (1.0 + e / 2.0) } else { 0.0 };
        assert!((g - exact).abs() < 1e-12, "eta = {e}: {g} vs {exact}");
    }
}

#[test]
fn series_law_inverts_and_differentiates() {
    let law = Series::new(&[(0.3, 2.5), (0.7, 9.0)]);
    for s in [-40.0, -1.0, -1e-6, 1e-9, 0.5, 3.0] {
        let (f, df) = law.flux(s);
        let back = 0.3 * f.abs().powf(1.0 / 1.5) + 0.7 * f.abs().powf(1.0 / 8.0);
        assert!((back - s.abs()).abs() < 1e-13 * s.abs().max(1.0), "s = {s}");
        let step = 1e-6 * s.abs();
        let numeric = (law.flux(s + step).0 - law.flux(s - step).0) / (2.0 * step);
        assert!((df / numeric - 1.0).abs() < 1e-6, "s = {s}: {df} vs {numeric}");
    }
    assert_eq!(law.flux(0.0), (0.0, 0.0));
}

#[test]
fn cut_cells_get_series_laws() {
    let exponent = Exponent::Piecewise { breaks: vec![0.25, 0.3037], values: vec![3.0, 6.0, 4.0] };
    let laws = exponent.laws(100);
    assert_eq!(laws.series.iter().map(|(j, _)| *j).collect::<Vec<_>>(), vec![30]);
    let expected = Series::new(&[(0.37, 6.0), (0.63, 4.0)]).flux(-2.0).0;
    assert!((laws.series[0].1.flux(-2.0).0 / expected - 1.0).abs() < 1e-12);
    assert_eq!(laws.pm2[24], 1.0);
    assert_eq!(laws.pm2[25], 4.0);
    assert_eq!(laws.pm2[31], 2.0);
}

#[test]
fn steady_state_has_constant_flux() {
    let exponent = Exponent::Piecewise { breaks: vec![0.4], values: vec![3.0, 7.0] };
    let (c, u) = steady_state(&exponent, 2.0, &[0.0, 0.4, 1.0]);
    assert!((0.4 * c.sqrt() + 0.6 * c.powf(1.0 / 6.0) - 2.0).abs() < 1e-13);
    assert!((u[0] - 2.0).abs() < 1e-15 && u[2].abs() < 1e-13);
    assert!((u[1] - (2.0 - 0.4 * c.sqrt())).abs() < 1e-13);
}

#[test]
fn fast_pow_matches_powf() {
    let mut state = 0x1234_5678_9abc_def0u64;
    for _ in 0..200_000 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let a = 10f64.powf(-30.0 + 40.0 * ((state >> 11) as f64 / (1u64 << 53) as f64));
        let e = 48.0 * ((state & 0xffff) as f64 / 65536.0);
        let exact = a.powf(e);
        if exact.is_finite() && exact > 1e-300 {
            let error = (fastpow::pow(a, e) / exact - 1.0).abs();
            assert!(error < 1e-15 * (1.0 + (e * a.ln()).abs()), "{a}^{e}");
        }
    }
    assert_eq!(fastpow::pow(0.0, 0.0), 1.0);
    assert_eq!(fastpow::pow(0.0, 1.5), 0.0);
    assert_eq!(fastpow::pow(1e300, 8.0), f64::INFINITY);
}

#[test]
fn cell_lookups_are_right_continuous_on_the_solver_grid() {
    for n in [200, 400] {
        let field = Exponent::Cells((0..n).map(|i| i as f64 + 2.0).collect());
        for i in 1..n {
            let x = i as f64 / n as f64;
            assert_eq!(field.at(x), i as f64 + 2.0, "x = {i}/{n}");
            assert_eq!(field.at(x.next_down()), i as f64 + 1.0, "x below {i}/{n}");
        }
        assert_eq!(field.at(1.0), n as f64 + 1.0);
    }
}

#[test]
fn invalid_exponents_return_errors() {
    assert!(Exponent::Cells(vec![]).validate(0).is_err());
    let empty = Exponent::Piecewise { breaks: vec![], values: vec![] };
    assert!(empty.validate(200).is_err());
}

#[test]
fn mixed_flux_is_flat_at_zero() {
    for p in [2.3, 3.0, 12.0] {
        let law = Series::new(&[(0.25, 2.0), (0.75, p)]);
        assert_eq!(law.flux(0.0), (0.0, 0.0));
        assert!(law.flux(1e-30).0 / 1e-30 < 1e-8);
    }
    let linear = Series::new(&[(0.25, 2.0), (0.75, 2.0)]);
    assert_eq!(linear.flux(0.0), (0.0, 1.0));
}

#[test]
fn thin_linear_layer_keeps_a_finite_flux() {
    let law = Series::new(&[(0.001, 2.0), (0.999, 16.0)]);
    let (flux, slope) = law.flux(1e25);
    let inverse = 0.001 * flux + 0.999 * flux.powf(1.0 / 15.0);
    assert!((inverse / 1e25 - 1.0).abs() < 1e-12);
    assert!((slope / 1e3 - 1.0).abs() < 1e-12);
}

#[test]
fn steady_profile_survives_flux_underflow() {
    let h = 1e-31;
    let (_, values) = steady_state(&Exponent::Constant(12.0), h, &[0.0, 0.5, 1.0]);
    assert!((values[1] / h - 0.5).abs() < 1e-13);
    assert_eq!(values[2], 0.0);
}

#[test]
fn subnormal_power_base_can_have_normal_result() {
    for a in [f64::MIN_POSITIVE / 4.0, f64::from_bits(1)] {
        assert!((fastpow::pow(a, 0.5) / a.sqrt() - 1.0).abs() < 1e-13);
    }
}

#[test]
fn near_linear_profiles_match_the_incomplete_beta_integral() {
    for (p, eta, expected) in [
        (2.05, 0.0295625, 0.8489238411606689),
        (2.02, 0.048625, 0.6240090418416282),
        (2.001, 0.0086875, 0.6975204123299156),
        (2.00001, 0.003, 0.1797098835534073),
    ] {
        let value = Shape::new(p).value(eta);
        assert!((value - expected).abs() < 1e-12, "p = {p}, value = {value}");
    }
}
