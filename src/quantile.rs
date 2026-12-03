//! The two curve families a page codec can use: the per-page PCHIP curve of
//! `spline_quantile` and the per-page Chebyshev series of `quantile_curve`.

use crate::error::{Error, Result};
use crate::spline::{PageCurve, level_coords};

/// The equation behind a page, evaluated at the page's levels.
pub enum LevelCurve {
    /// A monotone PCHIP curve through per-page knot values, on knots all pages share.
    Spline(PageCurve),
    /// A Chebyshev series per page in Clenshaw form, evaluated on the levels' coordinates.
    Chebyshev(Vec<f32>),
}

impl LevelCurve {
    pub fn spline(x_knots: &[f32], num_levels: usize) -> Result<LevelCurve> {
        Ok(LevelCurve::Spline(PageCurve::new(x_knots, num_levels)?))
    }

    pub fn chebyshev(num_levels: usize) -> LevelCurve {
        LevelCurve::Chebyshev(level_coords(num_levels))
    }

    pub fn num_levels(&self) -> usize {
        match self {
            LevelCurve::Spline(c) => c.num_levels(),
            LevelCurve::Chebyshev(xs) => xs.len(),
        }
    }

    /// Floats of scratch [level_values] needs for a page.
    pub fn work_len(&self) -> usize {
        match self {
            LevelCurve::Spline(c) => 2 * c.knots(),
            LevelCurve::Chebyshev(_) => 0,
        }
    }

    /// Write one page's level values into `out`, from its `params`: knot values or coefficients.
    pub fn level_values(&self, params: &[f32], work: &mut [f32], out: &mut [f32]) -> Result<()> {
        match self {
            LevelCurve::Spline(c) => c.level_values(params, work, out),
            LevelCurve::Chebyshev(xs) => {
                if out.len() < xs.len() {
                    return Err(Error::Format(
                        "the level buffer is too small for the curve".into(),
                    ));
                }
                chebyshev_levels(params, xs, &mut out[..xs.len()]);
                Ok(())
            }
        }
    }
}

/// Clenshaw's recurrence, with the roundings of the torch ops the Python decoder runs:
/// `b_k = c_k + 2x b_{k+1} - b_{k+2}`, summed from the top coefficient down.
fn chebyshev_levels(coeffs: &[f32], xs: &[f32], out: &mut [f32]) {
    match coeffs.len() {
        0 => out.fill(0.0),
        1 => out.fill(coeffs[0]),
        _ => {
            for (x, slot) in xs.iter().zip(out.iter_mut()) {
                let two_x = 2.0 * x;
                let (mut b1, mut b2) = (0.0f32, 0.0f32);
                for k in (1..coeffs.len()).rev() {
                    let b = coeffs[k] + two_x * b1 - b2;
                    b2 = b1;
                    b1 = b;
                }
                *slot = coeffs[0] + x * b1 - b2;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_chebyshev_series_evaluates_its_polynomial() {
        // T_0 = 1, T_1 = x, T_2 = 2x^2 - 1: 3 + 2x - (2x^2 - 1).
        let coeffs = [3.0f32, 2.0, -1.0];
        let xs = level_coords(16);
        let mut out = vec![0.0; 16];
        chebyshev_levels(&coeffs, &xs, &mut out);
        for (x, value) in xs.iter().zip(&out) {
            let expected = 3.0 + 2.0 * x - (2.0 * x * x - 1.0);
            assert!(
                (value - expected).abs() < 1e-5,
                "at {x}: {value} vs {expected}"
            );
        }
        let mut empty = vec![7.0; 4];
        chebyshev_levels(&[], &[0.0; 2], &mut empty);
        assert_eq!(empty, vec![0.0; 4]);
        chebyshev_levels(&[5.0], &[0.0; 2], &mut empty);
        assert_eq!(empty, vec![5.0; 4]);
    }

    #[test]
    fn both_families_fill_the_levels() {
        let spline = LevelCurve::spline(&[-1.0f32, 0.0, 1.0], 16).unwrap();
        assert_eq!(spline.num_levels(), 16);
        assert_eq!(spline.work_len(), 6);
        let mut work = vec![0.0; spline.work_len()];
        let mut out = vec![0.0; 16];
        spline
            .level_values(&[0.0, 1.0, 4.0], &mut work, &mut out)
            .unwrap();
        assert!(out.windows(2).all(|w| w[0] <= w[1]));
        assert_eq!(out[15], 4.0);

        let chebyshev = LevelCurve::chebyshev(16);
        let mut no_work: [f32; 0] = [];
        chebyshev
            .level_values(&[1.0, 2.0], &mut no_work, &mut out)
            .unwrap();
        assert_eq!(out[0], -1.0);
        assert_eq!(out[15], 3.0);
    }
}
