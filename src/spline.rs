//! Monotone PCHIP curves: the equation behind every page of the `spline_quantile` codec.
//!
//! Each page stores the values of a curve at a few knots shared by all pages; a level
//! is the curve evaluated between them. Everything here is float32 arithmetic that
//! rounds after every step, in the order of the torch ops the Python decoder runs, so
//! the level values agree with it bit for bit.

use crate::error::{Error, Result};

/// Most knots a page curve can have: the encoder never places more than its levels.
pub const MAX_KNOTS: usize = 256;

/// The coordinates of a page's `num_levels` levels: `torch.linspace(-1.0, 1.0, n)`.
///
/// torch's CPU kernel fills the first half forward from -1 and the second half backward
/// from +1 with a fused multiply-add, which rounds once where a separate multiply and
/// add would round twice, so this does the same.
pub fn level_coords(num_levels: usize) -> Vec<f32> {
    if num_levels == 1 {
        return vec![0.0];
    }
    let step = (2.0f64 / (num_levels as f64 - 1.0)) as f32;
    (0..num_levels)
        .map(|i| {
            if i < num_levels / 2 {
                step.mul_add(i as f32, -1.0)
            } else {
                (-step).mul_add((num_levels - 1 - i) as f32, 1.0)
            }
        })
        .collect()
}

/// `torch.linspace(start, end, n)` in float32, with the two halves filled as above.
pub fn linspace(start: f32, end: f32, n: usize) -> Vec<f32> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![start];
    }
    let step = (end - start) / (n - 1) as f32;
    (0..n)
        .map(|i| {
            if i < n / 2 {
                step.mul_add(i as f32, start)
            } else {
                (-step).mul_add((n - 1 - i) as f32, end)
            }
        })
        .collect()
}

/// The interval holding `x`: the last knot at or before it, as `searchsorted` picks it.
fn interval_of(x_knots: &[f32], x: f32) -> usize {
    let count = x_knots.iter().filter(|&&knot| knot <= x).count();
    count.saturating_sub(1).min(x_knots.len() - 2)
}

/// One level's position between its two knots, as the four Hermite basis values that
/// combine the knot values and slopes there.
#[derive(Clone, Copy)]
struct LevelBasis {
    interval: usize,
    h00: f32,
    h10: f32,
    h01: f32,
    h11: f32,
}

/// What every page of a tensor shares about its PCHIP curve: the levels' intervals and
/// Hermite basis, and the knot gaps and weights the slopes are built from.
pub struct PageCurve {
    knots: usize,
    gaps: Vec<f32>,
    /// For each interior knot: `w1 = 2 h1 + h0` and `w2 = h1 + 2 h0`.
    w1: Vec<f32>,
    w2: Vec<f32>,
    levels: Vec<LevelBasis>,
}

impl PageCurve {
    /// Prepare the evaluation of `num_levels` levels on the curve through `x_knots`.
    pub fn new(x_knots: &[f32], num_levels: usize) -> Result<PageCurve> {
        let k = x_knots.len();
        if k == 0 || k > MAX_KNOTS {
            return Err(Error::Format(format!(
                "a page curve needs 1..={MAX_KNOTS} knots, got {k}"
            )));
        }
        if num_levels == 0 {
            return Err(Error::Format(
                "a page curve needs at least one level".into(),
            ));
        }
        if k >= 2 && x_knots.windows(2).any(|w| w[0] >= w[1]) {
            return Err(Error::Format(
                "page curve knots must be strictly increasing".into(),
            ));
        }
        let gaps: Vec<f32> = x_knots.windows(2).map(|w| w[1] - w[0]).collect();
        let (w1, w2): (Vec<f32>, Vec<f32>) = gaps
            .windows(2)
            .map(|g| {
                let (h0, h1) = (g[0], g[1]);
                (2.0 * h1 + h0, h1 + 2.0 * h0)
            })
            .unzip();
        let (first, last) = (x_knots[0], x_knots[k - 1]);
        let levels = level_coords(num_levels)
            .into_iter()
            .map(|u| {
                if k == 1 {
                    return LevelBasis {
                        interval: 0,
                        h00: 1.0,
                        h10: 0.0,
                        h01: 0.0,
                        h11: 0.0,
                    };
                }
                let x = u.clamp(first, last);
                let interval = interval_of(x_knots, x);
                let (x0, x1) = (x_knots[interval], x_knots[interval + 1]);
                let h = x1 - x0;
                let t = (x - x0) / h;
                let t2 = t * t;
                let t3 = t2 * t;
                LevelBasis {
                    interval,
                    h00: 2.0 * t3 - 3.0 * t2 + 1.0,
                    h10: (t3 - 2.0 * t2 + t) * h,
                    h01: -2.0 * t3 + 3.0 * t2,
                    h11: (t3 - t2) * h,
                }
            })
            .collect();
        Ok(PageCurve {
            knots: k,
            gaps,
            w1,
            w2,
            levels,
        })
    }

    pub fn num_levels(&self) -> usize {
        self.levels.len()
    }

    pub fn knots(&self) -> usize {
        self.knots
    }

    /// The gaps between the knots, `knots - 1` of them.
    pub fn gaps(&self) -> &[f32] {
        &self.gaps
    }

    /// The weights of the interior knots' tangents, `knots - 2` pairs: `w1 = 2 h1 + h0`
    /// and `w2 = h1 + 2 h0` over the gaps `h0`, `h1` at either side of the knot.
    pub fn tangent_weights(&self) -> (&[f32], &[f32]) {
        (&self.w1, &self.w2)
    }

    /// One level's interval and Hermite basis `(h00, h10, h01, h11)`: what combines the
    /// knot values and the slopes at the interval's two ends into the level's value.
    pub fn level_basis(&self, level: usize) -> (usize, [f32; 4]) {
        let b = &self.levels[level];
        (b.interval, [b.h00, b.h10, b.h01, b.h11])
    }

    /// The Fritsch-Carlson tangents at the knots of one page.
    ///
    /// `work` takes the secant slopes; it needs room for `knots - 1` values.
    fn slopes<'a>(&self, y: &[f32], work: &'a mut [f32]) -> Result<&'a [f32]> {
        let k = self.knots;
        if y.len() != k || work.len() < 2 * k {
            return Err(Error::Format(
                "a page's knot values do not match its curve".into(),
            ));
        }
        let (m, delta) = work[..2 * k].split_at_mut(k);
        for j in 0..k - 1 {
            delta[j] = (y[j + 1] - y[j]) / self.gaps[j];
        }
        if k == 2 {
            m[0] = delta[0];
            m[1] = delta[0];
            return Ok(&m[..k]);
        }
        for j in 1..k - 1 {
            let (d0, d1) = (delta[j - 1], delta[j]);
            // The harmonic mean only where the two secants share a sign; elsewhere the
            // tangent is zero, so the safe denominators are never the result.
            if d0 * d1 > 0.0 {
                let (w1, w2) = (self.w1[j - 1], self.w2[j - 1]);
                m[j] = (w1 + w2) / (w1 / d0 + w2 / d1);
            } else {
                m[j] = 0.0;
            }
        }
        m[0] = endpoint(self.gaps[0], self.gaps[1], delta[0], delta[1]);
        m[k - 1] = endpoint(
            self.gaps[k - 2],
            self.gaps[k - 3],
            delta[k - 2],
            delta[k - 3],
        );
        Ok(&m[..k])
    }

    /// Write the curve's level values of one page into `out`.
    ///
    /// `work` is scratch for `2 * knots` floats. A curve of a single knot is constant.
    pub fn level_values(&self, y: &[f32], work: &mut [f32], out: &mut [f32]) -> Result<()> {
        if out.len() < self.levels.len() {
            return Err(Error::Format(
                "the level buffer is too small for the curve".into(),
            ));
        }
        let out = &mut out[..self.levels.len()];
        if self.knots == 1 {
            out.fill(y[0]);
            return Ok(());
        }
        let m = self.slopes(y, work)?;
        for (level, slot) in self.levels.iter().zip(out.iter_mut()) {
            let i = level.interval;
            *slot = ((level.h00 * y[i] + level.h10 * m[i]) + level.h01 * y[i + 1])
                + level.h11 * m[i + 1];
        }
        Ok(())
    }
}

/// The one-sided shape-preserving end slope (Fritsch-Butland) of one end of a page.
fn endpoint(h_a: f32, h_b: f32, del_a: f32, del_b: f32) -> f32 {
    let d = ((2.0 * h_a + h_b) * del_a - h_a * del_b) / (h_a + h_b);
    let d = if d * del_a <= 0.0 { 0.0 } else { d };
    let opposite = del_a * del_b <= 0.0;
    if opposite && d.abs() > 3.0 * del_a.abs() {
        3.0 * del_a
    } else {
        d
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() <= 1e-6 * b.abs().max(1.0)
    }

    #[test]
    fn levels_span_minus_one_to_one_symmetrically() {
        for n in [2usize, 3, 4, 8, 16, 64, 256] {
            let grid = level_coords(n);
            assert_eq!(grid[0], -1.0);
            assert_eq!(grid[n - 1], 1.0);
            assert!(grid.windows(2).all(|w| w[0] < w[1]), "n = {n}");
            for (a, b) in grid.iter().zip(grid.iter().rev()) {
                assert!(close(*a, -b), "n = {n}: {a} vs {b}");
            }
        }
        assert_eq!(level_coords(1), vec![0.0]);
    }

    #[test]
    fn a_straight_line_through_its_knots_is_its_own_curve() {
        // Monotone data: the PCHIP interpolant of a linear function is that function.
        let knots = [-1.0f32, -0.5, 0.25, 1.0];
        let curve = PageCurve::new(&knots, 16).unwrap();
        let mut work = vec![0.0; 2 * knots.len()];
        let mut out = vec![0.0; 16];
        for (slope, offset) in [(2.0f32, 0.5), (-0.25, 1.0), (0.0, -3.0)] {
            let y: Vec<f32> = knots.iter().map(|x| slope * x + offset).collect();
            curve.level_values(&y, &mut work, &mut out).unwrap();
            for (u, value) in level_coords(16).iter().zip(&out) {
                assert!(
                    (value - (slope * u + offset)).abs() < 2e-6,
                    "{slope}x + {offset} at {u}: {value}"
                );
            }
        }
    }

    #[test]
    fn a_curve_stays_between_its_knot_values() {
        // Monotone knots give a monotone interpolant: no level overshoots the range.
        let knots = [-1.0f32, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75];
        let mut worst = 0.0f32;
        for seed in 0u64..2000 {
            let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let mut next = move || {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 33) as f32) / (1u64 << 31) as f32
            };
            let mut y: Vec<f32> = (0..8).map(|_| next()).collect();
            y.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let curve = PageCurve::new(&knots, 64).unwrap();
            let mut work = vec![0.0; 16];
            let mut out = vec![0.0; 64];
            curve.level_values(&y, &mut work, &mut out).unwrap();
            for w in out.windows(2) {
                worst = worst.max(w[0] - w[1]);
            }
        }
        assert!(worst <= 0.0, "a level rose above the next by {worst}");
    }

    #[test]
    fn the_parts_of_a_curve_combine_into_its_levels() {
        // What a backend that evaluates the curve elsewhere needs: the same parts, and they
        // add up to the levels.
        let knots = [-1.0f32, -0.5, 0.25, 1.0];
        let curve = PageCurve::new(&knots, 16).unwrap();
        assert_eq!(curve.gaps(), &[0.5, 0.75, 0.75]);
        let (w1, w2) = curve.tangent_weights();
        assert_eq!(w1.len(), 2);
        for j in 0..2 {
            let (h0, h1) = (curve.gaps()[j], curve.gaps()[j + 1]);
            assert_eq!(w1[j], 2.0 * h1 + h0);
            assert_eq!(w2[j], h1 + 2.0 * h0);
        }
        let y = [0.0f32, 1.0, 0.25, -1.0];
        let mut work = vec![0.0; 2 * knots.len()];
        let mut levels = vec![0.0; 16];
        curve.level_values(&y, &mut work, &mut levels).unwrap();
        let slopes = &work[..knots.len()];
        for (level, value) in levels.iter().enumerate() {
            let (i, [h00, h10, h01, h11]) = curve.level_basis(level);
            assert!(i < knots.len() - 1, "level {level}");
            assert_eq!(
                ((h00 * y[i] + h10 * slopes[i]) + h01 * y[i + 1]) + h11 * slopes[i + 1],
                *value
            );
        }
        // A curve of one knot has no gaps and no interior tangents, and every level is that knot.
        let single = PageCurve::new(&[0.5], 4).unwrap();
        assert!(single.gaps().is_empty());
        assert!(single.tangent_weights().0.is_empty());
        assert_eq!(single.level_basis(3), (0, [1.0, 0.0, 0.0, 0.0]));
    }

    #[test]
    fn bad_curves_are_rejected() {
        assert!(PageCurve::new(&[], 16).is_err());
        assert!(PageCurve::new(&[0.0, 0.0], 16).is_err());
        assert!(PageCurve::new(&[0.0, 1.0, 0.5], 16).is_err());
        assert!(PageCurve::new(&[0.0], 0).is_err());
    }
}
