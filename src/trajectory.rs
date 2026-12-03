//! The depth trajectory: the weights that combine a group's basis tensors into one member.

use serde_json::Value;

use crate::container::{Entry, meta_f64_list, meta_str, meta_u64};
use crate::error::{Error, Result};

/// A basis tensor whose weight is below this is skipped, and one within this of 1 is
/// not scaled: the two thresholds `combine_basis` uses.
pub const WEIGHT_FLOOR: f64 = 1e-7;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Extrapolate {
    Clamp,
    Linear,
    Cubic,
}

impl Extrapolate {
    fn parse(name: &str) -> Result<Extrapolate> {
        Ok(match name {
            "clamp" => Extrapolate::Clamp,
            "linear" => Extrapolate::Linear,
            "cubic" => Extrapolate::Cubic,
            other => {
                return Err(Error::Unsupported(format!(
                    "the {other:?} spline extrapolation"
                )));
            }
        })
    }
}

/// The depth of a trajectory's member: its coordinate when the group records one,
/// otherwise its index.
pub fn member_depth(entry: &Entry, member: usize) -> f64 {
    match entry.meta.get("x_coords").and_then(Value::as_array) {
        Some(coords) if member < coords.len() => coords[member].as_f64().unwrap_or(member as f64),
        _ => member as f64,
    }
}

/// The weights that turn a trajectory's basis tensors into the member at depth `x`.
pub fn basis_weights_at_x(entry: &Entry, x: f64, extrapolate: Option<&str>) -> Result<Vec<f32>> {
    match meta_str(&entry.meta, "trajectory_mode", &entry.name)? {
        "spline" => spline_weights(entry, x, extrapolate),
        "chebyshev" => chebyshev_weights(entry, x),
        other => Err(Error::Unsupported(format!(
            "the {other:?} trajectory mode of {:?}",
            entry.name
        ))),
    }
}

fn spline_weights(entry: &Entry, x: f64, extrapolate: Option<&str>) -> Result<Vec<f32>> {
    // The manifest holds float32 values written out as decimals: reading them back
    // through float32 restores each one exactly.
    let x_knots: Vec<f64> = meta_f64_list(&entry.meta, "x_knots", &entry.name)?
        .into_iter()
        .map(|v| v as f32 as f64)
        .collect();
    if x_knots.is_empty() {
        return Err(Error::Format(format!(
            "trajectory {:?} lists no knots",
            entry.name
        )));
    }
    if x_knots.windows(2).any(|w| w[1] <= w[0]) {
        return Err(Error::Format(format!(
            "the knots of trajectory {:?} are not strictly increasing",
            entry.name
        )));
    }
    let mode = match extrapolate {
        Some(name) => Extrapolate::parse(name)?,
        None => match entry.meta.get("extrapolate").and_then(Value::as_str) {
            Some(name) => Extrapolate::parse(name)?,
            None => Extrapolate::Clamp,
        },
    };
    // The Python decoder builds its query from a float32 tensor: the depth is rounded to one first.
    Ok(spline_basis_row(&x_knots, x as f32 as f64, mode)
        .into_iter()
        .map(|w| w as f32)
        .collect())
}

/// The row of the natural cubic spline's evaluation matrix at `x`: the weights that
/// turn a spline's knot values into its value there.
///
/// The Python decoder solves the tridiagonal system for the knot second derivatives in
/// float32 through LAPACK; this solves it in float64. At a knot the second-derivative
/// terms vanish and both give a unit vector exactly. Between knots the weights agree
/// to the float32 rounding of the Python ones.
pub fn spline_basis_row(x_knots: &[f64], x: f64, extrapolate: Extrapolate) -> Vec<f64> {
    let k = x_knots.len();
    if k == 1 {
        return vec![1.0];
    }
    let gaps: Vec<f64> = x_knots.windows(2).map(|w| w[1] - w[0]).collect();
    let (first, last) = (x_knots[0], x_knots[k - 1]);
    let x_eff = if extrapolate == Extrapolate::Clamp {
        x.clamp(first, last)
    } else {
        x
    };
    let interval = (x_knots
        .iter()
        .filter(|&&knot| knot <= x_eff)
        .count()
        .saturating_sub(1))
    .min(k - 2);
    let (x0, x1) = (x_knots[interval], x_knots[interval + 1]);
    let h = x1 - x0;
    let a = (x1 - x_eff) / h;
    let b = (x_eff - x0) / h;
    let mut row = vec![0.0; k];
    row[interval] += a;
    row[interval + 1] += b;
    if k >= 3 {
        let c = (a * a * a - a) * h * h / 6.0;
        let d = (b * b * b - b) * h * h / 6.0;
        let m0 = second_derivative_row(&gaps, interval);
        let m1 = second_derivative_row(&gaps, interval + 1);
        for (j, slot) in row.iter_mut().enumerate() {
            *slot += c * m0[j] + d * m1[j];
        }
    }
    if extrapolate == Extrapolate::Linear {
        // Outside the knots, continue along the end tangent of the C^2 spline.
        if x < first {
            let h0 = gaps[0];
            let m1 = if k >= 3 {
                second_derivative_row(&gaps, 1)
            } else {
                vec![0.0; k]
            };
            let dx = x - first;
            row = (0..k)
                .map(|j| {
                    let value = f64::from(j == 0);
                    let slope =
                        f64::from(j == 1) / h0 - f64::from(j == 0) / h0 - (h0 / 6.0) * m1[j];
                    value + dx * slope
                })
                .collect();
        } else if x > last {
            let hn = gaps[k - 2];
            let mn = if k >= 3 {
                second_derivative_row(&gaps, k - 2)
            } else {
                vec![0.0; k]
            };
            let dx = x - last;
            row = (0..k)
                .map(|j| {
                    let value = f64::from(j == k - 1);
                    let slope = f64::from(j == k - 1) / hn - f64::from(j == k - 2) / hn
                        + (hn / 6.0) * mn[j];
                    value + dx * slope
                })
                .collect();
        }
    }
    row
}

/// Row `r` of the operator that maps a spline's knot values to the second derivatives
/// at its knots: the tridiagonal system of the natural spline, solved by the Thomas
/// algorithm for the unit vector of knot `r`.
fn second_derivative_row(gaps: &[f64], r: usize) -> Vec<f64> {
    let k = gaps.len() + 1;
    let n = k - 2;
    let mut row = vec![0.0; k];
    // Natural end conditions: the second derivative is zero at the outer knots.
    if n == 0 || r == 0 || r == k - 1 {
        return row;
    }
    let mut c_prime = vec![0.0; n];
    let mut d_prime = vec![0.0; n];
    let first_denominator = 2.0 * (gaps[0] + gaps[1]);
    c_prime[0] = gaps[1] / first_denominator;
    d_prime[0] = f64::from(r == 1) / first_denominator;
    for i in 1..n {
        let below = gaps[i];
        let diagonal = 2.0 * (gaps[i] + gaps[i + 1]);
        let above = if i < n - 1 { gaps[i + 1] } else { 0.0 };
        let denominator = diagonal - below * c_prime[i - 1];
        c_prime[i] = above / denominator;
        d_prime[i] = (f64::from(i == r - 1) - below * d_prime[i - 1]) / denominator;
    }
    let mut z = vec![0.0; n];
    z[n - 1] = d_prime[n - 1];
    for i in (0..n - 1).rev() {
        z[i] = d_prime[i] - c_prime[i] * z[i + 1];
    }
    // The row is z applied to the right-hand-side operator: each interior knot's
    // equation touches three consecutive knot values.
    for (j, slot) in row.iter_mut().enumerate() {
        let mut value = 0.0;
        if j < n {
            value += 6.0 * z[j] / gaps[j];
        }
        if j >= 1 && j - 1 < n {
            value -= 6.0 * z[j - 1] * (1.0 / gaps[j - 1] + 1.0 / gaps[j]);
        }
        if j >= 2 && j - 2 < n {
            value += 6.0 * z[j - 2] / gaps[j - 1];
        }
        *slot = value;
    }
    row
}

fn chebyshev_weights(entry: &Entry, x: f64) -> Result<Vec<f32>> {
    let (meta, name) = (&entry.meta, &entry.name);
    let degree = meta_u64(meta, "degree", name)? as usize;
    let num_layers = meta_u64(meta, "num_layers", name)?;
    let x_min = meta.get("x_min").and_then(Value::as_f64).unwrap_or(0.0);
    let x_max = meta
        .get("x_max")
        .and_then(Value::as_f64)
        .unwrap_or(num_layers.max(1) as f64 - 1.0);
    // The scalars of the torch ops are float32 too, as wrapped numbers of a float32 tensor.
    let span = (x_max - x_min) as f32;
    let x = x as f32;
    let x_norm = if num_layers <= 1 || (x_max - x_min).abs() < 1e-12 {
        0.0
    } else {
        2.0 * (x - x_min as f32) / span - 1.0
    };
    let mut weights = Vec::with_capacity(degree + 1);
    weights.push(1.0);
    if degree >= 1 {
        weights.push(x_norm);
    }
    for _ in 2..=degree {
        let prev = weights[weights.len() - 1];
        let prev2 = weights[weights.len() - 2];
        weights.push(2.0 * x_norm * prev - prev2);
    }
    Ok(weights)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn knots(n: usize) -> Vec<f64> {
        (0..n).map(|i| i as f64).collect()
    }

    #[test]
    fn a_knot_is_its_own_basis_tensor_exactly() {
        for n in [2usize, 3, 8, 47] {
            let x_knots = knots(n);
            for i in 0..n {
                for mode in [Extrapolate::Clamp, Extrapolate::Linear, Extrapolate::Cubic] {
                    let row = spline_basis_row(&x_knots, i as f64, mode);
                    assert_eq!(
                        row.iter()
                            .enumerate()
                            .filter(|(_, w)| **w != 0.0)
                            .map(|(j, _)| j)
                            .collect::<Vec<_>>(),
                        vec![i]
                    );
                    assert_eq!(row[i], 1.0);
                }
            }
        }
    }

    #[test]
    fn weights_sum_to_one_and_reproduce_a_straight_line() {
        // Interpolation weights always sum to 1, so a linear function is recovered.
        let x_knots = vec![0.0, 1.0, 2.5, 4.0, 7.0, 9.0, 12.0];
        let y: Vec<f64> = x_knots.iter().map(|x| 3.0 * x - 1.0).collect();
        for mode in [Extrapolate::Clamp, Extrapolate::Linear] {
            for x in [-3.0, -0.5, 0.0, 0.3, 2.5, 3.9, 6.999, 9.0, 11.0, 12.0, 15.0] {
                let row = spline_basis_row(&x_knots, x, mode);
                let sum: f64 = row.iter().sum();
                let value: f64 = row.iter().zip(&y).map(|(w, v)| w * v).sum();
                let clamped = if mode == Extrapolate::Clamp {
                    x.clamp(0.0, 12.0)
                } else {
                    x
                };
                assert!(
                    (sum - 1.0).abs() < 1e-12,
                    "{mode:?} at {x}: weights sum to {sum}"
                );
                assert!(
                    (value - (3.0 * clamped - 1.0)).abs() < 1e-10,
                    "{mode:?} at {x}: {value}"
                );
            }
        }
    }

    /// The textbook natural spline: second derivatives from a dense solve of the
    /// tridiagonal system, then the piecewise cubic formula.
    fn textbook_natural_spline(x_knots: &[f64], y: &[f64], x: f64) -> f64 {
        let k = x_knots.len();
        let n = k - 2;
        let mut a = vec![vec![0.0; n]; n];
        let mut rhs = vec![0.0; n];
        for i in 0..n {
            let (hi, hi1) = (x_knots[i + 1] - x_knots[i], x_knots[i + 2] - x_knots[i + 1]);
            a[i][i] = 2.0 * (hi + hi1);
            if i > 0 {
                a[i][i - 1] = hi;
            }
            if i < n - 1 {
                a[i][i + 1] = hi1;
            }
            rhs[i] = 6.0 * ((y[i + 2] - y[i + 1]) / hi1 - (y[i + 1] - y[i]) / hi);
        }
        for col in 0..n {
            let pivot = (col..n)
                .max_by(|&p, &q| a[p][col].abs().total_cmp(&a[q][col].abs()))
                .unwrap();
            a.swap(col, pivot);
            rhs.swap(col, pivot);
            for row in col + 1..n {
                let factor = a[row][col] / a[col][col];
                for c in col..n {
                    a[row][c] -= factor * a[col][c];
                }
                rhs[row] -= factor * rhs[col];
            }
        }
        let mut m = vec![0.0; k];
        for i in (0..n).rev() {
            m[i + 1] = (rhs[i] - (i + 1..n).map(|c| a[i][c] * m[c + 1]).sum::<f64>()) / a[i][i];
        }
        let interval = (0..k - 1).find(|&i| x <= x_knots[i + 1]).unwrap_or(k - 2);
        let (x0, x1) = (x_knots[interval], x_knots[interval + 1]);
        let h = x1 - x0;
        let (m0, m1) = (m[interval], m[interval + 1]);
        let (y0, y1) = (y[interval], y[interval + 1]);
        m0 * (x1 - x).powi(3) / (6.0 * h)
            + m1 * (x - x0).powi(3) / (6.0 * h)
            + (y0 / h - m0 * h / 6.0) * (x1 - x)
            + (y1 / h - m1 * h / 6.0) * (x - x0)
    }

    #[test]
    fn between_knots_the_row_is_the_natural_spline() {
        let x_knots = vec![0.0, 1.0, 2.5, 4.0, 7.0, 9.0, 12.0, 12.5, 20.0];
        let y: Vec<f64> = [3.0, -1.0, 4.0, -1.0, 5.0, -9.0, 2.0, 6.0, 5.0]
            .map(f64::from)
            .to_vec();
        for i in 0..=400 {
            let x = i as f64 / 20.0;
            let row = spline_basis_row(&x_knots, x, Extrapolate::Clamp);
            let value: f64 = row.iter().zip(&y).map(|(w, v)| w * v).sum();
            assert!(
                (value - textbook_natural_spline(&x_knots, &y, x.min(20.0))).abs() < 1e-9,
                "at {x}: {value}"
            );
        }
        let beyond = spline_basis_row(&x_knots, 99.0, Extrapolate::Clamp);
        let clamped: f64 = beyond.iter().zip(&y).map(|(w, v)| w * v).sum();
        assert!((clamped - 5.0).abs() < 1e-12);
    }

    #[test]
    fn chebyshev_weights_are_the_vandermonde_row() {
        let meta = serde_json::json!({
            "trajectory_mode": "chebyshev", "degree": 3, "num_layers": 5, "x_min": 0.0, "x_max": 4.0,
        });
        let entry = crate::container::Entry {
            name: "g".into(),
            kind: crate::container::EntryKind::Trajectory,
            codec: "hybrid".into(),
            shape: vec![5, 2],
            orig_dtype: "bfloat16".into(),
            meta,
            arrays: Default::default(),
            member_names: vec!["a".into(); 5],
        };
        let weights = chebyshev_weights(&entry, 1.0).unwrap();
        let x = 2.0 * 1.0f32 / 4.0 - 1.0;
        let expected = [1.0, x, 2.0 * x * x - 1.0, 2.0 * x * (2.0 * x * x - 1.0) - x];
        assert_eq!(weights, expected);
        assert_eq!(weights[0], 1.0);
        assert_eq!(weights[1], -0.5);
    }
}
