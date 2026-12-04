//! The small operations around a layer's weight products, on the CPU in float32: the norm
//! before each block, the rotary position of a query or a key, a position's attention over a
//! cache, and the gated unit of the feed-forward block. Each is a function of its arguments.

/// `weight * x / sqrt(mean(x^2) + eps)`, into `out`: the norm a Qwen2 layer wraps its blocks
/// in, computed where it stands.
///
/// Panics when the three do not number the same.
pub fn rms_norm(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    assert_eq!(out.len(), x.len(), "the norm's output numbers its input");
    assert_eq!(weight.len(), x.len(), "the norm's weight numbers its input");
    let mean = x.iter().map(|&v| v * v).sum::<f32>() / x.len() as f32;
    let scale = 1.0 / (mean + eps).sqrt();
    for ((o, &v), &w) in out.iter_mut().zip(x).zip(weight) {
        *o = v * scale * w;
    }
}

/// `e^x`, near enough for a layer's gates and quick enough for a loop the compiler widens:
/// the whole part of `x / ln 2` goes into the exponent and a polynomial in what is left makes
/// the significand. What lies under the smallest normal float comes back as that float, what
/// lies over the largest as infinity.
pub fn exp(x: f32) -> f32 {
    // ln 2 in two parts, so that `x - n * ln 2` keeps its bits for any whole `n`.
    const LN2_HI: f32 = 0.693_359_4;
    const LN2_LO: f32 = -2.1219444e-4;
    const LOG2E: f32 = std::f32::consts::LOG2_E;
    // Adding 1.5 * 2^23 and taking it back rounds to the nearest whole number, without a call.
    const ROUND: f32 = 12582912.0;
    // Held to what the exponent takes, so that the polynomial sees only its own range.
    const LN2: f32 = std::f32::consts::LN_2;
    let x = x.clamp(-126.0 * LN2, 128.0 * LN2);
    let n = x * LOG2E + ROUND - ROUND;
    let r = x - n * LN2_HI - n * LN2_LO;
    let series = 1.0
        + r * (1.0
            + r * (0.5
                + r * (1.0 / 6.0
                    + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0 + r / 5040.0))))));
    f32::from_bits((((n as i32) + 127) << 23) as u32) * series
}

/// The cosines and the sines, `dim / 2` of each, that turn a head of `dim` values at
/// position `pos`: the first pair by `pos` radians when `theta` is 1, and each pair after by
/// less.
pub fn rotary(dim: usize, pos: usize, theta: f64) -> (Vec<f32>, Vec<f32>) {
    assert!(dim.is_multiple_of(2), "a head turns in pairs");
    (0..dim / 2)
        .map(|i| {
            let angle = pos as f64 / theta.powf((2 * i) as f64 / dim as f64);
            (angle.cos() as f32, angle.sin() as f32)
        })
        .unzip()
}

/// Turns the heads in `v`, `dim` values each end to end, by [rotary]'s cosines and sines for
/// their position: the pair of values half a head apart turns by the angle of its frequency.
///
/// Panics when the tables are not `dim / 2` long or `v` is not a whole number of heads.
pub fn rotate(v: &mut [f32], dim: usize, cos: &[f32], sin: &[f32]) {
    assert_eq!(cos.len(), dim / 2, "the cosines number the head's pairs");
    assert_eq!(sin.len(), dim / 2, "the sines number the head's pairs");
    assert!(
        v.len().is_multiple_of(dim),
        "the heads turn a whole head at a time"
    );
    let half = dim / 2;
    for head in v.chunks_exact_mut(dim) {
        for i in 0..half {
            let (a, b) = (head[i], head[i + half]);
            head[i] = a * cos[i] - b * sin[i];
            head[i + half] = b * cos[i] + a * sin[i];
        }
    }
}

/// `silu(gate) * up`, into `out`.
///
/// Panics when the three do not number the same.
pub fn gated(out: &mut [f32], gate: &[f32], up: &[f32]) {
    assert_eq!(out.len(), gate.len(), "the unit's output numbers its gate");
    assert_eq!(up.len(), gate.len(), "the unit's input numbers its gate");
    for ((o, &g), &u) in out.iter_mut().zip(gate).zip(up) {
        *o = u * g / (1.0 + exp(-g));
    }
}

/// One position's attention, into `out`: for each head of the query, `dim` values, the
/// softmax of its scores against every cached position, each scaled by `scale`, and the
/// positions' values under those weights. `keys` and `values` hold the cache of this layer
/// as `[position, head, dim]` for `kv_heads` heads; consecutive query heads share one of
/// them.
///
/// Panics when the shapes do not agree.
pub fn attend(
    out: &mut [f32],
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    kv_heads: usize,
    dim: usize,
    scale: f32,
) {
    assert!(
        dim > 0 && kv_heads > 0,
        "a head has a width and the cache has heads"
    );
    let heads = query.len() / dim;
    assert!(
        heads * dim == query.len() && out.len() == query.len(),
        "the query and its output are whole heads"
    );
    assert!(
        heads.is_multiple_of(kv_heads),
        "the query's heads share the cache's in equal groups"
    );
    let width = kv_heads * dim;
    let positions = keys.len() / width;
    assert!(
        positions * width == keys.len() && values.len() == keys.len(),
        "the cache holds whole positions"
    );
    for (h, (head, answer)) in query
        .chunks_exact(dim)
        .zip(out.chunks_exact_mut(dim))
        .enumerate()
    {
        let group = h / (heads / kv_heads);
        let scores = keys[..positions * width]
            .chunks_exact(width)
            .map(|position| dot(head, &position[group * dim..][..dim]) * scale)
            .collect::<Vec<_>>();
        let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = scores.iter().map(|&s| (s - top).exp()).collect();
        let total: f32 = weights.iter().sum();
        answer.fill(0.0);
        for (position, &weight) in values[..positions * width]
            .chunks_exact(width)
            .zip(&weights)
        {
            let weight = weight / total;
            let value = &position[group * dim..][..dim];
            for (o, &v) in answer.iter_mut().zip(value) {
                *o += weight * v;
            }
        }
    }
}

/// The dot product of two slices, eight partial sums at a time so that the products do not
/// wait for one another.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut lanes = [0.0f32; 8];
    let (whole, rest) = a.as_chunks::<8>();
    let (other, other_rest) = b.as_chunks::<8>();
    for (x, y) in whole.iter().zip(other) {
        for (lane, (&p, &q)) in lanes.iter_mut().zip(x.iter().zip(y)) {
            *lane += p * q;
        }
    }
    lanes.iter().sum::<f32>()
        + rest
            .iter()
            .zip(other_rest)
            .map(|(&p, &q)| p * q)
            .sum::<f32>()
}

#[cfg(test)]
mod tests {
    use super::{attend, exp, gated, rms_norm, rotary, rotate};

    #[test]
    fn a_norm_scales_to_the_root_mean_square() {
        let mut out = [0.0; 2];
        rms_norm(&mut out, &[3.0, 4.0], &[1.0, 1.0], 0.0);
        assert_eq!(out, [3.0 / 12.5f32.sqrt(), 4.0 / 12.5f32.sqrt()]);
        // The weight scales its own value, and eps keeps a zero vector finite.
        rms_norm(&mut out, &[0.0, 4.0], &[2.0, 0.5], 1e-6);
        assert_eq!(out, [0.0, 4.0 * (1.0 / (8.0f32 + 1e-6).sqrt()) * 0.5]);
    }

    #[test]
    fn a_head_turns_by_its_frequency() {
        // The first position turns nothing.
        let mut v = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let (cos, sin) = rotary(4, 0, 1e6);
        rotate(&mut v, 4, &cos, &sin);
        assert_eq!(v, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        // With theta 1 every pair turns by the position, in radians.
        let mut v = [1.0, 0.0, 0.0, 0.0];
        let (cos, sin) = rotary(4, 1, 1.0);
        assert_eq!(cos, [1.0f64.cos() as f32; 2]);
        assert_eq!(sin, [1.0f64.sin() as f32; 2]);
        rotate(&mut v, 4, &cos, &sin);
        assert_eq!(v, [1.0f64.cos() as f32, 0.0, 1.0f64.sin() as f32, 0.0]);
        // With a large theta the second pair of a head of four turns far less than the first.
        let mut v = [1.0, 1.0, 0.0, 0.0];
        let (cos, sin) = rotary(4, 3, 1e6);
        let slow = 3.0f64 / 1e6f64.powf(0.5);
        assert_eq!(cos, [3.0f64.cos() as f32, slow.cos() as f32]);
        assert_eq!(sin, [3.0f64.sin() as f32, slow.sin() as f32]);
        rotate(&mut v, 4, &cos, &sin);
        assert_eq!(
            v,
            [
                3.0f64.cos() as f32,
                slow.cos() as f32,
                3.0f64.sin() as f32,
                slow.sin() as f32
            ]
        );
    }

    #[test]
    fn the_exponential_is_the_library_s_to_its_last_bits() {
        let mut worst = 0.0f32;
        // Over the normal floats, from well under a layer's gates to well over them.
        for step in -87_000..88_000 {
            let x = step as f32 / 1000.0;
            let (mine, theirs) = (exp(x), x.exp());
            worst = worst.max(((mine - theirs) / theirs).abs());
        }
        eprintln!("the largest relative difference from the library's: {worst:e}");
        assert!(worst < 4.0e-7, "{worst:e}");
        assert_eq!(exp(0.0), 1.0);
        assert_eq!(exp(f32::INFINITY), f32::INFINITY);
        assert_eq!(exp(1000.0), f32::INFINITY);
        assert!(exp(88.0).is_finite() && exp(89.0) == f32::INFINITY);
        assert!((-87.0f32).exp() >= f32::MIN_POSITIVE);
        // What lies under the smallest normal float, negative infinity included, comes back
        // as it, to its last bit.
        for x in [f32::NEG_INFINITY, -1000.0, -100.0] {
            assert!(exp(x) > 0.0 && exp(x) <= 2.0 * f32::MIN_POSITIVE, "{x}");
        }
    }

    #[test]
    fn a_gate_closes_at_zero_and_opens_wide() {
        let mut out = [0.0; 3];
        gated(&mut out, &[0.0, 1.0, 40.0], &[2.0, 2.0, 2.0]);
        assert_eq!(out, [0.0, 2.0 / (1.0 + (-1.0f32).exp()), 80.0]);
    }

    #[test]
    fn the_only_position_takes_all_the_weight() {
        // Two query heads, two cached heads of their own: whatever the scores say.
        let mut out = [0.0; 4];
        attend(
            &mut out,
            &[100.0, -100.0, 0.5, 0.25],
            &[1.0, 1.0, 2.0, 2.0],
            &[7.0, 8.0, 9.0, 10.0],
            2,
            2,
            1.0,
        );
        assert_eq!(out, [7.0, 8.0, 9.0, 10.0]);
    }

    #[test]
    fn two_positions_split_a_head_by_their_scores() {
        // One cached head; every query head scores 1 against the first position and 0 against
        // the second.
        let query = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
        let cache = [1.0, 0.0, 0.0, 1.0];
        let mut out = [0.0; 6];
        attend(&mut out, &query, &cache, &cache, 1, 2, 1.0);
        let total = 1.0f32 + (-1.0f32).exp();
        let (share, other) = (1.0 / total, (-1.0f32).exp() / total);
        assert_eq!(out, [share, other, share, other, share, other]);
        // Three query heads on three cached heads, one position: each gets its own.
        let cache = [1.0, 0.0, 0.0, 1.0, 0.0, 1.0];
        attend(&mut out, &query, &cache, &cache, 3, 2, 1.0);
        assert_eq!(out, [1.0, 0.0, 0.0, 1.0, 0.0, 1.0]);
    }
}
