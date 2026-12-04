//! Fitting a page of weights to the curve its archive stores: the encoder side of
//! `spline_quantile`.
//!
//! This is `fit_spline_quantile_pages` of the Python package, operation for operation and
//! in the same order, in float32 that rounds after every step, so that an archive written
//! from these fits holds the same bytes as theirs. Two parts of that order are easy to
//! get wrong and decide the last bit: each bin's sum is taken in the order of the page's
//! elements, as `scatter_add_` accumulates them, and a value that equals a boundary goes
//! to the level below it, as `searchsorted` counts on its left side.

use crate::convert::F16;
use crate::error::{Error, Result};
use crate::safetensors::Stored;
use crate::spline::{PageCurve, linspace};

/// How the pages of a tensor are fitted: the coordinates of their levels and knots, which
/// every page of a tensor shares, and how many times the centroids are refined.
pub struct PageFit {
    bits: u32,
    iterations: usize,
    levels: usize,
    knots: usize,
    /// The grid the first centroids are spread on, `linspace(0, 1, levels)`.
    grid: Vec<f32>,
    x_knots: Vec<f32>,
    /// Where each knot sits between two centroids, as the lower one, the upper one and
    /// the upper one's share. `None` when every centroid is a knot.
    spans: Option<Vec<(usize, usize, f32)>>,
    curve: PageCurve,
}

/// What fitting the pages of one tensor produced.
pub struct Fit {
    /// The pages' knot values, as the float16 bits the archive stores: `pages * knots`.
    pub y_knots: Vec<u16>,
    /// The coordinates of every element of every page, bit-packed as stored.
    pub packed: Vec<u8>,
    /// The pages' levels as the decoder evaluates them, float32: `pages * levels`.
    pub levels: Vec<f32>,
}

impl PageFit {
    /// Fit pages for coordinates of `bits` bits on curves of `knots` (at least two, at most
    /// one a level), refining the centroids `iterations` times.
    pub fn new(bits: u32, knots: usize, iterations: usize) -> Result<PageFit> {
        if !(1..=8).contains(&bits) {
            return Err(Error::Format(format!(
                "coordinates need a bit width in 1..=8, got {bits}"
            )));
        }
        let levels = 1usize << bits;
        let knots = knots.clamp(2, levels);
        let x_knots = linspace(-1.0, 1.0, knots);
        let spans = (knots < levels).then(|| {
            linspace(0.0, (levels - 1) as f32, knots)
                .into_iter()
                .map(|pos| {
                    let low = (pos.floor() as usize).min(levels - 1);
                    let high = (pos.ceil() as usize).min(levels - 1);
                    (low, high, pos - low as f32)
                })
                .collect()
        });
        let curve = PageCurve::new(&x_knots, levels)?;
        Ok(PageFit {
            bits,
            iterations,
            levels,
            knots,
            grid: linspace(0.0, 1.0, levels),
            x_knots,
            spans,
            curve,
        })
    }

    pub fn x_knots(&self) -> &[f32] {
        &self.x_knots
    }

    pub fn levels(&self) -> usize {
        self.levels
    }

    pub fn knots(&self) -> usize {
        self.knots
    }

    pub fn bits(&self) -> u32 {
        self.bits
    }

    /// Bytes that the coordinates of `count` elements fill.
    pub fn packed_len(&self, count: usize) -> usize {
        (count * self.bits as usize).div_ceil(8)
    }

    /// Fit `page` pages of `page_len` float32 elements, laid out one after the other.
    pub fn fit(&self, pages: &[f32], page_len: usize, scratch: &mut Scratch) -> Fit {
        let count = pages.len() / page_len;
        let (levels, knots) = (self.levels, self.knots);
        scratch.resize(page_len, levels, knots);
        let mut fit = Fit {
            y_knots: vec![0; count * knots],
            packed: vec![0; self.packed_len(count * page_len)],
            levels: vec![0.0; count * levels],
        };
        // The curves first: whether every page's is monotone decides how all are assigned.
        let mut monotone = true;
        for (p, work) in pages.chunks_exact(page_len).enumerate() {
            let centroids = self.centroids(work, scratch);
            let y: Vec<f32> = match &self.spans {
                None => centroids.to_vec(),
                Some(spans) => spans
                    .iter()
                    .map(|&(low, high, share)| {
                        centroids[low] * (1.0 - share) + centroids[high] * share
                    })
                    .collect(),
            };
            for (k, &value) in y.iter().enumerate() {
                fit.y_knots[p * knots + k] = F16::from_f32(value).0;
            }
            let stored: Vec<f32> = y
                .iter()
                .map(|&value| F16::from_f32(value).to_f32())
                .collect();
            let out = &mut fit.levels[p * levels..][..levels];
            self.curve
                .level_values(&stored, &mut scratch.work, out)
                .expect("a curve built for as many levels as it is given");
            // Lower, or not comparable (a NaN): `!(w[1] >= w[0])`, spelled for the lint.
            if out.windows(2).any(|w| {
                matches!(
                    w[1].partial_cmp(&w[0]),
                    None | Some(std::cmp::Ordering::Less)
                )
            }) {
                monotone = false;
            }
        }
        let (bits, packed) = (self.bits as usize, &mut fit.packed);
        for (p, work) in pages.chunks_exact(page_len).enumerate() {
            let curve = &fit.levels[p * levels..][..levels];
            let mids = &mut scratch.mids[..levels - 1];
            if monotone {
                for j in 0..levels - 1 {
                    mids[j] = 0.5 * (curve[j] + curve[j + 1]);
                }
            }
            for (g, &value) in work.iter().enumerate() {
                let index = if monotone {
                    mids.partition_point(|&m| m < value)
                } else {
                    // The nearest level by absolute difference, the first of any that tie.
                    let mut best = 0;
                    let mut best_difference = (value - curve[0]).abs();
                    for (j, &level) in curve.iter().enumerate().skip(1) {
                        let difference = (value - level).abs();
                        if difference < best_difference {
                            best = j;
                            best_difference = difference;
                        }
                    }
                    best
                };
                let bit = (p * page_len + g) * bits;
                for i in 0..bits {
                    if (index >> i) & 1 == 1 {
                        packed[(bit + i) >> 3] |= 1 << ((bit + i) & 7);
                    }
                }
            }
        }
        fit
    }

    /// A page's centroids: Lloyd-Max refinement from its 0.2% and 99.8% order statistics.
    fn centroids<'a>(&self, work: &[f32], scratch: &'a mut Scratch) -> &'a [f32] {
        let levels = self.levels;
        let g = work.len();
        let low_at = (0.002 * g as f64) as usize;
        let high_at = ((0.998 * g as f64) as usize).min(g - 1);
        let order = |a: &f32, b: &f32| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal);
        scratch.sorted[..g].copy_from_slice(work);
        scratch.sorted[..g].select_nth_unstable_by(high_at, order);
        let high = scratch.sorted[high_at];
        // The lower statistic lies below the upper one, so it is looked for beneath it.
        let low = if low_at < high_at {
            scratch.sorted[..high_at].select_nth_unstable_by(low_at, order);
            scratch.sorted[low_at]
        } else {
            high
        };
        let cents = &mut scratch.cents[..levels];
        for (c, &share) in cents.iter_mut().zip(&self.grid) {
            *c = low + (high - low) * share;
        }
        for _ in 0..self.iterations {
            let mids = &mut scratch.mids[..levels - 1];
            for j in 0..levels - 1 {
                mids[j] = 0.5 * (cents[j] + cents[j + 1]);
            }
            let sums = &mut scratch.sums[..levels];
            let bins = &mut scratch.bins[..levels];
            sums.fill(0.0);
            bins.fill(0.0);
            // Every bin is summed in the order of the page's elements.
            for &value in work {
                let bin = mids.partition_point(|&m| m < value);
                sums[bin] += value;
                bins[bin] += 1.0;
            }
            for j in 0..levels {
                if bins[j] > 0.0 {
                    cents[j] = sums[j] / bins[j].max(1.0);
                }
            }
            // The centroids are put in order, and the counts follow them.
            let order_by = &mut scratch.order[..levels];
            for (j, k) in order_by.iter_mut().enumerate() {
                *k = j;
            }
            order_by.sort_by(|&a, &b| order(&cents[a], &cents[b]));
            scratch.sorted[..levels].copy_from_slice(&cents[..levels]);
            scratch.work[..levels].copy_from_slice(&bins[..levels]);
            for (j, &k) in order_by.iter().enumerate() {
                cents[j] = scratch.sorted[k];
                bins[j] = scratch.work[k];
            }
        }
        cents
    }
    /// Fit the pages of a stored tensor: the first `numel` elements of `bytes`, read as
    /// `stored`, in pages of `page_len` with the last page completed by its last element.
    /// The pages are split evenly over `workers` threads, each with its own scratch, and
    /// the fits joined in page order.
    pub fn fit_stored(
        &self,
        bytes: &[u8],
        stored: Stored,
        numel: usize,
        page_len: usize,
        workers: usize,
    ) -> Fit {
        let pages = numel.div_ceil(page_len);
        let threads = workers.max(1).min(pages.max(1));
        // Where a page's coordinates do not fill whole bytes, neighbouring fits would
        // share a byte: one thread then fits the whole tensor.
        let threads = if (page_len * self.bits as usize).is_multiple_of(8) {
            threads
        } else {
            1
        };
        let mut parts: Vec<Option<Fit>> = (0..threads).map(|_| None).collect();
        std::thread::scope(|scope| -> () {
            for (t, part) in parts.iter_mut().enumerate() {
                let per = pages.div_ceil(threads);
                let (first, last) = (t * per, pages.min((t + 1) * per));
                if first >= last {
                    continue;
                }
                let size = stored.size();
                let fit = self;
                scope.spawn(move || {
                    let mut scratch = Scratch::new();
                    let (begin, end) = (first * page_len, (last * page_len).min(numel));
                    let mut values = vec![0.0; (last - first) * page_len];
                    stored.to_f32(&bytes[begin * size..end * size], &mut values[..end - begin]);
                    // The page's tail repeats its last element, as `pad_to_pages` pads.
                    if end < last * page_len {
                        let last = values[end - begin - 1];
                        values[end - begin..].fill(last);
                    }
                    *part = Some(fit.fit(&values, page_len, &mut scratch));
                });
            }
        });
        let mut whole = Fit {
            y_knots: Vec::with_capacity(pages * self.knots),
            packed: Vec::with_capacity(self.packed_len(pages * page_len)),
            levels: Vec::with_capacity(pages * self.levels),
        };
        for part in parts.into_iter().flatten() {
            whole.y_knots.extend_from_slice(&part.y_knots);
            whole.packed.extend_from_slice(&part.packed);
            whole.levels.extend_from_slice(&part.levels);
        }
        whole
    }
}

/// `(page length, pages, padding)` of a tensor of `n` elements on pages of `page_size`:
/// a tensor smaller than a page is one page of its own length.
pub fn page_geometry(n: usize, page_size: usize) -> (usize, usize, usize) {
    if n == 0 {
        return (0, 0, 0);
    }
    let page_len = page_size.max(1).min(n);
    let pages = n.div_ceil(page_len);
    (page_len, pages, pages * page_len - n)
}

/// A worker's buffers for fitting pages one at a time.
#[derive(Default)]
pub struct Scratch {
    sorted: Vec<f32>,
    cents: Vec<f32>,
    sums: Vec<f32>,
    bins: Vec<f32>,
    mids: Vec<f32>,
    order: Vec<usize>,
    /// The curve's own scratch: `2 * knots` floats.
    work: Vec<f32>,
}

impl Scratch {
    pub fn new() -> Scratch {
        Scratch::default()
    }

    fn resize(&mut self, page_len: usize, levels: usize, knots: usize) {
        self.sorted.resize(page_len.max(levels), 0.0);
        self.cents.resize(levels, 0.0);
        self.sums.resize(levels, 0.0);
        self.bins.resize(levels, 0.0);
        self.mids.resize(levels.saturating_sub(1), 0.0);
        self.order.resize(levels, 0);
        self.work.resize(2 * knots.max(page_len), 0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The fit runs on what it is given, and its parts agree with the stream it writes.
    #[test]
    fn a_fitted_page_round_trips_through_its_own_coordinates() {
        let fit = PageFit::new(4, 8, 10).unwrap();
        let page: Vec<f32> = (0..512)
            .map(|i| ((i * 37 % 512) as f32 - 256.0) / 300.0)
            .collect();
        let mut scratch = Scratch::new();
        let fitted = fit.fit(&page, 512, &mut scratch);
        assert_eq!(fitted.y_knots.len(), 8);
        assert_eq!(fitted.packed.len(), 256);
        assert_eq!(fitted.levels.len(), 16);
        let mut unpacked = vec![0u8; 512];
        crate::bits::unpack_into(&fitted.packed, 4, &mut unpacked).unwrap();
        for (i, &index) in unpacked.iter().enumerate() {
            let assigned = (page[i] - fitted.levels[index as usize]).abs();
            let nearest = fitted
                .levels
                .iter()
                .map(|&level| (page[i] - level).abs())
                .fold(f32::INFINITY, f32::min);
            assert!(
                assigned <= nearest,
                "element {i} was not given its nearest level"
            );
        }
    }

    #[test]
    fn a_knot_a_level_needs_no_spans_and_small_widths_keep_two_knots() {
        assert!(PageFit::new(2, 8, 10).unwrap().spans.is_none());
        assert!(PageFit::new(1, 8, 10).unwrap().spans.is_none());
        assert!(PageFit::new(4, 8, 10).unwrap().spans.is_some());
        assert!(PageFit::new(0, 8, 10).is_err());
        assert!(PageFit::new(9, 8, 10).is_err());
    }

    #[test]
    fn a_linspace_matches_the_one_torch_writes() {
        // Half-way points come from the end, so that 15 is exact and 0.5 is in the middle.
        assert_eq!(linspace(0.0, 15.0, 8)[7], 15.0);
        assert_eq!(linspace(0.0, 1.0, 2), vec![0.0, 1.0]);
        assert_eq!(linspace(3.0, 9.0, 1), vec![3.0]);
        assert!(linspace(0.0, 1.0, 0).is_empty());
    }
}
