//! Spreading page chunks over threads.

use std::ops::Range;
use std::thread;

use crate::error::{Error, Result};

/// Equal ranges of `total`, the last one taking the remainder.
pub fn chunk_ranges(total: usize, chunk: usize) -> Vec<Range<usize>> {
    (0..total)
        .step_by(chunk.max(1))
        .map(|start| start..(start + chunk.max(1)).min(total))
        .collect()
}

/// One unit of work: a range of pages and the output bytes they fill.
pub struct Chunk<'a> {
    pub pages: Range<usize>,
    pub out: &'a mut [u8],
}

/// Run `job` over every chunk on `workers` threads, each with its own scratch from
/// `new_scratch`. One worker, or a single chunk, runs on the calling thread. The result
/// does not depend on the worker count, since chunks write disjoint bytes. A failing
/// job does not stop the others; the failure of the lowest-numbered thread is returned.
pub fn run<S, N, F>(
    mut chunks: Vec<Chunk<'_>>,
    workers: usize,
    new_scratch: N,
    job: F,
) -> Result<()>
where
    N: Fn() -> S + Sync,
    F: Fn(&mut Chunk<'_>, &mut S) -> Result<()> + Sync,
    S: Send,
{
    if chunks.is_empty() {
        return Ok(());
    }
    let workers = workers.max(1).min(chunks.len());
    if workers == 1 {
        let mut scratch = new_scratch();
        for chunk in &mut chunks {
            job(chunk, &mut scratch)?;
        }
        return Ok(());
    }
    // Deal the chunks round-robin, so the threads finish together when sizes even out.
    let mut lanes: Vec<Vec<Chunk<'_>>> = (0..workers)
        .map(|_| Vec::with_capacity(chunks.len() / workers + 1))
        .collect();
    for (index, chunk) in chunks.into_iter().enumerate() {
        lanes[index % workers].push(chunk);
    }
    thread::scope(|scope| {
        let handles: Vec<_> = lanes
            .into_iter()
            .map(|lane| {
                let (job, new_scratch) = (&job, &new_scratch);
                scope.spawn(move || {
                    let mut scratch = new_scratch();
                    lane.into_iter()
                        .map(|mut chunk| job(&mut chunk, &mut scratch))
                        .find(Result::is_err)
                        .unwrap_or(Ok(()))
                })
            })
            .collect();
        handles
            .into_iter()
            .filter_map(|handle| match handle.join() {
                Ok(Ok(())) => None,
                Ok(Err(e)) => Some(e),
                Err(_) => Some(Error::Format("a decoder thread panicked".into())),
            })
            .next()
            .map_or(Ok(()), Err)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_element_is_written_once_on_any_worker_count() {
        for total in [0, 1, 5, 64, 1000] {
            let ranges = chunk_ranges(total, 64);
            assert_eq!(ranges.iter().map(|r| r.len()).sum::<usize>(), total);
            for workers in [1, 2, 3, 8, 100] {
                let mut out = vec![0u8; total];
                let chunks: Vec<Chunk<'_>> = ranges
                    .clone()
                    .into_iter()
                    .zip(out.chunks_mut(64))
                    .map(|(pages, out)| Chunk { pages, out })
                    .collect();
                let jobs = std::sync::atomic::AtomicUsize::new(0);
                run(
                    chunks,
                    workers,
                    || 0u32,
                    |chunk, _: &mut u32| {
                        jobs.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        for i in chunk.pages.clone() {
                            let slot = &mut chunk.out[i - chunk.pages.start];
                            assert_eq!(*slot, 0, "written twice");
                            *slot = (i % 255) as u8 + 1;
                        }
                        Ok(())
                    },
                )
                .unwrap();
                assert_eq!(
                    jobs.load(std::sync::atomic::Ordering::Relaxed),
                    ranges.len()
                );
                assert_eq!(
                    out,
                    (0..total).map(|i| (i % 255) as u8 + 1).collect::<Vec<_>>()
                );
            }
        }
    }

    #[test]
    fn the_first_failure_is_returned() {
        let mut out = vec![0u8; 300];
        let chunks: Vec<Chunk<'_>> = chunk_ranges(300, 100)
            .into_iter()
            .zip(out.chunks_mut(100))
            .map(|(pages, out)| Chunk { pages, out })
            .collect();
        let error = run(
            chunks,
            3,
            || (),
            |chunk, _: &mut ()| {
                if chunk.pages.start == 100 {
                    Err(Error::Format("second".into()))
                } else {
                    Ok(())
                }
            },
        )
        .unwrap_err();
        assert_eq!(error.to_string(), "not a readable .waeq archive: second");
    }
}
