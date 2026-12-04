//! Live cross-request decode scheduling. The Metal executor has one owner
//! thread. Each lane lends its state only while its next row is in flight.

use std::{
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, Sender},
    },
    time::{Duration, Instant},
};

use stark_engine::engine::hybrid::{BatchDecodeRow, Error, Qwen4BatchDecode, SharedBatchDecoder, SharedTextWeights};

pub(crate) const MAX_ROWS: usize = 16;

/// Briefly join peer requests that are entering through separate pipes.
const ADMISSION_WINDOW: Duration = Duration::from_millis(3);
/// Never hold a ready row behind prefill or an unrelated blocked writer.
const DECODE_WINDOW: Duration = Duration::from_millis(1);

struct Submission {
    row: BatchDecodeRow,
    reply: Sender<Completed>,
}

struct Completed {
    row: BatchDecodeRow,
    draw: Option<(u32, usize)>,
}

#[derive(Default)]
struct Activity {
    live: AtomicBool,
    turns: Mutex<ActiveTurns>,
    changed: Condvar,
}

#[derive(Default)]
struct ActiveTurns {
    compatible: usize,
    decode_rows: usize,
}

#[derive(Clone)]
pub(crate) struct BatchClient {
    queue: Sender<Submission>,
    activity: Arc<Activity>,
    pub(crate) rows: usize,
}

pub(crate) struct BatchRequest {
    client: BatchClient,
    decodes_rows: bool,
    pub(crate) steps: [usize; MAX_ROWS + 1],
}

impl BatchClient {
    pub(crate) fn start(
        weights: SharedTextWeights,
        rows: usize,
    ) -> Option<Self> {
        if !(2..=MAX_ROWS).contains(&rows) {
            return None;
        }
        let (queue, inbox) = mpsc::channel();
        let (initialized, startup) = mpsc::sync_channel(0);
        let activity = Arc::new(Activity::default());
        let owner_activity = activity.clone();
        std::thread::Builder::new()
            .name("stark-qwen4-batch".to_owned())
            .spawn(move || {
                let Ok(decoder) = SharedBatchDecoder::new(weights) else {
                    return;
                };
                let _guard = ExecutorActivity(&owner_activity);
                owner_activity.live.store(true, Ordering::Release);
                if initialized.send(()).is_ok() {
                    run(decoder, inbox, &owner_activity, rows);
                }
            })
            .ok()?;
        startup.recv().ok()?;
        Some(Self {
            queue,
            activity,
            rows,
        })
    }

    /// Preserve the normal solo decoder when the first ready request has no
    /// compatible peer. A batch can accept new requests in every later round.
    pub(crate) fn join(
        &self,
        drafting_off: bool,
        peer_reserved: bool,
    ) -> Option<(BatchRequest, bool)> {
        if !self.activity.live.load(Ordering::Acquire) {
            return None;
        }
        let mut active = self.activity.turns.lock().ok()?;
        active.compatible += 1;
        self.activity.changed.notify_all();
        if !peer_reserved {
            active = self
                .activity
                .changed
                .wait_timeout_while(active, ADMISSION_WINDOW, |turns| {
                    turns.compatible < 2 && self.activity.live.load(Ordering::Acquire)
                })
                .ok()?
                .0;
        }
        if !self.activity.live.load(Ordering::Acquire) {
            active.compatible -= 1;
            return None;
        }
        let overlap = peer_reserved || active.compatible >= 2;
        let decodes_rows = drafting_off || overlap;
        active.decode_rows += usize::from(decodes_rows);
        Some((
            BatchRequest {
                client: self.clone(),
                decodes_rows,
                steps: [0; MAX_ROWS + 1],
            },
            overlap,
        ))
    }
}

impl BatchRequest {
    fn decode(
        &mut self,
        row: BatchDecodeRow,
    ) -> Option<Completed> {
        let (reply, terminal) = mpsc::channel();
        if let Err(error) = self.client.queue.send(Submission {
            row,
            reply,
        }) {
            return Some(Completed {
                row: error.0.row,
                draw: None,
            });
        }
        let completed = terminal.recv().ok()?;
        if let Some((_, rows)) = completed.draw {
            self.steps[rows] += 1;
        }
        Some(completed)
    }
}

// SAFETY: Each submission owns its row and a private reply channel. The
// coordinator returns the same row through that channel after synchronous
// GPU completion, or returns it directly if it was never submitted.
unsafe impl Qwen4BatchDecode for BatchRequest {
    fn wants_row(&self) -> bool {
        self.client.activity.live.load(Ordering::Acquire)
            && self.client.activity.turns.lock().is_ok_and(|turns| turns.decode_rows >= 2)
    }

    fn decode_row(
        &mut self,
        row: BatchDecodeRow,
    ) -> Option<(BatchDecodeRow, stark_engine::engine::hybrid::Result<u32>)> {
        let completed = self.decode(row)?;
        let draw = completed.draw.map(|(token, _)| token).ok_or(Error::BatchDecode);
        Some((completed.row, draw))
    }
}

impl Drop for BatchRequest {
    fn drop(&mut self) {
        if let Ok(mut active) = self.client.activity.turns.lock() {
            active.compatible -= 1;
            active.decode_rows -= usize::from(self.decodes_rows);
            self.client.activity.changed.notify_all();
        }
    }
}

struct ExecutorActivity<'a>(&'a Activity);

impl Drop for ExecutorActivity<'_> {
    fn drop(&mut self) {
        self.0.live.store(false, Ordering::Release);
        self.0.changed.notify_all();
    }
}

fn run(
    mut decoder: SharedBatchDecoder,
    inbox: Receiver<Submission>,
    activity: &Activity,
    capacity: usize,
) {
    let mut rows = Vec::with_capacity(capacity);
    let mut replies = Vec::with_capacity(capacity);
    while let Ok(first) = inbox.recv() {
        rows.push(first.row);
        replies.push(first.reply);
        let deadline = Instant::now() + DECODE_WINDOW;
        while rows.len() < capacity {
            let next = inbox.try_recv().ok().or_else(|| {
                let active = activity.turns.lock().ok()?.decode_rows;
                if rows.len() >= active {
                    return None;
                }
                inbox.recv_timeout(deadline.saturating_duration_since(Instant::now())).ok()
            });
            let Some(next) = next else {
                break;
            };
            rows.push(next.row);
            replies.push(next.reply);
        }
        let count = rows.len();
        let draws = decoder.decode(&mut rows);
        let success = draws.as_ref().is_ok_and(|draws| draws.len() == count);
        if !success {
            activity.live.store(false, Ordering::Release);
            activity.changed.notify_all();
        }
        for (index, (row, reply)) in rows.drain(..).zip(replies.drain(..)).enumerate() {
            let draw = draws
                .as_ref()
                .ok()
                .and_then(|tokens| tokens.get(index))
                .copied()
                .filter(|_| success)
                .map(|token| (token, count));
            let _ = reply.send(Completed {
                row,
                draw,
            });
        }
        if !success {
            // A failed queue cannot safely accept another group. Preserve
            // state ownership for requests already submitted by the lanes.
            drop(decoder);
            while let Ok(queued) = inbox.recv() {
                let _ = queued.reply.send(Completed {
                    row: queued.row,
                    draw: None,
                });
            }
            return;
        }
    }
}

#[cfg(test)]
mod tests {

    use super::*;

    fn client_without_decoder() -> BatchClient {
        let (queue, _) = mpsc::channel();
        let activity = Arc::new(Activity::default());
        activity.live.store(true, Ordering::Release);
        BatchClient {
            queue,
            activity,
            rows: MAX_ROWS,
        }
    }

    #[test]
    fn staggered_defaults_keep_the_first_solo_policy_and_batch_following_peers() {
        let client = client_without_decoder();
        let (first, first_overlap) = client.join(false, false).unwrap();
        assert!(!first_overlap);
        let (second, second_overlap) = client.join(false, false).unwrap();
        assert!(second_overlap);
        assert!(!second.wants_row());
        let (third, third_overlap) = client.join(false, false).unwrap();
        assert!(third_overlap);
        assert!(second.wants_row() && third.wants_row());
        drop(third);
        assert!(!second.wants_row());
        drop((first, second));
        assert!(!client.join(false, false).unwrap().1);
    }

    #[test]
    fn active_mtp_off_lane_can_join_and_return_to_solo_as_peers_arrive_and_leave() {
        let client = client_without_decoder();
        let (first, overlap) = client.join(true, false).unwrap();
        assert!(!overlap && !first.wants_row());
        let (late, overlap) = client.join(true, false).unwrap();
        assert!(overlap && first.wants_row() && late.wants_row());
        drop(late);
        assert!(!first.wants_row());
    }

    #[test]
    fn reserved_peer_changes_the_default_before_that_lane_finishes_rendering() {
        let client = client_without_decoder();
        let (first, overlap) = client.join(false, true).unwrap();
        assert!(overlap && !first.wants_row());
        let (peer, overlap) = client.join(false, false).unwrap();
        assert!(overlap && first.wants_row() && peer.wants_row());
    }
}
