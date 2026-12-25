//! Maps the queues handed out to the runtime (one per CUDA stream) onto few hardware queues.
//!
//! The scheduler firmware runs `num_cp_queues` user compute queues at a time (8 on gfx10 and gfx11).
//! With more queues it time-slices between them, idle ones included, and every dispatch waits for
//! its queue's turn. `torch.cuda.Stream()` alone creates a pool of 32 streams.
//!
//! A queue therefore gets a hardware queue at its first submission. Up to [`max_hw_queues`] queues
//! per device have one of their own, further queues share the least used one. Packets of queues that
//! share a hardware queue run in submission order, which is always a valid order for streams.

use std::collections::HashMap;

/// Hardware queues per device and process, from the KFD topology's `num_cp_queues`.
///
/// Half of the slots, because other processes need some as well, and at most 8, the CUDA default.
/// `CUDA_DEVICE_MAX_CONNECTIONS` overrides the value up to `num_cp_queues`.
pub(crate) fn max_hw_queues(num_cp_queues: u32, max_connections: Option<&str>) -> usize {
    let slots = if num_cp_queues == 0 { 8 } else { num_cp_queues } as usize;
    match max_connections.and_then(|v| v.trim().parse::<usize>().ok()) {
        Some(n) if n > 0 => n.min(slots),
        _ => (slots / 2).clamp(1, 8),
    }
}

/// What a submission has to do to get a hardware queue.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Binding {
    /// Submit to this hardware queue.
    Hw(u64),
    /// Create a hardware queue on `device` with `ring_size` packets, then call [`QueueMap::bind`].
    Create { device: usize, ring_size: usize },
}

struct Entry {
    device: usize,
    ring_size: usize,
    hw: Option<u64>,
}

/// Bookkeeping only; the backend owns the hardware queues.
pub(crate) struct QueueMap {
    max_per_device: Vec<usize>,
    queues: HashMap<u64, Entry>,
}

impl QueueMap {
    pub(crate) fn new(max_per_device: Vec<usize>) -> Self {
        Self { max_per_device, queues: HashMap::new() }
    }

    pub(crate) fn insert(&mut self, id: u64, device: usize, ring_size: usize) {
        self.queues.insert(id, Entry { device, ring_size, hw: None });
    }

    /// Hardware queue of `id`, if it has one already.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub(crate) fn hw(&self, id: u64) -> Option<u64> {
        self.queues.get(&id)?.hw
    }

    /// Returns `true` if any queue of `device` has a hardware queue.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub(crate) fn has_hw(&self, device: usize) -> bool {
        self.queues.values().any(|e| e.device == device && e.hw.is_some())
    }

    /// `(hardware queue, number of queues using it)` on `device`, least used and oldest first.
    fn usage(&self, device: usize) -> Vec<(u64, usize)> {
        let mut n: HashMap<u64, usize> = HashMap::new();
        for hw in self.queues.values().filter(|e| e.device == device).filter_map(|e| e.hw) {
            *n.entry(hw).or_default() += 1;
        }
        let mut v: Vec<_> = n.into_iter().collect();
        v.sort_unstable_by_key(|&(hw, users)| (users, hw));
        v
    }

    /// Decides how `id` gets its hardware queue; binds it if an existing one is to be shared.
    pub(crate) fn resolve(&mut self, id: u64) -> Option<Binding> {
        let e = self.queues.get(&id)?;
        if let Some(hw) = e.hw {
            return Some(Binding::Hw(hw));
        }
        let (device, ring_size) = (e.device, e.ring_size);
        let max = self.max_per_device.get(device).copied().unwrap_or(1);
        if self.usage(device).len() < max {
            return Some(Binding::Create { device, ring_size });
        }
        self.share(id).map(Binding::Hw)
    }

    /// Binds `id` to the least used hardware queue of its device, if there is any.
    pub(crate) fn share(&mut self, id: u64) -> Option<u64> {
        let hw = self.usage(self.queues.get(&id)?.device).first()?.0;
        self.bind(id, hw);
        Some(hw)
    }

    pub(crate) fn bind(&mut self, id: u64, hw: u64) {
        if let Some(e) = self.queues.get_mut(&id) {
            e.hw = Some(hw);
        }
    }

    /// Forgets `id`. `None` if it is unknown, otherwise the hardware queue it was the last user of.
    pub(crate) fn remove(&mut self, id: u64) -> Option<Option<u64>> {
        let hw = self.queues.remove(&id)?.hw;
        Some(hw.filter(|h| !self.queues.values().any(|e| e.hw == Some(*h))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn submit(m: &mut QueueMap, id: u64, next_hw: &mut u64) -> u64 {
        match m.resolve(id).expect("known queue") {
            Binding::Hw(hw) => hw,
            Binding::Create { .. } => {
                *next_hw += 1;
                m.bind(id, *next_hw);
                *next_hw
            }
        }
    }

    #[test]
    fn limit_leaves_scheduler_slots_for_other_processes() {
        assert_eq!(max_hw_queues(8, None), 4);
        assert_eq!(max_hw_queues(24, None), 8);
        assert_eq!(max_hw_queues(0, None), 4);
        assert_eq!(max_hw_queues(1, None), 1);
        assert_eq!(max_hw_queues(8, Some("1")), 1);
        assert_eq!(max_hw_queues(8, Some("32")), 8);
        assert_eq!(max_hw_queues(8, Some("0")), 4);
        assert_eq!(max_hw_queues(8, Some("x")), 4);
    }

    #[test]
    fn unused_queues_cost_no_hardware_queue_and_used_ones_share_beyond_the_limit() {
        let mut m = QueueMap::new(vec![4, 4]);
        let mut hw = 100;
        for id in 0..33 {
            m.insert(id, 0, 4096);
        }
        assert_eq!(submit(&mut m, 0, &mut hw), 101);
        assert_eq!(submit(&mut m, 0, &mut hw), 101, "binding is stable");
        assert_eq!(hw, 101, "32 unused queues need nothing");

        let used: Vec<u64> = (1..9).map(|id| submit(&mut m, id, &mut hw)).collect();
        assert_eq!(hw, 104);
        assert_eq!(used, [102, 103, 104, 101, 102, 103, 104, 101]);

        // Another device has its own limit.
        m.insert(50, 1, 4096);
        assert_eq!(submit(&mut m, 50, &mut hw), 105);
    }

    #[test]
    fn hardware_queue_lives_until_its_last_user_is_gone() {
        let mut m = QueueMap::new(vec![1]);
        let mut hw = 0;
        for id in [10, 11, 12] {
            m.insert(id, 0, 64);
        }
        assert_eq!(submit(&mut m, 10, &mut hw), 1);
        assert_eq!(submit(&mut m, 11, &mut hw), 1);
        assert_eq!(m.remove(10), Some(None), "still used by 11");
        assert_eq!(m.remove(12), Some(None), "never bound");
        assert_eq!(m.remove(11), Some(Some(1)));
        assert_eq!(m.remove(11), None, "unknown");
    }
}
