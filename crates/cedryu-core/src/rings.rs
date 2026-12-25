// SPDX-License-Identifier: Apache-2.0

#[derive(Debug, Clone)]
pub struct ExternalInputRing<T> {
    slots: [Option<T>; 3],
    curr_idx: usize,
    prev_idx: usize,
    pending_idx: usize,
}

impl<T> Default for ExternalInputRing<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> ExternalInputRing<T> {
    pub const fn new() -> Self {
        Self { slots: [None, None, None], prev_idx: 0, curr_idx: 1, pending_idx: 2 }
    }

    pub fn stage_pending(&mut self, handle: T) {
        self.slots[self.pending_idx] = Some(handle);
    }

    pub fn promote_pending(&mut self) -> bool {
        if self.slots[self.pending_idx].is_none() {
            return false;
        }
        let old_prev = self.prev_idx;
        self.prev_idx = self.curr_idx;
        self.curr_idx = self.pending_idx;
        self.pending_idx = old_prev;
        true
    }

    pub fn curr_and_prev(&self) -> (Option<&T>, Option<&T>) {
        (self.slots[self.curr_idx].as_ref(), self.slots[self.prev_idx].as_ref())
    }
}

#[derive(Debug)]
pub struct ComputeRing<S> {
    slots: Vec<S>,
    cursor: usize,
}

impl<S> ComputeRing<S> {
    pub fn new(slots: Vec<S>) -> Self {
        assert!((2..=4).contains(&slots.len()), "ComputeRing requires 2..=4 slots");
        Self { slots, cursor: 0 }
    }

    pub fn advance(&mut self) -> (usize, &mut S) {
        let idx = self.cursor;
        self.cursor = (self.cursor + 1) % self.slots.len();
        (idx, &mut self.slots[idx])
    }
}
