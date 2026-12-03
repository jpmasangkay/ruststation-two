//! Cache-line-aligned (`#[repr(align(64))]`) lock-free Single-Producer Single-Consumer (SPSC)
//! bounded ring buffer and Dekker-safe `ThreadWakeSignal`.
//!
//! Designed to power all inter-thread communication paths in the PS2 emulator without ever
//! acquiring a mutex inside the frame loop:
//! - Phase 3b Step 3b: `EE <-> MTVU` (`MtvuCmdRing`, `MtvuGifRing`, `MtvuAckRing`)
//! - Phase 4: `EE + MTVU -> MTGS` (`MtgsCommandQueue`, readback ack ring)
//! - Audio: `SPU2 -> Audio Device` 48 kHz PCM ring

use std::cell::Cell;
use std::mem::align_of;
use std::ops::{Deref, DerefMut};

#[cfg(not(all(test, loom)))]
mod sync {
    use std::cell::UnsafeCell;
    use std::mem::MaybeUninit;
    use std::sync::OnceLock;

    pub use std::sync::atomic::{
        fence, AtomicBool, AtomicU64 as TelemetryAtomicU64, AtomicUsize, Ordering,
    };
    pub use std::sync::Arc;
    pub use std::thread::{self, Thread};

    #[derive(Debug)]
    pub struct TargetSlot(OnceLock<Thread>);

    impl TargetSlot {
        #[inline]
        pub fn new_empty() -> Self {
            Self(OnceLock::new())
        }

        #[inline]
        pub fn new_bound(thread: Thread) -> Self {
            let slot = OnceLock::new();
            let _ = slot.set(thread);
            Self(slot)
        }

        #[inline]
        pub fn register(&self, thread: Thread) {
            let _ = self.0.set(thread);
        }

        #[inline]
        pub fn unpark_if_set(&self) -> bool {
            if let Some(t) = self.0.get() {
                t.unpark();
                true
            } else {
                false
            }
        }
    }

    #[repr(transparent)]
    pub struct SlotCell<T>(UnsafeCell<MaybeUninit<T>>);

    impl<T> SlotCell<T> {
        #[inline(always)]
        pub fn uninit() -> Self {
            Self(UnsafeCell::new(MaybeUninit::uninit()))
        }

        #[inline(always)]
        pub unsafe fn write(&self, value: T) {
            // SAFETY: Caller guarantees exclusive producer ownership of this uninitialized slot.
            unsafe {
                (*self.0.get()).write(value);
            }
        }

        #[inline(always)]
        pub unsafe fn read(&self) -> T {
            // SAFETY: Caller guarantees this slot was initialized by the producer and is now
            // exclusively owned by the single consumer.
            unsafe { (*self.0.get()).assume_init_read() }
        }

        #[inline(always)]
        pub unsafe fn as_ref(&self) -> &T {
            // SAFETY: Caller guarantees this slot is initialized and immutable for the borrow.
            unsafe { (*self.0.get()).assume_init_ref() }
        }

        #[inline(always)]
        pub unsafe fn drop_in_place(&self) {
            // SAFETY: Caller guarantees exclusive drop ownership of this initialized slot.
            unsafe {
                (*self.0.get()).assume_init_drop();
            }
        }
    }
}

#[cfg(all(test, loom))]
mod sync {
    use loom::cell::UnsafeCell;
    use std::mem::MaybeUninit;
    use std::sync::OnceLock;

    pub use loom::sync::atomic::{fence, AtomicBool, AtomicUsize, Ordering};
    pub use loom::sync::Arc;
    pub use loom::thread::{self, Thread};
    // Pure diagnostic counters (`park_count`/`unpark_count`) never gate control flow; keep them
    // off `loom`'s DPOR scheduler so model checking focuses strictly on synchronization atomics.
    pub use std::sync::atomic::AtomicU64 as TelemetryAtomicU64;

    /// Under `loom`, all simulated threads run cooperatively on one OS thread; using `OnceLock`
    /// mirrors production without introducing `loom::sync::Mutex` `Notify::wait` blocking inside
    /// `unpark_if_set`.
    #[derive(Debug)]
    pub struct TargetSlot(OnceLock<Thread>);

    impl TargetSlot {
        pub fn new_empty() -> Self {
            Self(OnceLock::new())
        }

        pub fn new_bound(thread: Thread) -> Self {
            let slot = OnceLock::new();
            let _ = slot.set(thread);
            Self(slot)
        }

        pub fn register(&self, thread: Thread) {
            let _ = self.0.set(thread);
        }

        pub fn unpark_if_set(&self) -> bool {
            if let Some(t) = self.0.get() {
                t.unpark();
                true
            } else {
                false
            }
        }
    }

    pub struct SlotCell<T>(UnsafeCell<MaybeUninit<T>>);

    impl<T> SlotCell<T> {
        pub fn uninit() -> Self {
            Self(UnsafeCell::new(MaybeUninit::uninit()))
        }

        pub unsafe fn write(&self, value: T) {
            // SAFETY: Caller guarantees exclusive producer ownership of this uninitialized slot.
            self.0.with_mut(|ptr| unsafe {
                (*ptr).write(value);
            });
        }

        pub unsafe fn read(&self) -> T {
            // SAFETY: Caller guarantees this slot was initialized by the producer and is now
            // exclusively owned by the single consumer.
            self.0.with(|ptr| unsafe { (*ptr).assume_init_read() })
        }

        pub unsafe fn drop_in_place(&self) {
            // SAFETY: Caller guarantees exclusive drop ownership of this initialized slot.
            self.0.with_mut(|ptr| unsafe {
                (*ptr).assume_init_drop();
            });
        }
    }
}

use sync::{
    fence, Arc, AtomicBool, AtomicUsize, Ordering, SlotCell, TargetSlot, TelemetryAtomicU64, Thread,
};

/// Wrapper aligning `T` to a 64-byte host cache line to eliminate false sharing across cores.
#[repr(align(64))]
#[derive(Debug, Default)]
pub struct CachePadded<T>(pub T);

impl<T> CachePadded<T> {
    #[inline(always)]
    pub const fn new(value: T) -> Self {
        Self(value)
    }
}

impl<T> Deref for CachePadded<T> {
    type Target = T;

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T> DerefMut for CachePadded<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

const _: () = {
    assert!(align_of::<CachePadded<AtomicUsize>>() == 64);
    assert!(align_of::<CachePadded<AtomicBool>>() == 64);
};

/// Zero-mutex Dekker-safe sleep/wake signal backed by `std::thread::park` / `Thread::unpark`.
///
/// Formal Dekker Protocol (C++20 `[atomics.fences]` p4 — eliminates Store-Load lost wakeups on
/// x86-64 TSO and ARM64):
/// - **Waker** (after storing new state `X` with `Ordering::Release`, e.g. `head` on push, `tail`
///   on pop, `gif_thread1_flags`, or `disconnected`/`shutdown_requested`):
///   `fence(Ordering::SeqCst); if parked.load(Ordering::Relaxed) { thread.unpark(); }`
/// - **Sleeper** (after spinning):
///   `parked.store(true, Ordering::Relaxed); fence(Ordering::SeqCst); if still_idle() { park(); } parked.store(false, Ordering::Release);`
///
/// Soundness requirements on callers:
/// 1. `still_idle()` MUST perform an actual `Ordering::Acquire` load of every shared atomic state
///    variable `X` whenever it returns `true` ([`SpscProducer::free_slots`] guarantees an
///    `Acquire` load of `tail` before returning `0`; [`SpscConsumer::is_empty`] guarantees an
///    `Acquire` load of `head` before returning `true`).
/// 2. The Waker MUST call [`Self::wake_if_parked`] after every state store that can flip
///    `still_idle()` from `true` to `false` (never gating solely on [`SpscProducer::try_push`]'s
///    cached `was_empty` hint or a modulo pop counter before potentially-blocking work).
#[derive(Debug)]
pub struct ThreadWakeSignal {
    parked: CachePadded<AtomicBool>,
    target: TargetSlot,
    park_count: CachePadded<TelemetryAtomicU64>,
    unpark_count: CachePadded<TelemetryAtomicU64>,
}

impl Default for ThreadWakeSignal {
    fn default() -> Self {
        Self::new_unbound()
    }
}

impl ThreadWakeSignal {
    /// Construct a wake signal bound immediately to `target_thread`.
    #[must_use]
    pub fn new(target_thread: Thread) -> Self {
        Self {
            parked: CachePadded::new(AtomicBool::new(false)),
            target: TargetSlot::new_bound(target_thread),
            park_count: CachePadded::new(TelemetryAtomicU64::new(0)),
            unpark_count: CachePadded::new(TelemetryAtomicU64::new(0)),
        }
    }

    /// Construct an unbound wake signal whose sleeper thread will be registered once via
    /// [`Self::register_sleeper`] before parking.
    #[must_use]
    pub fn new_unbound() -> Self {
        Self {
            parked: CachePadded::new(AtomicBool::new(false)),
            target: TargetSlot::new_empty(),
            park_count: CachePadded::new(TelemetryAtomicU64::new(0)),
            unpark_count: CachePadded::new(TelemetryAtomicU64::new(0)),
        }
    }

    /// Return the total number of times the sleeper thread entered `std::thread::park()` on this signal.
    #[inline]
    pub fn park_count(&self) -> u64 {
        self.park_count.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Return the total number of times a waker thread invoked `Thread::unpark()` on this signal.
    #[inline]
    pub fn unpark_count(&self) -> u64 {
        self.unpark_count.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Return `true` if the sleeper thread is currently armed/parked inside
    /// [`Self::park_if_still_idle`].
    #[inline]
    pub fn is_parked(&self) -> bool {
        self.parked.load(Ordering::Acquire)
    }

    /// Idempotently register the sleeper's [`Thread`] handle (safe to call from both spawner and
    /// newly spawned worker).
    #[inline]
    pub fn register_sleeper(&self, thread: Thread) {
        self.target.register(thread);
    }

    /// Wake the sleeper if it has armed `parked == true`.
    ///
    /// Must be called **after** the caller's `Ordering::Release` store that publishes new work or
    /// sets `disconnected = true`. Uses `Relaxed` atomic load + explicit `fence(Ordering::SeqCst)`
    /// (matching both C++20 `[atomics.fences]` p4 and `loom 0.7`'s fence model).
    #[inline]
    pub fn wake_if_parked(&self) {
        fence(Ordering::SeqCst);
        if self.parked.load(Ordering::Relaxed) && self.target.unpark_if_set() {
            self.unpark_count
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Unconditionally unpark the sleeper (used on shutdown and disconnect `Drop`).
    #[inline]
    pub fn wake_unconditional(&self) {
        fence(Ordering::SeqCst);
        if self.target.unpark_if_set() {
            self.unpark_count
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Park the current thread only if `still_idle()` remains `true` after publishing `parked = true`
    /// across a `SeqCst` fence.
    #[inline]
    pub fn park_if_still_idle(&self, mut still_idle: impl FnMut() -> bool) {
        self.parked.store(true, Ordering::Relaxed);
        fence(Ordering::SeqCst);
        if still_idle() {
            self.park_count
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            sync::thread::park();
        }
        self.parked.store(false, Ordering::Release);
    }
}

/// Error returned by [`SpscProducer::try_push`].
#[derive(Debug, PartialEq, Eq)]
pub enum PushError<T> {
    /// Ring buffer is currently full; returns the unpushed item back to the caller.
    Full(T),
    /// Consumer endpoint was dropped (disconnected); returns the unpushed item.
    Disconnected(T),
}

impl<T> PushError<T> {
    #[inline]
    pub fn into_inner(self) -> T {
        match self {
            Self::Full(v) | Self::Disconnected(v) => v,
        }
    }

    #[inline]
    pub const fn is_disconnected(&self) -> bool {
        matches!(self, Self::Disconnected(_))
    }
}

struct SpscInner<T> {
    buf: Box<[SlotCell<T>]>,
    mask: usize,
    cap: usize,
    /// Producer-owned write cursor on its own 64-byte cache line.
    head: CachePadded<AtomicUsize>,
    /// Consumer-owned read cursor on a distinct 64-byte cache line.
    tail: CachePadded<AtomicUsize>,
    /// Set to `true` when either endpoint drops, preventing indefinite backpressure hangs.
    disconnected: CachePadded<AtomicBool>,
}

// SAFETY: `SpscInner<T>` enforces single-producer / single-consumer slot ownership:
// - Producer exclusively accesses slots `[head..tail + cap)` and writes `head` with `Release`.
// - Consumer exclusively accesses slots `[tail..head)` and writes `tail` with `Release`.
// - `SpscProducer<T>` and `SpscConsumer<T>` are non-`Clone` and `!Sync`, guaranteeing at most one
//   producer and one consumer exist at any time; `T: Send` permits transferring items across threads.
unsafe impl<T: Send> Sync for SpscInner<T> {}

impl<T> Drop for SpscInner<T> {
    fn drop(&mut self) {
        // Both producer and consumer are dropped (last `Arc` reference), so we have exclusive access.
        let mut idx = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Relaxed);
        while idx != head {
            // SAFETY: Every slot in `[tail..head)` was initialized by the producer and never popped.
            unsafe {
                self.buf[idx & self.mask].drop_in_place();
            }
            idx = idx.wrapping_add(1);
        }
    }
}

/// Error returned by [`SpscProducer::try_push_slice`] when the consumer endpoint has been dropped.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DisconnectedError;

/// Producer endpoint of a bounded cache-line-aligned lock-free SPSC ring buffer.
///
/// `!Sync` and non-`Clone`: owned exclusively by a single producer thread.
pub struct SpscProducer<T> {
    inner: Arc<SpscInner<T>>,
    local_head: Cell<usize>,
    cached_tail: Cell<usize>,
    peer_wake_on_drop: Option<Arc<ThreadWakeSignal>>,
}

/// Consumer endpoint of a bounded cache-line-aligned lock-free SPSC ring buffer.
///
/// `!Sync` and non-`Clone`: owned exclusively by a single consumer thread.
pub struct SpscConsumer<T> {
    inner: Arc<SpscInner<T>>,
    local_tail: Cell<usize>,
    cached_head: Cell<usize>,
    peer_wake_on_drop: Option<Arc<ThreadWakeSignal>>,
}

// SAFETY: `SpscProducer<T>` may be moved to another thread when `T: Send` because it holds unique
// producer ownership of `SpscInner<T>` (never `Sync`, never `Clone`).
unsafe impl<T: Send> Send for SpscProducer<T> {}
// SAFETY: `SpscConsumer<T>` may be moved to another thread when `T: Send` because it holds unique
// consumer ownership of `SpscInner<T>` (never `Sync`, never `Clone`).
unsafe impl<T: Send> Send for SpscConsumer<T> {}

/// Create a bounded lock-free SPSC ring buffer with power-of-two capacity `cap` (`>= 2`).
///
/// # Panics
/// Panics if `cap < 2`, `!cap.is_power_of_two()`, or `cap > (usize::MAX >> 2)`.
#[must_use]
pub fn spsc_channel<T>(cap: usize) -> (SpscProducer<T>, SpscConsumer<T>) {
    spsc_channel_with_wakes(cap, None, None)
}

/// Create a bounded lock-free SPSC ring buffer with optional peer wake signals triggered
/// unconditionally if either endpoint drops (Guardrail #2 disconnect/panic deadlock freedom).
///
/// # Panics
/// Panics if `cap < 2`, `!cap.is_power_of_two()`, or `cap > (usize::MAX >> 2)`.
#[must_use]
pub fn spsc_channel_with_wakes<T>(
    cap: usize,
    consumer_wake_on_producer_drop: Option<Arc<ThreadWakeSignal>>,
    producer_wake_on_consumer_drop: Option<Arc<ThreadWakeSignal>>,
) -> (SpscProducer<T>, SpscConsumer<T>) {
    assert!(
        cap >= 2 && cap.is_power_of_two(),
        "SPSC capacity must be a power of two >= 2 (got {cap})"
    );
    assert!(
        cap <= (usize::MAX >> 2),
        "SPSC capacity {cap} exceeds safe wraparound limit"
    );

    let mut slots = Vec::with_capacity(cap);
    for _ in 0..cap {
        slots.push(SlotCell::uninit());
    }

    let inner = Arc::new(SpscInner {
        buf: slots.into_boxed_slice(),
        mask: cap - 1,
        cap,
        head: CachePadded::new(AtomicUsize::new(0)),
        tail: CachePadded::new(AtomicUsize::new(0)),
        disconnected: CachePadded::new(AtomicBool::new(false)),
    });

    let producer = SpscProducer {
        inner: Arc::clone(&inner),
        local_head: Cell::new(0),
        cached_tail: Cell::new(0),
        peer_wake_on_drop: consumer_wake_on_producer_drop,
    };
    let consumer = SpscConsumer {
        inner,
        local_tail: Cell::new(0),
        cached_head: Cell::new(0),
        peer_wake_on_drop: producer_wake_on_consumer_drop,
    };
    (producer, consumer)
}

impl<T> SpscProducer<T> {
    /// Total fixed slot capacity of this ring buffer.
    #[inline(always)]
    pub fn capacity(&self) -> usize {
        self.inner.cap
    }

    /// Return `true` if the consumer endpoint has been dropped.
    #[inline(always)]
    pub fn is_disconnected(&self) -> bool {
        self.inner.disconnected.load(Ordering::Acquire)
    }

    /// Approximate number of currently free slots (refreshes `cached_tail` if needed).
    ///
    /// Dekker invariant: never returns `0` without first performing a fresh `Ordering::Acquire`
    /// load of `inner.tail`, so `free_slots() == 0` is safe inside
    /// [`ThreadWakeSignal::park_if_still_idle`].
    #[inline]
    pub fn free_slots(&self) -> usize {
        let head = self.local_head.get();
        let mut tail = self.cached_tail.get();
        let mut used = head.wrapping_sub(tail);
        if used >= self.inner.cap {
            tail = self.inner.tail.load(Ordering::Acquire);
            self.cached_tail.set(tail);
            used = head.wrapping_sub(tail);
        }
        self.inner.cap.saturating_sub(used)
    }

    /// Approximate number of unread items currently buffered in the ring.
    #[inline]
    pub fn len(&self) -> usize {
        let head = self.local_head.get();
        let tail = self.inner.tail.load(Ordering::Acquire);
        self.cached_tail.set(tail);
        head.wrapping_sub(tail)
    }

    /// Return `true` when the consumer has caught up to all pushed items.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Attempt to push `value` without blocking.
    ///
    /// Returns `Ok(was_empty_hint)` where `was_empty_hint` is `true` if `local_head == cached_tail`
    /// right before publishing `value`. Because `cached_tail` may lag behind `inner.tail`,
    /// `was_empty_hint` can be `false` even when the consumer has already drained the ring and
    /// parked; Dekker-safe callers MUST invoke [`ThreadWakeSignal::wake_if_parked`] unconditionally
    /// (or at every bounded non-blocking burst boundary) rather than gating solely on this hint.
    #[inline]
    pub fn try_push(&mut self, value: T) -> Result<bool, PushError<T>> {
        if self.inner.disconnected.load(Ordering::Acquire) {
            return Err(PushError::Disconnected(value));
        }

        let head = self.local_head.get();
        let mut tail = self.cached_tail.get();
        if head.wrapping_sub(tail) >= self.inner.cap {
            tail = self.inner.tail.load(Ordering::Acquire);
            self.cached_tail.set(tail);
            if head.wrapping_sub(tail) >= self.inner.cap {
                return Err(PushError::Full(value));
            }
        }

        let was_empty = head == tail;
        let slot = head & self.inner.mask;
        // SAFETY: `head.wrapping_sub(tail) < cap`, so slot `head & mask` is uninitialized and
        // exclusively owned by this single producer until `head` is published via `Release`.
        unsafe {
            self.inner.buf[slot].write(value);
        }

        let next_head = head.wrapping_add(1);
        self.local_head.set(next_head);
        self.inner.head.store(next_head, Ordering::Release);
        Ok(was_empty)
    }

    /// Push as many elements from `items` as currently fit in one batched `Release` store.
    ///
    /// Returns `Ok(pushed_count)` or `Err(DisconnectedError)` if the consumer has disconnected.
    pub fn try_push_slice(&mut self, items: &[T]) -> Result<usize, DisconnectedError>
    where
        T: Copy,
    {
        if self.inner.disconnected.load(Ordering::Acquire) {
            return Err(DisconnectedError);
        }
        if items.is_empty() {
            return Ok(0);
        }

        let head = self.local_head.get();
        let mut tail = self.cached_tail.get();
        let mut free = self.inner.cap.saturating_sub(head.wrapping_sub(tail));
        if free < items.len() {
            tail = self.inner.tail.load(Ordering::Acquire);
            self.cached_tail.set(tail);
            free = self.inner.cap.saturating_sub(head.wrapping_sub(tail));
        }
        let count = free.min(items.len());
        if count == 0 {
            return Ok(0);
        }

        #[cfg(not(all(test, loom)))]
        {
            let start = head & self.inner.mask;
            let first_len = count.min(self.inner.cap - start);
            let second_len = count - first_len;

            // SAFETY: Slots `[head .. head + count)` are exclusively owned by this producer
            // (`count <= free`) and split into at most two contiguous in-bounds sub-ranges of `buf`.
            // `SlotCell<T>` is `#[repr(transparent)]` over `UnsafeCell<MaybeUninit<T>>`.
            unsafe {
                let base = self.inner.buf.as_ptr() as *mut T;
                core::ptr::copy_nonoverlapping(items.as_ptr(), base.add(start), first_len);
                if second_len > 0 {
                    core::ptr::copy_nonoverlapping(items.as_ptr().add(first_len), base, second_len);
                }
            }
        }
        #[cfg(all(test, loom))]
        {
            for (offset, &item) in items[..count].iter().enumerate() {
                let slot = head.wrapping_add(offset) & self.inner.mask;
                // SAFETY: `count <= free`, so each slot is exclusively owned by this producer.
                unsafe {
                    self.inner.buf[slot].write(item);
                }
            }
        }

        let next_head = head.wrapping_add(count);
        self.local_head.set(next_head);
        self.inner.head.store(next_head, Ordering::Release);
        Ok(count)
    }
}

impl<T> Drop for SpscProducer<T> {
    fn drop(&mut self) {
        self.inner.disconnected.store(true, Ordering::Release);
        if let Some(ref wake) = self.peer_wake_on_drop {
            wake.wake_unconditional();
        }
    }
}

impl<T> SpscConsumer<T> {
    /// Total fixed slot capacity of this ring buffer.
    #[inline(always)]
    pub fn capacity(&self) -> usize {
        self.inner.cap
    }

    /// Return `true` if the producer endpoint has been dropped.
    #[inline(always)]
    pub fn is_disconnected(&self) -> bool {
        self.inner.disconnected.load(Ordering::Acquire)
    }

    /// Return `true` if no unread items are currently available (refreshes `cached_head`).
    ///
    /// Dekker invariant: never returns `true` without first performing a fresh `Ordering::Acquire`
    /// load of `inner.head`, so `is_empty()` is safe inside
    /// [`ThreadWakeSignal::park_if_still_idle`].
    #[inline]
    pub fn is_empty(&mut self) -> bool {
        let tail = self.local_tail.get();
        let mut head = self.cached_head.get();
        if tail == head {
            head = self.inner.head.load(Ordering::Acquire);
            self.cached_head.set(head);
        }
        tail == head
    }

    /// Peek at the next unread item without removing it from the ring.
    #[cfg(not(all(test, loom)))]
    #[inline]
    pub fn peek(&mut self) -> Option<&T> {
        let tail = self.local_tail.get();
        let mut head = self.cached_head.get();
        if tail == head {
            head = self.inner.head.load(Ordering::Acquire);
            self.cached_head.set(head);
            if tail == head {
                return None;
            }
        }
        let slot = tail & self.inner.mask;
        // SAFETY: `head` was loaded with `Acquire` and `tail != head`, so `buf[slot]` is
        // initialized and immutable while `&mut self` prevents concurrent pops.
        Some(unsafe { self.inner.buf[slot].as_ref() })
    }

    /// Attempt to pop the next unread item without blocking.
    #[inline]
    pub fn try_pop(&mut self) -> Option<T> {
        let tail = self.local_tail.get();
        let mut head = self.cached_head.get();
        if tail == head {
            head = self.inner.head.load(Ordering::Acquire);
            self.cached_head.set(head);
            if tail == head {
                return None;
            }
        }
        let slot = tail & self.inner.mask;
        // SAFETY: `head` was observed via `Acquire` and `tail != head`, so `buf[slot]` was
        // initialized by the producer and is exclusively owned by this consumer until `tail` updates.
        let value = unsafe { self.inner.buf[slot].read() };
        let next_tail = tail.wrapping_add(1);
        self.local_tail.set(next_tail);
        self.inner.tail.store(next_tail, Ordering::Release);
        Some(value)
    }

    /// Pop up to `out.len()` items in one batched `Release` store.
    pub fn try_pop_slice(&mut self, out: &mut [T]) -> usize
    where
        T: Copy,
    {
        if out.is_empty() {
            return 0;
        }
        let tail = self.local_tail.get();
        let mut head = self.cached_head.get();
        let mut avail = head.wrapping_sub(tail);
        if avail < out.len() {
            head = self.inner.head.load(Ordering::Acquire);
            self.cached_head.set(head);
            avail = head.wrapping_sub(tail);
        }
        let count = avail.min(out.len());
        if count == 0 {
            return 0;
        }

        #[cfg(not(all(test, loom)))]
        {
            let start = tail & self.inner.mask;
            let first_len = count.min(self.inner.cap - start);
            let second_len = count - first_len;

            // SAFETY: Slots `[tail .. tail + count)` were initialized before `head`'s `Release` store
            // observed via `Acquire`, and `SlotCell<T>` is `#[repr(transparent)]` over `T`.
            unsafe {
                let base = self.inner.buf.as_ptr() as *const T;
                core::ptr::copy_nonoverlapping(base.add(start), out.as_mut_ptr(), first_len);
                if second_len > 0 {
                    core::ptr::copy_nonoverlapping(
                        base,
                        out.as_mut_ptr().add(first_len),
                        second_len,
                    );
                }
            }
        }
        #[cfg(all(test, loom))]
        {
            for (offset, dst) in out[..count].iter_mut().enumerate() {
                let slot = tail.wrapping_add(offset) & self.inner.mask;
                // SAFETY: `count <= avail`, so each slot was initialized before `head`'s `Release`.
                *dst = unsafe { self.inner.buf[slot].read() };
            }
        }

        let next_tail = tail.wrapping_add(count);
        self.local_tail.set(next_tail);
        self.inner.tail.store(next_tail, Ordering::Release);
        count
    }
}

impl<T> Drop for SpscConsumer<T> {
    fn drop(&mut self) {
        self.inner.disconnected.store(true, Ordering::Release);
        if let Some(ref wake) = self.peer_wake_on_drop {
            wake.wake_unconditional();
        }
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn spsc_cache_line_layout_and_basic_wraparound() {
        assert_eq!(align_of::<CachePadded<AtomicUsize>>(), 64);
        assert_eq!(align_of::<CachePadded<AtomicBool>>(), 64);

        let (mut tx, mut rx) = spsc_channel::<u32>(4);
        assert_eq!(tx.capacity(), 4);
        assert!(rx.is_empty());

        for round in 0..16u32 {
            for i in 0..4u32 {
                assert!(tx.try_push(round * 10 + i).is_ok());
            }
            assert_eq!(tx.try_push(999), Err(PushError::Full(999)));
            assert_eq!(rx.peek(), Some(&(round * 10)));
            for i in 0..4u32 {
                assert_eq!(rx.try_pop(), Some(round * 10 + i));
            }
            assert_eq!(rx.try_pop(), None);
        }
    }

    #[test]
    fn spsc_index_wrapping_across_usize_max() {
        let (mut tx, mut rx) = spsc_channel::<u64>(8);
        // Simulate cursors right below `usize::MAX` to verify modular arithmetic across overflow.
        let near_max = usize::MAX - 3;
        tx.inner.head.store(near_max, Ordering::Relaxed);
        tx.inner.tail.store(near_max, Ordering::Relaxed);
        tx.local_head.set(near_max);
        tx.cached_tail.set(near_max);
        rx.local_tail.set(near_max);
        rx.cached_head.set(near_max);

        for i in 0..64u64 {
            assert!(tx.try_push(i).is_ok());
            assert_eq!(rx.try_pop(), Some(i));
        }
        assert!(tx.local_head.get() < 128);
        assert_eq!(tx.local_head.get(), rx.local_tail.get());
    }

    #[test]
    fn spsc_slice_batch_wraparound_and_drop_cleanup() {
        let (mut tx, mut rx) = spsc_channel::<u32>(8);
        assert_eq!(tx.try_push_slice(&[1, 2, 3, 4, 5]), Ok(5));
        let mut out = [0u32; 3];
        assert_eq!(rx.try_pop_slice(&mut out), 3);
        assert_eq!(out, [1, 2, 3]);
        // Push 6 more across the wrap boundary (slots 5,6,7,0,1,2).
        assert_eq!(tx.try_push_slice(&[6, 7, 8, 9, 10, 11, 12]), Ok(6));
        let mut out2 = [0u32; 8];
        assert_eq!(rx.try_pop_slice(&mut out2), 8);
        assert_eq!(out2, [4, 5, 6, 7, 8, 9, 10, 11]);

        // Verify non-Copy items left unread in the ring are dropped cleanly with zero leaks.
        let dropped = Arc::new(AtomicUsize::new(0));
        struct DropTracker(Arc<AtomicUsize>);
        impl Drop for DropTracker {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
        {
            let (mut dtx, mut drx) = spsc_channel::<DropTracker>(8);
            for _ in 0..5 {
                assert!(dtx.try_push(DropTracker(Arc::clone(&dropped))).is_ok());
            }
            let _ = drx.try_pop(); // drops 1 here
            let _ = drx.try_pop(); // drops 1 here
            assert_eq!(dropped.load(Ordering::Relaxed), 2);
            // Remaining 3 drop when both endpoints drop!
        }
        assert_eq!(dropped.load(Ordering::Relaxed), 5);
    }

    #[test]
    fn spsc_disconnect_wakes_parked_peer_without_deadlock() {
        let wake_main = Arc::new(ThreadWakeSignal::new(std::thread::current()));
        let (mut tx, rx) = spsc_channel_with_wakes::<u32>(4, None, Some(Arc::clone(&wake_main)));

        // Fill ring completely so producer would block on push, then have consumer thread drop!
        for i in 0..4 {
            assert!(tx.try_push(i).is_ok());
        }
        let handle = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(5));
            drop(rx);
        });

        let mut disconnected_seen = false;
        for _ in 0..10_000 {
            match tx.try_push(42) {
                Err(PushError::Disconnected(42)) => {
                    disconnected_seen = true;
                    break;
                }
                Err(PushError::Full(_)) => {
                    wake_main.park_if_still_idle(|| !tx.is_disconnected() && tx.free_slots() == 0);
                }
                Ok(_) => panic!("ring should remain full until consumer drops"),
                Err(PushError::Disconnected(v)) => panic!("wrong value {v}"),
            }
        }
        handle.join().expect("consumer thread should join cleanly");
        assert!(disconnected_seen);
    }

    #[test]
    fn spsc_multithreaded_one_million_message_stress_and_dekker_wake() {
        const TOTAL: u64 = 1_000_000;
        let wake_worker = Arc::new(ThreadWakeSignal::new_unbound());
        let wake_main = Arc::new(ThreadWakeSignal::new(std::thread::current()));

        let (mut tx, mut rx) = spsc_channel_with_wakes::<u64>(
            1024,
            Some(Arc::clone(&wake_worker)),
            Some(Arc::clone(&wake_main)),
        );

        let w_wake = Arc::clone(&wake_worker);
        let m_wake = Arc::clone(&wake_main);
        let consumer = std::thread::spawn(move || {
            w_wake.register_sleeper(std::thread::current());
            let mut expected = 0u64;
            let mut spins = 0u32;
            while expected < TOTAL {
                if let Some(v) = rx.try_pop() {
                    assert_eq!(v, expected, "out-of-order or corrupted SPSC item");
                    expected += 1;
                    spins = 0;
                    if (expected & 0xFF) == 0 {
                        m_wake.wake_if_parked();
                    }
                } else if rx.is_disconnected() {
                    break;
                } else if spins < 128 {
                    spins += 1;
                    core::hint::spin_loop();
                } else {
                    m_wake.wake_if_parked();
                    w_wake.park_if_still_idle(|| rx.is_empty() && !rx.is_disconnected());
                    spins = 0;
                }
            }
            m_wake.wake_if_parked();
            expected
        });
        wake_worker.register_sleeper(consumer.thread().clone());

        let mut sent = 0u64;
        while sent < TOTAL {
            match tx.try_push(sent) {
                Ok(was_empty) => {
                    sent += 1;
                    if was_empty || (sent & 0xFF) == 0 {
                        wake_worker.wake_if_parked();
                    }
                }
                Err(PushError::Full(_)) => {
                    wake_worker.wake_if_parked();
                    wake_main.park_if_still_idle(|| !tx.is_disconnected() && tx.free_slots() == 0);
                }
                Err(PushError::Disconnected(_)) => panic!("consumer disconnected early"),
            }
        }
        wake_worker.wake_if_parked();

        let received = consumer.join().expect("consumer thread panicked");
        assert_eq!(received, TOTAL);
    }
}

/// Loom 0.7 Dekker `fence(Ordering::SeqCst)` verification & mutation tests.
///
/// Runs under `CARGO_TARGET_DIR=target/loom RUSTFLAGS="--cfg loom" cargo test -p ps2-common --lib --release`.
#[cfg(all(test, loom))]
mod loom_dekker_mutation_tests {
    use loom::sync::atomic::{fence, AtomicBool, AtomicUsize, Ordering};
    use loom::sync::Arc;
    use loom::thread;

    #[test]
    fn loom_dekker_seqcst_fence_prevents_lost_wakeup() {
        loom::model(|| {
            let ready = Arc::new(AtomicUsize::new(0));
            let parked = Arc::new(AtomicBool::new(false));

            let r_rx = Arc::clone(&ready);
            let p_rx = Arc::clone(&parked);
            // Spawn the sleeper so the waker (main) calls `join()` without ever being an
            // `unpark()` target during `loom`'s `Notify::wait()`.
            let sleeper = thread::spawn(move || {
                // Exact `ThreadWakeSignal::park_if_still_idle`:
                // `parked.store(true, Relaxed)` + `fence(SeqCst)` + `Acquire` re-check.
                let mut spins = 0usize;
                while r_rx.load(Ordering::Acquire) == 0 {
                    spins += 1;
                    assert!(spins <= 4, "bounded park/recheck guard");
                    p_rx.store(true, Ordering::Relaxed);
                    fence(Ordering::SeqCst);
                    if r_rx.load(Ordering::Acquire) == 0 {
                        thread::park();
                    }
                    p_rx.store(false, Ordering::Release);
                }
                r_rx.load(Ordering::Acquire)
            });
            let sleeper_thread = sleeper.thread().clone();

            // Exact `SpscProducer::try_push` (`Release`) + `ThreadWakeSignal::wake_if_parked`
            // (`fence(SeqCst)` + `parked.load(Relaxed)`).
            ready.store(1, Ordering::Release);
            fence(Ordering::SeqCst);
            if parked.load(Ordering::Relaxed) {
                sleeper_thread.unpark();
            }

            assert_eq!(sleeper.join().expect("sleeper thread panicked"), 1);
        });
    }

    #[test]
    #[should_panic(expected = "lost wakeup")]
    fn loom_mutation_omitting_seqcst_fence_catches_lost_wakeup() {
        loom::model(|| {
            let ready = Arc::new(AtomicUsize::new(0));
            let parked = Arc::new(AtomicBool::new(false));

            let r_rx = Arc::clone(&ready);
            let p_rx = Arc::clone(&parked);
            // Assert the exact Dekker lost-wakeup condition (`will_park && !will_unpark`) after
            // `join()` so `loom` catches the Store-Load violation cleanly without unwinding a
            // suspended `generator` coroutine on Windows (`loom 0.7.3` `active == None` drop bug).
            let sleeper = thread::spawn(move || {
                p_rx.store(true, Ordering::Relaxed);
                // MUTATION: intentionally omit `fence(Ordering::SeqCst)` before `Acquire` re-check.
                let will_park = r_rx.load(Ordering::Acquire) == 0;
                p_rx.store(false, Ordering::Release);
                will_park
            });

            // MUTATION: intentionally omit `fence(Ordering::SeqCst)` between `Release` store
            // and `Relaxed` `parked` load; `loom` must find `(will_park && !will_unpark)`.
            ready.store(1, Ordering::Release);
            let will_unpark = parked.load(Ordering::Relaxed);

            let will_park = sleeper.join().expect("sleeper thread panicked");
            assert!(
                !(will_park && !will_unpark),
                "lost wakeup: sleeper decided to park (ready == 0) while waker saw parked == false"
            );
        });
    }
}

/// Exhaustive `loom 0.7` model checks directly over production `SpscProducer`, `SpscConsumer`,
/// and `ThreadWakeSignal`
/// (`CARGO_TARGET_DIR=target/loom RUSTFLAGS="--cfg loom" cargo test -p ps2-common --lib --release`).
#[cfg(all(test, loom))]
mod loom_spsc_tests {
    use super::*;

    #[test]
    fn loom_spsc_producer_to_consumer_empty_wake_cap2() {
        // Exhaustive (unbounded preemptions) check of producer -> consumer wakeup on empty `cap = 2`.
        loom::model(|| {
            let wake_consumer = Arc::new(ThreadWakeSignal::new_unbound());
            let (mut tx, mut rx) =
                spsc_channel_with_wakes::<u32>(2, Some(Arc::clone(&wake_consumer)), None);

            let c_wake = Arc::clone(&wake_consumer);
            let consumer = sync::thread::spawn(move || {
                c_wake.register_sleeper(sync::thread::current());
                let mut got = [0u32; 2];
                let mut count = 0usize;
                for _ in 0..8 {
                    if count == 2 {
                        break;
                    }
                    if let Some(v) = rx.try_pop() {
                        got[count] = v;
                        count += 1;
                    } else {
                        c_wake.park_if_still_idle(|| rx.is_empty() && !rx.is_disconnected());
                    }
                }
                assert_eq!(count, 2);
                got
            });
            wake_consumer.register_sleeper(consumer.thread().clone());

            assert!(tx.try_push(100).is_ok());
            wake_consumer.wake_if_parked();
            assert!(tx.try_push(200).is_ok());
            wake_consumer.wake_if_parked();

            assert_eq!(consumer.join().expect("consumer join"), [100, 200]);
        });
    }

    #[test]
    fn loom_spsc_consumer_to_producer_full_backpressure_wake_cap2() {
        // Exhaustive (unbounded preemptions) check of consumer -> producer full-ring wakeup on `cap = 2`.
        loom::model(|| {
            let wake_producer = Arc::new(ThreadWakeSignal::new_unbound());
            let (mut tx, mut rx) =
                spsc_channel_with_wakes::<u32>(2, None, Some(Arc::clone(&wake_producer)));

            assert!(tx.try_push(10).is_ok());
            assert!(tx.try_push(20).is_ok());

            let p_wake = Arc::clone(&wake_producer);
            let producer = sync::thread::spawn(move || {
                p_wake.register_sleeper(sync::thread::current());
                let mut pushed = false;
                for _ in 0..8 {
                    match tx.try_push(30) {
                        Ok(_) => {
                            pushed = true;
                            break;
                        }
                        Err(PushError::Full(_)) => {
                            p_wake.park_if_still_idle(|| {
                                !tx.is_disconnected() && tx.free_slots() == 0
                            });
                        }
                        Err(PushError::Disconnected(_)) => panic!("unexpected disconnect"),
                    }
                }
                assert!(pushed);
            });
            wake_producer.register_sleeper(producer.thread().clone());

            // Pop first two items, waking the full-blocked producer unconditionally after each pop.
            assert_eq!(rx.try_pop(), Some(10));
            wake_producer.wake_if_parked();
            assert_eq!(rx.try_pop(), Some(20));
            wake_producer.wake_if_parked();

            producer.join().expect("producer join");
            assert_eq!(rx.try_pop(), Some(30));
        });
    }

    #[test]
    fn loom_spsc_bidirectional_dekker_push_pop_cap2() {
        // Simultaneous bidirectional empty-wake + full-backpressure wake (`cap = 2`, `TOTAL = 3`)
        // with `preemption_bound = Some(2)` (complementing the unbounded directional tests above).
        const TOTAL: u32 = 3;
        let mut builder = loom::model::Builder::new();
        builder.preemption_bound = Some(2);
        builder.check(|| {
            let wake_consumer = Arc::new(ThreadWakeSignal::new_unbound());
            let wake_producer = Arc::new(ThreadWakeSignal::new_unbound());

            let (mut tx, mut rx) = spsc_channel_with_wakes::<u32>(
                2,
                Some(Arc::clone(&wake_consumer)),
                Some(Arc::clone(&wake_producer)),
            );

            let c_self_wake = Arc::clone(&wake_consumer);
            let c_peer_wake = Arc::clone(&wake_producer);
            let consumer = sync::thread::spawn(move || {
                c_self_wake.register_sleeper(sync::thread::current());
                let mut expected = 0u32;
                let mut iters = 0usize;
                while expected < TOTAL {
                    iters += 1;
                    assert!(iters <= 32, "consumer exceeded bounded iteration cap");
                    if let Some(v) = rx.try_pop() {
                        assert_eq!(v, expected, "out-of-order SPSC value");
                        expected += 1;
                        c_peer_wake.wake_if_parked();
                    } else {
                        c_peer_wake.wake_if_parked();
                        c_self_wake.park_if_still_idle(|| rx.is_empty() && !rx.is_disconnected());
                    }
                }
                c_peer_wake.wake_if_parked();
                expected
            });
            wake_consumer.register_sleeper(consumer.thread().clone());

            let p_self_wake = Arc::clone(&wake_producer);
            let p_peer_wake = Arc::clone(&wake_consumer);
            let producer = sync::thread::spawn(move || {
                p_self_wake.register_sleeper(sync::thread::current());
                let mut sent = 0u32;
                let mut iters = 0usize;
                while sent < TOTAL {
                    iters += 1;
                    assert!(iters <= 32, "producer exceeded bounded iteration cap");
                    match tx.try_push(sent) {
                        Ok(_) => {
                            sent += 1;
                            p_peer_wake.wake_if_parked();
                        }
                        Err(PushError::Full(_)) => {
                            p_peer_wake.wake_if_parked();
                            p_self_wake.park_if_still_idle(|| {
                                !tx.is_disconnected() && tx.free_slots() == 0
                            });
                        }
                        Err(PushError::Disconnected(_)) => panic!("consumer disconnected early"),
                    }
                }
                p_peer_wake.wake_if_parked();
                sent
            });
            wake_producer.register_sleeper(producer.thread().clone());

            assert_eq!(producer.join().expect("producer thread panicked"), TOTAL);
            assert_eq!(consumer.join().expect("consumer thread panicked"), TOTAL);
        });
    }

    #[test]
    fn loom_spsc_disconnect_wakes_parked_producer_cap2() {
        loom::model(|| {
            let wake_producer = Arc::new(ThreadWakeSignal::new_unbound());
            let (mut tx, rx) =
                spsc_channel_with_wakes::<u32>(2, None, Some(Arc::clone(&wake_producer)));

            assert!(tx.try_push(10).is_ok());
            assert!(tx.try_push(20).is_ok());

            let p_wake = Arc::clone(&wake_producer);
            let producer = sync::thread::spawn(move || {
                p_wake.register_sleeper(sync::thread::current());
                let mut disconnected = false;
                for _ in 0..8 {
                    match tx.try_push(30) {
                        Err(PushError::Disconnected(30)) => {
                            disconnected = true;
                            break;
                        }
                        Err(PushError::Full(_)) => {
                            p_wake.park_if_still_idle(|| {
                                !tx.is_disconnected() && tx.free_slots() == 0
                            });
                        }
                        other => {
                            panic!("unexpected push result on full disconnecting ring: {other:?}")
                        }
                    }
                }
                disconnected
            });
            wake_producer.register_sleeper(producer.thread().clone());

            drop(rx);
            assert!(producer.join().expect("producer join"));
        });
    }

    #[test]
    fn loom_spsc_disconnect_wakes_parked_consumer_cap2() {
        loom::model(|| {
            let wake_worker = Arc::new(ThreadWakeSignal::new_unbound());
            let (tx, mut rx) =
                spsc_channel_with_wakes::<u32>(2, Some(Arc::clone(&wake_worker)), None);

            let w_wake = Arc::clone(&wake_worker);
            let consumer = sync::thread::spawn(move || {
                w_wake.register_sleeper(sync::thread::current());
                let mut saw_disconnect = false;
                for _ in 0..8 {
                    if rx.try_pop().is_some() {
                        panic!("no items were pushed");
                    }
                    if rx.is_disconnected() {
                        saw_disconnect = true;
                        break;
                    }
                    w_wake.park_if_still_idle(|| rx.is_empty() && !rx.is_disconnected());
                }
                saw_disconnect
            });
            wake_worker.register_sleeper(consumer.thread().clone());

            drop(tx);
            assert!(consumer.join().expect("consumer join"));
        });
    }
}
