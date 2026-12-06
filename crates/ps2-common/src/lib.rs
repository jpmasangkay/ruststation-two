//! Common foundation types, non-IEEE 754 `ps2float` arithmetic, and virtual memory
//! primitives shared across the PS2 emulator workspace.

#[cfg(feature = "host-env")]
pub mod host_env;
pub mod ps2float;
pub mod spsc;
pub mod types;
pub mod vmem;

/// Log2 byte size of each RDRAM self-modifying-code (SMC) tracking granule (`2^8 = 256` bytes).
/// Single source of truth shared across `Bus`, `EeDmac`, and `ps2-jit` (`EeJit` and `IopJit`).
pub const SMC_GRANULE_SHIFT: u32 = 8;
/// Byte size of one SMC tracking granule (`256` bytes).
pub const SMC_GRANULE_SIZE: usize = 1 << SMC_GRANULE_SHIFT;
/// Number of 64-bit bitmap words covering 32 MiB EE Main RDRAM at [`SMC_GRANULE_SIZE`] resolution
/// (`32 MiB / 256 / 64 = 2,048` words = `16 KiB`, `131,072` granules).
pub const EE_SMC_BITMAP_WORDS: usize = (32 * 1024 * 1024) >> (SMC_GRANULE_SHIFT + 6);
/// Number of 64-bit summary words indexing [`EE_SMC_BITMAP_WORDS`] (`2,048 / 64 = 32` words = `256` B).
pub const EE_SMC_SUMMARY_WORDS: usize = EE_SMC_BITMAP_WORDS >> 6;

const _: () = {
    assert!(SMC_GRANULE_SHIFT == 8);
    assert!(SMC_GRANULE_SIZE == 256);
    assert!(EE_SMC_BITMAP_WORDS == 2048);
    assert!(EE_SMC_SUMMARY_WORDS == 32);
};

pub use ps2float::{ps2_clamp_f32_bits, Fcr31Flags, Ps2FloatResult};
pub use spsc::{
    spsc_channel, spsc_channel_with_wakes, CachePadded, DisconnectedError, PushError, SpscConsumer,
    SpscProducer, ThreadWakeSignal,
};
pub use types::Reg128;
pub use vmem::{
    ArenaView, DualMappedSlab, FastmemArena, FastmemError, FastmemFaultGuard, FastmemFaultSite,
    FastmemFaultSlot, FastmemSlotGuard, GuestMemory, VmemConfig,
};
