//! Common foundation types, non-IEEE 754 `ps2float` arithmetic, and virtual memory
//! primitives shared across the PS2 emulator workspace.

pub mod ps2float;
pub mod spsc;
pub mod types;
pub mod vmem;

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
