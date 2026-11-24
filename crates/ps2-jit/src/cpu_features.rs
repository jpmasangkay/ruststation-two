//! Runtime host CPU ISA feature detection for `ps2-jit`.
//!
//! Uses Rust's safe `std::arch::is_x86_feature_detected!` macro on x86-64 (never requires `AVX-512`;
//! targets `SSE2` baseline with `SSE4.1` and `AVX2+FMA` fast paths for Tier A Pascal/Coffee Lake
//! hosts and modern desktops).

/// Runtime-detected host SIMD feature set.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct HostCpuFeatures {
    /// x86-64 baseline `SSE2`.
    pub sse2: bool,
    /// `SSE4.1` (Tier A baseline for EE MMI/VU SIMD paths).
    pub sse4_1: bool,
    /// `AVX2` 256-bit integer/vector extension.
    pub avx2: bool,
    /// `FMA` fused multiply-add extension.
    pub fma: bool,
}

impl HostCpuFeatures {
    /// Query the running host CPU's SIMD features safely via `CPUID`.
    #[must_use]
    pub fn detect() -> Self {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            Self {
                sse2: std::arch::is_x86_feature_detected!("sse2"),
                sse4_1: std::arch::is_x86_feature_detected!("sse4.1"),
                avx2: std::arch::is_x86_feature_detected!("avx2"),
                fma: std::arch::is_x86_feature_detected!("fma"),
            }
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            Self::default()
        }
    }

    /// Return a compact human-readable label describing the active SIMD tier.
    #[must_use]
    pub const fn tier_label(&self) -> &'static str {
        if self.avx2 && self.fma {
            "AVX2+FMA"
        } else if self.sse4_1 {
            "SSE4.1"
        } else if self.sse2 {
            "SSE2"
        } else {
            "scalar"
        }
    }
}
