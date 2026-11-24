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
    /// `SSSE3` (`pshufb`, `pabsw`, `pabsd`, `palignr`).
    pub ssse3: bool,
    /// `SSE4.1` (Tier A baseline for EE MMI/VU SIMD paths: `pmaxsd`, `pminsd`, `pmaxud`, `pminud`, `pblendvb`).
    pub sse4_1: bool,
    /// `AVX2` 128/256-bit VEX integer/vector extension (`vpsllvd`, `vpsrlvd`, `vpsravd`, 3-op VEX).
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
                ssse3: std::arch::is_x86_feature_detected!("ssse3"),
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

    /// Return a feature set clamped to at most the capabilities supported by `self` (used by tests
    /// to verify `SSE2`, `SSE4.1`, and `AVX2+FMA` codegen tiers safely on the same host).
    #[must_use]
    pub const fn clamp_to(self, cap: Self) -> Self {
        Self {
            sse2: self.sse2 && cap.sse2,
            ssse3: self.ssse3 && cap.ssse3,
            sse4_1: self.sse4_1 && cap.sse4_1,
            avx2: self.avx2 && cap.avx2,
            fma: self.fma && cap.fma,
        }
    }

    /// Feature mask representing baseline `SSE2` only.
    pub const SSE2_ONLY: Self = Self {
        sse2: true,
        ssse3: false,
        sse4_1: false,
        avx2: false,
        fma: false,
    };

    /// Feature mask representing `SSE2 + SSSE3 + SSE4.1` (without `AVX2`/`FMA`).
    pub const SSE41_ONLY: Self = Self {
        sse2: true,
        ssse3: true,
        sse4_1: true,
        avx2: false,
        fma: false,
    };

    /// Return a compact human-readable label describing the active SIMD tier.
    #[must_use]
    pub const fn tier_label(&self) -> &'static str {
        if self.avx2 && self.fma {
            "AVX2+FMA"
        } else if self.avx2 {
            "AVX2"
        } else if self.sse4_1 {
            "SSE4.1"
        } else if self.sse2 {
            "SSE2"
        } else {
            "scalar"
        }
    }
}
