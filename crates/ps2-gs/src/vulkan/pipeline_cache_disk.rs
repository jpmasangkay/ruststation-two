//! Header-validated, atomic on-disk `VkPipelineCache` serialization (`0` `unsafe`).
//!
//! Wraps the driver's opaque `vkGetPipelineCacheData` blob in a 56-byte little-endian envelope
//! checked against `vendor_id`, `device_id`, `driver_version`, `pipeline_cache_uuid`, WGSL
//! shader-source hash, payload length cap, and payload checksum — PLUS validates the inner
//! Vulkan 1.1 `VkPipelineCacheHeaderVersionOne` fields before passing bytes to the driver.
//!
//! Any missing, truncated, corrupted, oversized, or mismatched cache file is discarded cleanly
//! with a `tracing::warn!` without ever failing Vulkan device initialization.

#![forbid(unsafe_code)]

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;

use super::caps::VulkanCaps;

/// Outer envelope magic bytes (`8` bytes).
const OUTER_MAGIC: [u8; 8] = *b"PS2VKPCA";
/// Outer envelope schema version.
const OUTER_VERSION: u32 = 1;
/// Exact byte size of the outer envelope header (`8 + 4*4 + 16 + 8 + 4*2 = 56` bytes).
const OUTER_HEADER_BYTES: usize = 56;
/// Minimum byte length of Vulkan 1.1 `VkPipelineCacheHeaderVersionOne` (`4+4+4+4+16 = 32` bytes).
const VK_HEADER_V1_MIN_BYTES: usize = 32;
/// Explicit upper bound on on-disk `VkPipelineCache` payload size (`64 MiB`).
pub const MAX_PIPELINE_CACHE_BYTES: usize = 64 * 1024 * 1024;
/// Environment variable overriding the default disk pipeline cache path (empty string disables).
pub const PIPELINE_CACHE_ENV_VAR: &str = "PS2_VK_PIPELINE_CACHE";

static TMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Identity fields used to validate on-disk `VkPipelineCache` compatibility.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PipelineCacheIdentity {
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_version: u32,
    pub pipeline_cache_uuid: [u8; vk::UUID_SIZE],
    pub shader_source_hash: u64,
}

impl PipelineCacheIdentity {
    #[inline]
    pub fn from_caps(caps: &VulkanCaps, shader_source_hash: u64) -> Self {
        Self {
            vendor_id: caps.vendor_id,
            device_id: caps.device_id,
            driver_version: caps.driver_version,
            pipeline_cache_uuid: caps.pipeline_cache_uuid,
            shader_source_hash,
        }
    }
}

/// Outcome of loading and validating an on-disk `VkPipelineCache` file.
#[derive(Debug, PartialEq, Eq)]
pub enum PipelineCacheLoadOutcome {
    /// No cache file existed yet (cold start).
    Missing,
    /// Cache file passed all outer & inner Vulkan 1.1 header checks.
    Loaded(Vec<u8>),
    /// Cache file was stale, corrupted, oversized, or mismatched and discarded cleanly.
    Discarded(&'static str),
}

/// Resolve the default OS-local disk cache path (`PS2_VK_PIPELINE_CACHE` overrides; empty disables).
///
/// Never points inside the git workspace.
pub fn default_pipeline_cache_path() -> Option<PathBuf> {
    if let Ok(env_val) = std::env::var(PIPELINE_CACHE_ENV_VAR) {
        let trimmed = env_val.trim();
        if trimmed.is_empty() {
            return None;
        }
        return Some(PathBuf::from(trimmed));
    }

    #[cfg(target_os = "windows")]
    {
        std::env::var_os("LOCALAPPDATA")
            .filter(|v| !v.is_empty())
            .map(|dir| {
                PathBuf::from(dir)
                    .join("ps2-emu")
                    .join("vk_pipeline_cache.bin")
            })
    }
    #[cfg(not(target_os = "windows"))]
    {
        if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME").filter(|v| !v.is_empty()) {
            return Some(
                PathBuf::from(xdg)
                    .join("ps2-emu")
                    .join("vk_pipeline_cache.bin"),
            );
        }
        std::env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .map(|home| {
                PathBuf::from(home)
                    .join(".cache")
                    .join("ps2-emu")
                    .join("vk_pipeline_cache.bin")
            })
    }
}

#[inline]
fn fnv1a_32(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0x811C_9DC5;
    for &b in bytes {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

/// Encode outer envelope + driver blob into a byte vector.
pub fn encode_pipeline_cache_blob(
    id: PipelineCacheIdentity,
    payload: &[u8],
) -> Result<Vec<u8>, &'static str> {
    if payload.len() > MAX_PIPELINE_CACHE_BYTES {
        return Err("pipeline cache payload exceeds 64 MiB cap");
    }
    let payload_len = u32::try_from(payload.len()).map_err(|_| "payload length overflow")?;
    let checksum = fnv1a_32(payload);

    let mut out = Vec::with_capacity(OUTER_HEADER_BYTES + payload.len());
    out.extend_from_slice(&OUTER_MAGIC);
    out.extend_from_slice(&OUTER_VERSION.to_le_bytes());
    out.extend_from_slice(&id.vendor_id.to_le_bytes());
    out.extend_from_slice(&id.device_id.to_le_bytes());
    out.extend_from_slice(&id.driver_version.to_le_bytes());
    out.extend_from_slice(&id.pipeline_cache_uuid);
    out.extend_from_slice(&id.shader_source_hash.to_le_bytes());
    out.extend_from_slice(&payload_len.to_le_bytes());
    out.extend_from_slice(&checksum.to_le_bytes());
    debug_assert_eq!(out.len(), OUTER_HEADER_BYTES);
    out.extend_from_slice(payload);
    Ok(out)
}

/// Validate both the 56-byte outer envelope and the inner Vulkan 1.1 `VkPipelineCacheHeaderVersionOne`.
pub fn validate_pipeline_cache_blob(
    bytes: &[u8],
    expected: PipelineCacheIdentity,
) -> PipelineCacheLoadOutcome {
    if bytes.len() < OUTER_HEADER_BYTES {
        return PipelineCacheLoadOutcome::Discarded("truncated outer header");
    }
    if bytes[0..8] != OUTER_MAGIC {
        return PipelineCacheLoadOutcome::Discarded("invalid outer magic");
    }
    let version = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    if version != OUTER_VERSION {
        return PipelineCacheLoadOutcome::Discarded("outer format version mismatch");
    }
    let vendor_id = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    let device_id = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let driver_version = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    if vendor_id != expected.vendor_id || device_id != expected.device_id {
        return PipelineCacheLoadOutcome::Discarded("GPU vendor/device mismatch");
    }
    if driver_version != expected.driver_version {
        return PipelineCacheLoadOutcome::Discarded("GPU driver version mismatch");
    }
    if bytes[24..40] != expected.pipeline_cache_uuid {
        return PipelineCacheLoadOutcome::Discarded("pipelineCacheUUID mismatch");
    }
    let shader_hash = u64::from_le_bytes([
        bytes[40], bytes[41], bytes[42], bytes[43], bytes[44], bytes[45], bytes[46], bytes[47],
    ]);
    if shader_hash != expected.shader_source_hash {
        return PipelineCacheLoadOutcome::Discarded("shader source hash mismatch");
    }
    let payload_len = u32::from_le_bytes([bytes[48], bytes[49], bytes[50], bytes[51]]) as usize;
    let expected_crc = u32::from_le_bytes([bytes[52], bytes[53], bytes[54], bytes[55]]);
    if payload_len > MAX_PIPELINE_CACHE_BYTES {
        return PipelineCacheLoadOutcome::Discarded("payload exceeds 64 MiB safety limit");
    }
    let payload = &bytes[OUTER_HEADER_BYTES..];
    if payload.len() != payload_len {
        return PipelineCacheLoadOutcome::Discarded("payload length mismatch/truncated");
    }
    if fnv1a_32(payload) != expected_crc {
        return PipelineCacheLoadOutcome::Discarded("payload checksum mismatch");
    }

    // Validate inner Vulkan 1.1 spec `VkPipelineCacheHeaderVersionOne`:
    //   [0..4]  headerSize (>= 32)
    //   [4..8]  headerVersion == VK_PIPELINE_CACHE_HEADER_VERSION_ONE (1)
    //   [8..12] vendorID
    //   [12..16] deviceID
    //   [16..32] pipelineCacheUUID
    if payload.len() < VK_HEADER_V1_MIN_BYTES {
        return PipelineCacheLoadOutcome::Discarded("inner VkPipelineCache header truncated");
    }
    let inner_hdr_size =
        u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]) as usize;
    let inner_hdr_ver = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
    let inner_vendor = u32::from_le_bytes([payload[8], payload[9], payload[10], payload[11]]);
    let inner_device = u32::from_le_bytes([payload[12], payload[13], payload[14], payload[15]]);
    if inner_hdr_size < VK_HEADER_V1_MIN_BYTES || inner_hdr_size > payload.len() {
        return PipelineCacheLoadOutcome::Discarded("invalid inner VkPipelineCache headerSize");
    }
    if inner_hdr_ver != (vk::PipelineCacheHeaderVersion::ONE.as_raw() as u32) {
        return PipelineCacheLoadOutcome::Discarded("unsupported inner VkPipelineCache version");
    }
    if inner_vendor != expected.vendor_id
        || inner_device != expected.device_id
        || payload[16..32] != expected.pipeline_cache_uuid
    {
        return PipelineCacheLoadOutcome::Discarded("inner VkPipelineCache device/UUID mismatch");
    }

    PipelineCacheLoadOutcome::Loaded(payload.to_vec())
}

/// Read and validate an on-disk `VkPipelineCache` file (bounded to `OUTER_HEADER_BYTES + 64 MiB`).
pub fn load_validated_pipeline_cache(
    path: &Path,
    expected: PipelineCacheIdentity,
) -> PipelineCacheLoadOutcome {
    let file = match File::open(path) {
        Ok(f) => f,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return PipelineCacheLoadOutcome::Missing;
        }
        Err(err) => {
            tracing::warn!(path = %path.display(), error = %err, "Failed to open VkPipelineCache file; starting cold");
            return PipelineCacheLoadOutcome::Discarded("I/O error opening cache file");
        }
    };

    let max_file_bytes = (OUTER_HEADER_BYTES + MAX_PIPELINE_CACHE_BYTES) as u64;
    if let Ok(meta) = file.metadata() {
        if meta.len() > max_file_bytes {
            return PipelineCacheLoadOutcome::Discarded("cache file exceeds 64 MiB safety limit");
        }
    }

    let mut buf = Vec::new();
    let mut limited = file.take(max_file_bytes.saturating_add(1));
    if let Err(err) = limited.read_to_end(&mut buf) {
        tracing::warn!(path = %path.display(), error = %err, "Failed to read VkPipelineCache file; starting cold");
        return PipelineCacheLoadOutcome::Discarded("I/O error reading cache file");
    }
    if (buf.len() as u64) > max_file_bytes {
        return PipelineCacheLoadOutcome::Discarded("cache file exceeds 64 MiB safety limit");
    }

    validate_pipeline_cache_blob(&buf, expected)
}

/// Atomically persist `VkPipelineCache` bytes via a unique sibling temp file + `fs::rename`.
///
/// Only called on explicit `save_pipeline_cache()` or `Drop` (never inside hot `flush()`).
pub fn save_pipeline_cache_atomic(
    path: &Path,
    id: PipelineCacheIdentity,
    payload: &[u8],
) -> std::io::Result<usize> {
    if payload.len() < VK_HEADER_V1_MIN_BYTES {
        return Ok(0);
    }
    let encoded = encode_pipeline_cache_blob(id, payload)
        .map_err(|msg| std::io::Error::new(std::io::ErrorKind::InvalidData, msg))?;

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let seq = TMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("vk_pipeline_cache.bin");
    let tmp_path = path.with_file_name(format!("{file_name}.tmp.{pid}.{seq}"));

    let write_res = (|| -> std::io::Result<()> {
        let mut f = File::create(&tmp_path)?;
        f.write_all(&encoded)?;
        f.flush()?;
        let _ = f.sync_all();
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    Ok(encoded.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_identity() -> PipelineCacheIdentity {
        PipelineCacheIdentity {
            vendor_id: 0x10DE,
            device_id: 0x2D18,
            driver_version: 0x9999_0001,
            pipeline_cache_uuid: [
                0x10, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x87, 0x98, 0xA9, 0xBA, 0xCB, 0xDC, 0xED,
                0xFE, 0x0F,
            ],
            shader_source_hash: 0xDEAD_BEEF_CAFE_BABEu64,
        }
    }

    fn make_valid_vk_payload(id: PipelineCacheIdentity, extra: &[u8]) -> Vec<u8> {
        let mut p = Vec::with_capacity(VK_HEADER_V1_MIN_BYTES + extra.len());
        p.extend_from_slice(&(VK_HEADER_V1_MIN_BYTES as u32).to_le_bytes());
        p.extend_from_slice(&(vk::PipelineCacheHeaderVersion::ONE.as_raw() as u32).to_le_bytes());
        p.extend_from_slice(&id.vendor_id.to_le_bytes());
        p.extend_from_slice(&id.device_id.to_le_bytes());
        p.extend_from_slice(&id.pipeline_cache_uuid);
        p.extend_from_slice(extra);
        p
    }

    #[test]
    fn pipeline_cache_envelope_validates_and_rejects_all_corruption_and_mismatches() {
        let id = sample_identity();
        let payload = make_valid_vk_payload(id, &[1, 2, 3, 4, 5, 6, 7, 8]);
        let blob = encode_pipeline_cache_blob(id, &payload).expect("encode");

        assert_eq!(
            validate_pipeline_cache_blob(&blob, id),
            PipelineCacheLoadOutcome::Loaded(payload.clone())
        );

        // 1. Truncated outer header
        assert!(matches!(
            validate_pipeline_cache_blob(&blob[..16], id),
            PipelineCacheLoadOutcome::Discarded(_)
        ));
        // 2. Bad magic
        let mut bad_magic = blob.clone();
        bad_magic[0] ^= 0xFF;
        assert!(matches!(
            validate_pipeline_cache_blob(&bad_magic, id),
            PipelineCacheLoadOutcome::Discarded(_)
        ));
        // 3. Mismatched vendor / device / driver / UUID / shader hash
        let mut other = id;
        other.vendor_id ^= 1;
        assert!(matches!(
            validate_pipeline_cache_blob(&blob, other),
            PipelineCacheLoadOutcome::Discarded(_)
        ));
        let mut other = id;
        other.device_id ^= 1;
        assert!(matches!(
            validate_pipeline_cache_blob(&blob, other),
            PipelineCacheLoadOutcome::Discarded(_)
        ));
        let mut other = id;
        other.driver_version ^= 1;
        assert!(matches!(
            validate_pipeline_cache_blob(&blob, other),
            PipelineCacheLoadOutcome::Discarded(_)
        ));
        let mut other = id;
        other.pipeline_cache_uuid[7] ^= 0x80;
        assert!(matches!(
            validate_pipeline_cache_blob(&blob, other),
            PipelineCacheLoadOutcome::Discarded(_)
        ));
        let mut other = id;
        other.shader_source_hash ^= 0x01;
        assert!(matches!(
            validate_pipeline_cache_blob(&blob, other),
            PipelineCacheLoadOutcome::Discarded(_)
        ));
        // 4. Truncated payload / bit-flipped payload checksum
        assert!(matches!(
            validate_pipeline_cache_blob(&blob[..blob.len() - 1], id),
            PipelineCacheLoadOutcome::Discarded(_)
        ));
        let mut bad_crc = blob.clone();
        *bad_crc.last_mut().expect("last") ^= 0x01;
        assert!(matches!(
            validate_pipeline_cache_blob(&bad_crc, id),
            PipelineCacheLoadOutcome::Discarded(_)
        ));
        // 5. Inner VkPipelineCacheHeaderVersionOne UUID mismatch (even with valid outer checksum!)
        let mut bad_inner = payload;
        bad_inner[20] ^= 0xFF;
        let bad_inner_blob = encode_pipeline_cache_blob(id, &bad_inner).expect("encode");
        assert!(matches!(
            validate_pipeline_cache_blob(&bad_inner_blob, id),
            PipelineCacheLoadOutcome::Discarded(_)
        ));
    }

    #[test]
    fn pipeline_cache_atomic_save_and_reload_roundtrips_cleanly() {
        let id = sample_identity();
        let payload1 = make_valid_vk_payload(id, b"cold-pipeline-data-v1");
        let payload2 = make_valid_vk_payload(id, b"updated-pipeline-data-v2-longer");
        let seq = TMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("ps2_vk_pcache_test_{}_{}", std::process::id(), seq));
        let path = dir.join("cache.bin");

        assert_eq!(
            load_validated_pipeline_cache(&path, id),
            PipelineCacheLoadOutcome::Missing
        );

        let written1 = save_pipeline_cache_atomic(&path, id, &payload1).expect("save 1");
        assert_eq!(written1, OUTER_HEADER_BYTES + payload1.len());
        assert_eq!(
            load_validated_pipeline_cache(&path, id),
            PipelineCacheLoadOutcome::Loaded(payload1)
        );

        // Overwrite atomically and verify no leftover .tmp files remain.
        let written2 = save_pipeline_cache_atomic(&path, id, &payload2).expect("save 2");
        assert_eq!(written2, OUTER_HEADER_BYTES + payload2.len());
        assert_eq!(
            load_validated_pipeline_cache(&path, id),
            PipelineCacheLoadOutcome::Loaded(payload2)
        );

        let entries: Vec<_> = fs::read_dir(&dir)
            .expect("read_dir")
            .filter_map(Result::ok)
            .collect();
        assert_eq!(entries.len(), 1, "expected zero leftover temp files");

        let _ = fs::remove_dir_all(&dir);
    }
}
