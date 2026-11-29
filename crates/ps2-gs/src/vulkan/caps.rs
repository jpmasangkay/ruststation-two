//! Vulkan 1.1 physical-device capability probing (`VulkanCaps`).

use std::ffi::CStr;

use ash::vk;

/// Minimum required Vulkan API version (`1.1.0`, Blueprint §3/§7).
pub const MIN_VULKAN_API_VERSION: u32 = vk::API_VERSION_1_1;

const EXT_FRAGMENT_SHADER_INTERLOCK: &CStr = c"VK_EXT_fragment_shader_interlock";
const EXT_RASTERIZATION_ORDER_ATTACHMENT_ACCESS: &CStr =
    c"VK_EXT_rasterization_order_attachment_access";

/// Probed hardware limits and optional PS2-relevant extensions for a Vulkan 1.1 device.
#[derive(Clone, Debug)]
pub struct VulkanCaps {
    pub device_name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: vk::PhysicalDeviceType,
    pub api_version: u32,
    pub driver_version: u32,
    pub pipeline_cache_uuid: [u8; vk::UUID_SIZE],
    pub graphics_queue_family: u32,
    pub dual_src_blend: bool,
    pub independent_blend: bool,
    pub has_fragment_shader_interlock_ext: bool,
    pub fragment_shader_pixel_interlock: bool,
    pub has_rasterization_order_attachment_access_ext: bool,
    pub max_push_constants_size: u32,
    pub max_bound_descriptor_sets: u32,
    pub max_per_stage_descriptor_sampled_images: u32,
    pub sub_pixel_precision_bits: u32,
    pub max_memory_allocation_count: u32,
    pub device_local_vram_bytes: u64,
    pub timestamp_valid_bits: u32,
    pub timestamp_period_ns: f32,
}

impl VulkanCaps {
    /// Return `true` when the selected graphics queue supports hardware GPU timestamp queries.
    #[inline]
    pub fn supports_gpu_timestamps(&self) -> bool {
        self.timestamp_valid_bits > 0 && self.timestamp_period_ns > 0.0
    }

    /// Format Vulkan `api_version` as `(major, minor, patch)`.
    #[inline]
    pub const fn api_version_tuple(&self) -> (u32, u32, u32) {
        (
            vk::api_version_major(self.api_version),
            vk::api_version_minor(self.api_version),
            vk::api_version_patch(self.api_version),
        )
    }

    /// Selection priority (higher is preferred): discrete > integrated > virtual > CPU > other.
    pub fn selection_score(&self) -> u64 {
        let type_rank: u64 = match self.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => 5,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 4,
            vk::PhysicalDeviceType::VIRTUAL_GPU => 3,
            vk::PhysicalDeviceType::CPU => 2,
            _ => 1,
        };
        let bonus = u64::from(self.dual_src_blend) * 10
            + u64::from(self.fragment_shader_pixel_interlock) * 5;
        type_rank * 1_000_000 + bonus * 1_000 + (self.device_local_vram_bytes >> 24).min(999)
    }

    /// Human-readable device-type label for CLI GPU enumeration and telemetry.
    #[inline]
    pub const fn device_type_label(&self) -> &'static str {
        match self.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => "Discrete",
            vk::PhysicalDeviceType::INTEGRATED_GPU => "Integrated",
            vk::PhysicalDeviceType::VIRTUAL_GPU => "Virtual",
            vk::PhysicalDeviceType::CPU => "CPU",
            _ => "Other",
        }
    }

    /// Return `true` when the device satisfies minimum push-constant & descriptor limits required
    /// by the Vulkan 1.1 HW GS shaders.
    #[inline]
    pub const fn meets_min_limits(&self) -> bool {
        self.max_push_constants_size >= 72
            && self.max_bound_descriptor_sets >= 1
            && self.max_per_stage_descriptor_sampled_images >= 8
    }

    /// Convert to a backend-agnostic [`crate::backend::VulkanGpuInfo`] descriptor.
    pub fn to_gpu_info(
        &self,
        index: usize,
        selected_by_default: bool,
    ) -> crate::backend::VulkanGpuInfo {
        crate::backend::VulkanGpuInfo {
            index,
            name: self.device_name.clone(),
            device_type: self.device_type_label(),
            vendor_id: self.vendor_id,
            device_id: self.device_id,
            api_version: self.api_version_tuple(),
            vram_mib: self.device_local_vram_bytes / (1024 * 1024),
            dual_src_blend: self.dual_src_blend,
            independent_blend: self.independent_blend,
            pixel_interlock: self.fragment_shader_pixel_interlock,
            gpu_timestamps: self.supports_gpu_timestamps(),
            selected_by_default,
        }
    }
}

/// Probe a physical device for Vulkan 1.1 compliance, a graphics+transfer queue family, and
/// PS2 hardware GS capability flags.
///
/// Returns `None` if the device does not meet Vulkan 1.1 or lacks a graphics queue.
pub fn probe_physical_device(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> Option<VulkanCaps> {
    // SAFETY: `instance` and `physical_device` are valid Vulkan handles enumerated from `instance`.
    let props = unsafe { instance.get_physical_device_properties(physical_device) };
    if props.api_version < MIN_VULKAN_API_VERSION {
        return None;
    }

    // SAFETY: `instance` and `physical_device` are valid Vulkan handles.
    let queue_families =
        unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
    let graphics_queue_family = queue_families
        .iter()
        .enumerate()
        .find(|(_, q)| q.queue_count > 0 && q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
        .map(|(idx, _)| idx as u32)?;
    let timestamp_valid_bits = queue_families[graphics_queue_family as usize].timestamp_valid_bits;

    // SAFETY: `instance` and `physical_device` are valid Vulkan handles.
    let exts = unsafe {
        instance
            .enumerate_device_extension_properties(physical_device)
            .unwrap_or_default()
    };
    let mut has_interlock_ext = false;
    let mut has_roaa_ext = false;
    for ext in &exts {
        // SAFETY: Vulkan guarantees `extension_name` is a NUL-terminated UTF-8/ASCII C string.
        let name = unsafe { CStr::from_ptr(ext.extension_name.as_ptr()) };
        if name == EXT_FRAGMENT_SHADER_INTERLOCK {
            has_interlock_ext = true;
        } else if name == EXT_RASTERIZATION_ORDER_ATTACHMENT_ACCESS {
            has_roaa_ext = true;
        }
    }

    let mut interlock_features = vk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT::default();
    let mut features2 = vk::PhysicalDeviceFeatures2::default();
    if has_interlock_ext {
        features2 = features2.push_next(&mut interlock_features);
    }
    // SAFETY: `features2` (and optional `interlock_features` on stack) remain valid for the call;
    // `props.api_version >= VK_API_VERSION_1_1` guarantees `vkGetPhysicalDeviceFeatures2` exists.
    unsafe {
        instance.get_physical_device_features2(physical_device, &mut features2);
    }

    // SAFETY: `instance` and `physical_device` are valid Vulkan handles.
    let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
    let mut device_local_vram_bytes = 0u64;
    for heap in mem_props.memory_heaps_as_slice() {
        if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
            device_local_vram_bytes = device_local_vram_bytes.saturating_add(heap.size);
        }
    }

    // SAFETY: Vulkan guarantees `device_name` is NUL-terminated within `[c_char; 256]`.
    let device_name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
        .to_string_lossy()
        .into_owned();

    Some(VulkanCaps {
        device_name,
        vendor_id: props.vendor_id,
        device_id: props.device_id,
        device_type: props.device_type,
        api_version: props.api_version,
        driver_version: props.driver_version,
        pipeline_cache_uuid: props.pipeline_cache_uuid,
        graphics_queue_family,
        dual_src_blend: features2.features.dual_src_blend == vk::TRUE,
        independent_blend: features2.features.independent_blend == vk::TRUE,
        has_fragment_shader_interlock_ext: has_interlock_ext,
        fragment_shader_pixel_interlock: has_interlock_ext
            && interlock_features.fragment_shader_pixel_interlock == vk::TRUE,
        has_rasterization_order_attachment_access_ext: has_roaa_ext,
        max_push_constants_size: props.limits.max_push_constants_size,
        max_bound_descriptor_sets: props.limits.max_bound_descriptor_sets,
        max_per_stage_descriptor_sampled_images: props
            .limits
            .max_per_stage_descriptor_sampled_images,
        sub_pixel_precision_bits: props.limits.sub_pixel_precision_bits,
        max_memory_allocation_count: props.limits.max_memory_allocation_count,
        device_local_vram_bytes,
        timestamp_valid_bits,
        timestamp_period_ns: props.limits.timestamp_period,
    })
}
