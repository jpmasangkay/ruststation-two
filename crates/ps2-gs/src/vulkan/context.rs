//! Headless Vulkan 1.1 instance, device, graphics queue, command pool, fence, and TLSF allocator.

use std::cell::Cell;
use std::time::Instant;

use ash::vk;
use gpu_allocator::vulkan::{Allocator, AllocatorCreateDesc};
use gpu_allocator::{AllocationSizes, AllocatorDebugSettings};

use crate::backend::{VkSubmitBreakdown, VkSubmitHistogram, VkSubmitReason, VulkanGpuInfo};

use super::caps::{probe_physical_device, VulkanCaps, MIN_VULKAN_API_VERSION};
use super::VulkanGsError;

/// Internal `Copy` telemetry snapshot tracked inside [`VulkanContext`].
#[derive(Copy, Clone, Debug, Default)]
pub struct VkSubmitTelemetry {
    pub submits_total: u64,
    pub reasons: VkSubmitBreakdown,
    pub queue_submit_ns: u64,
    pub fence_wait_ns: u64,
    pub hist: VkSubmitHistogram,
}

/// Headless Vulkan 1.1 execution context (no `VK_KHR_surface` / windowing extensions required).
pub struct VulkanContext {
    _entry: ash::Entry,
    pub instance: ash::Instance,
    _physical_device: vk::PhysicalDevice,
    pub gpu_index: usize,
    pub selected_by_default: bool,
    pub caps: VulkanCaps,
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub command_pool: vk::CommandPool,
    pub command_buffer: vk::CommandBuffer,
    pub fence: vk::Fence,
    timestamp_pool: Option<vk::QueryPool>,
    profile_gpu_timestamps: Cell<bool>,
    gpu_timestamp_ns: Cell<u64>,
    submit_telemetry: Cell<VkSubmitTelemetry>,
    /// True while `command_buffer` is currently in the recording state (`vkBeginCommandBuffer`
    /// succeeded and `vkEndCommandBuffer` / `vkQueueSubmit` has not yet executed).
    cmd_open: Cell<bool>,
    /// True when the currently open command buffer recorded `vkCmdResetQueryPool` + `TOP_OF_PIPE`
    /// timestamp 0 and therefore must record `BOTTOM_OF_PIPE` timestamp 1 before submission.
    cmd_ts_active: Cell<bool>,
    /// Dropped strictly before `device` in [`Drop::drop`].
    allocator: Option<Allocator>,
}

type CompatibleDeviceList = (Vec<(vk::PhysicalDevice, VulkanCaps)>, Option<usize>);

impl VulkanContext {
    fn create_loader_and_instance() -> Result<(ash::Entry, ash::Instance), VulkanGsError> {
        // SAFETY: Dynamically loading the platform Vulkan ICD loader (`vulkan-1.dll`,
        // `libvulkan.so.1`, `libMoltenVK.dylib`) via `ash::Entry::load` is safe when checked.
        let entry =
            unsafe { ash::Entry::load() }.map_err(|err| VulkanGsError::Loader(err.to_string()))?;

        // Check loader instance version >= 1.1 before creating a 1.1 instance.
        // SAFETY: `entry` was loaded cleanly above.
        let loader_ver = unsafe { entry.try_enumerate_instance_version() }
            .map_err(|err| VulkanGsError::VkCall("vkEnumerateInstanceVersion", err))?
            .unwrap_or(vk::API_VERSION_1_0);
        if loader_ver < MIN_VULKAN_API_VERSION {
            return Err(VulkanGsError::UnsupportedVulkanVersion(loader_ver));
        }

        let app_info = vk::ApplicationInfo::default()
            .application_name(c"ps2-gs-vulkan")
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .engine_name(c"ps2-emu")
            .engine_version(vk::make_api_version(0, 0, 1, 0))
            .api_version(MIN_VULKAN_API_VERSION);

        let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        // SAFETY: `create_info` and `app_info` remain live for the duration of `create_instance`.
        let instance = unsafe { entry.create_instance(&create_info, None) }
            .map_err(|err| VulkanGsError::VkCall("vkCreateInstance", err))?;

        Ok((entry, instance))
    }

    fn enumerate_compatible_devices(
        instance: &ash::Instance,
    ) -> Result<CompatibleDeviceList, VulkanGsError> {
        // SAFETY: `instance` is a valid Vulkan 1.1 instance.
        let pdevs = unsafe { instance.enumerate_physical_devices() }
            .map_err(|err| VulkanGsError::VkCall("vkEnumeratePhysicalDevices", err))?;

        let mut compatible: Vec<(vk::PhysicalDevice, VulkanCaps)> = Vec::new();
        let mut best_idx: Option<usize> = None;
        let mut best_score = 0u64;
        for pdev in pdevs {
            if let Some(caps) = probe_physical_device(instance, pdev) {
                if !caps.meets_min_limits() {
                    continue;
                }
                let idx = compatible.len();
                let score = caps.selection_score();
                if best_idx.is_none() || score > best_score {
                    best_idx = Some(idx);
                    best_score = score;
                }
                compatible.push((pdev, caps));
            }
        }
        Ok((compatible, best_idx))
    }

    /// Enumerate all Vulkan 1.1 compatible graphics GPUs in stable index order without creating a
    /// logical device.
    pub fn enumerate_gpus() -> Result<Vec<VulkanGpuInfo>, VulkanGsError> {
        let (_entry, instance) = Self::create_loader_and_instance()?;
        let res = Self::enumerate_compatible_devices(&instance).map(|(devs, best_idx)| {
            devs.iter()
                .enumerate()
                .map(|(idx, (_, caps))| caps.to_gpu_info(idx, best_idx == Some(idx)))
                .collect()
        });
        // SAFETY: Temporary enumeration instance created above has no live child objects.
        unsafe {
            instance.destroy_instance(None);
        }
        res
    }

    /// Dynamically load Vulkan 1.1, select the best compatible GPU (discrete-first), and
    /// initialize a headless device, graphics queue, command buffer, fence, and TLSF allocator.
    pub fn new() -> Result<Self, VulkanGsError> {
        Self::new_with_gpu_index(None)
    }

    /// Dynamically load Vulkan 1.1 and initialize a headless device, optionally overriding the
    /// default discrete-first selection with explicit compatible-device index `gpu_index`.
    pub fn new_with_gpu_index(gpu_index: Option<usize>) -> Result<Self, VulkanGsError> {
        let (entry, instance) = Self::create_loader_and_instance()?;
        let result = Self::init_with_instance(entry, instance.clone(), gpu_index);
        if result.is_err() {
            // SAFETY: Initialization failed before `VulkanContext` took ownership of `instance`.
            unsafe {
                instance.destroy_instance(None);
            }
        }
        result
    }

    fn init_with_instance(
        entry: ash::Entry,
        instance: ash::Instance,
        gpu_index: Option<usize>,
    ) -> Result<Self, VulkanGsError> {
        let (mut compatible, best_idx) = Self::enumerate_compatible_devices(&instance)?;
        let default_idx = best_idx.ok_or(VulkanGsError::NoSuitableDevice)?;
        let chosen_idx = match gpu_index {
            None => default_idx,
            Some(idx) if idx < compatible.len() => idx,
            Some(requested) => {
                return Err(VulkanGsError::InvalidGpuIndex {
                    requested,
                    available: compatible.len(),
                });
            }
        };
        let selected_by_default = chosen_idx == default_idx;
        let (physical_device, caps) = compatible.swap_remove(chosen_idx);
        let (maj, min, patch) = caps.api_version_tuple();
        tracing::info!(
            device = %caps.device_name,
            vendor_id = format_args!("0x{:04X}", caps.vendor_id),
            device_id = format_args!("0x{:04X}", caps.device_id),
            vulkan_api = format_args!("{maj}.{min}.{patch}"),
            dual_src_blend = caps.dual_src_blend,
            independent_blend = caps.independent_blend,
            pixel_interlock = caps.fragment_shader_pixel_interlock,
            roaa = caps.has_rasterization_order_attachment_access_ext,
            push_const_bytes = caps.max_push_constants_size,
            max_desc_sets = caps.max_bound_descriptor_sets,
            max_sampled_imgs = caps.max_per_stage_descriptor_sampled_images,
            subpixel_bits = caps.sub_pixel_precision_bits,
            vram_mib = caps.device_local_vram_bytes / (1024 * 1024),
            timestamp_valid_bits = caps.timestamp_valid_bits,
            timestamp_period_ns = caps.timestamp_period_ns,
            "Initialized headless Vulkan 1.1 GS physical device"
        );

        let queue_priorities = [1.0f32];
        let queue_infos = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(caps.graphics_queue_family)
            .queue_priorities(&queue_priorities)];

        let enabled_features = vk::PhysicalDeviceFeatures::default()
            .dual_src_blend(caps.dual_src_blend)
            .independent_blend(caps.independent_blend);

        let device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_features(&enabled_features);

        // SAFETY: `physical_device` supports `graphics_queue_family` and every enabled feature
        // was verified true in `probe_physical_device`.
        let device = unsafe { instance.create_device(physical_device, &device_info, None) }
            .map_err(|err| VulkanGsError::VkCall("vkCreateDevice", err))?;

        // SAFETY: Queue index 0 was requested in `queue_infos` for `caps.graphics_queue_family`.
        let queue = unsafe { device.get_device_queue(caps.graphics_queue_family, 0) };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(caps.graphics_queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: `device` and `caps.graphics_queue_family` are valid.
        let command_pool = match unsafe { device.create_command_pool(&pool_info, None) } {
            Ok(pool) => pool,
            Err(err) => {
                // SAFETY: Clean up `device` on partial init failure.
                unsafe { device.destroy_device(None) };
                return Err(VulkanGsError::VkCall("vkCreateCommandPool", err));
            }
        };

        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `command_pool` was created from `device`.
        let cmd_bufs = match unsafe { device.allocate_command_buffers(&alloc_info) } {
            Ok(bufs) => bufs,
            Err(err) => {
                // SAFETY: Clean up `command_pool` and `device` on partial init failure.
                unsafe {
                    device.destroy_command_pool(command_pool, None);
                    device.destroy_device(None);
                }
                return Err(VulkanGsError::VkCall("vkAllocateCommandBuffers", err));
            }
        };
        let command_buffer = cmd_bufs[0];

        let fence_info = vk::FenceCreateInfo::default();
        // SAFETY: `device` is valid.
        let fence = match unsafe { device.create_fence(&fence_info, None) } {
            Ok(f) => f,
            Err(err) => {
                // SAFETY: Clean up `command_pool` and `device` on partial init failure.
                unsafe {
                    device.destroy_command_pool(command_pool, None);
                    device.destroy_device(None);
                }
                return Err(VulkanGsError::VkCall("vkCreateFence", err));
            }
        };

        let timestamp_pool = if caps.supports_gpu_timestamps() {
            let qp_info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(2);
            // SAFETY: `device` is valid and `caps.supports_gpu_timestamps()` verified support.
            unsafe { device.create_query_pool(&qp_info, None) }.ok()
        } else {
            None
        };

        let allocator = match Allocator::new(&AllocatorCreateDesc {
            instance: instance.clone(),
            device: device.clone(),
            physical_device,
            debug_settings: AllocatorDebugSettings::default(),
            buffer_device_address: false,
            // 16 MiB device/host TLSF slabs keep Tier A 4 GB VRAM footprint tight while keeping
            // total `vkAllocateMemory` calls well below Vulkan 1.1's 4096 minimum limit.
            allocation_sizes: AllocationSizes::new(16 * 1024 * 1024, 16 * 1024 * 1024),
        }) {
            Ok(a) => a,
            Err(err) => {
                // SAFETY: Clean up created Vulkan handles on allocator failure.
                unsafe {
                    if let Some(qp) = timestamp_pool {
                        device.destroy_query_pool(qp, None);
                    }
                    device.destroy_fence(fence, None);
                    device.destroy_command_pool(command_pool, None);
                    device.destroy_device(None);
                }
                return Err(VulkanGsError::Allocation(err.to_string()));
            }
        };

        Ok(Self {
            _entry: entry,
            instance,
            _physical_device: physical_device,
            gpu_index: chosen_idx,
            selected_by_default,
            caps,
            device,
            queue,
            command_pool,
            command_buffer,
            fence,
            timestamp_pool,
            profile_gpu_timestamps: Cell::new(false),
            gpu_timestamp_ns: Cell::new(0),
            submit_telemetry: Cell::new(VkSubmitTelemetry::default()),
            cmd_open: Cell::new(false),
            cmd_ts_active: Cell::new(false),
            allocator: Some(allocator),
        })
    }

    #[inline]
    pub fn is_cmd_open(&self) -> bool {
        self.cmd_open.get()
    }

    #[inline]
    pub fn set_profile_gpu_timestamps(&self, enable: bool) {
        self.profile_gpu_timestamps.set(enable);
    }

    #[inline]
    pub fn gpu_timestamp_ns(&self) -> u64 {
        self.gpu_timestamp_ns.get()
    }

    #[inline]
    pub fn submit_telemetry(&self) -> VkSubmitTelemetry {
        self.submit_telemetry.get()
    }

    #[inline]
    pub fn reset_profiling_counters(&self) {
        self.gpu_timestamp_ns.set(0);
        self.submit_telemetry.set(VkSubmitTelemetry::default());
    }

    #[inline]
    pub fn supports_gpu_timestamps(&self) -> bool {
        self.timestamp_pool.is_some() && self.caps.supports_gpu_timestamps()
    }

    #[inline]
    pub fn allocator_mut(&mut self) -> Result<&mut Allocator, VulkanGsError> {
        self.allocator
            .as_mut()
            .ok_or_else(|| VulkanGsError::Allocation("allocator already destroyed".to_owned()))
    }

    /// Begin the primary command buffer lazily if not already recording.
    ///
    /// Keeps `vkCmdResetQueryPool` and `TOP_OF_PIPE` timestamp 0 strictly outside any render pass.
    fn ensure_cmd_open(&self) -> Result<(), VulkanGsError> {
        if self.cmd_open.get() {
            return Ok(());
        }
        let ts_pool = if self.profile_gpu_timestamps.get() {
            self.timestamp_pool
        } else {
            None
        };

        // SAFETY: Single-threaded ownership of `VulkanContext` ensures `command_buffer`, `fence`,
        // and `timestamp_pool` are idle whenever `!self.cmd_open.get()`.
        unsafe {
            self.device
                .reset_command_buffer(self.command_buffer, vk::CommandBufferResetFlags::empty())
                .map_err(|err| VulkanGsError::VkCall("vkResetCommandBuffer", err))?;
            self.device
                .reset_fences(&[self.fence])
                .map_err(|err| VulkanGsError::VkCall("vkResetFences", err))?;

            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device
                .begin_command_buffer(self.command_buffer, &begin)
                .map_err(|err| VulkanGsError::VkCall("vkBeginCommandBuffer", err))?;

            if let Some(pool) = ts_pool {
                self.device
                    .cmd_reset_query_pool(self.command_buffer, pool, 0, 2);
                self.device.cmd_write_timestamp(
                    self.command_buffer,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    pool,
                    0,
                );
            }
        }
        self.cmd_ts_active.set(ts_pool.is_some());
        self.cmd_open.set(true);
        Ok(())
    }

    /// Append Vulkan commands into the open primary command buffer (lazily opening it on first
    /// use) WITHOUT submitting to the graphics queue or stalling on the fence.
    pub fn record_into_cmd<F>(&self, record: F) -> Result<(), VulkanGsError>
    where
        F: FnOnce(&ash::Device, vk::CommandBuffer) -> Result<(), VulkanGsError>,
    {
        self.ensure_cmd_open()?;
        if let Err(err) = record(&self.device, self.command_buffer) {
            self.discard_open_cmd();
            return Err(err);
        }
        Ok(())
    }

    /// End, submit, and fence-wait the currently open command buffer (no-op if not open),
    /// accumulating hardware GPU timestamps across multiple submits within a frame.
    pub fn submit_open_cmd(&self, reason: VkSubmitReason) -> Result<(), VulkanGsError> {
        if !self.cmd_open.get() {
            return Ok(());
        }
        let profile = self.profile_gpu_timestamps.get();
        let ts_pool = if self.cmd_ts_active.get() {
            self.timestamp_pool
        } else {
            None
        };
        self.cmd_open.set(false);
        self.cmd_ts_active.set(false);

        // SAFETY: `command_buffer` is in the recording state, strictly outside any render pass,
        // and `fence` was reset when `ensure_cmd_open` opened the buffer.
        let (submit_ns, wait_ns) = unsafe {
            if let Some(pool) = ts_pool {
                self.device.cmd_write_timestamp(
                    self.command_buffer,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    pool,
                    1,
                );
            }

            self.device
                .end_command_buffer(self.command_buffer)
                .map_err(|err| VulkanGsError::VkCall("vkEndCommandBuffer", err))?;

            let cmd_bufs = [self.command_buffer];
            let submits = [vk::SubmitInfo::default().command_buffers(&cmd_bufs)];

            let t_sub = profile.then(Instant::now);
            self.device
                .queue_submit(self.queue, &submits, self.fence)
                .map_err(|err| VulkanGsError::VkCall("vkQueueSubmit", err))?;
            let sub_ns = t_sub.map_or(0, |t| t.elapsed().as_nanos() as u64);

            let t_wait = profile.then(Instant::now);
            self.device
                .wait_for_fences(&[self.fence], true, u64::MAX)
                .map_err(|err| VulkanGsError::VkCall("vkWaitForFences", err))?;
            let fence_ns = t_wait.map_or(0, |t| t.elapsed().as_nanos() as u64);

            if let Some(pool) = ts_pool {
                let mut stamps = [0u64; 2];
                if self
                    .device
                    .get_query_pool_results(
                        pool,
                        0,
                        &mut stamps,
                        vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                    )
                    .is_ok()
                {
                    let bits = self.caps.timestamp_valid_bits.min(64);
                    let mask = if bits == 64 {
                        u64::MAX
                    } else {
                        (1u64 << bits) - 1
                    };
                    let delta_ticks = stamps[1].wrapping_sub(stamps[0]) & mask;
                    let elapsed_ns = ((delta_ticks as f64)
                        * f64::from(self.caps.timestamp_period_ns))
                    .round() as u64;
                    self.gpu_timestamp_ns
                        .set(self.gpu_timestamp_ns.get().saturating_add(elapsed_ns));
                }
            }
            (sub_ns, fence_ns)
        };

        let mut st = self.submit_telemetry.get();
        st.submits_total = st.submits_total.saturating_add(1);
        st.reasons.record(reason);
        if profile {
            st.queue_submit_ns = st.queue_submit_ns.saturating_add(submit_ns);
            st.fence_wait_ns = st.fence_wait_ns.saturating_add(wait_ns);
            st.hist.record_ns(submit_ns.saturating_add(wait_ns));
        }
        self.submit_telemetry.set(st);

        Ok(())
    }

    /// Reset and discard any unsubmitted open command buffer (used on `reset()` / `Drop` / errors).
    pub fn discard_open_cmd(&self) {
        if self.cmd_open.get() {
            // SAFETY: Command buffer is open/recording and has never been submitted to `queue`.
            unsafe {
                let _ = self.device.reset_command_buffer(
                    self.command_buffer,
                    vk::CommandBufferResetFlags::empty(),
                );
            }
            self.cmd_open.set(false);
            self.cmd_ts_active.set(false);
        }
    }

    /// Record commands into the primary command buffer, submit to the graphics queue, and wait
    /// synchronously for completion via the context fence (default [`VkSubmitReason::Flush`]).
    pub fn submit_and_wait<F>(&self, record: F) -> Result<(), VulkanGsError>
    where
        F: FnOnce(&ash::Device, vk::CommandBuffer) -> Result<(), VulkanGsError>,
    {
        self.submit_and_wait_with_reason(VkSubmitReason::Flush, record)
    }

    /// Record commands into the primary command buffer, submit to the graphics queue, wait
    /// synchronously for completion via the context fence, and attribute the submit to `reason`.
    pub fn submit_and_wait_with_reason<F>(
        &self,
        reason: VkSubmitReason,
        record: F,
    ) -> Result<(), VulkanGsError>
    where
        F: FnOnce(&ash::Device, vk::CommandBuffer) -> Result<(), VulkanGsError>,
    {
        self.record_into_cmd(record)?;
        self.submit_open_cmd(reason)
    }
}

impl Drop for VulkanContext {
    fn drop(&mut self) {
        // SAFETY: Wait for all GPU work to idle, drop `gpu-allocator` first (freeing device memory
        // blocks while `device` is still alive), then destroy query pool, fence, command pool,
        // device, and instance.
        unsafe {
            let _ = self.device.device_wait_idle();
            drop(self.allocator.take());
            if let Some(qp) = self.timestamp_pool.take() {
                self.device.destroy_query_pool(qp, None);
            }
            self.device.destroy_fence(self.fence, None);
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
