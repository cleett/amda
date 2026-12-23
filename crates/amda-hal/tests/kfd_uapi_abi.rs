//! Multi-LTS Linux `/dev/kfd` UAPI layout and `_IOWR` command verification across
//! Linux 5.15 LTS, 6.1 LTS, 6.6 LTS, 6.8, and 6.12 LTS.
//!
//! Compiles a C inspector against each vendored upstream `include/uapi/linux/kfd_ioctl.h`
//! snapshot (using host `/usr/include/linux/{types.h,ioctl.h}` on Linux, or the LP64 Linux
//! x86_64/aarch64 fallback shim on non-Linux hosts) and cross-checks `KFD_IOCTL_*_VERSION`,
//! flag constants, `sizeof(...)`, every struct field's `offsetof(...)`, and evaluated
//! `AMDKFD_IOC_*` command constants byte-for-byte against `amda_hal::kfd`.

use amda_hal::kfd::{
    KfdAbiVersion, KfdEventData, KfdIoctlAcquireVmArgs, KfdIoctlAllocMemoryOfGpuArgs,
    KfdIoctlCreateEventArgs, KfdIoctlCreateQueueArgs, KfdIoctlCreateQueueArgsLegacy,
    KfdIoctlDestroyEventArgs, KfdIoctlDestroyQueueArgs, KfdIoctlExportDmabufArgs,
    KfdIoctlFreeMemoryOfGpuArgs, KfdIoctlGetProcessAperturesNewArgs, KfdIoctlGetVersionArgs,
    KfdIoctlImportDmabufArgs, KfdIoctlMapMemoryToGpuArgs, KfdIoctlSetEventArgs,
    KfdIoctlSetScratchBackingVaArgs, KfdIoctlUnmapMemoryFromGpuArgs, KfdIoctlWaitEventsArgs,
    KfdProcessDeviceApertures, AMDKFD_IOC_ACQUIRE_VM, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU,
    AMDKFD_IOC_CREATE_EVENT, AMDKFD_IOC_CREATE_QUEUE, AMDKFD_IOC_CREATE_QUEUE_LEGACY,
    AMDKFD_IOC_DESTROY_EVENT, AMDKFD_IOC_DESTROY_QUEUE, AMDKFD_IOC_EXPORT_DMABUF,
    AMDKFD_IOC_FREE_MEMORY_OF_GPU, AMDKFD_IOC_GET_PROCESS_APERTURES_NEW, AMDKFD_IOC_GET_VERSION,
    AMDKFD_IOC_IMPORT_DMABUF, AMDKFD_IOC_MAP_MEMORY_TO_GPU, AMDKFD_IOC_SET_EVENT,
    AMDKFD_IOC_SET_SCRATCH_BACKING_VA, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, AMDKFD_IOC_WAIT_EVENTS,
    KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM, KFD_IOC_ALLOC_MEM_FLAGS_COHERENT,
    KFD_IOC_ALLOC_MEM_FLAGS_CONTIGUOUS, KFD_IOC_ALLOC_MEM_FLAGS_DOORBELL,
    KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE, KFD_IOC_ALLOC_MEM_FLAGS_EXT_COHERENT,
    KFD_IOC_ALLOC_MEM_FLAGS_GTT, KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP,
    KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE, KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC,
    KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED, KFD_IOC_ALLOC_MEM_FLAGS_USERPTR,
    KFD_IOC_ALLOC_MEM_FLAGS_VRAM, KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE, KFD_IOC_EVENT_SIGNAL,
    KFD_IOC_QUEUE_TYPE_COMPUTE, KFD_IOC_QUEUE_TYPE_COMPUTE_AQL, KFD_IOC_QUEUE_TYPE_SDMA,
    KFD_IOC_QUEUE_TYPE_SDMA_BY_ENG_ID, KFD_IOC_QUEUE_TYPE_SDMA_XGMI, KFD_SIGNAL_EVENT_LIMIT,
};
use core::mem::{offset_of, size_of};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

struct UapiSnapshotSpec {
    kernel_label: &'static str,
    header_file: &'static str,
    expected_major: u32,
    expected_minor: u32,
    has_extended_create_queue: bool,
    has_export_dmabuf: bool,
    has_ext_coherent_flag: bool,
    has_contiguous_flag: bool,
}

const LTS_SNAPSHOTS: &[UapiSnapshotSpec] = &[
    UapiSnapshotSpec {
        kernel_label: "5.15",
        header_file: "kfd_ioctl_5_15.h",
        expected_major: 1,
        expected_minor: 6,
        has_extended_create_queue: false,
        has_export_dmabuf: false,
        has_ext_coherent_flag: false,
        has_contiguous_flag: false,
    },
    UapiSnapshotSpec {
        kernel_label: "6.1",
        header_file: "kfd_ioctl_6_1.h",
        expected_major: 1,
        expected_minor: 11,
        has_extended_create_queue: false,
        has_export_dmabuf: false,
        has_ext_coherent_flag: false,
        has_contiguous_flag: false,
    },
    UapiSnapshotSpec {
        kernel_label: "6.6",
        header_file: "kfd_ioctl_6_6.h",
        expected_major: 1,
        expected_minor: 14,
        has_extended_create_queue: false,
        has_export_dmabuf: true,
        has_ext_coherent_flag: false,
        has_contiguous_flag: false,
    },
    UapiSnapshotSpec {
        kernel_label: "6.8",
        header_file: "kfd_ioctl_6_8.h",
        expected_major: 1,
        expected_minor: 14,
        has_extended_create_queue: false,
        has_export_dmabuf: true,
        has_ext_coherent_flag: true,
        has_contiguous_flag: false,
    },
    UapiSnapshotSpec {
        kernel_label: "6.12",
        header_file: "kfd_ioctl_6_12.h",
        expected_major: 1,
        expected_minor: 17,
        has_extended_create_queue: true,
        has_export_dmabuf: true,
        has_ext_coherent_flag: true,
        has_contiguous_flag: true,
    },
];

fn build_c_probe_source(header_path: &Path) -> String {
    let escaped_header = header_path
        .to_str()
        .expect("UTF-8 UAPI header path")
        .replace('\\', "/");
    format!(
        r#"#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include "{escaped_header}"

#define EMIT_U64(key, val) printf("%s=%llu\n", (key), (unsigned long long)(uint64_t)(val))
#define EMIT_SIZE(key, ty) printf("sizeof.%s=%zu\n", (key), sizeof(ty))
#define EMIT_OFF(key, ty, field) printf("offsetof.%s.%s=%zu\n", (key), #field, offsetof(ty, field))

int main(void) {{
    EMIT_U64("KFD_IOCTL_MAJOR_VERSION", KFD_IOCTL_MAJOR_VERSION);
    EMIT_U64("KFD_IOCTL_MINOR_VERSION", KFD_IOCTL_MINOR_VERSION);

    EMIT_U64("KFD_IOC_QUEUE_TYPE_COMPUTE", KFD_IOC_QUEUE_TYPE_COMPUTE);
    EMIT_U64("KFD_IOC_QUEUE_TYPE_SDMA", KFD_IOC_QUEUE_TYPE_SDMA);
    EMIT_U64("KFD_IOC_QUEUE_TYPE_COMPUTE_AQL", KFD_IOC_QUEUE_TYPE_COMPUTE_AQL);
    EMIT_U64("KFD_IOC_QUEUE_TYPE_SDMA_XGMI", KFD_IOC_QUEUE_TYPE_SDMA_XGMI);
#ifdef KFD_IOC_QUEUE_TYPE_SDMA_BY_ENG_ID
    EMIT_U64("KFD_IOC_QUEUE_TYPE_SDMA_BY_ENG_ID", KFD_IOC_QUEUE_TYPE_SDMA_BY_ENG_ID);
#endif

    EMIT_U64("KFD_IOC_EVENT_SIGNAL", KFD_IOC_EVENT_SIGNAL);
    EMIT_U64("KFD_SIGNAL_EVENT_LIMIT", KFD_SIGNAL_EVENT_LIMIT);

    EMIT_U64("KFD_IOC_ALLOC_MEM_FLAGS_VRAM", (uint32_t)KFD_IOC_ALLOC_MEM_FLAGS_VRAM);
    EMIT_U64("KFD_IOC_ALLOC_MEM_FLAGS_GTT", (uint32_t)KFD_IOC_ALLOC_MEM_FLAGS_GTT);
    EMIT_U64("KFD_IOC_ALLOC_MEM_FLAGS_USERPTR", (uint32_t)KFD_IOC_ALLOC_MEM_FLAGS_USERPTR);
    EMIT_U64("KFD_IOC_ALLOC_MEM_FLAGS_DOORBELL", (uint32_t)KFD_IOC_ALLOC_MEM_FLAGS_DOORBELL);
    EMIT_U64("KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP", (uint32_t)KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP);
    EMIT_U64("KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE", (uint32_t)KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE);
    EMIT_U64("KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE", (uint32_t)KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE);
    EMIT_U64("KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC", (uint32_t)KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC);
    EMIT_U64("KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE", (uint32_t)KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE);
    EMIT_U64("KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM", (uint32_t)KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM);
    EMIT_U64("KFD_IOC_ALLOC_MEM_FLAGS_COHERENT", (uint32_t)KFD_IOC_ALLOC_MEM_FLAGS_COHERENT);
    EMIT_U64("KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED", (uint32_t)KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED);
#ifdef KFD_IOC_ALLOC_MEM_FLAGS_EXT_COHERENT
    EMIT_U64("KFD_IOC_ALLOC_MEM_FLAGS_EXT_COHERENT", (uint32_t)KFD_IOC_ALLOC_MEM_FLAGS_EXT_COHERENT);
#endif
#ifdef KFD_IOC_ALLOC_MEM_FLAGS_CONTIGUOUS
    EMIT_U64("KFD_IOC_ALLOC_MEM_FLAGS_CONTIGUOUS", (uint32_t)KFD_IOC_ALLOC_MEM_FLAGS_CONTIGUOUS);
#endif

    EMIT_SIZE("get_version", struct kfd_ioctl_get_version_args);
    EMIT_OFF("get_version", struct kfd_ioctl_get_version_args, major_version);
    EMIT_OFF("get_version", struct kfd_ioctl_get_version_args, minor_version);

    EMIT_SIZE("create_queue", struct kfd_ioctl_create_queue_args);
    EMIT_OFF("create_queue", struct kfd_ioctl_create_queue_args, ring_base_address);
    EMIT_OFF("create_queue", struct kfd_ioctl_create_queue_args, write_pointer_address);
    EMIT_OFF("create_queue", struct kfd_ioctl_create_queue_args, read_pointer_address);
    EMIT_OFF("create_queue", struct kfd_ioctl_create_queue_args, doorbell_offset);
    EMIT_OFF("create_queue", struct kfd_ioctl_create_queue_args, ring_size);
    EMIT_OFF("create_queue", struct kfd_ioctl_create_queue_args, gpu_id);
    EMIT_OFF("create_queue", struct kfd_ioctl_create_queue_args, queue_type);
    EMIT_OFF("create_queue", struct kfd_ioctl_create_queue_args, queue_percentage);
    EMIT_OFF("create_queue", struct kfd_ioctl_create_queue_args, queue_priority);
    EMIT_OFF("create_queue", struct kfd_ioctl_create_queue_args, queue_id);
    EMIT_OFF("create_queue", struct kfd_ioctl_create_queue_args, eop_buffer_address);
    EMIT_OFF("create_queue", struct kfd_ioctl_create_queue_args, eop_buffer_size);
    EMIT_OFF("create_queue", struct kfd_ioctl_create_queue_args, ctx_save_restore_address);
    EMIT_OFF("create_queue", struct kfd_ioctl_create_queue_args, ctx_save_restore_size);
    EMIT_OFF("create_queue", struct kfd_ioctl_create_queue_args, ctl_stack_size);
#if KFD_IOCTL_MINOR_VERSION >= 17
    EMIT_OFF("create_queue", struct kfd_ioctl_create_queue_args, sdma_engine_id);
    EMIT_OFF("create_queue", struct kfd_ioctl_create_queue_args, pad);
#endif

    EMIT_SIZE("destroy_queue", struct kfd_ioctl_destroy_queue_args);
    EMIT_OFF("destroy_queue", struct kfd_ioctl_destroy_queue_args, queue_id);
    EMIT_OFF("destroy_queue", struct kfd_ioctl_destroy_queue_args, pad);

    EMIT_SIZE("create_event", struct kfd_ioctl_create_event_args);
    EMIT_OFF("create_event", struct kfd_ioctl_create_event_args, event_page_offset);
    EMIT_OFF("create_event", struct kfd_ioctl_create_event_args, event_trigger_data);
    EMIT_OFF("create_event", struct kfd_ioctl_create_event_args, event_type);
    EMIT_OFF("create_event", struct kfd_ioctl_create_event_args, auto_reset);
    EMIT_OFF("create_event", struct kfd_ioctl_create_event_args, node_id);
    EMIT_OFF("create_event", struct kfd_ioctl_create_event_args, event_id);
    EMIT_OFF("create_event", struct kfd_ioctl_create_event_args, event_slot_index);

    EMIT_SIZE("destroy_event", struct kfd_ioctl_destroy_event_args);
    EMIT_OFF("destroy_event", struct kfd_ioctl_destroy_event_args, event_id);
    EMIT_OFF("destroy_event", struct kfd_ioctl_destroy_event_args, pad);

    EMIT_SIZE("set_event", struct kfd_ioctl_set_event_args);
    EMIT_OFF("set_event", struct kfd_ioctl_set_event_args, event_id);
    EMIT_OFF("set_event", struct kfd_ioctl_set_event_args, pad);

    EMIT_SIZE("event_data", struct kfd_event_data);
    EMIT_OFF("event_data", struct kfd_event_data, memory_exception_data);
    EMIT_OFF("event_data", struct kfd_event_data, hw_exception_data);
    EMIT_OFF("event_data", struct kfd_event_data, kfd_event_data_ext);
    EMIT_OFF("event_data", struct kfd_event_data, event_id);
    EMIT_OFF("event_data", struct kfd_event_data, pad);

    EMIT_SIZE("wait_events", struct kfd_ioctl_wait_events_args);
    EMIT_OFF("wait_events", struct kfd_ioctl_wait_events_args, events_ptr);
    EMIT_OFF("wait_events", struct kfd_ioctl_wait_events_args, num_events);
    EMIT_OFF("wait_events", struct kfd_ioctl_wait_events_args, wait_for_all);
    EMIT_OFF("wait_events", struct kfd_ioctl_wait_events_args, timeout);
    EMIT_OFF("wait_events", struct kfd_ioctl_wait_events_args, wait_result);

    EMIT_SIZE("set_scratch_backing_va", struct kfd_ioctl_set_scratch_backing_va_args);
    EMIT_OFF("set_scratch_backing_va", struct kfd_ioctl_set_scratch_backing_va_args, va_addr);
    EMIT_OFF("set_scratch_backing_va", struct kfd_ioctl_set_scratch_backing_va_args, gpu_id);
    EMIT_OFF("set_scratch_backing_va", struct kfd_ioctl_set_scratch_backing_va_args, pad);

    EMIT_SIZE("process_device_apertures", struct kfd_process_device_apertures);
    EMIT_OFF("process_device_apertures", struct kfd_process_device_apertures, lds_base);
    EMIT_OFF("process_device_apertures", struct kfd_process_device_apertures, lds_limit);
    EMIT_OFF("process_device_apertures", struct kfd_process_device_apertures, scratch_base);
    EMIT_OFF("process_device_apertures", struct kfd_process_device_apertures, scratch_limit);
    EMIT_OFF("process_device_apertures", struct kfd_process_device_apertures, gpuvm_base);
    EMIT_OFF("process_device_apertures", struct kfd_process_device_apertures, gpuvm_limit);
    EMIT_OFF("process_device_apertures", struct kfd_process_device_apertures, gpu_id);
    EMIT_OFF("process_device_apertures", struct kfd_process_device_apertures, pad);

    EMIT_SIZE("get_process_apertures_new", struct kfd_ioctl_get_process_apertures_new_args);
    EMIT_OFF("get_process_apertures_new", struct kfd_ioctl_get_process_apertures_new_args, kfd_process_device_apertures_ptr);
    EMIT_OFF("get_process_apertures_new", struct kfd_ioctl_get_process_apertures_new_args, num_of_nodes);
    EMIT_OFF("get_process_apertures_new", struct kfd_ioctl_get_process_apertures_new_args, pad);

    EMIT_SIZE("acquire_vm", struct kfd_ioctl_acquire_vm_args);
    EMIT_OFF("acquire_vm", struct kfd_ioctl_acquire_vm_args, drm_fd);
    EMIT_OFF("acquire_vm", struct kfd_ioctl_acquire_vm_args, gpu_id);

    EMIT_SIZE("alloc_memory_of_gpu", struct kfd_ioctl_alloc_memory_of_gpu_args);
    EMIT_OFF("alloc_memory_of_gpu", struct kfd_ioctl_alloc_memory_of_gpu_args, va_addr);
    EMIT_OFF("alloc_memory_of_gpu", struct kfd_ioctl_alloc_memory_of_gpu_args, size);
    EMIT_OFF("alloc_memory_of_gpu", struct kfd_ioctl_alloc_memory_of_gpu_args, handle);
    EMIT_OFF("alloc_memory_of_gpu", struct kfd_ioctl_alloc_memory_of_gpu_args, mmap_offset);
    EMIT_OFF("alloc_memory_of_gpu", struct kfd_ioctl_alloc_memory_of_gpu_args, gpu_id);
    EMIT_OFF("alloc_memory_of_gpu", struct kfd_ioctl_alloc_memory_of_gpu_args, flags);

    EMIT_SIZE("free_memory_of_gpu", struct kfd_ioctl_free_memory_of_gpu_args);
    EMIT_OFF("free_memory_of_gpu", struct kfd_ioctl_free_memory_of_gpu_args, handle);

    EMIT_SIZE("map_memory_to_gpu", struct kfd_ioctl_map_memory_to_gpu_args);
    EMIT_OFF("map_memory_to_gpu", struct kfd_ioctl_map_memory_to_gpu_args, handle);
    EMIT_OFF("map_memory_to_gpu", struct kfd_ioctl_map_memory_to_gpu_args, device_ids_array_ptr);
    EMIT_OFF("map_memory_to_gpu", struct kfd_ioctl_map_memory_to_gpu_args, n_devices);
    EMIT_OFF("map_memory_to_gpu", struct kfd_ioctl_map_memory_to_gpu_args, n_success);

    EMIT_SIZE("unmap_memory_from_gpu", struct kfd_ioctl_unmap_memory_from_gpu_args);
    EMIT_OFF("unmap_memory_from_gpu", struct kfd_ioctl_unmap_memory_from_gpu_args, handle);
    EMIT_OFF("unmap_memory_from_gpu", struct kfd_ioctl_unmap_memory_from_gpu_args, device_ids_array_ptr);
    EMIT_OFF("unmap_memory_from_gpu", struct kfd_ioctl_unmap_memory_from_gpu_args, n_devices);
    EMIT_OFF("unmap_memory_from_gpu", struct kfd_ioctl_unmap_memory_from_gpu_args, n_success);

    EMIT_SIZE("import_dmabuf", struct kfd_ioctl_import_dmabuf_args);
    EMIT_OFF("import_dmabuf", struct kfd_ioctl_import_dmabuf_args, va_addr);
    EMIT_OFF("import_dmabuf", struct kfd_ioctl_import_dmabuf_args, handle);
    EMIT_OFF("import_dmabuf", struct kfd_ioctl_import_dmabuf_args, gpu_id);
    EMIT_OFF("import_dmabuf", struct kfd_ioctl_import_dmabuf_args, dmabuf_fd);

#ifdef AMDKFD_IOC_EXPORT_DMABUF
    EMIT_U64("HAS_EXPORT_DMABUF", 1);
    EMIT_SIZE("export_dmabuf", struct kfd_ioctl_export_dmabuf_args);
    EMIT_OFF("export_dmabuf", struct kfd_ioctl_export_dmabuf_args, handle);
    EMIT_OFF("export_dmabuf", struct kfd_ioctl_export_dmabuf_args, flags);
    EMIT_OFF("export_dmabuf", struct kfd_ioctl_export_dmabuf_args, dmabuf_fd);
    EMIT_U64("AMDKFD_IOC_EXPORT_DMABUF", (uint32_t)AMDKFD_IOC_EXPORT_DMABUF);
#else
    EMIT_U64("HAS_EXPORT_DMABUF", 0);
#endif

    EMIT_U64("AMDKFD_IOC_GET_VERSION", (uint32_t)AMDKFD_IOC_GET_VERSION);
    EMIT_U64("AMDKFD_IOC_CREATE_QUEUE", (uint32_t)AMDKFD_IOC_CREATE_QUEUE);
    EMIT_U64("AMDKFD_IOC_DESTROY_QUEUE", (uint32_t)AMDKFD_IOC_DESTROY_QUEUE);
    EMIT_U64("AMDKFD_IOC_CREATE_EVENT", (uint32_t)AMDKFD_IOC_CREATE_EVENT);
    EMIT_U64("AMDKFD_IOC_DESTROY_EVENT", (uint32_t)AMDKFD_IOC_DESTROY_EVENT);
    EMIT_U64("AMDKFD_IOC_SET_EVENT", (uint32_t)AMDKFD_IOC_SET_EVENT);
    EMIT_U64("AMDKFD_IOC_WAIT_EVENTS", (uint32_t)AMDKFD_IOC_WAIT_EVENTS);
    EMIT_U64("AMDKFD_IOC_SET_SCRATCH_BACKING_VA", (uint32_t)AMDKFD_IOC_SET_SCRATCH_BACKING_VA);
    EMIT_U64("AMDKFD_IOC_GET_PROCESS_APERTURES_NEW", (uint32_t)AMDKFD_IOC_GET_PROCESS_APERTURES_NEW);
    EMIT_U64("AMDKFD_IOC_ACQUIRE_VM", (uint32_t)AMDKFD_IOC_ACQUIRE_VM);
    EMIT_U64("AMDKFD_IOC_ALLOC_MEMORY_OF_GPU", (uint32_t)AMDKFD_IOC_ALLOC_MEMORY_OF_GPU);
    EMIT_U64("AMDKFD_IOC_FREE_MEMORY_OF_GPU", (uint32_t)AMDKFD_IOC_FREE_MEMORY_OF_GPU);
    EMIT_U64("AMDKFD_IOC_MAP_MEMORY_TO_GPU", (uint32_t)AMDKFD_IOC_MAP_MEMORY_TO_GPU);
    EMIT_U64("AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU", (uint32_t)AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU);
    EMIT_U64("AMDKFD_IOC_IMPORT_DMABUF", (uint32_t)AMDKFD_IOC_IMPORT_DMABUF);

    return 0;
}}
"#
    )
}

fn compile_and_run_c_probe(uapi_dir: &Path, spec: &UapiSnapshotSpec) -> HashMap<String, u64> {
    let header_path = uapi_dir.join(spec.header_file);
    assert!(
        header_path.is_file(),
        "missing vendored UAPI snapshot {}",
        header_path.display()
    );

    let work_dir = std::env::temp_dir().join(format!(
        "amda-kfd-uapi-abi-{}-{}",
        std::process::id(),
        spec.kernel_label.replace('.', "_")
    ));
    std::fs::create_dir_all(&work_dir).expect("create temp dir for C UAPI probe");
    let c_path = work_dir.join("probe.c");
    let bin_path = work_dir.join("probe_bin");
    std::fs::write(&c_path, build_c_probe_source(&header_path)).expect("write probe.c");

    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_owned());
    let mut cmd = Command::new(&cc);
    cmd.arg("-std=gnu11")
        .arg("-Wall")
        .arg("-Wextra")
        .arg("-Werror");
    // On Linux CI, strictly compile against host `/usr/include/linux/{types.h,ioctl.h}`.
    // On non-Linux hosts (e.g. macOS), include the LP64 Linux fallback shim.
    if !cfg!(target_os = "linux") {
        cmd.arg("-I").arg(uapi_dir.join("shim"));
    }
    let compile_out = cmd
        .arg(&c_path)
        .arg("-o")
        .arg(&bin_path)
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke C compiler '{cc}': {e}"));
    assert!(
        compile_out.status.success(),
        "cc failed for Linux {} ({}):\nstdout: {}\nstderr: {}",
        spec.kernel_label,
        spec.header_file,
        String::from_utf8_lossy(&compile_out.stdout),
        String::from_utf8_lossy(&compile_out.stderr)
    );

    let run_out = Command::new(&bin_path)
        .output()
        .expect("execute compiled C UAPI probe");
    let _ = std::fs::remove_dir_all(&work_dir);
    assert!(
        run_out.status.success(),
        "C UAPI probe exited non-zero for Linux {}",
        spec.kernel_label
    );

    let stdout = String::from_utf8(run_out.stdout).expect("UTF-8 probe output");
    let mut values = HashMap::new();
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (k, v) = trimmed
            .split_once('=')
            .unwrap_or_else(|| panic!("malformed C probe line '{trimmed}'"));
        let parsed = v
            .parse::<u64>()
            .unwrap_or_else(|e| panic!("invalid integer for '{k}'='{v}': {e}"));
        values.insert(k.to_owned(), parsed);
    }
    values
}

fn expect_val(map: &HashMap<String, u64>, kernel: &str, key: &str, expected: u64) {
    let actual = *map
        .get(key)
        .unwrap_or_else(|| panic!("[Linux {kernel}] missing key '{key}' in C probe output"));
    assert_eq!(
        actual, expected,
        "[Linux {kernel}] mismatch for '{key}': C UAPI={actual} (0x{actual:x}) vs Rust={expected} (0x{expected:x})"
    );
}

#[test]
fn verify_multi_lts_kfd_uapi_layouts_and_ioctl_commands() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let uapi_dir = manifest_dir.join("tests").join("uapi");

    for spec in LTS_SNAPSHOTS {
        let c = compile_and_run_c_probe(&uapi_dir, spec);
        let k = spec.kernel_label;

        // 1. UAPI version macros and negotiated KfdAbiVersion capabilities
        expect_val(&c, k, "KFD_IOCTL_MAJOR_VERSION", spec.expected_major as u64);
        expect_val(&c, k, "KFD_IOCTL_MINOR_VERSION", spec.expected_minor as u64);
        let abi = KfdAbiVersion::new(spec.expected_major, spec.expected_minor);
        assert!(abi.is_supported_major());
        assert_eq!(
            abi.supports_extended_create_queue(),
            spec.has_extended_create_queue
        );
        assert_eq!(abi.supports_export_dmabuf(), spec.has_export_dmabuf);

        // 2. Queue, event, and allocation flag constants
        expect_val(&c, k, "KFD_IOC_QUEUE_TYPE_COMPUTE", KFD_IOC_QUEUE_TYPE_COMPUTE as u64);
        expect_val(&c, k, "KFD_IOC_QUEUE_TYPE_SDMA", KFD_IOC_QUEUE_TYPE_SDMA as u64);
        expect_val(
            &c,
            k,
            "KFD_IOC_QUEUE_TYPE_COMPUTE_AQL",
            KFD_IOC_QUEUE_TYPE_COMPUTE_AQL as u64,
        );
        expect_val(
            &c,
            k,
            "KFD_IOC_QUEUE_TYPE_SDMA_XGMI",
            KFD_IOC_QUEUE_TYPE_SDMA_XGMI as u64,
        );
        if spec.has_extended_create_queue {
            expect_val(
                &c,
                k,
                "KFD_IOC_QUEUE_TYPE_SDMA_BY_ENG_ID",
                KFD_IOC_QUEUE_TYPE_SDMA_BY_ENG_ID as u64,
            );
        }
        expect_val(&c, k, "KFD_IOC_EVENT_SIGNAL", KFD_IOC_EVENT_SIGNAL as u64);
        expect_val(&c, k, "KFD_SIGNAL_EVENT_LIMIT", KFD_SIGNAL_EVENT_LIMIT as u64);
        expect_val(&c, k, "KFD_IOC_ALLOC_MEM_FLAGS_VRAM", KFD_IOC_ALLOC_MEM_FLAGS_VRAM as u64);
        expect_val(&c, k, "KFD_IOC_ALLOC_MEM_FLAGS_GTT", KFD_IOC_ALLOC_MEM_FLAGS_GTT as u64);
        expect_val(
            &c,
            k,
            "KFD_IOC_ALLOC_MEM_FLAGS_USERPTR",
            KFD_IOC_ALLOC_MEM_FLAGS_USERPTR as u64,
        );
        expect_val(
            &c,
            k,
            "KFD_IOC_ALLOC_MEM_FLAGS_DOORBELL",
            KFD_IOC_ALLOC_MEM_FLAGS_DOORBELL as u64,
        );
        expect_val(
            &c,
            k,
            "KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP",
            KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP as u64,
        );
        expect_val(
            &c,
            k,
            "KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE",
            KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE as u64,
        );
        expect_val(
            &c,
            k,
            "KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE",
            KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE as u64,
        );
        expect_val(
            &c,
            k,
            "KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC",
            KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC as u64,
        );
        expect_val(
            &c,
            k,
            "KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE",
            KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE as u64,
        );
        expect_val(
            &c,
            k,
            "KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM",
            KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM as u64,
        );
        expect_val(
            &c,
            k,
            "KFD_IOC_ALLOC_MEM_FLAGS_COHERENT",
            KFD_IOC_ALLOC_MEM_FLAGS_COHERENT as u64,
        );
        expect_val(
            &c,
            k,
            "KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED",
            KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED as u64,
        );
        if spec.has_ext_coherent_flag {
            expect_val(
                &c,
                k,
                "KFD_IOC_ALLOC_MEM_FLAGS_EXT_COHERENT",
                KFD_IOC_ALLOC_MEM_FLAGS_EXT_COHERENT as u64,
            );
        }
        if spec.has_contiguous_flag {
            expect_val(
                &c,
                k,
                "KFD_IOC_ALLOC_MEM_FLAGS_CONTIGUOUS",
                KFD_IOC_ALLOC_MEM_FLAGS_CONTIGUOUS as u64,
            );
        }

        // 3. Struct sizes and every field offset
        expect_val(&c, k, "sizeof.get_version", size_of::<KfdIoctlGetVersionArgs>() as u64);
        expect_val(
            &c,
            k,
            "offsetof.get_version.major_version",
            offset_of!(KfdIoctlGetVersionArgs, major_version) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.get_version.minor_version",
            offset_of!(KfdIoctlGetVersionArgs, minor_version) as u64,
        );

        if spec.has_extended_create_queue {
            expect_val(&c, k, "sizeof.create_queue", size_of::<KfdIoctlCreateQueueArgs>() as u64);
            expect_val(
                &c,
                k,
                "offsetof.create_queue.sdma_engine_id",
                offset_of!(KfdIoctlCreateQueueArgs, sdma_engine_id) as u64,
            );
            expect_val(
                &c,
                k,
                "offsetof.create_queue.pad",
                offset_of!(KfdIoctlCreateQueueArgs, metadata_ring_size) as u64,
            );
        } else {
            expect_val(
                &c,
                k,
                "sizeof.create_queue",
                size_of::<KfdIoctlCreateQueueArgsLegacy>() as u64,
            );
        }
        expect_val(
            &c,
            k,
            "offsetof.create_queue.ring_base_address",
            offset_of!(KfdIoctlCreateQueueArgs, ring_base_address) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.create_queue.write_pointer_address",
            offset_of!(KfdIoctlCreateQueueArgs, write_pointer_address) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.create_queue.read_pointer_address",
            offset_of!(KfdIoctlCreateQueueArgs, read_pointer_address) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.create_queue.doorbell_offset",
            offset_of!(KfdIoctlCreateQueueArgs, doorbell_offset) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.create_queue.ring_size",
            offset_of!(KfdIoctlCreateQueueArgs, ring_size) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.create_queue.gpu_id",
            offset_of!(KfdIoctlCreateQueueArgs, gpu_id) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.create_queue.queue_type",
            offset_of!(KfdIoctlCreateQueueArgs, queue_type) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.create_queue.queue_percentage",
            offset_of!(KfdIoctlCreateQueueArgs, queue_percentage) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.create_queue.queue_priority",
            offset_of!(KfdIoctlCreateQueueArgs, queue_priority) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.create_queue.queue_id",
            offset_of!(KfdIoctlCreateQueueArgs, queue_id) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.create_queue.eop_buffer_address",
            offset_of!(KfdIoctlCreateQueueArgs, eop_buffer_address) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.create_queue.eop_buffer_size",
            offset_of!(KfdIoctlCreateQueueArgs, eop_buffer_size) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.create_queue.ctx_save_restore_address",
            offset_of!(KfdIoctlCreateQueueArgs, ctx_save_restore_address) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.create_queue.ctx_save_restore_size",
            offset_of!(KfdIoctlCreateQueueArgs, ctx_save_restore_size) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.create_queue.ctl_stack_size",
            offset_of!(KfdIoctlCreateQueueArgs, ctl_stack_size) as u64,
        );

        expect_val(&c, k, "sizeof.destroy_queue", size_of::<KfdIoctlDestroyQueueArgs>() as u64);
        expect_val(
            &c,
            k,
            "offsetof.destroy_queue.queue_id",
            offset_of!(KfdIoctlDestroyQueueArgs, queue_id) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.destroy_queue.pad",
            offset_of!(KfdIoctlDestroyQueueArgs, pad) as u64,
        );

        expect_val(&c, k, "sizeof.create_event", size_of::<KfdIoctlCreateEventArgs>() as u64);
        expect_val(
            &c,
            k,
            "offsetof.create_event.event_page_offset",
            offset_of!(KfdIoctlCreateEventArgs, event_page_offset) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.create_event.event_trigger_data",
            offset_of!(KfdIoctlCreateEventArgs, event_trigger_data) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.create_event.event_type",
            offset_of!(KfdIoctlCreateEventArgs, event_type) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.create_event.auto_reset",
            offset_of!(KfdIoctlCreateEventArgs, auto_reset) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.create_event.node_id",
            offset_of!(KfdIoctlCreateEventArgs, node_id) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.create_event.event_id",
            offset_of!(KfdIoctlCreateEventArgs, event_id) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.create_event.event_slot_index",
            offset_of!(KfdIoctlCreateEventArgs, event_slot_index) as u64,
        );

        expect_val(&c, k, "sizeof.destroy_event", size_of::<KfdIoctlDestroyEventArgs>() as u64);
        expect_val(
            &c,
            k,
            "offsetof.destroy_event.event_id",
            offset_of!(KfdIoctlDestroyEventArgs, event_id) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.destroy_event.pad",
            offset_of!(KfdIoctlDestroyEventArgs, pad) as u64,
        );

        expect_val(&c, k, "sizeof.set_event", size_of::<KfdIoctlSetEventArgs>() as u64);
        expect_val(
            &c,
            k,
            "offsetof.set_event.event_id",
            offset_of!(KfdIoctlSetEventArgs, event_id) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.set_event.pad",
            offset_of!(KfdIoctlSetEventArgs, pad) as u64,
        );

        expect_val(&c, k, "sizeof.event_data", size_of::<KfdEventData>() as u64);
        expect_val(
            &c,
            k,
            "offsetof.event_data.memory_exception_data",
            offset_of!(KfdEventData, payload) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.event_data.hw_exception_data",
            offset_of!(KfdEventData, payload) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.event_data.kfd_event_data_ext",
            offset_of!(KfdEventData, kfd_event_data_ext) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.event_data.event_id",
            offset_of!(KfdEventData, event_id) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.event_data.pad",
            offset_of!(KfdEventData, pad) as u64,
        );

        expect_val(&c, k, "sizeof.wait_events", size_of::<KfdIoctlWaitEventsArgs>() as u64);
        expect_val(
            &c,
            k,
            "offsetof.wait_events.events_ptr",
            offset_of!(KfdIoctlWaitEventsArgs, events_ptr) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.wait_events.num_events",
            offset_of!(KfdIoctlWaitEventsArgs, num_events) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.wait_events.wait_for_all",
            offset_of!(KfdIoctlWaitEventsArgs, wait_for_all) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.wait_events.timeout",
            offset_of!(KfdIoctlWaitEventsArgs, timeout) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.wait_events.wait_result",
            offset_of!(KfdIoctlWaitEventsArgs, wait_result) as u64,
        );

        expect_val(
            &c,
            k,
            "sizeof.set_scratch_backing_va",
            size_of::<KfdIoctlSetScratchBackingVaArgs>() as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.set_scratch_backing_va.va_addr",
            offset_of!(KfdIoctlSetScratchBackingVaArgs, va_addr) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.set_scratch_backing_va.gpu_id",
            offset_of!(KfdIoctlSetScratchBackingVaArgs, gpu_id) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.set_scratch_backing_va.pad",
            offset_of!(KfdIoctlSetScratchBackingVaArgs, pad) as u64,
        );

        expect_val(
            &c,
            k,
            "sizeof.process_device_apertures",
            size_of::<KfdProcessDeviceApertures>() as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.process_device_apertures.lds_base",
            offset_of!(KfdProcessDeviceApertures, lds_base) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.process_device_apertures.lds_limit",
            offset_of!(KfdProcessDeviceApertures, lds_limit) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.process_device_apertures.scratch_base",
            offset_of!(KfdProcessDeviceApertures, scratch_base) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.process_device_apertures.scratch_limit",
            offset_of!(KfdProcessDeviceApertures, scratch_limit) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.process_device_apertures.gpuvm_base",
            offset_of!(KfdProcessDeviceApertures, gpuvm_base) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.process_device_apertures.gpuvm_limit",
            offset_of!(KfdProcessDeviceApertures, gpuvm_limit) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.process_device_apertures.gpu_id",
            offset_of!(KfdProcessDeviceApertures, gpu_id) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.process_device_apertures.pad",
            offset_of!(KfdProcessDeviceApertures, pad) as u64,
        );

        expect_val(
            &c,
            k,
            "sizeof.get_process_apertures_new",
            size_of::<KfdIoctlGetProcessAperturesNewArgs>() as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.get_process_apertures_new.kfd_process_device_apertures_ptr",
            offset_of!(
                KfdIoctlGetProcessAperturesNewArgs,
                kfd_process_device_apertures_ptr
            ) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.get_process_apertures_new.num_of_nodes",
            offset_of!(KfdIoctlGetProcessAperturesNewArgs, num_of_nodes) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.get_process_apertures_new.pad",
            offset_of!(KfdIoctlGetProcessAperturesNewArgs, pad) as u64,
        );

        expect_val(&c, k, "sizeof.acquire_vm", size_of::<KfdIoctlAcquireVmArgs>() as u64);
        expect_val(
            &c,
            k,
            "offsetof.acquire_vm.drm_fd",
            offset_of!(KfdIoctlAcquireVmArgs, drm_fd) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.acquire_vm.gpu_id",
            offset_of!(KfdIoctlAcquireVmArgs, gpu_id) as u64,
        );

        expect_val(
            &c,
            k,
            "sizeof.alloc_memory_of_gpu",
            size_of::<KfdIoctlAllocMemoryOfGpuArgs>() as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.alloc_memory_of_gpu.va_addr",
            offset_of!(KfdIoctlAllocMemoryOfGpuArgs, va_addr) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.alloc_memory_of_gpu.size",
            offset_of!(KfdIoctlAllocMemoryOfGpuArgs, size) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.alloc_memory_of_gpu.handle",
            offset_of!(KfdIoctlAllocMemoryOfGpuArgs, handle) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.alloc_memory_of_gpu.mmap_offset",
            offset_of!(KfdIoctlAllocMemoryOfGpuArgs, mmap_offset) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.alloc_memory_of_gpu.gpu_id",
            offset_of!(KfdIoctlAllocMemoryOfGpuArgs, gpu_id) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.alloc_memory_of_gpu.flags",
            offset_of!(KfdIoctlAllocMemoryOfGpuArgs, flags) as u64,
        );

        expect_val(
            &c,
            k,
            "sizeof.free_memory_of_gpu",
            size_of::<KfdIoctlFreeMemoryOfGpuArgs>() as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.free_memory_of_gpu.handle",
            offset_of!(KfdIoctlFreeMemoryOfGpuArgs, handle) as u64,
        );

        expect_val(
            &c,
            k,
            "sizeof.map_memory_to_gpu",
            size_of::<KfdIoctlMapMemoryToGpuArgs>() as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.map_memory_to_gpu.handle",
            offset_of!(KfdIoctlMapMemoryToGpuArgs, handle) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.map_memory_to_gpu.device_ids_array_ptr",
            offset_of!(KfdIoctlMapMemoryToGpuArgs, device_ids_array_ptr) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.map_memory_to_gpu.n_devices",
            offset_of!(KfdIoctlMapMemoryToGpuArgs, n_devices) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.map_memory_to_gpu.n_success",
            offset_of!(KfdIoctlMapMemoryToGpuArgs, n_success) as u64,
        );

        expect_val(
            &c,
            k,
            "sizeof.unmap_memory_from_gpu",
            size_of::<KfdIoctlUnmapMemoryFromGpuArgs>() as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.unmap_memory_from_gpu.handle",
            offset_of!(KfdIoctlUnmapMemoryFromGpuArgs, handle) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.unmap_memory_from_gpu.device_ids_array_ptr",
            offset_of!(KfdIoctlUnmapMemoryFromGpuArgs, device_ids_array_ptr) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.unmap_memory_from_gpu.n_devices",
            offset_of!(KfdIoctlUnmapMemoryFromGpuArgs, n_devices) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.unmap_memory_from_gpu.n_success",
            offset_of!(KfdIoctlUnmapMemoryFromGpuArgs, n_success) as u64,
        );

        expect_val(&c, k, "sizeof.import_dmabuf", size_of::<KfdIoctlImportDmabufArgs>() as u64);
        expect_val(
            &c,
            k,
            "offsetof.import_dmabuf.va_addr",
            offset_of!(KfdIoctlImportDmabufArgs, va_addr) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.import_dmabuf.handle",
            offset_of!(KfdIoctlImportDmabufArgs, handle) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.import_dmabuf.gpu_id",
            offset_of!(KfdIoctlImportDmabufArgs, gpu_id) as u64,
        );
        expect_val(
            &c,
            k,
            "offsetof.import_dmabuf.dmabuf_fd",
            offset_of!(KfdIoctlImportDmabufArgs, dmabuf_fd) as u64,
        );

        // 4. Evaluated AMDKFD_IOC_* command words
        expect_val(&c, k, "AMDKFD_IOC_GET_VERSION", AMDKFD_IOC_GET_VERSION as u64);
        let expected_create_queue_ioc = if spec.has_extended_create_queue {
            AMDKFD_IOC_CREATE_QUEUE
        } else {
            AMDKFD_IOC_CREATE_QUEUE_LEGACY
        };
        assert_eq!(abi.primary_create_queue_cmd(), expected_create_queue_ioc);
        expect_val(&c, k, "AMDKFD_IOC_CREATE_QUEUE", expected_create_queue_ioc as u64);
        expect_val(&c, k, "AMDKFD_IOC_DESTROY_QUEUE", AMDKFD_IOC_DESTROY_QUEUE as u64);
        expect_val(&c, k, "AMDKFD_IOC_CREATE_EVENT", AMDKFD_IOC_CREATE_EVENT as u64);
        expect_val(&c, k, "AMDKFD_IOC_DESTROY_EVENT", AMDKFD_IOC_DESTROY_EVENT as u64);
        expect_val(&c, k, "AMDKFD_IOC_SET_EVENT", AMDKFD_IOC_SET_EVENT as u64);
        expect_val(&c, k, "AMDKFD_IOC_WAIT_EVENTS", AMDKFD_IOC_WAIT_EVENTS as u64);
        expect_val(
            &c,
            k,
            "AMDKFD_IOC_SET_SCRATCH_BACKING_VA",
            AMDKFD_IOC_SET_SCRATCH_BACKING_VA as u64,
        );
        expect_val(
            &c,
            k,
            "AMDKFD_IOC_GET_PROCESS_APERTURES_NEW",
            AMDKFD_IOC_GET_PROCESS_APERTURES_NEW as u64,
        );
        expect_val(&c, k, "AMDKFD_IOC_ACQUIRE_VM", AMDKFD_IOC_ACQUIRE_VM as u64);
        expect_val(
            &c,
            k,
            "AMDKFD_IOC_ALLOC_MEMORY_OF_GPU",
            AMDKFD_IOC_ALLOC_MEMORY_OF_GPU as u64,
        );
        expect_val(
            &c,
            k,
            "AMDKFD_IOC_FREE_MEMORY_OF_GPU",
            AMDKFD_IOC_FREE_MEMORY_OF_GPU as u64,
        );
        expect_val(
            &c,
            k,
            "AMDKFD_IOC_MAP_MEMORY_TO_GPU",
            AMDKFD_IOC_MAP_MEMORY_TO_GPU as u64,
        );
        expect_val(
            &c,
            k,
            "AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU",
            AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU as u64,
        );
        expect_val(&c, k, "AMDKFD_IOC_IMPORT_DMABUF", AMDKFD_IOC_IMPORT_DMABUF as u64);

        expect_val(&c, k, "HAS_EXPORT_DMABUF", u64::from(spec.has_export_dmabuf));
        if spec.has_export_dmabuf {
            expect_val(&c, k, "sizeof.export_dmabuf", size_of::<KfdIoctlExportDmabufArgs>() as u64);
            expect_val(
                &c,
                k,
                "offsetof.export_dmabuf.handle",
                offset_of!(KfdIoctlExportDmabufArgs, handle) as u64,
            );
            expect_val(
                &c,
                k,
                "offsetof.export_dmabuf.flags",
                offset_of!(KfdIoctlExportDmabufArgs, flags) as u64,
            );
            expect_val(
                &c,
                k,
                "offsetof.export_dmabuf.dmabuf_fd",
                offset_of!(KfdIoctlExportDmabufArgs, dmabuf_fd) as u64,
            );
            expect_val(&c, k, "AMDKFD_IOC_EXPORT_DMABUF", AMDKFD_IOC_EXPORT_DMABUF as u64);
        }

        println!(
            "[OK] Linux {:<4} ({:<18}) -> KFD UAPI {}, CREATE_QUEUE={}B (0x{:08x}), EXPORT_DMABUF={}",
            spec.kernel_label,
            spec.header_file,
            abi,
            c["sizeof.create_queue"],
            expected_create_queue_ioc,
            if spec.has_export_dmabuf {
                "present"
            } else {
                "absent"
            }
        );
    }
}
