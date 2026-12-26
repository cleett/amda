//! CUDA device attributes not covered by the pinned driver's base capability map.

use super::surface::{MAX_TEXEL_BYTES, ROW_ALIGNMENT};
use crate::types::CUresult;
use amda_hal::{device::PciAddress, DeviceInfo};
use std::{fs, path::PathBuf};

// CUDA CUdevice_attribute numeric ABI, including unsupported texture variants.
const TEXTURE_1D_WIDTH: i32 = 21;
const TEXTURE_2D_LAYER_COUNT: i32 = 29;
const SURFACE_ALIGNMENT: i32 = 30;
const TEXTURE_1D_LAYER_WIDTH: i32 = 42;
const TEXTURE_3D_ALTERNATE_DEPTH: i32 = 49;
const TEXTURE_PITCH_ALIGNMENT: i32 = 51;
const TEXTURE_CUBEMAP_LAYER_COUNT: i32 = 54;
const SURFACE_1D_WIDTH: i32 = 55;
const SURFACE_2D_WIDTH: i32 = 56;
const SURFACE_2D_HEIGHT: i32 = 57;
const SURFACE_3D_WIDTH: i32 = 58;
const SURFACE_3D_HEIGHT: i32 = 59;
const SURFACE_3D_DEPTH: i32 = 60;
const SURFACE_1D_LAYER_WIDTH: i32 = 61;
const SURFACE_CUBEMAP_LAYER_COUNT: i32 = 68;
const TEXTURE_1D_LINEAR_WIDTH: i32 = 69;
const TEXTURE_2D_MIPMAPPED_HEIGHT: i32 = 74;
const TEXTURE_1D_MIPMAPPED_WIDTH: i32 = 77;
const RDMA_FLUSH_OPTIONS: i32 = 117;
const RDMA_WRITES_ORDERING: i32 = 118;
const MEMPOOL_IPC_HANDLE_TYPES: i32 = 119;
const CLUSTER_LAUNCH: i32 = 120;
const DEFERRED_ARRAY_MAPPING: i32 = 121;
const IPC_EVENT: i32 = 125;
const UNIFIED_FUNCTION_POINTERS: i32 = 129;
const GPU_NUMA_CONFIG: i32 = 130;
const GPU_NUMA_ID: i32 = 131;
const MPS_ENABLED: i32 = 133;
const HOST_NUMA_ID: i32 = 134;
const PCI_DEVICE_ID: i32 = 139;
const PCI_SUBSYSTEM_ID: i32 = 140;
const HOST_NUMA_MULTINODE_IPC: i32 = 143;

fn pci_directory(address: PciAddress) -> PathBuf {
    let PciAddress { domain, bus, device, function } = address;
    PathBuf::from(format!("/sys/bus/pci/devices/{domain:04x}:{bus:02x}:{device:02x}.{function:x}"))
}

fn pci_id(info: &DeviceInfo, device: &str, vendor: &str) -> Result<i32, CUresult> {
    let Some(address) = info.pci_address else {
        return Ok(0); // Virtual devices have no PCI identity.
    };
    let directory = pci_directory(address);
    let read = |file| {
        let value = fs::read_to_string(directory.join(file))
            .map_err(|_| CUresult::CUDA_ERROR_NOT_SUPPORTED)?;
        let value = value.trim();
        u16::from_str_radix(value.trim_start_matches("0x"), 16)
            .map_err(|_| CUresult::CUDA_ERROR_NOT_SUPPORTED)
    };
    Ok(((u32::from(read(device)?) << 16) | u32::from(read(vendor)?)) as i32)
}

pub(super) fn query(info: &DeviceInfo, attribute: i32) -> Result<i32, CUresult> {
    Ok(match attribute {
        // AMDA supports dense array-backed surfaces, not texture sampling.
        TEXTURE_1D_WIDTH..=TEXTURE_2D_LAYER_COUNT
        | TEXTURE_1D_LAYER_WIDTH..=TEXTURE_3D_ALTERNATE_DEPTH
        | TEXTURE_PITCH_ALIGNMENT..=TEXTURE_CUBEMAP_LAYER_COUNT
        | TEXTURE_1D_LINEAR_WIDTH..=TEXTURE_2D_MIPMAPPED_HEIGHT
        | TEXTURE_1D_MIPMAPPED_WIDTH => 0,
        SURFACE_ALIGNMENT => ROW_ALIGNMENT as i32,
        // These are per-axis descriptor limits; combined shapes must still
        // fit the slice pitch and available device memory in create_array.
        SURFACE_1D_WIDTH | SURFACE_2D_WIDTH | SURFACE_3D_WIDTH => i32::MAX / MAX_TEXEL_BYTES as i32,
        SURFACE_2D_HEIGHT | SURFACE_3D_HEIGHT => (u32::MAX as usize / ROW_ALIGNMENT) as i32,
        SURFACE_3D_DEPTH => i32::MAX,
        SURFACE_1D_LAYER_WIDTH..=SURFACE_CUBEMAP_LAYER_COUNT => 0,
        RDMA_FLUSH_OPTIONS | RDMA_WRITES_ORDERING | MEMPOOL_IPC_HANDLE_TYPES | CLUSTER_LAUNCH
        | DEFERRED_ARRAY_MAPPING | IPC_EVENT | UNIFIED_FUNCTION_POINTERS | MPS_ENABLED
        | HOST_NUMA_MULTINODE_IPC | GPU_NUMA_CONFIG => 0,
        GPU_NUMA_ID => -1, // The backend does not expose GPU memory as a NUMA node.
        HOST_NUMA_ID => info.pci_address
            .and_then(|address| fs::read_to_string(pci_directory(address).join("numa_node")).ok())
            .and_then(|value| value.trim().parse().ok())
            .unwrap_or(-1),
        PCI_DEVICE_ID => pci_id(info, "device", "vendor")?,
        PCI_SUBSYSTEM_ID => pci_id(info, "subsystem_device", "subsystem_vendor")?,
        _ => return Err(CUresult::CUDA_ERROR_INVALID_VALUE),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{cuDeviceGetAttribute, cuInit, cudaDeviceGetAttribute, CudaErrorT};
    use core::ptr;

    #[test]
    fn ordinary_device_capability_queries() {
        let _lock = crate::CUDA_TEST_LOCK.lock().expect("CUDA test lock");
        assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
        let mut value = i32::MIN;
        for (attr, expected) in [(21, 0), (22, 0), (26, 0), (45, 0), (52, 0), (69, 0), (77, 0), (60, i32::MAX), (61, 0), (120, 0), (125, 0), (131, -1), (134, -1), (139, 0)] {
            assert_eq!(cuDeviceGetAttribute(&mut value, attr, 0), CUresult::CUDA_SUCCESS);
            assert_eq!(value, expected, "driver attribute {attr}");
        }
        assert_eq!(cudaDeviceGetAttribute(&mut value, TEXTURE_1D_WIDTH, 0), CudaErrorT::CudaSuccess);
        assert_eq!(value, 0);
        assert_eq!(cuDeviceGetAttribute(&mut value, SURFACE_2D_WIDTH, 0), CUresult::CUDA_SUCCESS);
        assert!(value > 0);
        let worst_row_bytes = (value as usize).checked_mul(MAX_TEXEL_BYTES).unwrap();
        assert!(worst_row_bytes <= i32::MAX as usize);
        assert!(worst_row_bytes + MAX_TEXEL_BYTES > i32::MAX as usize);
        assert_eq!(cuDeviceGetAttribute(&mut value, i32::MAX, 0), CUresult::CUDA_ERROR_INVALID_VALUE);
        assert_eq!(cuDeviceGetAttribute(&mut value, TEXTURE_1D_WIDTH, -1), CUresult::CUDA_ERROR_INVALID_VALUE);
        assert_eq!(cuDeviceGetAttribute(ptr::null_mut(), TEXTURE_1D_WIDTH, 0), CUresult::CUDA_ERROR_INVALID_VALUE);
    }
}
