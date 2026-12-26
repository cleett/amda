//! Device-side layout shared by CUDA surface construction and PTX lowering.

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SurfaceDescriptor {
    pub address: u64,
    pub row_bytes: u32,
    pub row_pitch: u32,
    pub rows: u32,
    pub slice_pitch: u32,
    pub slices: u32,
    pub dimensions: u32,
}

impl SurfaceDescriptor {
    pub const SIZE: usize = core::mem::size_of::<Self>();

    pub fn to_le_bytes(self) -> [u8; Self::SIZE] {
        let mut bytes = [0; Self::SIZE];
        bytes[..8].copy_from_slice(&self.address.to_le_bytes());
        for (slot, word) in bytes[8..].chunks_exact_mut(4).zip([
            self.row_bytes, self.row_pitch, self.rows, self.slice_pitch, self.slices, self.dimensions,
        ]) {
            slot.copy_from_slice(&word.to_le_bytes());
        }
        bytes
    }
}

const _: () = assert!(SurfaceDescriptor::SIZE == 32);
