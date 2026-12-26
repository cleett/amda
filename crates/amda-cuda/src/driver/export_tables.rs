use std::ffi::c_void;

pub struct Table<const N: usize> { pub callbacks: [*const c_void; N] }
impl<const N: usize> Table<N> { pub const fn new(c: [*const c_void; N]) -> Self { Self { callbacks: c } } }

fn current_process() -> u32 { std::process::id() }
fn current_thread_handle() -> u32 { 0 }
fn device_count() -> u32 { 1 }
fn device_node_chunk(_d: u32) -> [u8; 28] { [0; 28] }

static CUDART: Table<8> = Table::new([ptr::null(); 8]);

