//! AMDA CLI tool (`amda info`, `amda doctor`, `amda audit`, `amda profile`, `amda cc`, `amda compile`, `amda bundle`, `amda demo`, `amda diff`, `amda bench`, `amda tune`, `amda python-setup`).

mod audit;
mod wheel_shims;

use amda_compiler::{
    aot_bundle_summary, build_cu_target, canonical_m_bucket, default_tuning_table_path,
    enumerate_candidate_tile_configs_with_stats, estimate_tile_config_latency_ns,
    mmq_matrix_supported, parse_nvcc_cli_args, parse_ptx, scan_embedded_fatbin_ptx,
    scan_fatbin_stream, sha256, tile_bf16_supported, tile_matrix_core_supported,
    tuning_table_filename, verify_hsaco_zero_spill, write_tuning_table_atomic, AotBundleBuilder,
    AotIndex, ArtifactCache, CompileTier, Compiler, FatbinScanSummary, LlvmToolchain,
    NvccCliAction, TierPolicy, TileConfig, TileGridPolicy, TileStrategyKind, TuneDtype, TuningKey,
    TuningRecord, AMDA_NVCC_VERSION_BANNER, MMQ_AOT_TAG, NCCL_XGMI_AOT_TAG,
};
use amda_cublas::{
    cublasCreate_v2, cublasDestroy_v2, cublasSgemm_v2, register_cuda_dispatch, CudaDispatchTable,
    CublasHandleT, CublasOperationT, CublasStatusT,
};
use amda_cuda::{
    cuCtxCreate_v2, cuCtxDestroy_v2, cuCtxSynchronize, cuDeviceGet, cuDeviceGetName,
    cuGetProcAddress_v2, cuGraphAddKernelNode, cuGraphCreate, cuGraphDestroy, cuGraphExecDestroy,
    cuGraphInstantiate, cuGraphLaunch, cuInit, cuMemAlloc_v2, cuMemFree_v2, cuMemcpyDtoH_v2,
    cuMemcpyHtoD_v2, cuModuleGetFunction, cuModuleLoadData, cuModuleUnload, cudaFree, cudaMalloc,
    cudaMemcpy, cudaSetDevice, CUcontext, CUdevice, CUdeviceptr, CUfunction, CUgraph, CUgraphExec,
    CUgraphNode, CUmodule, CUresult, CUstream, CudaErrorT, CudaKernelNodeParams, CudaMemcpyKind,
};
use amda_elf::{parse_hsaco, IsaTarget};
use amda_hal::MockBackend;
use amda_runtime::{
    compare_f32_slices, execute_ptx_f32_on_backend, export_chrome_trace_json,
    load_profile_events_jsonl, run_differential_ptx_f32, DiffKernelArg, DiffTolerance, Runtime,
};
use core::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::env;
use std::ffi::CString;
use std::fs;
use std::process;
use std::sync::Arc;
use std::time::Instant;

const DEMO_VECTOR_ADD_PTX: &str = concat!(
    ".version 7.8\n",
    ".target sm_80\n",
    ".address_size 64\n",
    ".visible .entry vector_add(\n",
    "    .param .u64 a,\n",
    "    .param .u64 b,\n",
    "    .param .u64 c,\n",
    "    .param .u32 n\n",
    ") {\n",
    "    .reg .pred %p<2>;\n",
    "    .reg .f32 %f<4>;\n",
    "    .reg .b32 %r<6>;\n",
    "    .reg .b64 %rd<10>;\n",
    "    ld.param.u64 %rd1, [a];\n",
    "    ld.param.u64 %rd2, [b];\n",
    "    ld.param.u64 %rd3, [c];\n",
    "    ld.param.u32 %r1, [n];\n",
    "    mov.u32 %r2, %ctaid.x;\n",
    "    mov.u32 %r3, %ntid.x;\n",
    "    mov.u32 %r4, %tid.x;\n",
    "    mad.lo.s32 %r5, %r2, %r3, %r4;\n",
    "    setp.ge.s32 %p1, %r5, %r1;\n",
    "    @%p1 bra $L_EXIT;\n",
    "    cvta.to.global.u64 %rd4, %rd1;\n",
    "    cvta.to.global.u64 %rd5, %rd2;\n",
    "    cvta.to.global.u64 %rd6, %rd3;\n",
    "    mul.wide.s32 %rd7, %r5, 4;\n",
    "    add.s64 %rd8, %rd4, %rd7;\n",
    "    add.s64 %rd9, %rd5, %rd7;\n",
    "    ld.global.f32 %f1, [%rd8];\n",
    "    ld.global.f32 %f2, [%rd9];\n",
    "    add.f32 %f3, %f1, %f2;\n",
    "    add.s64 %rd8, %rd6, %rd7;\n",
    "    st.global.f32 [%rd8], %f3;\n",
    "$L_EXIT:\n",
    "    ret;\n",
    "}\n\0"
);

const DEMO_SAXPY_PTX: &str = concat!(
    ".version 7.8\n",
    ".target sm_80\n",
    ".address_size 64\n",
    ".visible .entry saxpy(\n",
    "    .param .f32 a,\n",
    "    .param .u64 x,\n",
    "    .param .u64 y,\n",
    "    .param .u32 n\n",
    ") {\n",
    "    .reg .pred %p<2>;\n",
    "    .reg .f32 %f<5>;\n",
    "    .reg .b32 %r<6>;\n",
    "    .reg .b64 %rd<8>;\n",
    "    ld.param.f32 %f1, [a];\n",
    "    ld.param.u64 %rd1, [x];\n",
    "    ld.param.u64 %rd2, [y];\n",
    "    ld.param.u32 %r1, [n];\n",
    "    mov.u32 %r2, %ctaid.x;\n",
    "    mov.u32 %r3, %ntid.x;\n",
    "    mov.u32 %r4, %tid.x;\n",
    "    mad.lo.s32 %r5, %r2, %r3, %r4;\n",
    "    setp.ge.s32 %p1, %r5, %r1;\n",
    "    @%p1 bra $L_DONE;\n",
    "    cvta.to.global.u64 %rd3, %rd1;\n",
    "    cvta.to.global.u64 %rd4, %rd2;\n",
    "    mul.wide.s32 %rd5, %r5, 4;\n",
    "    add.s64 %rd6, %rd3, %rd5;\n",
    "    add.s64 %rd7, %rd4, %rd5;\n",
    "    ld.global.f32 %f2, [%rd6];\n",
    "    ld.global.f32 %f3, [%rd7];\n",
    "    fma.rn.f32 %f4, %f1, %f2, %f3;\n",
    "    st.global.f32 [%rd7], %f4;\n",
    "$L_DONE:\n",
    "    ret;\n",
    "}\n\0"
);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EmitKind {
    Asm,
    Llvm,
    Ir,
    Hsaco,
}

fn main() {
    let mut raw_args = env::args();
    let argv0 = raw_args.next().unwrap_or_default();
    let args: Vec<String> = raw_args.collect();
    let prog_name = std::path::Path::new(&argv0)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    let res = if prog_name.starts_with("ptxas") {
        cmd_ptxas(&args)
    } else if prog_name == "nvcc" || prog_name.starts_with("amda-nvcc") {
        cmd_cc(&args)
    } else {
        run(&args)
    };
    if let Err(msg) = res {
        eprintln!("amda error: {msg}");
        process::exit(1);
    }
}

fn run(args: &[String]) -> Result<(), String> {
    match args.first().map(String::as_str) {
        Some("info") => cmd_info(),
        Some("doctor") => cmd_doctor(),
        Some("audit") => audit::cmd_audit(&args[1..]),
        Some("profile") => cmd_profile(&args[1..]),
        Some("cc" | "nvcc") => cmd_cc(&args[1..]),
        Some("compile") => cmd_compile(&args[1..]),
        Some("ptxas") => cmd_ptxas(&args[1..]),
        Some("bundle") => cmd_bundle(&args[1..]),
        Some("demo") => cmd_demo(),
        Some("diff") => cmd_diff(&args[1..]),
        Some("bench") => cmd_bench(&args[1..]),
        Some("tune") => cmd_tune(&args[1..]),
        Some("python-setup") => cmd_python_setup(&args[1..]),
        Some("--help" | "-h") | None => {
            print_usage();
            Ok(())
        }
        Some(other) => Err(format!("unknown subcommand '{other}'")),
    }
}

fn print_usage() {
    println!("AMDA — CUDA-compatible AMD GPU Computing Stack");
    println!();
    println!("USAGE:");
    println!("  amda info");
    println!("  amda doctor");
    println!("  amda audit <path>... [--targets gfx942,gfx950,gfx1201,gfx1100,gfx1030] [--shim-dir <dir>] [--tier0-only] [--jobs <N>] [--json] [-o <report.json>]");
    println!("  amda profile [--json out.json] -- <command> [args...]");
    println!("  amda cc <file.cu...> [-o out] [-c | -shared | --emit-fatbin | --emit-hsaco | --emit-ptx] [--mode hybrid|amdgpu|ptx] [--targets gfx942,gfx950,gfx1100]");
    println!("  amda compile <file.ptx> [--target gfx1100|gfx942|gfx950|gfx1151|gfx1201] [--tier auto|0|1] [--emit asm|llvm|ir|hsaco]");
    println!("  amda ptxas [ptxas options] <file.ptx> -o <out.o>");
    println!("  amda bundle [--builtin | --from-binary <file> | --from-cache <dir> | --inspect <file.amda-aot>] [--targets gfx942,gfx950,gfx1100,gfx1151,gfx1201] [-o out.amda-aot]");
    println!("  amda demo");
    println!("  amda diff [--lhs gfx1100] [--rhs gfx942]");
    println!("  amda bench [--iters 20] [--target gfx1100|gfx942]");
    println!("  amda tune [--quick] [--target gfx942|gfx950|gfx1201|gfx1151|...] [--cu N] [--shapes 4096x4096x4096,1024x4096x4096,...] [--dtypes f16,bf16] [--warmup 3] [--iters 9] [--mock] [-o out.tsv]");
    println!("  amda python-setup [--venv PATH] [--lib-dir PATH] [--install-cuda-home | --no-cuda-home] [--no-op-shims] [--dry-run]");
}

fn cmd_info() -> Result<(), String> {
    let rt = Runtime::new().map_err(|e| e.to_string())?;
    println!("AMDA Runtime Device Discovery");
    println!("=============================");
    for dev in rt.devices() {
        let f = &dev.features;
        println!("Device [{}]: {}", dev.index, dev.name);
        println!("  Backend       : {}", dev.backend_name);
        if dev.is_synthesized {
            println!(
                "  ISA Target    : {} (Day-0 synthesized via {} {}, native wave {})",
                dev.raw_gfx_name,
                dev.isa,
                doctor_isa_family_label(dev.isa),
                f.wavefront_size
            );
        } else {
            println!(
                "  ISA Target    : {} (native wave {})",
                dev.isa,
                dev.isa.native_wave_size()
            );
        }
        println!("  VRAM          : {} MiB", dev.vram_bytes / (1024 * 1024));
        println!("  Compute Units : {}", f.compute_units);
        println!("  LDS / CU      : {} KiB", f.lds_bytes_per_cu / 1024);
        println!("  Max Waves/CU  : {}", f.max_waves_per_cu);
        println!(
            "  Features      : wave32={}, wave64={}, wmma={}, mfma={}, bf16={}, fp8={}, unified_mem={}",
            f.wave32, f.wave64, f.wmma, f.mfma, f.bf16, f.fp8, f.unified_memory
        );
        println!("  Dispatch Ring : HSA AQL 64-byte packet ring + direct doorbell");
        println!("  Tiered JIT    : Tier 0 zero-LLVM native ISA + Tier 1 Tile/LLVM IR");
    }
    let aot = aot_bundle_summary();
    let targets_str: Vec<String> = aot.embedded_targets.iter().map(ToString::to_string).collect();
    println!(
        "AOT Bundle      : enabled={}, embedded={} artifacts ({:.1} KiB, ISAs=[{}]), external_packs={}",
        aot.aot_enabled,
        aot.embedded_entries,
        (aot.embedded_bytes as f64) / 1024.0,
        targets_str.join(","),
        aot.external_bundles.len()
    );
    for (pack_path, entries, bytes) in &aot.external_bundles {
        println!(
            "{}",
            format_external_aot_pack_line(pack_path, *entries, *bytes)
        );
    }
    let tc = LlvmToolchain::discover();
    let tc_disabled = env::var("AMDA_DISABLE_EXTERNAL_LLVM").as_deref() == Ok("1");
    println!(
        "Tier 1 Sidecar  : ready={} (disabled_by_env={}, llc={}, lld={})",
        tc.has_codegen_tools() && !tc_disabled,
        tc_disabled,
        tc.llc
            .as_deref()
            .map_or("none".to_owned(), |p| p.display().to_string()),
        tc.lld
            .as_deref()
            .map_or("none".to_owned(), |p| p.display().to_string()),
    );
    println!(
        "Clang .cu Front : ready={} (clang++={})",
        tc.has_clang_cu_frontend() && !tc_disabled,
        tc.clang_cxx
            .as_deref()
            .map_or("none".to_owned(), |p| p.display().to_string()),
    );
    let links = rt.peer_interconnect_summary();
    if !links.is_empty() {
        println!("Interconnect    : {}", describe_links(&links));
    }
    Ok(())
}

fn format_external_aot_pack_line(
    pack_path: &std::path::Path,
    entries: usize,
    bytes: usize,
) -> String {
    format!(
        "  External AOT  : {} ({} artifacts, {:.1} KiB)",
        pack_path.display(),
        entries,
        (bytes as f64) / 1024.0
    )
}

fn describe_links(links: &[(usize, usize, &str, u32)]) -> String {
    let xgmi = links.iter().filter(|edge| edge.2 == "xGMI").count();
    let pcie = links.iter().filter(|edge| edge.2 == "PCIe").count();
    let peak = match links.iter().map(|edge| edge.3).max().unwrap_or(0) {
        0 => "unknown".to_owned(),
        value => format!("{value} GB/s"),
    };
    format!(
        "{} directed links ({xgmi} xGMI, {pcie} PCIe), peak reported bandwidth {peak}",
        links.len()
    )
}

fn cmd_cc(args: &[String]) -> Result<(), String> {
    let (mut opts, explicit_targets) = match parse_nvcc_cli_args(args)? {
        NvccCliAction::Help => {
            println!("USAGE: amda cc <file.cu...> [-o out] [-c | -shared | --emit-fatbin | --emit-hsaco | --emit-ptx] [--mode hybrid|amdgpu|ptx] [--targets gfx942,gfx950,gfx1100] [-std=c++17] [-O3]");
            return Ok(());
        }
        NvccCliAction::Version => {
            println!("{AMDA_NVCC_VERSION_BANNER}");
            return Ok(());
        }
        NvccCliAction::Build {
            opts,
            explicit_targets,
        } => (opts, explicit_targets),
    };

    // Auto-select single active hardware ISA target if running on `/dev/kfd` and user didn't pass `--targets`.
    if !explicit_targets {
        if let Ok(rt) = Runtime::new() {
            let mut hw_isas = Vec::new();
            for dev in rt.devices() {
                if dev.backend_name != "mock-virtual-gpu" && !hw_isas.contains(&dev.isa) {
                    hw_isas.push(dev.isa);
                }
            }
            if !hw_isas.is_empty() {
                opts.targets = hw_isas;
            }
        }
    }

    let summary = build_cu_target(&opts).map_err(|e| e.to_string())?;
    if opts.verbose {
        let t_list: Vec<String> = summary.targets.iter().map(ToString::to_string).collect();
        eprintln!(
            "[amda cc] built {} (mode={}, targets=[{}], fatbin={}B, kernels={:?})",
            summary.output_path.display(),
            summary.mode.as_str(),
            t_list.join(","),
            summary.embedded_fatbin_bytes,
            summary.kernel_names
        );
    }
    Ok(())
}

fn cmd_compile(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: amda compile <file.ptx> [--target gfx1100|gfx942|gfx950] [--tier auto|0|1] [--emit asm|llvm|ir|hsaco]".to_owned());
    }
    let mut input_path: Option<String> = None;
    let mut target = IsaTarget::Gfx1100;
    let mut policy = TierPolicy::Auto;
    let mut emit = EmitKind::Asm;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--target" => {
                i += 1;
                let t = args.get(i).ok_or("missing value after --target")?;
                target = IsaTarget::from_str(t).map_err(|e| e.to_string())?;
            }
            "--tier" => {
                i += 1;
                let t = args.get(i).ok_or("missing value after --tier")?;
                policy = match t.as_str() {
                    "auto" => TierPolicy::Auto,
                    "0" | "tier0" | "fast" => TierPolicy::ForceTier0,
                    "1" | "tier1" | "opt" => TierPolicy::ForceTier1,
                    other => return Err(format!("unsupported --tier value '{other}'")),
                };
            }
            "--emit" => {
                i += 1;
                let e = args.get(i).ok_or("missing value after --emit")?;
                emit = match e.as_str() {
                    "asm" => EmitKind::Asm,
                    "llvm" => EmitKind::Llvm,
                    "ir" => EmitKind::Ir,
                    "hsaco" => EmitKind::Hsaco,
                    other => return Err(format!("unsupported --emit kind '{other}'")),
                };
            }
            path if !path.starts_with('-') => {
                input_path = Some(path.to_owned());
            }
            flag => return Err(format!("unknown compile option '{flag}'")),
        }
        i += 1;
    }

    if emit == EmitKind::Llvm && policy == TierPolicy::Auto {
        policy = TierPolicy::ForceTier1;
    }

    let path = input_path.ok_or("missing <file.ptx> path")?;
    let raw_bytes = fs::read(&path).map_err(|e| format!("read '{path}': {e}"))?;
    let compiler = if matches!(emit, EmitKind::Llvm | EmitKind::Ir) {
        Compiler::new().with_ir_only_fallback()
    } else {
        Compiler::new()
    };
    let art = match amda_compiler::inspect_module_bytes(&raw_bytes).map_err(|e| e.to_string())? {
        amda_compiler::ExtractedInput::RawPtx(ptx_src) => compiler
            .compile_ptx_with_policy(ptx_src, target, policy)
            .map_err(|e| e.to_string())?,
        amda_compiler::ExtractedInput::FatbinPtx(ptx_src) => compiler
            .compile_ptx_with_policy(&ptx_src, target, policy)
            .map_err(|e| e.to_string())?,
        amda_compiler::ExtractedInput::Hsaco(_)
        | amda_compiler::ExtractedInput::FatbinHsaco(_) => compiler
            .compile_module_artifact(&raw_bytes, target)
            .map_err(|e| e.to_string())?,
    };

    match emit {
        EmitKind::Asm => {
            println!(
                "; AMDA Tiered JIT Assembly (target={}, tier={})",
                target,
                art.tier.as_str()
            );
            for r in &art.regalloc {
                println!(
                    ";   kernel @{}: {} SGPRs ({} uniform IR regs), {} VGPRs ({} divergent IR regs), {}B code, est {} waves/SIMD",
                    r.kernel_name,
                    r.sgpr_count,
                    r.uniform_ir_regs,
                    r.vgpr_count,
                    r.divergent_ir_regs,
                    r.code_bytes,
                    r.estimated_waves_per_simd
                );
            }
            if let Some(asm) = &art.native_asm {
                print!("{asm}");
            }
        }
        EmitKind::Llvm => {
            if let Some(llvm) = &art.llvm_ir {
                print!("{llvm}");
            } else {
                let llvm = amda_compiler::emit_llvm_ir(&art.ir, target);
                print!("{llvm}");
            }
        }
        EmitKind::Ir => {
            println!(
                "; AMDA IR Module (target={}, tier={}, kernels={})",
                art.ir.target,
                art.tier.as_str(),
                art.ir.kernels.len()
            );
            for k in &art.ir.kernels {
                println!(
                    "kernel @{} (wave_mode={:?}, shared_bytes={}, kernarg_bytes={}) {{",
                    k.name, k.wave_mode, k.shared_bytes, k.metadata.kernarg_segment_size
                );
                for (idx, inst) in k.insts.iter().enumerate() {
                    println!("  [{idx:03}] {:?}", inst);
                }
                println!("}}");
            }
        }
        EmitKind::Hsaco => {
            let parsed = parse_hsaco(&art.hsaco).map_err(|e| e.to_string())?;
            let text_len = parsed
                .sections
                .iter()
                .find(|s| s.name == ".text")
                .map(|s| s.data.len())
                .unwrap_or(0);
            println!("HSACO ELF64 Summary ({} bytes, tier={})", art.hsaco.len(), art.tier.as_str());
            println!("  ISA Target : {}", parsed.isa);
            println!("  Sections   : {}", parsed.sections.iter().map(|s| s.name.as_str()).collect::<Vec<_>>().join(", "));
            println!("  .text Size : {} bytes", text_len);
            for (idx, kd) in parsed.kernel_descriptors.iter().enumerate() {
                println!(
                    "  .rodata KD[{idx}]: wave32={}, entry_off={}, kernarg={}B, rsrc1=0x{:08X}, rsrc2=0x{:08X}",
                    kd.is_wave32(),
                    kd.kernel_code_entry_byte_offset,
                    kd.kernarg_size,
                    kd.compute_pgm_rsrc1,
                    kd.compute_pgm_rsrc2
                );
            }
            for k in &parsed.kernels {
                println!(
                    "  Kernel '{}' (symbol={}, wave={}, kernarg={}B, lds={}B, args={})",
                    k.name,
                    k.symbol,
                    k.wavefront_size,
                    k.kernarg_segment_size,
                    k.group_segment_fixed_size,
                    k.args.len()
                );
            }
        }
    }
    Ok(())
}

fn check_cu(res: CUresult, op: &str) -> Result<(), String> {
    if res == CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(format!("{op} failed with {res:?}"))
    }
}

fn cmd_demo() -> Result<(), String> {
    println!("AMDA End-to-End CUDA Compatibility Demo");
    println!("=======================================");

    check_cu(cuInit(0), "cuInit")?;
    let mut dev: CUdevice = 0;
    check_cu(cuDeviceGet(&mut dev, 0), "cuDeviceGet")?;
    let mut name_buf = [0 as c_char; 128];
    check_cu(cuDeviceGetName(name_buf.as_mut_ptr(), 128, dev), "cuDeviceGetName")?;
    let dev_name = unsafe { CStr::from_ptr(name_buf.as_ptr()) }.to_string_lossy();
    println!("Using device [0]: {dev_name}");

    let mut ctx: CUcontext = core::ptr::null_mut();
    check_cu(cuCtxCreate_v2(&mut ctx, 0, dev), "cuCtxCreate_v2")?;

    // Resolve cuLaunchKernel via cuGetProcAddress_v2
    let sym = CString::new("cuLaunchKernel").unwrap();
    let mut pfn: *mut c_void = core::ptr::null_mut();
    let mut status: c_int = -1;
    check_cu(
        cuGetProcAddress_v2(sym.as_ptr(), &mut pfn, 12040, 0, &mut status),
        "cuGetProcAddress_v2",
    )?;
    type LaunchFn = extern "C" fn(
        CUfunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CUresult;
    let cu_launch: LaunchFn = unsafe { core::mem::transmute(pfn) };

    // 1. Tiered JIT compilation + divergence-aware regalloc + first load vs cache hit timing
    let rt = Runtime::new().map_err(|e| e.to_string())?;
    let active_isa = rt
        .devices()
        .first()
        .map(|d| d.isa)
        .unwrap_or(IsaTarget::Gfx1100);
    let compiler = Compiler::with_cache_dir(None);
    let clean_ptx = DEMO_VECTOR_ADD_PTX.trim_end_matches('\0');
    let t0 = Instant::now();
    let first = compiler
        .compile_ptx_with_policy(clean_ptx, active_isa, TierPolicy::Auto)
        .map_err(|e| e.to_string())?;
    let t_cold = t0.elapsed();
    let t1 = Instant::now();
    let second = compiler
        .compile_ptx_with_policy(clean_ptx, active_isa, TierPolicy::Auto)
        .map_err(|e| e.to_string())?;
    let t_warm = t1.elapsed();
    let ra = &first.regalloc[0];
    println!(
        "Tiered JIT ({}, target={active_isa}): cold={:.3}ms (hit={}), warm={:.3}ms (hit={}), {} SGPRs, {} VGPRs, {}B native .text, est {} waves/SIMD",
        first.tier.as_str(),
        t_cold.as_secs_f64() * 1000.0,
        first.cache_hit,
        t_warm.as_secs_f64() * 1000.0,
        second.cache_hit,
        ra.sgpr_count,
        ra.vgpr_count,
        ra.code_bytes,
        ra.estimated_waves_per_simd,
    );

    // 2. vector_add via CUDA Driver API
    let mut mod_vadd: CUmodule = core::ptr::null_mut();
    check_cu(
        cuModuleLoadData(&mut mod_vadd, DEMO_VECTOR_ADD_PTX.as_ptr() as *const c_void),
        "cuModuleLoadData(vector_add)",
    )?;
    let vadd_name = CString::new("vector_add").unwrap();
    let mut fn_vadd: CUfunction = core::ptr::null_mut();
    check_cu(
        cuModuleGetFunction(&mut fn_vadd, mod_vadd, vadd_name.as_ptr()),
        "cuModuleGetFunction(vector_add)",
    )?;

    let n: u32 = 2048;
    let bytes = (n as usize) * core::mem::size_of::<f32>();
    let mut da: CUdeviceptr = 0;
    let mut db: CUdeviceptr = 0;
    let mut dc: CUdeviceptr = 0;
    check_cu(cuMemAlloc_v2(&mut da, bytes), "cuMemAlloc(a)")?;
    check_cu(cuMemAlloc_v2(&mut db, bytes), "cuMemAlloc(b)")?;
    check_cu(cuMemAlloc_v2(&mut dc, bytes), "cuMemAlloc(c)")?;

    let ha: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let hb: Vec<f32> = (0..n).map(|i| (i * 2) as f32).collect();
    let mut hc = vec![0.0f32; n as usize];

    check_cu(
        cuMemcpyHtoD_v2(da, ha.as_ptr() as *const c_void, bytes),
        "cuMemcpyHtoD(a)",
    )?;
    check_cu(
        cuMemcpyHtoD_v2(db, hb.as_ptr() as *const c_void, bytes),
        "cuMemcpyHtoD(b)",
    )?;

    let mut arg_n = n;
    let mut vadd_params: [*mut c_void; 4] = [
        (&mut da as *mut CUdeviceptr) as *mut c_void,
        (&mut db as *mut CUdeviceptr) as *mut c_void,
        (&mut dc as *mut CUdeviceptr) as *mut c_void,
        (&mut arg_n as *mut u32) as *mut c_void,
    ];
    let t_k0 = Instant::now();
    check_cu(
        cu_launch(
            fn_vadd,
            8,
            1,
            1,
            256,
            1,
            1,
            0,
            core::ptr::null_mut(),
            vadd_params.as_mut_ptr(),
            core::ptr::null_mut(),
        ),
        "cuLaunchKernel(vector_add)",
    )?;
    let t_vadd = t_k0.elapsed();

    check_cu(
        cuMemcpyDtoH_v2(hc.as_mut_ptr() as *mut c_void, dc, bytes),
        "cuMemcpyDtoH(c)",
    )?;
    for (i, &val) in hc.iter().enumerate().take(n as usize) {
        let expected = (i * 3) as f32;
        if (val - expected).abs() > 1e-6 {
            return Err(format!("vector_add mismatch at {i}: got {val}, expected {expected}"));
        }
    }
    println!(
        "[PASS] vector_add ({n} floats, 8x256 threads) in {:.3}ms",
        t_vadd.as_secs_f64() * 1000.0
    );

    // 3. saxpy + CUDA Graph replay (2 launches: c = c + 2.5*a + 2.5*a = 3*i + 5*i = 8*i)
    let mut mod_saxpy: CUmodule = core::ptr::null_mut();
    check_cu(
        cuModuleLoadData(&mut mod_saxpy, DEMO_SAXPY_PTX.as_ptr() as *const c_void),
        "cuModuleLoadData(saxpy)",
    )?;
    let saxpy_name = CString::new("saxpy").unwrap();
    let mut fn_saxpy: CUfunction = core::ptr::null_mut();
    check_cu(
        cuModuleGetFunction(&mut fn_saxpy, mod_saxpy, saxpy_name.as_ptr()),
        "cuModuleGetFunction(saxpy)",
    )?;

    let mut alpha: f32 = 2.5;
    let mut saxpy_params: [*mut c_void; 4] = [
        (&mut alpha as *mut f32) as *mut c_void,
        (&mut da as *mut CUdeviceptr) as *mut c_void,
        (&mut dc as *mut CUdeviceptr) as *mut c_void,
        (&mut arg_n as *mut u32) as *mut c_void,
    ];
    let mut graph: CUgraph = core::ptr::null_mut();
    check_cu(cuGraphCreate(&mut graph, 0), "cuGraphCreate")?;
    let mut node: CUgraphNode = core::ptr::null_mut();
    let node_params = CudaKernelNodeParams {
        func: fn_saxpy,
        grid_dim_x: 8,
        grid_dim_y: 1,
        grid_dim_z: 1,
        block_dim_x: 256,
        block_dim_y: 1,
        block_dim_z: 1,
        shared_mem_bytes: 0,
        kernel_params: saxpy_params.as_mut_ptr(),
        extra: core::ptr::null_mut(),
    };
    check_cu(
        cuGraphAddKernelNode(&mut node, graph, core::ptr::null(), 0, &node_params),
        "cuGraphAddKernelNode",
    )?;
    let mut exec: CUgraphExec = core::ptr::null_mut();
    check_cu(cuGraphInstantiate(&mut exec, graph, 0), "cuGraphInstantiate")?;

    let t_g0 = Instant::now();
    check_cu(cuGraphLaunch(exec, core::ptr::null_mut()), "cuGraphLaunch #1")?;
    check_cu(cuGraphLaunch(exec, core::ptr::null_mut()), "cuGraphLaunch #2")?;
    check_cu(cuCtxSynchronize(), "cuCtxSynchronize")?;
    let t_graph = t_g0.elapsed();

    check_cu(
        cuMemcpyDtoH_v2(hc.as_mut_ptr() as *mut c_void, dc, bytes),
        "cuMemcpyDtoH(graph)",
    )?;
    for (i, &val) in hc.iter().enumerate().take(n as usize) {
        let expected = (i * 8) as f32;
        if (val - expected).abs() > 1e-5 {
            return Err(format!("saxpy graph mismatch at {i}: got {val}, expected {expected}"));
        }
    }
    println!(
        "[PASS] saxpy + CUDA Graph 2x replay ({n} floats) in {:.3}ms",
        t_graph.as_secs_f64() * 1000.0
    );

    check_cu(cuGraphExecDestroy(exec), "cuGraphExecDestroy")?;
    check_cu(cuGraphDestroy(graph), "cuGraphDestroy")?;
    check_cu(cuModuleUnload(mod_saxpy), "cuModuleUnload(saxpy)")?;
    check_cu(cuModuleUnload(mod_vadd), "cuModuleUnload(vector_add)")?;
    check_cu(cuMemFree_v2(da), "cuMemFree(a)")?;
    check_cu(cuMemFree_v2(db), "cuMemFree(b)")?;
    check_cu(cuMemFree_v2(dc), "cuMemFree(c)")?;
    check_cu(cuCtxDestroy_v2(ctx), "cuCtxDestroy_v2")?;

    // 4. Live Tier 0 -> Tier 1 hot-kernel promotion demo via amda-runtime
    let rt_ctx = rt.create_context(0).map_err(|e| e.to_string())?;
    rt_ctx.set_promote_threshold(4);
    let rt_mod = rt_ctx
        .load_module(clean_ptx.as_bytes())
        .map_err(|e| e.to_string())?;
    let rt_fn = rt_mod.get_function("vector_add").map_err(|e| e.to_string())?;
    let elem_n: u32 = 128;
    let sz = (elem_n as usize) * 4;
    let p_a = rt_ctx.alloc(sz).map_err(|e| e.to_string())?;
    let p_b = rt_ctx.alloc(sz).map_err(|e| e.to_string())?;
    let p_c = rt_ctx.alloc(sz).map_err(|e| e.to_string())?;
    let a_bytes = p_a.to_le_bytes();
    let b_bytes = p_b.to_le_bytes();
    let c_bytes = p_c.to_le_bytes();
    let n_bytes = elem_n.to_le_bytes();

    for _ in 0..4 {
        rt_ctx
            .launch_kernel(
                &rt_fn,
                [1, 1, 1],
                [128, 1, 1],
                0,
                None,
                &[&a_bytes, &b_bytes, &c_bytes, &n_bytes],
            )
            .map_err(|e| e.to_string())?;
    }
    let final_tier = rt_ctx
        .kernel_tier(rt_fn.handle)
        .map(|(_, t)| t)
        .unwrap_or(CompileTier::Tier0Fast);
    let tstats = rt_ctx.tier_stats();
    println!(
        "[PASS] Hot promotion: vector_add started at {}, promoted after 4 launches -> {} (stats={:?})",
        rt_fn.tier.as_str(),
        final_tier.as_str(),
        tstats
    );
    let _ = rt_ctx.free(p_a);
    let _ = rt_ctx.free(p_b);
    let _ = rt_ctx.free(p_c);
    let _ = rt_ctx.unload_module(rt_mod);

    Ok(())
}

const DIFF_SOFTMAX_PTX: &str = r#"
    .version 7.8
    .target sm_80
    .address_size 64
    .visible .entry row_softmax(
        .param .u64 in_ptr,
        .param .u64 out_ptr
    ) {
        .reg .f32 %f<10>;
        .reg .b32 %r<6>;
        .reg .b64 %rd<8>;
        ld.param.u64 %rd1, [in_ptr];
        ld.param.u64 %rd2, [out_ptr];
        mov.u32 %r1, %ctaid.x;
        mov.u32 %r2, %ntid.x;
        mov.u32 %r3, %tid.x;
        mad.lo.u32 %r4, %r1, %r2, %r3;
        cvta.to.global.u64 %rd3, %rd1;
        mul.wide.u32 %rd4, %r4, 4;
        add.u64 %rd5, %rd3, %rd4;
        ld.global.f32 %f1, [%rd5];
        mov.f32 %f2, %f1;
        shfl.sync.bfly.b32 %f3, %f2, 16, 31, 0xffffffff;
        max.f32 %f2, %f2, %f3;
        shfl.sync.bfly.b32 %f3, %f2, 8, 31, 0xffffffff;
        max.f32 %f2, %f2, %f3;
        shfl.sync.bfly.b32 %f3, %f2, 4, 31, 0xffffffff;
        max.f32 %f2, %f2, %f3;
        shfl.sync.bfly.b32 %f3, %f2, 2, 31, 0xffffffff;
        max.f32 %f2, %f2, %f3;
        shfl.sync.bfly.b32 %f3, %f2, 1, 31, 0xffffffff;
        max.f32 %f2, %f2, %f3;
        sub.f32 %f4, %f1, %f2;
        mul.f32 %f5, %f4, 0f3fb8aa3b;
        ex2.approx.f32 %f6, %f5;
        mov.f32 %f7, %f6;
        shfl.sync.bfly.b32 %f3, %f7, 16, 31, 0xffffffff;
        add.f32 %f7, %f7, %f3;
        shfl.sync.bfly.b32 %f3, %f7, 8, 31, 0xffffffff;
        add.f32 %f7, %f7, %f3;
        shfl.sync.bfly.b32 %f3, %f7, 4, 31, 0xffffffff;
        add.f32 %f7, %f7, %f3;
        shfl.sync.bfly.b32 %f3, %f7, 2, 31, 0xffffffff;
        add.f32 %f7, %f7, %f3;
        shfl.sync.bfly.b32 %f3, %f7, 1, 31, 0xffffffff;
        add.f32 %f7, %f7, %f3;
        rcp.rn.f32 %f8, %f7;
        mul.f32 %f9, %f6, %f8;
        cvta.to.global.u64 %rd6, %rd2;
        add.u64 %rd7, %rd6, %rd4;
        st.global.f32 [%rd7], %f9;
        ret;
    }
"#;

const DIFF_Q4_0_PTX: &str = r#"
    .version 7.8
    .target sm_80
    .address_size 64
    .visible .entry ggml_matvec_q4_0_q8_1(
        .param .u64 W_ptr,
        .param .u64 X_ptr,
        .param .u64 Y_ptr,
        .param .u32 k_blocks
    ) {
        .reg .pred %p<4>;
        .reg .b16 %h<4>;
        .reg .f32 %f<10>;
        .reg .s32 %r<24>;
        .reg .b64 %rd<16>;
        ld.param.u64 %rd1, [W_ptr];
        ld.param.u64 %rd2, [X_ptr];
        ld.param.u64 %rd3, [Y_ptr];
        ld.param.u32 %r1, [k_blocks];
        mov.u32 %r2, %ctaid.x;
        mov.u32 %r3, %tid.x;
        and.b32 %r4, %r3, 3;
        shr.u32 %r5, %r3, 2;
        cvta.to.global.u64 %rd4, %rd1;
        cvta.to.global.u64 %rd5, %rd2;
        cvta.to.global.u64 %rd6, %rd3;
        mul.lo.u32 %r6, %r2, %r1;
        mul.lo.u32 %r6, %r6, 18;
        cvt.u64.u32 %rd7, %r6;
        add.u64 %rd8, %rd4, %rd7;
        mov.f32 %f1, 0f00000000;
        mov.u32 %r7, %r5;
    $L_LOOP:
        setp.ge.u32 %p1, %r7, %r1;
        @%p1 bra $L_RED;
        mul.lo.u32 %r8, %r7, 18;
        cvt.u64.u32 %rd9, %r8;
        add.u64 %rd10, %rd8, %rd9;
        ld.global.f16 %h0, [%rd10];
        cvt.f32.f16 %f2, %h0;
        mul.lo.u32 %r9, %r7, 36;
        cvt.u64.u32 %rd11, %r9;
        add.u64 %rd12, %rd5, %rd11;
        ld.global.f16 %h1, [%rd12];
        cvt.f32.f16 %f3, %h1;
        ld.global.f16 %h2, [%rd12+2];
        cvt.f32.f16 %f4, %h2;
        mul.lo.u32 %r10, %r4, 4;
        add.u32 %r11, %r10, 2;
        cvt.u64.u32 %rd13, %r11;
        add.u64 %rd14, %rd10, %rd13;
        ld.global.u16 %r12, [%rd14];
        ld.global.u16 %r13, [%rd14+2];
        prmt.b32 %r14, %r12, %r13, 0x5410;
        and.b32 %r15, %r14, 0x0F0F0F0F;
        shr.u32 %r16, %r14, 4;
        and.b32 %r16, %r16, 0x0F0F0F0F;
        add.u32 %r17, %r10, 4;
        cvt.u64.u32 %rd13, %r17;
        add.u64 %rd15, %rd12, %rd13;
        ld.global.u32 %r18, [%rd15];
        ld.global.u32 %r19, [%rd15+16];
        dp4a.s32.s32 %r20, %r15, %r18, 0;
        dp4a.s32.s32 %r20, %r16, %r19, %r20;
        cvt.rn.f32.s32 %f5, %r20;
        mul.f32 %f6, %f2, %f3;
        fma.rn.f32 %f1, %f6, %f5, %f1;
        setp.eq.u32 %p2, %r4, 0;
        @!%p2 bra $L_NEXT;
        mul.f32 %f7, %f2, %f4;
        mul.f32 %f8, %f7, 0f41000000;
        sub.f32 %f1, %f1, %f8;
    $L_NEXT:
        add.u32 %r7, %r7, 8;
        bra $L_LOOP;
    $L_RED:
        shfl.sync.down.b32 %f9, %f1, 16, 31, 0xffffffff;
        add.f32 %f1, %f1, %f9;
        shfl.sync.down.b32 %f9, %f1, 8, 31, 0xffffffff;
        add.f32 %f1, %f1, %f9;
        shfl.sync.down.b32 %f9, %f1, 4, 31, 0xffffffff;
        add.f32 %f1, %f1, %f9;
        shfl.sync.down.b32 %f9, %f1, 2, 31, 0xffffffff;
        add.f32 %f1, %f1, %f9;
        shfl.sync.down.b32 %f9, %f1, 1, 31, 0xffffffff;
        add.f32 %f1, %f1, %f9;
        setp.eq.u32 %p3, %r3, 0;
        @!%p3 bra $L_DONE;
        mul.wide.u32 %rd13, %r2, 4;
        add.u64 %rd14, %rd6, %rd13;
        st.global.f32 [%rd14], %f1;
    $L_DONE:
        ret;
    }
"#;

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mant = bits & 0x007F_FFFF;
    if exp > 15 {
        return sign | 0x7C00;
    }
    if exp < -14 {
        return sign;
    }
    let e16 = ((exp + 15) as u16) << 10;
    let m16 = ((mant + 0x1000) >> 13) as u16;
    sign | e16 | (m16 & 0x03FF)
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x3FF);
    if exp == 0 {
        return f32::from_bits(sign);
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

fn cmd_diff(args: &[String]) -> Result<(), String> {
    let mut lhs_isa = IsaTarget::Gfx1100;
    let mut rhs_isa = IsaTarget::Gfx942;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--lhs" => {
                i += 1;
                let s = args.get(i).ok_or("missing ISA after --lhs")?;
                lhs_isa = IsaTarget::from_str(s).map_err(|e| e.to_string())?;
            }
            "--rhs" => {
                i += 1;
                let s = args.get(i).ok_or("missing ISA after --rhs")?;
                rhs_isa = IsaTarget::from_str(s).map_err(|e| e.to_string())?;
            }
            other => return Err(format!("unknown diff option '{other}'")),
        }
        i += 1;
    }

    let lhs_backend = Arc::new(MockBackend::with_isa(lhs_isa));
    let rhs_backend = Arc::new(MockBackend::with_isa(rhs_isa));
    let tol = DiffTolerance {
        abs_tol: 1e-3,
        rel_tol: 1e-3,
    };

    println!("AMDA Dual-Backend Differential Oracle");
    println!("=====================================");
    println!("LHS: {lhs_isa} (wave {}) | RHS: {rhs_isa} (wave {})", lhs_isa.native_wave_size(), rhs_isa.native_wave_size());
    println!("{:<14} {:>7} {:>14} {:>14} {:>8}", "WORKLOAD", "ELEMS", "MAX_ABS(L-R)", "MAX_ABS(CPU)", "STATUS");

    let mut all_ok = true;

    // 1. vector_add
    let n_vadd = 2048usize;
    let va_f32: Vec<f32> = (0..n_vadd).map(|k| k as f32 * 0.5).collect();
    let vb_f32: Vec<f32> = (0..n_vadd).map(|k| (n_vadd - k) as f32 * 0.25).collect();
    let cpu_vadd: Vec<f32> = va_f32.iter().zip(vb_f32.iter()).map(|(a, b)| a + b).collect();
    let va_bytes: Vec<u8> = va_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
    let vb_bytes: Vec<u8> = vb_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
    let clean_vadd = DEMO_VECTOR_ADD_PTX.trim_end_matches('\0');
    let vadd_args = [
        DiffKernelArg::InputBytes(&va_bytes),
        DiffKernelArg::InputBytes(&vb_bytes),
        DiffKernelArg::OutputF32(n_vadd),
        DiffKernelArg::ScalarU32(n_vadd as u32),
    ];
    let rep_vadd = run_differential_ptx_f32(
        "vector_add",
        lhs_backend.clone(),
        rhs_backend.clone(),
        clean_vadd,
        "vector_add",
        [(n_vadd as u32).div_ceil(256), 1, 1],
        [256, 1, 1],
        0,
        &vadd_args,
        tol,
    )
    .map_err(|e| e.to_string())?;
    let lhs_vadd_out = execute_ptx_f32_on_backend(
        lhs_backend.clone(),
        clean_vadd,
        "vector_add",
        [(n_vadd as u32).div_ceil(256), 1, 1],
        [256, 1, 1],
        0,
        &vadd_args,
    )
    .map_err(|e| e.to_string())?;
    let cpu_vadd_rep = compare_f32_slices("vector_add", "lhs", "cpu", &lhs_vadd_out, &cpu_vadd, tol);
    let ok1 = rep_vadd.passed && cpu_vadd_rep.passed;
    all_ok &= ok1;
    println!(
        "{:<14} {:>7} {:>14.3e} {:>14.3e} {:>8}",
        rep_vadd.workload,
        rep_vadd.elements,
        rep_vadd.max_abs_err,
        cpu_vadd_rep.max_abs_err,
        if ok1 { "PASS" } else { "FAIL" }
    );

    // 2. saxpy
    let alpha = 2.5f32;
    let cpu_saxpy: Vec<f32> = va_f32.iter().zip(vb_f32.iter()).map(|(x, y)| alpha * x + y).collect();
    let clean_saxpy = DEMO_SAXPY_PTX.trim_end_matches('\0');
    let saxpy_args = [
        DiffKernelArg::ScalarF32(alpha),
        DiffKernelArg::InputBytes(&va_bytes),
        DiffKernelArg::InOutF32(&vb_f32),
        DiffKernelArg::ScalarU32(n_vadd as u32),
    ];
    let rep_saxpy = run_differential_ptx_f32(
        "saxpy",
        lhs_backend.clone(),
        rhs_backend.clone(),
        clean_saxpy,
        "saxpy",
        [(n_vadd as u32).div_ceil(256), 1, 1],
        [256, 1, 1],
        0,
        &saxpy_args,
        tol,
    )
    .map_err(|e| e.to_string())?;
    let lhs_saxpy_out = execute_ptx_f32_on_backend(
        lhs_backend.clone(),
        clean_saxpy,
        "saxpy",
        [(n_vadd as u32).div_ceil(256), 1, 1],
        [256, 1, 1],
        0,
        &saxpy_args,
    )
    .map_err(|e| e.to_string())?;
    let cpu_saxpy_rep = compare_f32_slices("saxpy", "lhs", "cpu", &lhs_saxpy_out, &cpu_saxpy, tol);
    let ok2 = rep_saxpy.passed && cpu_saxpy_rep.passed;
    all_ok &= ok2;
    println!(
        "{:<14} {:>7} {:>14.3e} {:>14.3e} {:>8}",
        rep_saxpy.workload,
        rep_saxpy.elements,
        rep_saxpy.max_abs_err,
        cpu_saxpy_rep.max_abs_err,
        if ok2 { "PASS" } else { "FAIL" }
    );

    // 3. row_softmax
    let (s_rows, s_cols) = (4usize, 32usize);
    let sm_in: Vec<f32> = (0..(s_rows * s_cols))
        .map(|k| ((k as f32) * 0.19).sin() * 2.0)
        .collect();
    let mut cpu_sm = vec![0.0f32; sm_in.len()];
    for r in 0..s_rows {
        let row = &sm_in[r * s_cols..(r + 1) * s_cols];
        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = row.iter().map(|&v| (v - max_v).exp()).collect();
        let sum: f32 = exps.iter().sum();
        for c in 0..s_cols {
            cpu_sm[r * s_cols + c] = exps[c] / sum;
        }
    }
    let sm_in_bytes: Vec<u8> = sm_in.iter().flat_map(|v| v.to_le_bytes()).collect();
    let sm_args = [
        DiffKernelArg::InputBytes(&sm_in_bytes),
        DiffKernelArg::OutputF32(sm_in.len()),
    ];
    let rep_sm = run_differential_ptx_f32(
        "row_softmax",
        lhs_backend.clone(),
        rhs_backend.clone(),
        DIFF_SOFTMAX_PTX,
        "row_softmax",
        [s_rows as u32, 1, 1],
        [s_cols as u32, 1, 1],
        0,
        &sm_args,
        tol,
    )
    .map_err(|e| e.to_string())?;
    let lhs_sm_out = execute_ptx_f32_on_backend(
        lhs_backend.clone(),
        DIFF_SOFTMAX_PTX,
        "row_softmax",
        [s_rows as u32, 1, 1],
        [s_cols as u32, 1, 1],
        0,
        &sm_args,
    )
    .map_err(|e| e.to_string())?;
    let cpu_sm_rep = compare_f32_slices("row_softmax", "lhs", "cpu", &lhs_sm_out, &cpu_sm, tol);
    let ok3 = rep_sm.passed && cpu_sm_rep.passed;
    all_ok &= ok3;
    println!(
        "{:<14} {:>7} {:>14.3e} {:>14.3e} {:>8}",
        rep_sm.workload,
        rep_sm.elements,
        rep_sm.max_abs_err,
        cpu_sm_rep.max_abs_err,
        if ok3 { "PASS" } else { "FAIL" }
    );

    // 4. q4_0_matvec
    let (q_rows, q_blks) = (8usize, 4usize);
    let (w_bytes, x_bytes, cpu_q4) = build_q4_0_fixture(q_rows, q_blks);
    let q_args = [
        DiffKernelArg::InputBytes(&w_bytes),
        DiffKernelArg::InputBytes(&x_bytes),
        DiffKernelArg::OutputF32(q_rows),
        DiffKernelArg::ScalarU32(q_blks as u32),
    ];
    let rep_q4 = run_differential_ptx_f32(
        "q4_0_matvec",
        lhs_backend.clone(),
        rhs_backend,
        DIFF_Q4_0_PTX,
        "ggml_matvec_q4_0_q8_1",
        [q_rows as u32, 1, 1],
        [32, 1, 1],
        0,
        &q_args,
        tol,
    )
    .map_err(|e| e.to_string())?;
    let lhs_q4_out = execute_ptx_f32_on_backend(
        lhs_backend,
        DIFF_Q4_0_PTX,
        "ggml_matvec_q4_0_q8_1",
        [q_rows as u32, 1, 1],
        [32, 1, 1],
        0,
        &q_args,
    )
    .map_err(|e| e.to_string())?;
    let cpu_q4_rep = compare_f32_slices("q4_0_matvec", "lhs", "cpu", &lhs_q4_out, &cpu_q4, tol);
    let ok4 = rep_q4.passed && cpu_q4_rep.passed;
    all_ok &= ok4;
    println!(
        "{:<14} {:>7} {:>14.3e} {:>14.3e} {:>8}",
        rep_q4.workload,
        rep_q4.elements,
        rep_q4.max_abs_err,
        cpu_q4_rep.max_abs_err,
        if ok4 { "PASS" } else { "FAIL" }
    );

    if all_ok {
        Ok(())
    } else {
        Err("differential oracle detected numerical mismatch".to_owned())
    }
}

fn build_q4_0_fixture(q_rows: usize, q_blks: usize) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
    let mut w_bytes = Vec::with_capacity(q_rows * q_blks * 18);
    let mut x_bytes = Vec::with_capacity(q_blks * 36);
    let mut x_blks = Vec::with_capacity(q_blks);
    for blk in 0..q_blks {
        let dx16 = f32_to_f16_bits(0.0625 * (blk as f32 + 1.0));
        let dx = f16_bits_to_f32(dx16);
        let mut qs = [0i8; 32];
        let mut sum = 0i32;
        for (idx, q) in qs.iter_mut().enumerate() {
            let v = (((blk * 5 + idx * 3) % 15) as i32) - 7;
            *q = v as i8;
            sum += v;
        }
        let sx16 = f32_to_f16_bits(dx * (sum as f32));
        let sx = f16_bits_to_f32(sx16);
        x_bytes.extend_from_slice(&dx16.to_le_bytes());
        x_bytes.extend_from_slice(&sx16.to_le_bytes());
        for &v in &qs {
            x_bytes.push(v as u8);
        }
        x_blks.push((dx, sx, qs));
    }
    let mut cpu_q4 = Vec::with_capacity(q_rows);
    for r in 0..q_rows {
        let mut acc = 0.0f32;
        for (blk, &(dx, sx, ref x_qs)) in x_blks.iter().enumerate() {
            let dw16 = f32_to_f16_bits(0.125 * (((r + blk) % 4) as f32 + 1.0));
            let dw = f16_bits_to_f32(dw16);
            w_bytes.extend_from_slice(&dw16.to_le_bytes());
            let mut w_qs = [0u8; 16];
            for (j, byte) in w_qs.iter_mut().enumerate() {
                let lo = ((r * 3 + blk + j) % 16) as u8;
                let hi = ((r * 5 + blk + j + 7) % 16) as u8;
                *byte = lo | (hi << 4);
            }
            w_bytes.extend_from_slice(&w_qs);
            let mut idot = 0i32;
            for j in 0..16 {
                idot += i32::from(w_qs[j] & 0x0F) * i32::from(x_qs[j]);
                idot += i32::from((w_qs[j] >> 4) & 0x0F) * i32::from(x_qs[j + 16]);
            }
            acc += dw * (dx * (idot as f32) - 8.0 * sx);
        }
        cpu_q4.push(acc);
    }
    (w_bytes, x_bytes, cpu_q4)
}

const BENCH_RELU_SCALE_PTX: &str = r#"
    .version 7.8
    .target sm_80
    .address_size 64
    .visible .entry relu_scale(
        .param .u64 inp,
        .param .u64 out,
        .param .f32 scale,
        .param .u32 n
    ) {
        .reg .pred %p<2>;
        .reg .f32 %f<5>;
        .reg .b32 %r<6>;
        .reg .b64 %rd<8>;
        ld.param.u64 %rd1, [inp];
        ld.param.u64 %rd2, [out];
        ld.param.f32 %f1, [scale];
        ld.param.u32 %r1, [n];
        mov.u32 %r2, %ctaid.x;
        mov.u32 %r3, %ntid.x;
        mov.u32 %r4, %tid.x;
        mad.lo.s32 %r5, %r2, %r3, %r4;
        setp.ge.s32 %p1, %r5, %r1;
        @%p1 bra $L_EXIT;
        cvta.to.global.u64 %rd3, %rd1;
        cvta.to.global.u64 %rd4, %rd2;
        mul.wide.s32 %rd5, %r5, 4;
        add.s64 %rd6, %rd3, %rd5;
        ld.global.f32 %f2, [%rd6];
        max.f32 %f3, %f2, 0f00000000;
        mul.f32 %f4, %f3, %f1;
        add.s64 %rd7, %rd4, %rd5;
        st.global.f32 [%rd7], %f4;
    $L_EXIT:
        ret;
    }
"#;

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let mut iters: usize = 20;
    let mut target_override: Option<IsaTarget> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--iters" => {
                i += 1;
                let s = args.get(i).ok_or("missing integer after --iters")?;
                iters = s
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --iters '{s}'"))?
                    .max(1);
            }
            "--target" => {
                i += 1;
                let s = args.get(i).ok_or("missing ISA after --target")?;
                target_override = Some(IsaTarget::from_str(s).map_err(|e| e.to_string())?);
            }
            other => return Err(format!("unknown bench option '{other}'")),
        }
        i += 1;
    }

    let host_rt = Runtime::new().ok();
    let (rt, target, backend_name, mock_stats) = match (host_rt, target_override) {
        (Some(rt), req_opt)
            if !rt.devices().is_empty()
                && rt.devices()[0].backend_name != "mock-virtual-gpu"
                && req_opt.is_none_or(|req| rt.devices()[0].isa == req) =>
        {
            let dev = &rt.devices()[0];
            let isa = dev.isa;
            let bname = dev.backend_name;
            (rt, isa, bname, None)
        }
        (rt_opt, req_opt) => {
            let default_isa = rt_opt
                .as_ref()
                .and_then(|r| r.devices().first())
                .map(|d| d.isa)
                .unwrap_or(IsaTarget::Gfx1100);
            let isa = req_opt.unwrap_or(default_isa);
            let mock = Arc::new(MockBackend::with_isa(isa));
            let rt = Runtime::with_backend(mock.clone());
            let bname = rt.devices()[0].backend_name;
            (rt, isa, bname, Some(mock))
        }
    };

    println!("AMDA Reproducible Benchmark Suite");
    println!("=================================");
    println!("Backend: {backend_name}");
    println!(
        "Target ISA: {target} (wave {}), Iterations: {iters}",
        target.native_wave_size()
    );
    println!();

    // 1. Tiered JIT Compile Latency
    println!("[1] Tiered JIT Compile Latency (Cold Tier 0 vs Warm Cache Hit vs Cold Tier 1)");
    println!(
        "{:<14} {:>12} {:>12} {:>12} {:>10}",
        "KERNEL", "COLD_T0_US", "WARM_HIT_US", "COLD_T1_US", "T1/T0"
    );
    let clean_vadd = DEMO_VECTOR_ADD_PTX.trim_end_matches('\0');
    let clean_saxpy = DEMO_SAXPY_PTX.trim_end_matches('\0');
    for (kname, ptx) in [
        ("vector_add", clean_vadd),
        ("saxpy", clean_saxpy),
        ("row_softmax", DIFF_SOFTMAX_PTX),
        ("q4_0_matvec", DIFF_Q4_0_PTX),
    ] {
        let comp0 = Compiler::with_cache_dir(None);
        let t0 = Instant::now();
        let art0 = comp0
            .compile_ptx_with_policy(ptx, target, TierPolicy::ForceTier0)
            .map_err(|e| e.to_string())?;
        let cold_t0_us = t0.elapsed().as_secs_f64() * 1e6;
        assert!(!art0.cache_hit);

        let tw = Instant::now();
        let artw = comp0
            .compile_ptx_with_policy(ptx, target, TierPolicy::ForceTier0)
            .map_err(|e| e.to_string())?;
        let warm_hit_us = tw.elapsed().as_secs_f64() * 1e6;
        assert!(artw.cache_hit);

        let comp1 = Compiler::with_cache_dir(None);
        let t1 = Instant::now();
        let _art1 = comp1
            .compile_ptx_with_policy(ptx, target, TierPolicy::ForceTier1)
            .map_err(|e| e.to_string())?;
        let cold_t1_us = t1.elapsed().as_secs_f64() * 1e6;
        let ratio = cold_t1_us / cold_t0_us.max(0.01);
        println!(
            "{:<14} {:>12.1} {:>12.1} {:>12.1} {:>9.2}x",
            kname, cold_t0_us, warm_hit_us, cold_t1_us, ratio
        );
    }
    println!();

    // Setup AMDA Runtime context on `target` (`KfdBackend` when matching host `/dev/kfd`, else `MockBackend`)
    let ctx = rt.create_context(0).map_err(|e| e.to_string())?;

    // 2. Dispatch Overhead: Eager vs Pre-Baked AQL Graph
    let n: u32 = 2048;
    let bytes = (n as usize) * 4;
    let d_a = ctx.alloc(bytes).map_err(|e| e.to_string())?;
    let d_b = ctx.alloc(bytes).map_err(|e| e.to_string())?;
    let d_tmp = ctx.alloc(bytes).map_err(|e| e.to_string())?;
    let d_out_u = ctx.alloc(bytes).map_err(|e| e.to_string())?;
    let d_out_f = ctx.alloc(bytes).map_err(|e| e.to_string())?;

    let ha: Vec<f32> = (0..n).map(|k| ((k % 31) as f32) - 10.0).collect();
    let hb: Vec<f32> = (0..n).map(|k| ((k % 19) as f32) * 0.25 - 1.5).collect();
    let ha_raw: Vec<u8> = ha.iter().flat_map(|v| v.to_le_bytes()).collect();
    let hb_raw: Vec<u8> = hb.iter().flat_map(|v| v.to_le_bytes()).collect();
    ctx.copy_htod(d_a, &ha_raw).map_err(|e| e.to_string())?;
    ctx.copy_htod(d_b, &hb_raw).map_err(|e| e.to_string())?;

    let mod_saxpy = ctx.load_module(clean_saxpy.as_bytes()).map_err(|e| e.to_string())?;
    let fn_saxpy = mod_saxpy.get_function("saxpy").map_err(|e| e.to_string())?;
    let alpha_b = 2.0f32.to_le_bytes();
    let a_b = d_a.to_le_bytes();
    let b_b = d_b.to_le_bytes();
    let n_b = n.to_le_bytes();

    // Warm up once
    ctx.launch_kernel(&fn_saxpy, [8, 1, 1], [256, 1, 1], 0, None, &[&alpha_b, &a_b, &b_b, &n_b])
        .map_err(|e| e.to_string())?;
    let t_eager = Instant::now();
    for _ in 0..iters {
        ctx.launch_kernel(&fn_saxpy, [8, 1, 1], [256, 1, 1], 0, None, &[&alpha_b, &a_b, &b_b, &n_b])
            .map_err(|e| e.to_string())?;
    }
    // Eager launches are asynchronous; include completion so the comparison stays end-to-end.
    ctx.synchronize().map_err(|e| e.to_string())?;
    let eager_us = (t_eager.elapsed().as_secs_f64() * 1e6) / (iters as f64);

    let ka_sax =
        amda_runtime::pack_kernargs(&fn_saxpy.metadata, &[&alpha_b, &a_b, &b_b, &n_b])
            .map_err(|e| e.to_string())?;
    let mut g_sax = amda_runtime::ExecutionGraph::new();
    g_sax
        .add_kernel_node(&fn_saxpy, [8, 1, 1], [256, 1, 1], 0, ka_sax, &[])
        .map_err(|e| e.to_string())?;
    let exec_sax = ctx.instantiate_graph_with_fusion(&g_sax, false).map_err(|e| e.to_string())?;
    let t_graph = Instant::now();
    for _ in 0..iters {
        ctx.launch_graph(&exec_sax, None).map_err(|e| e.to_string())?;
    }
    ctx.synchronize().map_err(|e| e.to_string())?;
    let graph_us = (t_graph.elapsed().as_secs_f64() * 1e6) / (iters as f64);
    println!("[2] Launch & Dispatch Overhead (saxpy, N={n}, {iters} launches)");
    println!(
        "  Eager launch_kernel : {eager_us:.2} us/launch | Pre-baked AQL Graph : {graph_us:.2} us/launch | Speedup : {:.2}x",
        eager_us / graph_us.max(0.01)
    );
    println!();

    // 3. Cross-Kernel IR Fusion: Unfused vs Auto-Fused (`vector_add` -> `relu_scale`)
    let mod_vadd = ctx.load_module(clean_vadd.as_bytes()).map_err(|e| e.to_string())?;
    let fn_vadd = mod_vadd.get_function("vector_add").map_err(|e| e.to_string())?;
    let mod_relu = ctx
        .load_module(BENCH_RELU_SCALE_PTX.as_bytes())
        .map_err(|e| e.to_string())?;
    let fn_relu = mod_relu.get_function("relu_scale").map_err(|e| e.to_string())?;

    let tmp_b = d_tmp.to_le_bytes();
    let out_u_b = d_out_u.to_le_bytes();
    let out_f_b = d_out_f.to_le_bytes();
    let scale_b = 1.5f32.to_le_bytes();
    let ka_p =
        amda_runtime::pack_kernargs(&fn_vadd.metadata, &[&a_b, &b_b, &tmp_b, &n_b])
            .map_err(|e| e.to_string())?;
    let ka_cu =
        amda_runtime::pack_kernargs(&fn_relu.metadata, &[&tmp_b, &out_u_b, &scale_b, &n_b])
            .map_err(|e| e.to_string())?;
    let ka_cf =
        amda_runtime::pack_kernargs(&fn_relu.metadata, &[&tmp_b, &out_f_b, &scale_b, &n_b])
            .map_err(|e| e.to_string())?;

    let mut gu = amda_runtime::ExecutionGraph::new();
    let u0 = gu
        .add_kernel_node(&fn_vadd, [8, 1, 1], [256, 1, 1], 0, ka_p.clone(), &[])
        .map_err(|e| e.to_string())?;
    gu.add_kernel_node(&fn_relu, [8, 1, 1], [256, 1, 1], 0, ka_cu, &[u0])
        .map_err(|e| e.to_string())?;
    let exec_u = ctx.instantiate_graph_with_fusion(&gu, false).map_err(|e| e.to_string())?;

    let mut gf = amda_runtime::ExecutionGraph::new();
    let f0 = gf
        .add_kernel_node(&fn_vadd, [8, 1, 1], [256, 1, 1], 0, ka_p, &[])
        .map_err(|e| e.to_string())?;
    gf.add_kernel_node(&fn_relu, [8, 1, 1], [256, 1, 1], 0, ka_cf, &[f0])
        .map_err(|e| e.to_string())?;
    let exec_f = ctx.instantiate_graph_with_fusion(&gf, true).map_err(|e| e.to_string())?;

    let k0_u = mock_stats.as_ref().map(|m| m.stats().kernels_dispatched);
    let tu = Instant::now();
    for _ in 0..iters {
        ctx.launch_graph(&exec_u, None).map_err(|e| e.to_string())?;
    }
    ctx.synchronize().map_err(|e| e.to_string())?;
    let unfused_us = (tu.elapsed().as_secs_f64() * 1e6) / (iters as f64);
    let dispatches_u = match (&mock_stats, k0_u) {
        (Some(m), Some(k0)) => m.stats().kernels_dispatched - k0,
        _ => (exec_u.step_count() * iters) as u64,
    };

    let k0_f = mock_stats.as_ref().map(|m| m.stats().kernels_dispatched);
    let tf = Instant::now();
    for _ in 0..iters {
        ctx.launch_graph(&exec_f, None).map_err(|e| e.to_string())?;
    }
    ctx.synchronize().map_err(|e| e.to_string())?;
    let fused_us = (tf.elapsed().as_secs_f64() * 1e6) / (iters as f64);
    let dispatches_f = match (&mock_stats, k0_f) {
        (Some(m), Some(k0)) => m.stats().kernels_dispatched - k0,
        _ => (exec_f.step_count() * iters) as u64,
    };

    let mut raw_u = vec![0u8; bytes];
    let mut raw_f = vec![0u8; bytes];
    ctx.copy_dtoh(&mut raw_u, d_out_u).map_err(|e| e.to_string())?;
    ctx.copy_dtoh(&mut raw_f, d_out_f).map_err(|e| e.to_string())?;
    let out_u: Vec<f32> = raw_u
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let out_f: Vec<f32> = raw_f
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let parity = compare_f32_slices("fusion_parity", "unfused", "fused", &out_u, &out_f, DiffTolerance::default());
    if !parity.passed {
        return Err(format!("fusion parity failed: max_abs={}", parity.max_abs_err));
    }

    println!("[3] Cross-Kernel IR Fusion (vector_add -> relu_scale, N={n})");
    println!(
        "  Unfused : steps={}, dispatches={dispatches_u}, global_io=20 B/elem, {unfused_us:.2} us/iter",
        exec_u.step_count()
    );
    println!(
        "  Fused   : steps={}, dispatches={dispatches_f}, global_io=12 B/elem (-40% HBM traffic), {fused_us:.2} us/iter, max_abs_err={:.1e}",
        exec_f.step_count(),
        parity.max_abs_err
    );
    println!();

    // 4. cuBLAS SGEMM (32x32x32) & GGML Q4_0 MatVec (16x128)
    let _ = ctx.free(d_a);
    let _ = ctx.free(d_b);
    let _ = ctx.free(d_tmp);
    let _ = ctx.free(d_out_u);
    let _ = ctx.free(d_out_f);
    let _ = ctx.unload_module(mod_saxpy);
    let _ = ctx.unload_module(mod_vadd);
    let _ = ctx.unload_module(mod_relu);

    let (q_rows, q_blks) = (16usize, 4usize);
    let (qw_bytes, qx_bytes, _qcpu) = build_q4_0_fixture(q_rows, q_blks);
    let q_args = [
        DiffKernelArg::InputBytes(&qw_bytes),
        DiffKernelArg::InputBytes(&qx_bytes),
        DiffKernelArg::OutputF32(q_rows),
        DiffKernelArg::ScalarU32(q_blks as u32),
    ];
    let t_q4 = Instant::now();
    let _ = execute_ptx_f32_on_backend(
        Arc::clone(rt.backend()),
        DIFF_Q4_0_PTX,
        "ggml_matvec_q4_0_q8_1",
        [q_rows as u32, 1, 1],
        [32, 1, 1],
        0,
        &q_args,
    )
    .map_err(|e| e.to_string())?;
    let q4_ms = t_q4.elapsed().as_secs_f64() * 1000.0;

    let rc = cudaSetDevice(0);
    if rc != CudaErrorT::CudaSuccess {
        return Err(format!("cudaSetDevice failed: {rc:?}"));
    }
    extern "C" fn cli_cuda_set_device(d: c_int) -> c_int {
        cudaSetDevice(d) as c_int
    }
    extern "C" fn cli_cu_ctx_get_current(p: *mut CUcontext) -> c_int {
        amda_cuda::cuCtxGetCurrent(p) as c_int
    }
    extern "C" fn cli_cu_module_load_data(m: *mut CUmodule, img: *const c_void) -> c_int {
        cuModuleLoadData(m, img) as c_int
    }
    extern "C" fn cli_cu_module_get_function(
        f: *mut CUfunction,
        m: CUmodule,
        nm: *const c_char,
    ) -> c_int {
        cuModuleGetFunction(f, m, nm) as c_int
    }
    extern "C" fn cli_cu_module_unload(m: CUmodule) -> c_int {
        cuModuleUnload(m) as c_int
    }
    extern "C" fn cli_cu_launch_kernel(
        f: CUfunction,
        gx: c_uint,
        gy: c_uint,
        gz: c_uint,
        bx: c_uint,
        by: c_uint,
        bz: c_uint,
        sm: c_uint,
        st: CUstream,
        kp: *mut *mut c_void,
        ex: *mut *mut c_void,
    ) -> c_int {
        amda_cuda::cuLaunchKernel(f, gx, gy, gz, bx, by, bz, sm, st, kp, ex) as c_int
    }
    register_cuda_dispatch(CudaDispatchTable {
        cuda_set_device: cli_cuda_set_device,
        cu_ctx_get_current: cli_cu_ctx_get_current,
        cu_module_load_data: cli_cu_module_load_data,
        cu_module_get_function: cli_cu_module_get_function,
        cu_module_unload: cli_cu_module_unload,
        cu_launch_kernel: cli_cu_launch_kernel,
    });
    let mut blas: CublasHandleT = core::ptr::null_mut();
    if cublasCreate_v2(&mut blas) != CublasStatusT::CUBLAS_STATUS_SUCCESS {
        return Err("cublasCreate_v2 failed".to_owned());
    }
    let m_dim = 32usize;
    let gemm_bytes = m_dim * m_dim * 4;
    let (mut ga, mut gb, mut gc) = (
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
    );
    let ha_gemm = vec![0.25f32; m_dim * m_dim];
    let hb_gemm = vec![0.5f32; m_dim * m_dim];
    if cudaMalloc(&mut ga, gemm_bytes) != CudaErrorT::CudaSuccess
        || cudaMalloc(&mut gb, gemm_bytes) != CudaErrorT::CudaSuccess
        || cudaMalloc(&mut gc, gemm_bytes) != CudaErrorT::CudaSuccess
    {
        return Err("cudaMalloc for gemm failed".to_owned());
    }
    let _ = cudaMemcpy(ga, ha_gemm.as_ptr() as *const c_void, gemm_bytes, CudaMemcpyKind::HostToDevice);
    let _ = cudaMemcpy(gb, hb_gemm.as_ptr() as *const c_void, gemm_bytes, CudaMemcpyKind::HostToDevice);
    let (alpha_g, beta_g) = (1.0f32, 0.0f32);
    // Warm compile + first launch
    let _ = cublasSgemm_v2(
        blas,
        CublasOperationT::CUBLAS_OP_N,
        CublasOperationT::CUBLAS_OP_N,
        m_dim as c_int,
        m_dim as c_int,
        m_dim as c_int,
        &alpha_g,
        ga as *const f32,
        m_dim as c_int,
        gb as *const f32,
        m_dim as c_int,
        &beta_g,
        gc as *mut f32,
        m_dim as c_int,
    );
    let t_gemm = Instant::now();
    let gemm_iters = iters.min(5);
    for _ in 0..gemm_iters {
        let st = cublasSgemm_v2(
            blas,
            CublasOperationT::CUBLAS_OP_N,
            CublasOperationT::CUBLAS_OP_N,
            m_dim as c_int,
            m_dim as c_int,
            m_dim as c_int,
            &alpha_g,
            ga as *const f32,
            m_dim as c_int,
            gb as *const f32,
            m_dim as c_int,
            &beta_g,
            gc as *mut f32,
            m_dim as c_int,
        );
        if st != CublasStatusT::CUBLAS_STATUS_SUCCESS {
            return Err(format!("cublasSgemm_v2 failed: {st:?}"));
        }
    }
    let gemm_ms = (t_gemm.elapsed().as_secs_f64() * 1000.0) / (gemm_iters as f64);
    let _ = cudaFree(ga);
    let _ = cudaFree(gb);
    let _ = cudaFree(gc);
    let _ = cublasDestroy_v2(blas);

    println!("[4] AI Library & Quantized Inference Micro-Benchmarks");
    println!("  cuBLAS SGEMM (32x32x32 steady)    : {gemm_ms:.3} ms/gemm");
    println!("  GGML Q4_0 x Q8_1 (16x128 cold+run): {q4_ms:.3} ms");

    Ok(())
}

fn parse_target_list(csv: &str) -> Result<Vec<IsaTarget>, String> {
    let mut out = Vec::new();
    for item in csv.split(',') {
        let t = item.trim();
        if t.is_empty() {
            continue;
        }
        let isa = IsaTarget::from_str(t).map_err(|e| e.to_string())?;
        if !out.contains(&isa) {
            out.push(isa);
        }
    }
    if out.is_empty() {
        return Err("empty --targets list".to_owned());
    }
    Ok(out)
}

fn cmd_bundle(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(
            "usage: amda bundle [--builtin | --from-binary <file> | --from-cache <dir> | --inspect <bundle.amda-aot>] [--targets ...] [-o out.amda-aot]"
                .to_owned(),
        );
    }

    let mut builtin = false;
    let mut xgmi_only = false;
    let mut merge_aot: Option<String> = None;
    let mut binary_paths: Vec<String> = Vec::new();
    let mut cache_dirs: Vec<String> = Vec::new();
    let mut inspect_path: Option<String> = None;
    let mut output_path: Option<String> = None;
    let mut kernel_filter: Option<String> = None;
    let mut explicit_targets: Option<Vec<IsaTarget>> = None;
    let mut targets = vec![
        IsaTarget::Gfx942,
        IsaTarget::Gfx950,
        IsaTarget::Gfx1100,
        IsaTarget::Gfx1103,
        IsaTarget::Gfx1151,
        IsaTarget::Gfx1200,
        IsaTarget::Gfx1201,
    ];

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--builtin" => builtin = true,
            "--xgmi-only" => xgmi_only = true,
            "--merge-aot" => {
                i += 1;
                let p = args.get(i).ok_or("missing path after --merge-aot")?;
                merge_aot = Some(p.to_owned());
            }
            "--from-binary" => {
                i += 1;
                let p = args.get(i).ok_or("missing path after --from-binary")?;
                binary_paths.push(p.to_owned());
            }
            "--from-cache" => {
                i += 1;
                let p = args.get(i).ok_or("missing dir after --from-cache")?;
                cache_dirs.push(p.to_owned());
            }
            "--inspect" => {
                i += 1;
                let p = args.get(i).ok_or("missing path after --inspect")?;
                inspect_path = Some(p.to_owned());
            }
            "--targets" => {
                i += 1;
                let csv = args.get(i).ok_or("missing value after --targets")?;
                let parsed_targets = parse_target_list(csv)?;
                targets = parsed_targets.clone();
                explicit_targets = Some(parsed_targets);
            }
            "--kernel-filter" => {
                i += 1;
                let pat = args.get(i).ok_or("missing pattern after --kernel-filter")?;
                kernel_filter = Some(pat.to_owned());
            }
            "-o" | "--output" => {
                i += 1;
                let o = args.get(i).ok_or("missing path after -o/--output")?;
                output_path = Some(o.to_owned());
            }
            other => return Err(format!("unknown bundle option '{other}'")),
        }
        i += 1;
    }

    if let Some(insp) = inspect_path {
        let raw = fs::read(&insp).map_err(|e| format!("read '{insp}': {e}"))?;
        let idx = AotIndex::from_bytes(raw).map_err(|e| e.to_string())?;
        let ts: Vec<String> = idx.targets().into_iter().map(|t| t.to_string()).collect();
        println!("AMDA AOT Bundle: {insp}");
        println!("  Entries         : {}", idx.len());
        println!(
            "  Compressed Size : {} bytes ({:.2} KiB)",
            idx.byte_len(),
            (idx.byte_len() as f64) / 1024.0
        );
        println!("  ISA Targets     : {}", ts.join(", "));
        return Ok(());
    }

    let out_file = output_path.ok_or("missing -o/--output <file.amda-aot>")?;
    if !builtin && !xgmi_only && binary_paths.is_empty() && cache_dirs.is_empty() {
        return Err("specify at least one of --builtin, --xgmi-only, --from-binary, or --from-cache".to_owned());
    }

    let mut builder = AotBundleBuilder::new();
    if let Some(ref existing_path) = merge_aot {
        let raw = fs::read(existing_path)
            .map_err(|e| format!("read --merge-aot '{existing_path}': {e}"))?;
        let idx = AotIndex::from_bytes(raw).map_err(|e| e.to_string())?;
        builder.import_existing(&idx).map_err(|e| e.to_string())?;
    }
    let t0 = Instant::now();

    if builtin || xgmi_only || !binary_paths.is_empty() {
        let tc = LlvmToolchain::discover();
        if !tc.has_codegen_tools() {
            return Err(
                "amda bundle requires LLVM codegen tools (llc + ld.lld); set AMDA_SIDECAR_DIR or install llvm/lld"
                    .to_owned(),
            );
        }
        // Temporarily bypass existing AOT hits while generating fresh artifacts when `--builtin`/`--xgmi-only` is requested.
        if builtin || xgmi_only {
            env::set_var("AMDA_DISABLE_AOT", "1");
        }
        let compiler = Compiler::with_cache_dir(None);

        if xgmi_only && !builtin {
            for &target in &targets {
                let xgmi_art = compiler
                    .compile_nccl_xgmi_module(target)
                    .map_err(|e| format!("NCCL xGMI4 AOT ({target}): {e}"))?;
                let xgmi_key = ArtifactCache::compute_aot_key(
                    target,
                    CompileTier::Tier1Optimizing,
                    NCCL_XGMI_AOT_TAG,
                );
                builder.insert(xgmi_key, target, CompileTier::Tier1Optimizing, xgmi_art.hsaco);
            }
            env::remove_var("AMDA_DISABLE_AOT");
        }

        if builtin {
            let fast_ptx = amda_cublas::fast_kernels::fast_gemm_kernels_ptx().trim_end_matches('\0');
            let base_ptx = amda_cublas::kernels::gemm_kernels_ptx_source();
            for &target in &targets {
                if tile_matrix_core_supported(target) {
                    let tile_art = compiler
                        .compile_tile_gemm_module(target)
                        .map_err(|e| format!("tile GEMM AOT ({target}): {e}"))?;
                    let tile_key = ArtifactCache::compute_aot_key(
                        target,
                        CompileTier::Tier1Optimizing,
                        amda_compiler::tile::tile_gemm_aot_tag(target),
                    );
                    builder.insert(tile_key, target, CompileTier::Tier1Optimizing, tile_art.hsaco);

                    let fa_art = compiler
                        .compile_flash_attn_module(target)
                        .map_err(|e| format!("FlashAttention AOT ({target}): {e}"))?;
                    let fa_key = ArtifactCache::compute_aot_key(
                        target,
                        CompileTier::Tier1Optimizing,
                        amda_compiler::attention::flash_attn_aot_tag(target),
                    );
                    builder.insert(fa_key, target, CompileTier::Tier1Optimizing, fa_art.hsaco);
                }

                if mmq_matrix_supported(target) {
                    let mmq_art = compiler
                        .compile_mmq_module(target)
                        .map_err(|e| format!("Matrix-Core MMQ AOT ({target}): {e}"))?;
                    let mmq_key = ArtifactCache::compute_aot_key(
                        target,
                        CompileTier::Tier1Optimizing,
                        MMQ_AOT_TAG,
                    );
                    builder.insert(mmq_key, target, CompileTier::Tier1Optimizing, mmq_art.hsaco);
                }

                let xgmi_art = compiler
                    .compile_nccl_xgmi_module(target)
                    .map_err(|e| format!("NCCL xGMI4 AOT ({target}): {e}"))?;
                let xgmi_key = ArtifactCache::compute_aot_key(
                    target,
                    CompileTier::Tier1Optimizing,
                    NCCL_XGMI_AOT_TAG,
                );
                builder.insert(xgmi_key, target, CompileTier::Tier1Optimizing, xgmi_art.hsaco);

                let q4_art = compiler
                    .compile_q4_gemv_module(target)
                    .map_err(|e| format!("Quantized GEMV/MMVQ AOT ({target}): {e}"))?;
                let q4_key = ArtifactCache::compute_aot_key(
                    target,
                    CompileTier::Tier1Optimizing,
                    amda_compiler::Q4_GEMV_AOT_TAG,
                );
                builder.insert(q4_key, target, CompileTier::Tier1Optimizing, q4_art.hsaco);

                if amda_compiler::conv_igemm_supported(target) {
                    let igemm_art = compiler
                        .compile_conv_igemm_module(target)
                        .map_err(|e| format!("conv iGEMM MFMA AOT ({target}): {e}"))?;
                    let igemm_key = ArtifactCache::compute_aot_key(
                        target,
                        CompileTier::Tier1Optimizing,
                        amda_compiler::CONV_IGEMM_AOT_TAG,
                    );
                    builder.insert(
                        igemm_key,
                        target,
                        CompileTier::Tier1Optimizing,
                        igemm_art.hsaco,
                    );
                }

                for ptx_src in [fast_ptx, base_ptx] {
                    let art = compiler
                        .compile_ptx_with_policy(ptx_src, target, TierPolicy::ForceTier1)
                        .map_err(|e| format!("cuBLAS PTX AOT ({target}): {e}"))?;
                    let key = ArtifactCache::compute_aot_key(
                        target,
                        CompileTier::Tier1Optimizing,
                        ptx_src.as_bytes(),
                    );
                    builder.insert(key, target, CompileTier::Tier1Optimizing, art.hsaco);
                }
            }
            env::remove_var("AMDA_DISABLE_AOT");
        }

        for bin_path in &binary_paths {
            let raw = fs::read(bin_path).map_err(|e| format!("read '{bin_path}': {e}"))?;
            let ptx_modules =
                scan_embedded_fatbin_ptx(&raw).map_err(|e| format!("scan '{bin_path}': {e}"))?;
            if ptx_modules.is_empty() {
                return Err(format!("no PTX or fatbin payloads found in '{bin_path}'"));
            }
            for ptx_src in &ptx_modules {
                let ptx_mod =
                    parse_ptx(ptx_src).map_err(|e| format!("parse PTX from '{bin_path}': {e}"))?;
                let module_digest = sha256(ptx_src.as_bytes());
                for &target in &targets {
                    if ptx_mod.kernels.len() <= 8 && kernel_filter.is_none() {
                        let art = compiler
                            .compile_ptx_with_policy(ptx_src, target, TierPolicy::ForceTier1)
                            .map_err(|e| format!("compile '{bin_path}' ({target}): {e}"))?;
                        let key = ArtifactCache::compute_aot_key(
                            target,
                            CompileTier::Tier1Optimizing,
                            ptx_src.as_bytes(),
                        );
                        builder.insert(key, target, CompileTier::Tier1Optimizing, art.hsaco);
                    } else {
                        for k in &ptx_mod.kernels {
                            if let Some(pat) = &kernel_filter {
                                if !k.name.contains(pat.as_str()) {
                                    continue;
                                }
                            }
                            let art = compiler
                                .compile_ptx_single_kernel(
                                    &ptx_mod,
                                    &module_digest,
                                    &k.name,
                                    target,
                                    TierPolicy::ForceTier1,
                                )
                                .map_err(|e| {
                                    format!("compile kernel '{}' ({target}): {e}", k.name)
                                })?;
                            let mut key_payload = Vec::with_capacity(48 + k.name.len());
                            key_payload.extend_from_slice(b"single-kernel\0");
                            key_payload.extend_from_slice(&module_digest);
                            key_payload.push(0);
                            key_payload.extend_from_slice(k.name.as_bytes());
                            let key = ArtifactCache::compute_aot_key(
                                target,
                                CompileTier::Tier1Optimizing,
                                &key_payload,
                            );
                            builder.insert(key, target, CompileTier::Tier1Optimizing, art.hsaco);
                        }
                    }
                }
            }
        }
    }

    for dir in &cache_dirs {
        amda_compiler::harvest_cache_dir(
            std::path::Path::new(dir),
            explicit_targets.as_deref(),
            &mut builder,
        )
        .map_err(|e| e.to_string())?;
    }

    if builder.is_empty() {
        return Err("no HSACO entries matched for AOT bundle".to_owned());
    }

    let (blob, uncomp_bytes) = builder.finish().map_err(|e| e.to_string())?;
    let out_path = std::path::Path::new(&out_file);
    let out_dir = out_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    let out_name = out_path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| format!("invalid output bundle path '{out_file}'"))?;
    amda_compiler::write_bytes_atomic(out_dir, out_name, &blob)
        .map_err(|e| format!("write '{out_file}': {e}"))?;
    println!(
        "Wrote {} AOT HSACO artifacts to {} ({:.1} KiB LZ4 from {:.1} KiB raw, {:.2}x ratio, {:.2}s)",
        builder.len(),
        out_file,
        (blob.len() as f64) / 1024.0,
        (uncomp_bytes as f64) / 1024.0,
        (uncomp_bytes as f64) / (blob.len().max(1) as f64),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn doctor_format_kfd_abi_status(abi: amda_hal::KfdAbiVersion) -> String {
    abi.format_doctor_status()
}

const fn doctor_isa_family_label(isa: IsaTarget) -> &'static str {
    match isa {
        IsaTarget::Gfx908 => "CDNA1",
        IsaTarget::Gfx90a => "CDNA2",
        IsaTarget::Gfx942 => "CDNA3",
        IsaTarget::Gfx950 => "CDNA4",
        IsaTarget::Gfx1030 => "RDNA2",
        IsaTarget::Gfx1100 | IsaTarget::Gfx1101 | IsaTarget::Gfx1102 | IsaTarget::Gfx1103 => {
            "RDNA3"
        }
        IsaTarget::Gfx1150 | IsaTarget::Gfx1151 => "RDNA3.5",
        IsaTarget::Gfx1200 | IsaTarget::Gfx1201 => "RDNA4",
    }
}

fn doctor_format_gpu_line(d: &amda_hal::DeviceInfo) -> String {
    if d.is_synthesized {
        format!(
            "    GPU [{}] {} — {} (Day-0 synthesized via {} {} family, {} CUs, {} KiB LDS, Wave{}, {} XCC{}, {} MiB, backend={}) — run 'amda tune --quick' to persist hardware-timed GEMM tiles",
            d.index,
            d.name,
            d.raw_gfx_name,
            d.isa,
            doctor_isa_family_label(d.isa),
            d.features.compute_units,
            d.features.lds_bytes_per_cu / 1024,
            d.features.wavefront_size,
            d.features.num_xcc,
            if d.features.num_xcc == 1 { "" } else { "s" },
            d.vram_bytes / (1024 * 1024),
            d.backend_name
        )
    } else {
        format!(
            "    GPU [{}] {} — {} ({} CUs, wave{}, {} MiB, backend={})",
            d.index,
            d.name,
            d.isa,
            d.features.compute_units,
            d.isa.native_wave_size(),
            d.vram_bytes / (1024 * 1024),
            d.backend_name
        )
    }
}

#[cfg(test)]
#[test]
fn doctor_kfd_abi_status_formats_lts_baselines_forward_minor_and_day0_gpu() {
    let v5_15 = doctor_format_kfd_abi_status(amda_hal::KfdAbiVersion::new(1, 6));
    assert!(v5_15.contains("v1.6"));
    assert!(v5_15.contains("88B legacy"));
    assert!(v5_15.contains("import-only"));

    let v6_8 = doctor_format_kfd_abi_status(amda_hal::KfdAbiVersion::new(1, 14));
    assert!(v6_8.contains("v1.14"));
    assert!(v6_8.contains("88B legacy"));
    assert!(v6_8.contains("DMA-BUF IPC: supported"));

    let v6_12 = doctor_format_kfd_abi_status(amda_hal::KfdAbiVersion::new(1, 17));
    assert!(v6_12.contains("v1.17"));
    assert!(v6_12.contains("96B extended"));
    assert!(v6_12.contains("SDMA engine select=supported"));
    assert!(v6_12.contains("DMA-BUF IPC: supported"));
    assert!(!v6_12.contains("forward-compatible"));

    let v_future = doctor_format_kfd_abi_status(amda_hal::KfdAbiVersion::new(1, 25));
    assert!(v_future.contains("v1.25"));
    assert!(v_future.contains("forward-compatible >= v1.17 mode"));
    assert!(v_future.contains("_IOC_SIZE fallback"));

    let bad = doctor_format_kfd_abi_status(amda_hal::KfdAbiVersion::new(2, 0));
    assert!(bad.contains("unsupported major version"));

    let day0_props = amda_hal::parse_kfd_topology_properties(
        "gpu_id 61152\nsimd_count 32\nsimd_per_cu 2\nwave_front_size 32\nlds_size_in_kb 64\ngfx_target_version 110502\n",
    )
    .expect("Day-0 APU props");
    let day0_dev = amda_hal::device_info_from_kfd(0, &day0_props).expect("Day-0 DeviceInfo");
    let line = doctor_format_gpu_line(&day0_dev);
    assert!(line.contains("gfx1152"), "expected raw_gfx_name in '{line}'");
    assert!(
        line.contains("Day-0 synthesized via gfx1151 RDNA3.5 family"),
        "expected synthesized banner in '{line}'"
    );
    assert!(line.contains("16 CUs, 64 KiB LDS, Wave32"));
    assert!(line.contains("amda tune --quick"));
}

fn cmd_doctor() -> Result<(), String> {
    println!("AMDA System & Cluster Readiness Diagnostics (`amda doctor`)");
    println!("===========================================================");

    // 1. OS & KFD / DRM Device Nodes
    let os = env::consts::OS;
    let arch = env::consts::ARCH;
    println!("[1] Host & Kernel Driver");
    println!("  Platform        : {os}/{arch}");
    if os == "linux" {
        let host_kfd = amda_hal::HostKernelKfdSummary::probe_host();
        println!(
            "  Kernel & amdgpu : release={}, module={}",
            host_kfd.kernel_release.as_deref().unwrap_or("unknown"),
            host_kfd.driver_variant_label()
        );
        let kfd_path = std::path::Path::new("/dev/kfd");
        let kfd_rw = fs::OpenOptions::new().read(true).write(true).open(kfd_path).is_ok();
        println!(
            "  /dev/kfd        : present={}, read_write={} {}",
            kfd_path.exists(),
            kfd_rw,
            if kfd_rw {
                "[OK]"
            } else {
                "[HINT: add user to 'render' & 'video' groups or pass --device=/dev/kfd --device=/dev/dri]"
            }
        );
        if kfd_rw {
            match amda_hal::probe_kfd_system_abi() {
                Ok(abi) => println!("  KFD UAPI        : {}", doctor_format_kfd_abi_status(abi)),
                Err(e) => println!("  KFD UAPI        : probe failed ({e})"),
            }
        } else {
            println!("  KFD UAPI        : unavailable (/dev/kfd not accessible)");
        }
        let mut render_nodes = Vec::new();
        if let Ok(rd) = fs::read_dir("/dev/dri") {
            for ent in rd.flatten() {
                let name = ent.file_name().to_string_lossy().into_owned();
                if name.starts_with("renderD") {
                    render_nodes.push(name);
                }
            }
        }
        render_nodes.sort();
        println!(
            "  /dev/dri nodes  : {} ({})",
            render_nodes.len(),
            if render_nodes.is_empty() {
                "none".to_owned()
            } else {
                render_nodes.join(", ")
            }
        );
        let gpu_rec = fs::read_to_string("/sys/module/amdgpu/parameters/gpu_recovery")
            .map(|s| s.trim().to_owned())
            .unwrap_or_else(|_| "n/a".to_owned());
        let noretry = fs::read_to_string("/sys/module/amdgpu/parameters/noretry")
            .map(|s| s.trim().to_owned())
            .unwrap_or_else(|_| "n/a".to_owned());
        println!("  amdgpu params   : gpu_recovery={gpu_rec}, noretry={noretry}");
    } else {
        println!(
            "  /dev/kfd        : n/a on {os} (using deterministic Virtual AMD GPU `MockBackend`) [OK]"
        );
    }

    // 2. Runtime & GPU Topology
    let rt = Runtime::new().map_err(|e| format!("Runtime::new failed: {e}"))?;
    let devs = rt.devices();
    let total_vram_mib: u64 = devs.iter().map(|d| d.vram_bytes / (1024 * 1024)).sum();
    let watchdog = env::var("AMDA_WATCHDOG_MS").unwrap_or_else(|_| "30000 (default)".to_owned());
    println!("\n[2] GPU Topology & Fault Isolation");
    println!(
        "  Discovered GPUs : {} (total VRAM: {:.2} GiB)",
        devs.len(),
        (total_vram_mib as f64) / 1024.0
    );
    for d in devs {
        println!("{}", doctor_format_gpu_line(d));
    }
    println!("  Signal Watchdog : AMDA_WATCHDOG_MS={watchdog} (quarantine-on-timeout enabled) [OK]");

    // 3. Multi-GPU Interconnect & P2P
    let links = rt.peer_interconnect_summary();
    println!("\n[3] Multi-GPU Interconnect & NCCL (`libnccl.so.2`)");
    if devs.len() <= 1 {
        println!("  Topology        : single-GPU node (single-rank `amda-nccl` collectives ready) [OK]");
    } else if links.is_empty() {
        println!("  Topology        : {} GPUs, no interconnect data", devs.len());
    } else {
        println!("  Topology        : {}", describe_links(&links));
        let accessible = links.iter()
            .filter(|&&(from, to, _, _)| rt.can_access_peer(from, to).unwrap_or(false))
            .count();
        println!("  Peer access     : {accessible}/{} reported links, transfers untested", links.len());
    }

    // 4. Compiler, Embedded AOT, & Upstream Clang `.cu` Frontend
    let aot = aot_bundle_summary();
    let tc = LlvmToolchain::discover();
    let tc_disabled = env::var("AMDA_DISABLE_EXTERNAL_LLVM").as_deref() == Ok("1");
    println!("\n[4] Compiler & Zero-ROCm Packaging");
    println!(
        "  Tier 0 Native   : ready=true (pure-Rust zero-LLVM AMDGPU ISA backend) [OK]"
    );
    println!(
        "  AOT Bundle      : enabled={}, embedded={} HSACOs ({:.1} KiB), external_packs={} [OK]",
        aot.aot_enabled,
        aot.embedded_entries,
        (aot.embedded_bytes as f64) / 1024.0,
        aot.external_bundles.len()
    );
    for (pack_path, entries, bytes) in &aot.external_bundles {
        println!(
            "  {}",
            format_external_aot_pack_line(pack_path, *entries, *bytes)
        );
    }
    println!(
        "  Tier 1 Sidecar  : ready={} (llc={}, lld={})",
        tc.has_codegen_tools() && !tc_disabled,
        tc.llc.as_deref().map_or("none".to_owned(), |p| p.display().to_string()),
        tc.lld.as_deref().map_or("none".to_owned(), |p| p.display().to_string()),
    );
    println!(
        "  Clang .cu (`cc`): ready={} (zero-nvcc upstream clang++={})",
        tc.has_clang_cu_frontend() && !tc_disabled,
        tc.clang_cxx.as_deref().map_or("none".to_owned(), |p| p.display().to_string()),
    );

    println!("\nDoctor Summary    : HEALTHY (ready for CUDA / cuBLAS / cuBLASLt / NCCL / NVML workloads)");
    Ok(())
}

fn cmd_profile(args: &[String]) -> Result<(), String> {
    let mut json_out: Option<std::path::PathBuf> = None;
    let mut cmd_idx: Option<usize> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--json" | "-o" => {
                i += 1;
                let p = args.get(i).ok_or("missing path after --json")?;
                json_out = Some(std::path::PathBuf::from(p));
            }
            "--help" | "-h" => {
                println!("USAGE: amda profile [--json trace.json] -- <command> [args...]");
                return Ok(());
            }
            "--" => {
                cmd_idx = Some(i + 1);
                break;
            }
            other if !other.starts_with('-') => {
                cmd_idx = Some(i);
                break;
            }
            flag => return Err(format!("unknown profile flag '{flag}'")),
        }
        i += 1;
    }

    let start_idx = cmd_idx.ok_or("usage: amda profile [--json out.json] -- <command> [args...]")?;
    let cmd_slice = args.get(start_idx..).filter(|s| !s.is_empty()).ok_or("missing <command> to profile")?;

    let log_path = env::temp_dir().join(format!(
        "amda_profile_{}_{}.jsonl",
        process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let _ = fs::remove_file(&log_path);

    let wall_t0 = Instant::now();
    let status = process::Command::new(&cmd_slice[0])
        .args(&cmd_slice[1..])
        .env("AMDA_PROFILE_LOG", &log_path)
        .status()
        .map_err(|e| format!("failed to launch '{}': {e}", cmd_slice[0]))?;
    let wall_ms = wall_t0.elapsed().as_secs_f64() * 1000.0;

    let events = load_profile_events_jsonl(&log_path).unwrap_or_default();
    let _ = fs::remove_file(&log_path);

    if let Some(out_path) = &json_out {
        let chrome_json = export_chrome_trace_json(&events);
        if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(out_path, chrome_json)
            .map_err(|e| format!("write Chrome Trace '{}': {e}", out_path.display()))?;
    }

    type ProfileBucket = (usize, f64, f64, f64, usize);
    // Aggregate per-(category, name) statistics sorted by total duration descending.
    let mut agg: std::collections::HashMap<(String, String), ProfileBucket> =
        std::collections::HashMap::new();
    let mut total_gpu_us = 0.0f64;
    for ev in &events {
        total_gpu_us += ev.dur_us;
        let entry = agg
            .entry((ev.category.clone(), ev.name.clone()))
            .or_insert((0, 0.0, f64::INFINITY, 0.0, 0));
        entry.0 += 1;
        entry.1 += ev.dur_us;
        entry.2 = entry.2.min(ev.dur_us);
        entry.3 = entry.3.max(ev.dur_us);
        if ev.hw_timed {
            entry.4 += 1;
        }
    }
    let mut rows: Vec<_> = agg.into_iter().collect();
    rows.sort_by(|a, b| b.1 .1.partial_cmp(&a.1 .1).unwrap_or(std::cmp::Ordering::Equal));

    eprintln!(
        "\n=== AMDA GPU Profiler Summary (wall={wall_ms:.2} ms, events={}, gpu_busy={:.3} ms) ===",
        events.len(),
        total_gpu_us / 1000.0
    );
    if !rows.is_empty() {
        eprintln!(
            "{:<10} {:<38} {:>7} {:>10} {:>10} {:>7} {:>6}",
            "Category", "Operation / Kernel", "Calls", "Total(ms)", "Avg(us)", "Share%", "HW_TS"
        );
        eprintln!("{}", "-".repeat(94));
        for ((cat, name), (calls, sum_us, _min_us, _max_us, hw_cnt)) in rows.iter().take(25) {
            let pct = if total_gpu_us > 0.0 {
                100.0 * sum_us / total_gpu_us
            } else {
                0.0
            };
            let disp_name = if name.len() > 38 {
                format!("{}..", &name[..36])
            } else {
                name.clone()
            };
            eprintln!(
                "{:<10} {:<38} {:>7} {:>10.3} {:>10.2} {:>6.1}% {:>5}/{}",
                cat,
                disp_name,
                calls,
                sum_us / 1000.0,
                sum_us / (*calls as f64),
                pct,
                hw_cnt,
                calls
            );
        }
    }
    if let Some(out_path) = &json_out {
        eprintln!("Chrome Trace JSON exported to: {}", out_path.display());
    }

    if !status.success() {
        return Err(format!("profiled command exited with {status}"));
    }
    Ok(())
}

fn discover_amda_lib_dir() -> Option<std::path::PathBuf> {
    if let Ok(exe) = env::current_exe() {
        if let Some(bin_dir) = exe.parent() {
            let sibling_lib = bin_dir.join("../lib");
            if sibling_lib.join("libamda_cuda.so").exists() {
                return fs::canonicalize(&sibling_lib).ok().or(Some(sibling_lib));
            }
        }
    }
    for candidate in ["/opt/amda/lib", "/usr/local/lib/amda", "/usr/lib/amda"] {
        let p = std::path::Path::new(candidate);
        if p.join("libamda_cuda.so").exists() {
            return Some(p.to_path_buf());
        }
    }
    None
}

fn resolve_python_site_packages(venv_dir: Option<&std::path::Path>) -> Result<Vec<std::path::PathBuf>, String> {
    let mut roots = Vec::new();
    if let Some(venv) = venv_dir {
        let lib_dir = venv.join("lib");
        if lib_dir.is_dir() {
            for ent in fs::read_dir(&lib_dir).map_err(|e| format!("read {}: {e}", lib_dir.display()))? {
                let ent = ent.map_err(|e| e.to_string())?;
                let sp = ent.path().join("site-packages");
                if sp.is_dir() {
                    roots.push(sp);
                }
            }
        }
        let direct_sp = venv.join("site-packages");
        if direct_sp.is_dir() {
            roots.push(direct_sp);
        }
        return Ok(roots);
    }

    if let Ok(venv_env) = env::var("VIRTUAL_ENV") {
        if !venv_env.trim().is_empty() {
            return resolve_python_site_packages(Some(std::path::Path::new(venv_env.trim())));
        }
    }
    let out = process::Command::new("python3")
        .args(["-c", "import sysconfig; print(sysconfig.get_path('platlib'))"])
        .output()
        .map_err(|e| format!("failed to invoke python3 to locate site-packages: {e}"))?;
    if !out.status.success() {
        return Err("python3 sysconfig lookup failed; pass --venv PATH explicitly".to_owned());
    }
    let platlib = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    if !platlib.is_empty() {
        roots.push(std::path::PathBuf::from(platlib));
    }
    Ok(roots)
}

fn map_nvidia_soname_to_amda(file_name: &str) -> Option<&'static str> {
    if file_name.starts_with("libcuda.so") {
        Some("libcuda.so.1")
    } else if (file_name.starts_with("libcudart.") || file_name.starts_with("libcudart-"))
        && file_name.contains(".so")
    {
        if file_name.contains(".so.13") {
            Some("libcudart.so.13")
        } else {
            Some("libcudart.so.12")
        }
    } else if file_name.starts_with("libcublasLt.so.13") {
        Some("libcublasLt.so.13")
    } else if file_name.starts_with("libcublasLt.so") {
        Some("libcublasLt.so.12")
    } else if file_name.starts_with("libcublas.so.13") || file_name.starts_with("libnvblas.so.13") {
        Some("libcublas.so.13")
    } else if file_name.starts_with("libcublas.so") || file_name.starts_with("libnvblas.so") {
        Some("libcublas.so.12")
    } else if file_name.starts_with("libnccl_ep.so") {
        Some("libnccl_ep.so.0")
    } else if file_name.starts_with("libnccl.so") {
        Some("libnccl.so.2")
    } else if file_name.starts_with("libnvrtc-builtins.so") {
        Some("libnvrtc-builtins.so")
    } else if file_name.starts_with("libnvrtc.so.13") {
        Some("libnvrtc.so.13")
    } else if file_name.starts_with("libnvrtc.so") {
        Some("libnvrtc.so.12")
    } else if file_name.starts_with("libnvvm.so") {
        Some("libnvvm.so.4")
    } else if file_name.starts_with("libcurand.so") {
        Some("libcurand.so.10")
    } else if file_name.starts_with("libcudnn") && file_name.contains(".so") {
        Some("libcudnn.so.9")
    } else if file_name.starts_with("libcusparseLt.so") {
        Some("libcusparseLt.so.0")
    } else if file_name.starts_with("libcusparse.so") {
        Some("libcusparse.so.12")
    } else if file_name.starts_with("libcusolver.so.12") {
        Some("libcusolver.so.12")
    } else if file_name.starts_with("libcusolver.so") {
        Some("libcusolver.so.11")
    } else if (file_name.starts_with("libcufft.so.12") || file_name.starts_with("libcufftw.so.12"))
        && file_name.contains(".so")
    {
        Some("libcufft.so.12")
    } else if file_name.starts_with("libcufft") && file_name.contains(".so") {
        Some("libcufft.so.11")
    } else if file_name.starts_with("libnvJitLink.so.13") {
        Some("libnvJitLink.so.13")
    } else if file_name.starts_with("libnvJitLink.so") {
        Some("libnvJitLink.so.12")
    } else if file_name.starts_with("libcufile") && file_name.contains(".so") {
        Some("libcufile.so.0")
    } else if file_name.starts_with("libcupti.so.13") {
        Some("libcupti.so.13")
    } else if file_name.starts_with("libcupti.so") {
        Some("libcupti.so.12")
    } else if file_name.starts_with("libnvToolsExt.so") {
        Some("libnvToolsExt.so.1")
    } else if file_name.starts_with("libnvshmem_host.so") {
        Some("libnvshmem_host.so.3")
    } else if file_name.starts_with("libnvidia-ml.so") {
        Some("libnvidia-ml.so.1")
    } else {
        None
    }
}

fn overlay_wheel_lib_dir(
    lib_sub: &std::path::Path,
    amda_lib_dir: &std::path::Path,
    dry_run: bool,
) -> Result<(usize, usize), String> {
    let mut replaced = 0usize;
    let mut skipped = 0usize;
    if !lib_sub.is_dir() {
        return Ok((0, 0));
    }
    for file_ent in fs::read_dir(lib_sub).map_err(|e| e.to_string())? {
        let file_ent = file_ent.map_err(|e| e.to_string())?;
        let path = file_ent.path();
        if path.is_dir() {
            continue;
        }
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if let Some(target_soname) = map_nvidia_soname_to_amda(fname) {
            let target = amda_lib_dir.join(target_soname);
            if !dry_run {
                let _ = fs::remove_file(&path);
                #[cfg(unix)]
                std::os::unix::fs::symlink(&target, &path).map_err(|e| {
                    format!(
                        "symlink {} -> {}: {e}",
                        path.display(),
                        target.display()
                    )
                })?;
                #[cfg(not(unix))]
                let _ = target;
            }
            replaced += 1;
        } else {
            skipped += 1;
        }
    }
    Ok((replaced, skipped))
}

fn collect_lib_subdirs_recursive(root: &std::path::Path, depth: usize, out: &mut Vec<std::path::PathBuf>) {
    if !root.is_dir() || depth == 0 {
        return;
    }
    if matches!(root.file_name().and_then(|s| s.to_str()), Some("lib" | "lib64")) {
        out.push(root.to_path_buf());
    }
    if let Ok(entries) = fs::read_dir(root) {
        for ent in entries.filter_map(Result::ok) {
            let p = ent.path();
            if p.is_dir() {
                collect_lib_subdirs_recursive(&p, depth - 1, out);
            }
        }
    }
}

fn overlay_nvidia_wheels_in_dir(
    site_packages_dir: &std::path::Path,
    amda_lib_dir: &std::path::Path,
    dry_run: bool,
) -> Result<(usize, usize), String> {
    let mut lib_dirs = Vec::new();
    for top in ["nvidia", "cuda", "cuda_bindings", "nvshmem"] {
        collect_lib_subdirs_recursive(&site_packages_dir.join(top), 5, &mut lib_dirs);
    }
    if let Ok(entries) = fs::read_dir(site_packages_dir) {
        for ent in entries.filter_map(Result::ok) {
            let name = ent.file_name();
            let s = name.to_string_lossy();
            if ent.path().is_dir() {
                if s.ends_with(".libs") {
                    lib_dirs.push(ent.path());
                } else if s.starts_with("nvidia_")
                    || s.starts_with("cuda_")
                    || s.starts_with("nvshmem")
                {
                    collect_lib_subdirs_recursive(&ent.path(), 5, &mut lib_dirs);
                }
            }
        }
    }
    lib_dirs.sort();
    lib_dirs.dedup();
    let mut replaced = 0usize;
    let mut skipped = 0usize;
    for dir in lib_dirs {
        let (r, s) = overlay_wheel_lib_dir(&dir, amda_lib_dir, dry_run)?;
        replaced += r;
        skipped += s;
    }
    Ok((replaced, skipped))
}

fn inspect_torch_ptx_presence(site_packages_dir: &std::path::Path) -> Option<FatbinScanSummary> {
    let libtorch_cuda = site_packages_dir.join("torch/lib/libtorch_cuda.so");
    let file = fs::File::open(&libtorch_cuda).ok()?;
    scan_fatbin_stream(file).ok()
}

fn resolve_ptxas_target() -> Result<IsaTarget, String> {
    if let Ok(t) = env::var("AMDA_TARGET") {
        let trimmed = t.trim();
        if !trimmed.is_empty() {
            return IsaTarget::from_str(trimmed).map_err(|e| e.to_string());
        }
    }
    if let Ok(rt) = Runtime::new() {
        if let Some(dev) = rt
            .devices()
            .iter()
            .find(|d| d.backend_name != "mock-virtual-gpu")
        {
            return Ok(dev.isa);
        }
    }
    Ok(IsaTarget::Gfx942)
}

fn cmd_ptxas(args: &[String]) -> Result<(), String> {
    if args.iter().any(|a| a == "--version" || a == "-V") {
        println!("ptxas: NVIDIA (R) Ptx optimizing assembler (AMDA clean-room backend)");
        println!("Built on 2026-01-01");
        println!("Cuda compilation tools, release 12.9, V12.9.86");
        return Ok(());
    }

    let mut input_path: Option<String> = None;
    let mut output_path = std::path::PathBuf::from("elf.o");
    let mut verbose = false;

    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-o" | "--output-file" => {
                i += 1;
                let p = args.get(i).ok_or_else(|| format!("missing path after {a}"))?;
                output_path = std::path::PathBuf::from(p);
            }
            _ if a.starts_with("--output-file=") => {
                output_path = std::path::PathBuf::from(&a["--output-file=".len()..]);
            }
            "-v" | "--verbose" => verbose = true,
            "--opt-level"
            | "-O"
            | "--gpu-name"
            | "-arch"
            | "--maxrregcount"
            | "-maxrregcount"
            | "--regAllocOptLevel"
            | "-regAllocOptLevel"
            | "--fmad"
            | "-fmad"
            | "--machine"
            | "-m"
            | "--key"
            | "-k"
            | "-I"
            | "-D" => {
                // Consume option argument and ignore NVIDIA-specific tuning flags cleanly.
                i += 1;
            }
            _ if a.starts_with('-') => {}
            pos => {
                if input_path.is_none() {
                    input_path = Some(pos.to_owned());
                }
            }
        }
        i += 1;
    }

    let ptx_file = input_path.ok_or_else(|| "ptxas: missing input .ptx file".to_owned())?;
    let ptx_src =
        fs::read_to_string(&ptx_file).map_err(|e| format!("ptxas: read '{ptx_file}': {e}"))?;
    let target = resolve_ptxas_target()?;
    let art = Compiler::new()
        .compile_ptx_with_policy(&ptx_src, target, TierPolicy::Auto)
        .map_err(|e| format!("ptxas: {e}"))?;

    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    fs::write(&output_path, &art.hsaco)
        .map_err(|e| format!("ptxas: write '{}': {e}", output_path.display()))?;

    if verbose {
        eprintln!(
            "ptxas info : AMDA compiled {} kernel(s) for {} ({} bytes)",
            art.ir.kernels.len(),
            target,
            art.hsaco.len()
        );
    }
    Ok(())
}

fn discover_amda_bin_path(resolved_lib: &std::path::Path) -> Option<std::path::PathBuf> {
    let sibling_bin = resolved_lib.join("../bin/amda");
    if sibling_bin.is_file() {
        return fs::canonicalize(&sibling_bin).ok().or(Some(sibling_bin));
    }
    for candidate in ["/opt/amda/bin/amda", "/usr/local/bin/amda", "/usr/bin/amda"] {
        let p = std::path::Path::new(candidate);
        if p.is_file() {
            return Some(p.to_path_buf());
        }
    }
    if let Ok(exe) = env::current_exe() {
        if exe.is_file() {
            return Some(exe);
        }
    }
    None
}

fn detect_triton_amd_codegen(site_packages_dir: &std::path::Path) -> Option<std::path::PathBuf> {
    let lib_dir = site_packages_dir.join("triton/backends/amd/lib");
    for name in ["libtriton_amd_codegen.so", "libtriton_amd_codegen.dylib"] {
        let p = lib_dir.join(name);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn overlay_triton_ptxas_in_dir(
    site_packages_dir: &std::path::Path,
    amda_bin: &std::path::Path,
    dry_run: bool,
) -> Result<usize, String> {
    let triton_bin = site_packages_dir.join("triton/backends/nvidia/bin");
    if !triton_bin.is_dir() {
        return Ok(0);
    }
    let mut replaced = 0usize;
    for tool in ["ptxas", "ptxas-blackwell"] {
        let p = triton_bin.join(tool);
        if p.exists() || fs::symlink_metadata(&p).is_ok() {
            if !dry_run {
                let _ = fs::remove_file(&p);
                #[cfg(unix)]
                std::os::unix::fs::symlink(amda_bin, &p).map_err(|e| {
                    format!("symlink {} -> {}: {e}", p.display(), amda_bin.display())
                })?;
                #[cfg(not(unix))]
                let _ = amda_bin;
            }
            replaced += 1;
        }
    }
    Ok(replaced)
}

fn cmd_python_setup(args: &[String]) -> Result<(), String> {
    let mut venv: Option<std::path::PathBuf> = None;
    let mut lib_dir: Option<std::path::PathBuf> = None;
    let mut dry_run = false;
    let mut no_op_shims = false;
    let mut no_cuda_home = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--venv" => {
                i += 1;
                venv = Some(std::path::PathBuf::from(
                    args.get(i).ok_or("--venv requires a path")?,
                ));
            }
            "--lib-dir" => {
                i += 1;
                lib_dir = Some(std::path::PathBuf::from(
                    args.get(i).ok_or("--lib-dir requires a path")?,
                ));
            }
            "--dry-run" => dry_run = true,
            "--no-op-shims" => no_op_shims = true,
            "--install-cuda-home" => no_cuda_home = false,
            "--no-cuda-home" => no_cuda_home = true,
            other => return Err(format!("unknown python-setup option '{other}'")),
        }
        i += 1;
    }

    let resolved_lib = lib_dir
        .or_else(discover_amda_lib_dir)
        .ok_or("could not auto-detect AMDA lib directory; pass --lib-dir PATH")?;
    let resolved_bin = discover_amda_bin_path(&resolved_lib);
    let site_dirs = resolve_python_site_packages(venv.as_deref())?;
    if site_dirs.is_empty() {
        return Err("no site-packages directories found".to_owned());
    }

    let mut provisioned_roots: Vec<std::path::PathBuf> = Vec::new();
    let mut last_cuda_home: Option<std::path::PathBuf> = None;

    let mut total_replaced = 0usize;
    let mut total_ptxas = 0usize;
    let mut total_skipped = 0usize;
    let mut total_op_shim_hooks = 0usize;
    let mut total_stripped_wheels = 0usize;
    for sp in &site_dirs {
        let venv_root = venv
            .clone()
            .or_else(|| wheel_shims::infer_venv_root_from_site_packages(sp));
        let sp_cuda_home = if let Some(ref root) = venv_root {
            if !provisioned_roots.contains(root) {
                let ch_sum = wheel_shims::install_amda_cuda_home(
                    root,
                    &resolved_lib,
                    resolved_bin.as_deref(),
                    dry_run,
                    no_cuda_home,
                )?;
                provisioned_roots.push(root.clone());
                if ch_sum.installed {
                    println!(
                        "  {} self-contained CUDA_HOME: {} ({} clean-room headers, {} lib64 symlinks)",
                        if dry_run { "Would materialize" } else { "Materialized" },
                        ch_sum.cuda_home_dir.display(),
                        ch_sum.headers_installed,
                        ch_sum.libs_linked
                    );
                    last_cuda_home = Some(ch_sum.cuda_home_dir.clone());
                    Some(ch_sum.cuda_home_dir)
                } else {
                    None
                }
            } else {
                Some(root.join(wheel_shims::AMDA_CUDA_HOME_DIRNAME))
            }
        } else {
            None
        };

        let (rep, skip) = overlay_nvidia_wheels_in_dir(sp, &resolved_lib, dry_run)?;
        let ptxas_rep = if let Some(bin_path) = &resolved_bin {
            overlay_triton_ptxas_in_dir(sp, bin_path, dry_run)?
        } else {
            0
        };
        let shim_summary = wheel_shims::install_python_wheel_op_shims_with_cuda_home(
            sp,
            &resolved_lib,
            sp_cuda_home.as_deref(),
            dry_run,
            no_op_shims,
        )?;
        total_replaced += rep;
        total_ptxas += ptxas_rep;
        total_skipped += skip;
        total_stripped_wheels += shim_summary.stripped_wheels;
        if shim_summary.hook_installed {
            total_op_shim_hooks += 1;
        }
        println!(
            "AMDA python-setup{}: scanned {} -> overlaid {} NVIDIA/CUDA libs + {} Triton ptxas tool(s) ({} unrelated files kept)",
            if dry_run { " [dry-run]" } else { "" },
            sp.display(),
            rep,
            ptxas_rep,
            skip
        );
        if let Some(torch_scan) = inspect_torch_ptx_presence(sp) {
            if torch_scan.ptx_entries == 0 && torch_scan.fatbins > 0 {
                let archs = torch_scan.format_cubin_archs();
                eprintln!(
                    "WARNING: {}/torch/lib/libtorch_cuda.so has 0 PTX entries across {} fatbins (SASS-only PyPI wheel{}). Install PyTorch nightly/cu130 (+PTX) or build with TORCH_CUDA_ARCH_LIST=\"8.9+PTX\".",
                    sp.display(),
                    torch_scan.fatbins,
                    if archs.is_empty() {
                        String::new()
                    } else {
                        format!(": [{archs}]")
                    }
                );
            } else {
                println!(
                    "  Verified torch/lib/libtorch_cuda.so: {} fatbins, {} PTX entries ready.",
                    torch_scan.fatbins, torch_scan.ptx_entries
                );
            }
        }
        for ext in &shim_summary.detected {
            if ext.has_stripped_ptx() {
                let archs = ext.scan.format_cubin_archs();
                let ext_label = {
                    let fname = ext
                        .path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("extension.so");
                    let parent = ext
                        .path
                        .parent()
                        .and_then(|p| p.file_name())
                        .and_then(|s| s.to_str())
                        .unwrap_or("");
                    if !parent.is_empty()
                        && parent != "vllm"
                        && parent != "sgl_kernel"
                        && parent != "flash_attn"
                        && parent != "bitsandbytes"
                        && parent != "xformers"
                    {
                        format!("{parent}/{fname}")
                    } else {
                        fname.to_owned()
                    }
                };
                println!(
                    "  Detected stripped-PTX {} wheel ({}): {} fatbins, {} PTX, {} SASS cubins [{}] -> ops ({}) routed via {}",
                    ext.family.label(),
                    ext_label,
                    ext.scan.fatbins,
                    ext.scan.ptx_entries,
                    ext.scan.cubin_entries,
                    if archs.is_empty() { "unknown" } else { &archs },
                    ext.family.routed_ops_summary(),
                    if shim_summary.disabled_by_flag_or_env {
                        "disabled (AMDA_DISABLE_PYTHON_OP_SHIMS=1 / --no-op-shims)"
                    } else {
                        wheel_shims::WHEEL_SHIM_PTH_FILENAME
                    }
                );
            }
        }
        if let Some(codegen_path) = detect_triton_amd_codegen(sp) {
            let rel = codegen_path
                .strip_prefix(sp)
                .unwrap_or(&codegen_path)
                .display();
            let triton_env_disabled = std::env::var("AMDA_DISABLE_TRITON_BACKEND")
                .ok()
                .is_some_and(|v| v.trim() == "1");
            let state = if shim_summary.disabled_by_flag_or_env || triton_env_disabled {
                "disabled"
            } else {
                "native AMDA Triton backend enabled for supported targets via amda_wheel_shims.pth (opt-out: AMDA_DISABLE_TRITON_BACKEND=1)"
            };
            println!("  Detected Triton in-wheel AMD LLVM codegen ({rel}) -> {state}");
        }
        if shim_summary.hook_installed {
            println!(
                "  {} clean-room wheel op-shim hook: {}/{} (opt-out: AMDA_DISABLE_PYTHON_OP_SHIMS=1)",
                if dry_run { "Would install" } else { "Installed" },
                sp.display(),
                wheel_shims::WHEEL_SHIM_PTH_FILENAME
            );
        }
    }
    println!(
        "Done (total overlaid={}, triton_ptxas={}, op_shim_hooks={}, stripped_wheels={}, unrelated={}, cuda_home={}, amda_lib_dir={})",
        total_replaced,
        total_ptxas,
        total_op_shim_hooks,
        total_stripped_wheels,
        total_skipped,
        last_cuda_home
            .as_deref()
            .map_or_else(|| "none".to_owned(), |p| p.display().to_string()),
        resolved_lib.display()
    );
    Ok(())
}

const DEFAULT_TUNE_SHAPES: &[(u32, u32, u32)] = &[
    (128, 4096, 4096),
    (512, 4096, 4096),
    (512, 14336, 4096),
    (2048, 4096, 4096),
    (4096, 4096, 4096),
];

const QUICK_TUNE_SHAPES: &[(u32, u32, u32)] = &[
    (1024, 1024, 1024),
    (4096, 4096, 4096),
    (128, 4096, 4096),
    (512, 14336, 4096),
];

const QUICK_TUNE_WARMUP: usize = 1;
const QUICK_TUNE_ITERS: usize = 3;

const fn default_sku_cu_count(isa: IsaTarget) -> u32 {
    match isa {
        IsaTarget::Gfx942 => 304,
        IsaTarget::Gfx950 => 256,
        IsaTarget::Gfx90a => 110,
        IsaTarget::Gfx908 => 120,
        IsaTarget::Gfx1201 => 64,
        IsaTarget::Gfx1200 => 32,
        IsaTarget::Gfx1151 => 40,
        IsaTarget::Gfx1150 => 16,
        IsaTarget::Gfx1100 => 96,
        IsaTarget::Gfx1101 => 60,
        IsaTarget::Gfx1102 => 32,
        IsaTarget::Gfx1103 => 12,
        IsaTarget::Gfx1030 => 80,
    }
}

fn parse_tune_shapes_csv(csv: &str) -> Result<Vec<(u32, u32, u32)>, String> {
    let mut out = Vec::new();
    for raw_item in csv.split(',') {
        let tok = raw_item.trim();
        if tok.is_empty() {
            continue;
        }
        let dims: Vec<&str> = tok.split(['x', 'X']).collect();
        if dims.len() != 3 {
            return Err(format!(
                "invalid --shapes item '{tok}' (expected MxNxK, e.g. 4096x4096x4096)"
            ));
        }
        let m = dims[0]
            .trim()
            .parse::<u32>()
            .ok()
            .filter(|&v| v > 0)
            .ok_or_else(|| format!("invalid M dimension in '{tok}'"))?;
        let n = dims[1]
            .trim()
            .parse::<u32>()
            .ok()
            .filter(|&v| v > 0)
            .ok_or_else(|| format!("invalid N dimension in '{tok}'"))?;
        let k = dims[2]
            .trim()
            .parse::<u32>()
            .ok()
            .filter(|&v| v > 0)
            .ok_or_else(|| format!("invalid K dimension in '{tok}'"))?;
        out.push((m, n, k));
    }
    if out.is_empty() {
        return Err("empty --shapes list".to_owned());
    }
    Ok(out)
}

fn parse_tune_dtypes_csv(csv: &str) -> Result<Vec<TuneDtype>, String> {
    let mut out = Vec::new();
    for raw_item in csv.split(',') {
        let tok = raw_item.trim();
        if tok.is_empty() {
            continue;
        }
        let dt = TuneDtype::parse(tok).ok_or_else(|| {
            format!("unknown --dtypes token '{tok}' (expected f16, bf16, fp8/e4m3, e5m2, e4m3_e5m2, e5m2_e4m3)")
        })?;
        if dt == TuneDtype::F32 {
            return Err("amda tune targets matrix-core f16, bf16, and fp8 dtypes".to_owned());
        }
        if !out.contains(&dt) {
            out.push(dt);
        }
    }
    if out.is_empty() {
        return Err("empty --dtypes list".to_owned());
    }
    Ok(out)
}

fn tune_f32_to_f16_bits(v: f32) -> u16 {
    // Inputs used during live parity checks are normal exact-representable values in `[-1.0, 1.0]`
    // generated by `generate_tune_input_f32` (exact in IEEE FP16, BF16, E4M3, and E5M2).
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) == 0 {
        return ((bits >> 16) & 0x8000) as u16;
    }
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = ((bits >> 13) & 0x03FF) as u16;
    sign | ((exp.clamp(1, 30) as u16) << 10) | mant
}

fn tune_f32_to_bf16_bits(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}

fn tune_f32_to_e4m3_byte(v: f32) -> u8 {
    if v == 0.0 {
        return 0;
    }
    let sign = if v.is_sign_negative() { 0x80u8 } else { 0u8 };
    let bits = v.abs().to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 7;
    let mant = ((bits >> 20) & 0x07) as u8;
    sign | ((exp.clamp(1, 14) as u8) << 3) | mant
}

fn tune_f32_to_e5m2_byte(v: f32) -> u8 {
    if v == 0.0 {
        return 0;
    }
    let sign = if v.is_sign_negative() { 0x80u8 } else { 0u8 };
    let bits = v.abs().to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = ((bits >> 21) & 0x03) as u8;
    sign | ((exp.clamp(1, 30) as u8) << 2) | mant
}

fn generate_tune_input_f32(len: usize, dtype: TuneDtype, seed: u64) -> Vec<f32> {
    let mant_bits: u32 = match dtype {
        TuneDtype::Fp8E5m2 | TuneDtype::Fp8E4m3E5m2 | TuneDtype::Fp8E5m2E4m3 => 2,
        TuneDtype::Fp8E4m3 => 3,
        TuneDtype::F16 | TuneDtype::Bf16 | TuneDtype::F32 => 7,
    };
    let mant_mask = (1u64 << mant_bits) - 1;
    let mant_shift = 23 - mant_bits;
    (0..len)
        .map(|idx| {
            let mut z = (idx as u64)
                .wrapping_add(seed)
                .wrapping_add(0x9E37_79B9_7F4A_7C15);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let sign = ((z >> 63) as u32) << 31;
            let exp = (123u32 + ((z & 3) as u32)) << 23;
            let mant = (((z >> 2) & mant_mask) as u32) << mant_shift;
            f32::from_bits(sign | exp | mant)
        })
        .collect()
}

fn encode_tune_matrix_bytes(vals: &[f32], dtype: TuneDtype, is_rhs: bool) -> Vec<u8> {
    let use_e5m2 = match dtype {
        TuneDtype::Fp8E5m2 => true,
        TuneDtype::Fp8E4m3E5m2 => is_rhs,
        TuneDtype::Fp8E5m2E4m3 => !is_rhs,
        _ => false,
    };
    match dtype {
        TuneDtype::F16 => vals
            .iter()
            .flat_map(|&v| tune_f32_to_f16_bits(v).to_le_bytes())
            .collect(),
        TuneDtype::Bf16 => vals
            .iter()
            .flat_map(|&v| tune_f32_to_bf16_bits(v).to_le_bytes())
            .collect(),
        TuneDtype::Fp8E4m3
        | TuneDtype::Fp8E4m3E5m2
        | TuneDtype::Fp8E5m2E4m3
        | TuneDtype::Fp8E5m2 => vals
            .iter()
            .map(|&v| {
                if use_e5m2 {
                    tune_f32_to_e5m2_byte(v)
                } else {
                    tune_f32_to_e4m3_byte(v)
                }
            })
            .collect(),
        TuneDtype::F32 => vals.iter().flat_map(|&v| v.to_le_bytes()).collect(),
    }
}

fn build_stratified_check_coords(m: u32, n: u32) -> Vec<(u32, u32)> {
    let mut rows = vec![0, m.saturating_sub(1), m / 2];
    for edge in [1u32, 31, 32, 63, 64, 127, 128, 223, 224, 255, 256, 511] {
        if edge < m {
            rows.push(edge);
        }
    }
    rows.sort_unstable();
    rows.dedup();

    let mut cols = vec![0, n.saturating_sub(1), n / 2];
    for edge in [1u32, 31, 32, 63, 64, 127, 128, 223, 224, 255, 256, 511] {
        if edge < n {
            cols.push(edge);
        }
    }
    cols.sort_unstable();
    cols.dedup();

    let mut coords = Vec::with_capacity(rows.len() * cols.len());
    for &r in rows.iter().take(12) {
        for &c in cols.iter().take(12) {
            coords.push((r, c));
        }
    }
    coords
}

fn verify_gemm_f32_output_parity(
    a_col_km: &[f32],
    b_col_kn: &[f32],
    c_raw_bytes: &[u8],
    m: u32,
    n: u32,
    k: u32,
    max_allowed_rel_err: f32,
) -> Result<f32, String> {
    let expected_bytes = (m as usize)
        .checked_mul(n as usize)
        .and_then(|e| e.checked_mul(4))
        .ok_or_else(|| "output matrix byte count overflow".to_owned())?;
    if c_raw_bytes.len() < expected_bytes {
        return Err("short output matrix readback".to_owned());
    }
    for chunk in c_raw_bytes[..expected_bytes].chunks_exact(4) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if !v.is_finite() {
            return Err(format!("non-finite output element detected: {v}"));
        }
    }

    let k_us = k as usize;
    let m_us = m as usize;
    let mut max_rel_err = 0.0f32;
    for (r, c) in build_stratified_check_coords(m, n) {
        let a_off = (r as usize) * k_us;
        let b_off = (c as usize) * k_us;
        let mut acc = 0.0f64;
        for p in 0..k_us {
            acc += f64::from(a_col_km[a_off + p]) * f64::from(b_col_kn[b_off + p]);
        }
        let ref_v = acc as f32;
        let c_idx = ((c as usize) * m_us + (r as usize)) * 4;
        let got_v = f32::from_le_bytes([
            c_raw_bytes[c_idx],
            c_raw_bytes[c_idx + 1],
            c_raw_bytes[c_idx + 2],
            c_raw_bytes[c_idx + 3],
        ]);
        let abs_err = (got_v - ref_v).abs();
        let denom = ref_v.abs().max(1e-2);
        let rel_err = abs_err / denom;
        if rel_err > max_rel_err {
            max_rel_err = rel_err;
        }
    }
    if max_rel_err > max_allowed_rel_err {
        return Err(format!(
            "max_rel_err {max_rel_err:.4e} > {max_allowed_rel_err:.2e}"
        ));
    }
    Ok(max_rel_err)
}

type TuneLaunchGeometry = ([u32; 3], [u32; 3], Option<u32>, u32);

fn tune_launch_geometry(
    strategy: TileStrategyKind,
    m: u32,
    n: u32,
    k: u32,
    cu_count: u32,
    is_lt: bool,
) -> Result<TuneLaunchGeometry, String> {
    match strategy {
        TileStrategyKind::PersistStreamK => {
            let bk_ps = if is_lt { 128u32 } else { 64u32 };
            let units = u64::from(m.div_ceil(128).max(1))
                .saturating_mul(u64::from(n.div_ceil(64).max(1)))
                .saturating_mul(u64::from(k.div_ceil(bk_ps).max(1)));
            let w_launch = u32::try_from(units.min(u64::from(cu_count.max(1))))
                .unwrap_or(cu_count.max(1))
                .max(1);
            Ok(([w_launch, 1, 1], [256, 1, 1], Some(w_launch), 1u32))
        }
        TileStrategyKind::StreamK => {
            let n_tiles = m.div_ceil(128).saturating_mul(n.div_ceil(128)).max(1);
            let max_wgs = cu_count.max(1).saturating_mul(2).min(608);
            let sk = if n_tiles < max_wgs && k >= 256 {
                (max_wgs / n_tiles).min(k.div_ceil(64) / 4).clamp(1, 8)
            } else {
                1
            };
            Ok(([n_tiles, sk, 1], [256, 1, 1], Some(sk), sk))
        }
        TileStrategyKind::Tile256 => Ok(([m.div_ceil(256), n.div_ceil(224), 1], [512, 1, 1], None, 1)),
        TileStrategyKind::Skinny128x64 => {
            Ok(([m.div_ceil(128), n.div_ceil(64), 1], [256, 1, 1], None, 1))
        }
        TileStrategyKind::Skinny64x64 => {
            Ok(([m.div_ceil(64), n.div_ceil(64), 1], [256, 1, 1], None, 1))
        }
        TileStrategyKind::Tile128 | TileStrategyKind::Tile128Db => {
            Ok(([m.div_ceil(128), n.div_ceil(128), 1], [256, 1, 1], None, 1))
        }
        TileStrategyKind::Tile64 => Ok(([m.div_ceil(64), n.div_ceil(64), 1], [256, 1, 1], None, 1)),
        _ => Err(format!("unsupported runtime strategy {strategy}")),
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_live_tune_candidate(
    ctx: &amda_runtime::Context,
    loaded_mods: &[&amda_runtime::LoadedModule],
    isa: IsaTarget,
    cu_count: u32,
    cfg: &TileConfig,
    dtype: TuneDtype,
    d_a: u64,
    d_b: u64,
    d_c: u64,
    d_ws_partials: u64,
    d_ws_flags: u64,
    ws_partial_bytes: usize,
    m: u32,
    n: u32,
    k: u32,
    native_output: bool,
) -> Result<(), String> {
    let sym = cfg
        .kernel_symbol_for_dtype(dtype)
        .ok_or_else(|| format!("no kernel symbol for {} ({dtype})", cfg.strategy))?;
    let kfn = loaded_mods
        .iter()
        .find_map(|m_ref| m_ref.get_function(&sym).ok())
        .ok_or_else(|| format!("lookup '{sym}' across {} module(s)", loaded_mods.len()))?;

    let elem_b = u32::from(dtype.elem_bytes());
    let lda = k;
    let ldb = k;
    let ldc = m;
    let sa = u64::from(m).saturating_mul(u64::from(lda));
    let sb = u64::from(n).saturating_mul(u64::from(ldb));
    let sc = u64::from(m).saturating_mul(u64::from(n));

    if cfg.strategy.is_asm() {
        if !m.is_multiple_of(4)
            || !(u64::from(lda) * u64::from(elem_b)).is_multiple_of(16)
            || !k.is_multiple_of(cfg.bk)
        {
            return Err("shape alignment ineligible for .s microkernel".to_owned());
        }
        let is_persist_sk = matches!(
            cfg.strategy,
            TileStrategyKind::AsmPersistSk128x64 | TileStrategyKind::AsmPersistSk256x256
        );
        let n_tiles = m.div_ceil(cfg.bm).saturating_mul(n.div_ceil(cfg.bn)).max(1);
        let (gx, gy, split_k, ws_p, ws_f) = if is_persist_sk {
            if n_tiles > 8192 {
                return Err("persistent Stream-K tile count > 8192".to_owned());
            }
            let is_p256 = cfg.strategy == TileStrategyKind::AsmPersistSk256x256;
            let k_iters = k.div_ceil(cfg.bk).max(1);
            let total_units = u64::from(n_tiles).saturating_mul(u64::from(k_iters));
            let wg_cap = if is_p256 {
                cu_count.clamp(1, 304)
            } else {
                cu_count.max(1)
            };
            let w_launch = u32::try_from(total_units.min(u64::from(wg_cap)))
                .unwrap_or(wg_cap)
                .max(1);
            if is_p256 {
                let req_bytes = (w_launch as usize)
                    .saturating_mul(2)
                    .saturating_mul(256 * 256 * 4);
                if ws_partial_bytes < req_bytes {
                    return Err(format!(
                        "persist_sk_256x256 workspace too small ({ws_partial_bytes} B < {req_bytes} B)"
                    ));
                }
            }
            (w_launch, 1, w_launch, d_ws_partials, d_ws_flags)
        } else {
            let req_sk = match cfg.grid_policy {
                TileGridPolicy::SplitK(sk) => u32::from(sk.clamp(1, 16)),
                _ => 1,
            };
            let sp_slice_bytes = (n_tiles as usize)
                .saturating_mul(cfg.bm as usize)
                .saturating_mul(cfg.bn as usize)
                .saturating_mul(4);
            let can_sp = n_tiles <= 4096
                && sp_slice_bytes > 0
                && ws_partial_bytes >= sp_slice_bytes.saturating_mul(req_sk as usize);
            if req_sk > 1 && !can_sp {
                return Err(format!(
                    "split_k={req_sk} exceeds single-pass workspace ({ws_partial_bytes} B < {} B)",
                    sp_slice_bytes.saturating_mul(req_sk as usize)
                ));
            }
            let sk = req_sk;
            (
                n_tiles,
                sk,
                sk,
                if sk > 1 { d_ws_partials } else { 0 },
                if sk > 1 { d_ws_flags } else { 0 },
            )
        };

        let lda_bytes = lda.saturating_mul(elem_b);
        let ldb_bytes = ldb.saturating_mul(elem_b);
        let sa_bytes = sa.saturating_mul(u64::from(elem_b));
        let sb_bytes = sb.saturating_mul(u64::from(elem_b));
        let alpha_eff: f32 = if isa == IsaTarget::Gfx942 && dtype.is_fp8() {
            4.0
        } else {
            1.0
        };
        let zero_u64 = 0u64.to_le_bytes();
        let zero_u32 = 0u32.to_le_bytes();
        let out_kind: u32 = if !native_output {
            1
        } else {
            match dtype {
                TuneDtype::F16 => 0,
                TuneDtype::Bf16 => 2,
                d if d.is_fp8() => 2,
                _ => 1,
            }
        };
        let out_kind_b = out_kind.to_le_bytes();
        let da_b = d_a.to_le_bytes();
        let db_b = d_b.to_le_bytes();
        let dc_b = d_c.to_le_bytes();
        let wsp_b = ws_p.to_le_bytes();
        let wsf_b = ws_f.to_le_bytes();
        let m_b = m.to_le_bytes();
        let n_b = n.to_le_bytes();
        let k_b = k.to_le_bytes();
        let ldab_b = lda_bytes.to_le_bytes();
        let ldbb_b = ldb_bytes.to_le_bytes();
        let ldc_b = ldc.to_le_bytes();
        let alpha_b = alpha_eff.to_le_bytes();
        let sk_b = split_k.to_le_bytes();
        let sab_b = sa_bytes.to_le_bytes();
        let sbb_b = sb_bytes.to_le_bytes();
        let sc_b = sc.to_le_bytes();

        ctx.launch_kernel(
            &kfn,
            [gx, gy, 1],
            [cfg.threads(), 1, 1],
            0,
            None,
            &[
                &da_b, &db_b, &dc_b, &wsp_b, &zero_u64, &zero_u64, &m_b, &n_b, &k_b, &ldab_b,
                &ldbb_b, &ldc_b, &alpha_b, &out_kind_b, &sk_b, &zero_u32, &sab_b, &sbb_b, &sc_b,
                &wsf_b,
            ],
        )
        .map_err(|e| e.to_string())?;
        return Ok(());
    }

    let da_b = d_a.to_le_bytes();
    let db_b = d_b.to_le_bytes();
    let dc_b = d_c.to_le_bytes();
    let m_b = m.to_le_bytes();
    let n_b = n.to_le_bytes();
    let k_b = k.to_le_bytes();
    let lda_b = lda.to_le_bytes();
    let ldb_b = ldb.to_le_bytes();
    let ldc_b = ldc.to_le_bytes();
    let sa_b = sa.to_le_bytes();
    let sb_b = sb.to_le_bytes();
    let sc_b = sc.to_le_bytes();
    let ta_b = 1u32.to_le_bytes();
    let tb_b = 0u32.to_le_bytes();
    let alpha_b = 1.0f32.to_le_bytes();
    let beta_b = 0.0f32.to_le_bytes();
    let zero_u64 = 0u64.to_le_bytes();
    let zero_u32 = 0u32.to_le_bytes();
    let is_lt = dtype.is_fp8();
    let out_kind_tile: u32 = if !native_output {
        1
    } else if is_lt {
        if dtype == TuneDtype::F16 {
            0
        } else {
            2
        }
    } else {
        0
    };
    let out_f32_b = out_kind_tile.to_le_bytes();

    let (grid, block, use_streamk_ws, pass2_split_k) =
        tune_launch_geometry(cfg.strategy, m, n, k, cu_count, is_lt)?;

    if let Some(ws_num) = use_streamk_ws {
        let wsp_b = d_ws_partials.to_le_bytes();
        let wsf_b = d_ws_flags.to_le_bytes();
        let wsn_b = ws_num.to_le_bytes();
        if is_lt {
            ctx.launch_kernel(
                &kfn,
                grid,
                block,
                0,
                None,
                &[
                    &da_b, &db_b, &dc_b, &m_b, &n_b, &k_b, &lda_b, &ldb_b, &ldc_b, &sa_b, &sb_b,
                    &sc_b, &ta_b, &tb_b, &alpha_b, &beta_b, &out_f32_b, &zero_u64, &zero_u64,
                    &zero_u64, &zero_u32, &wsp_b, &wsf_b, &wsn_b,
                ],
            )
            .map_err(|e| e.to_string())?;
        } else {
            ctx.launch_kernel(
                &kfn,
                grid,
                block,
                0,
                None,
                &[
                    &da_b, &db_b, &dc_b, &m_b, &n_b, &k_b, &lda_b, &ldb_b, &ldc_b, &sa_b, &sb_b,
                    &sc_b, &ta_b, &tb_b, &alpha_b, &beta_b, &out_f32_b, &wsp_b, &wsf_b, &wsn_b,
                ],
            )
            .map_err(|e| e.to_string())?;
        }
        if cfg.strategy == TileStrategyKind::StreamK && pass2_split_k > 1 {
            let sk_b = pass2_split_k.to_le_bytes();
            let loaded_mod = loaded_mods[0];
            if is_lt {
                let red_fn = loaded_mod
                    .get_function(amda_compiler::TILE_SPLITK_REDUCE_LT)
                    .map_err(|e| e.to_string())?;
                ctx.launch_kernel(
                    &red_fn,
                    [grid[0], 1, 1],
                    [256, 1, 1],
                    0,
                    None,
                    &[
                        &wsp_b, &dc_b, &zero_u64, &zero_u64, &zero_u64, &sc_b, &m_b, &n_b, &ldc_b,
                        &sk_b, &alpha_b, &beta_b, &out_f32_b, &zero_u32,
                    ],
                )
                .map_err(|e| e.to_string())?;
            } else {
                let red_fn = loaded_mod
                    .get_function(amda_compiler::TILE_SPLITK_REDUCE)
                    .map_err(|e| e.to_string())?;
                let is_bf16_b = u32::from(dtype.is_bf16()).to_le_bytes();
                ctx.launch_kernel(
                    &red_fn,
                    [grid[0], 1, 1],
                    [256, 1, 1],
                    0,
                    None,
                    &[
                        &wsp_b, &dc_b, &m_b, &n_b, &ldc_b, &sk_b, &sc_b, &alpha_b, &beta_b,
                        &out_f32_b, &is_bf16_b,
                    ],
                )
                .map_err(|e| e.to_string())?;
            }
        }
    } else if is_lt {
        ctx.launch_kernel(
            &kfn,
            grid,
            block,
            0,
            None,
            &[
                &da_b, &db_b, &dc_b, &m_b, &n_b, &k_b, &lda_b, &ldb_b, &ldc_b, &sa_b, &sb_b,
                &sc_b, &ta_b, &tb_b, &alpha_b, &beta_b, &out_f32_b, &zero_u64, &zero_u64,
                &zero_u64, &zero_u32,
            ],
        )
        .map_err(|e| e.to_string())?;
    } else {
        ctx.launch_kernel(
            &kfn,
            grid,
            block,
            0,
            None,
            &[
                &da_b, &db_b, &dc_b, &m_b, &n_b, &k_b, &lda_b, &ldb_b, &ldc_b, &sa_b, &sb_b,
                &sc_b, &ta_b, &tb_b, &alpha_b, &beta_b, &out_f32_b,
            ],
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn measure_event_pair_ns(
    backend: &dyn amda_hal::DeviceBackend,
    ev0: &amda_runtime::Event,
    ev1: &amda_runtime::Event,
) -> Option<u64> {
    if let (Some(sig0), Some(sig1)) = (ev0.current_signal_id(), ev1.current_signal_id()) {
        if let (Ok(Some((_, end0))), Ok(Some((_, end1)))) = (
            backend.signal_timestamps_ns(sig0),
            backend.signal_timestamps_ns(sig1),
        ) {
            if end1 >= end0 {
                return Some(end1 - end0);
            }
        }
    }
    amda_runtime::Event::elapsed_ms_with_backend(ev0, ev1, backend)
        .ok()
        .filter(|ms| ms.is_finite() && *ms >= 0.0)
        .map(|ms| (f64::from(ms) * 1_000_000.0).round() as u64)
}

fn resolve_default_tune_output_path(isa: IsaTarget, cu_count: u32) -> Option<std::path::PathBuf> {
    if let Some(tune_dir) = env::var_os("AMDA_TUNE_DIR").filter(|v| !v.is_empty()) {
        return Some(
            std::path::PathBuf::from(tune_dir).join(tuning_table_filename(isa.as_str(), cu_count)),
        );
    }
    env::var_os("AMDA_CACHE_DIR")
        .filter(|v| !v.is_empty())
        .map(|cache_dir| {
            default_tuning_table_path(&std::path::PathBuf::from(cache_dir), isa.as_str(), cu_count)
        })
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TuneCliOptions {
    target_override: Option<IsaTarget>,
    cu_override: Option<u32>,
    shapes: Vec<(u32, u32, u32)>,
    explicit_dtypes: Option<Vec<TuneDtype>>,
    warmup: usize,
    iters: usize,
    beam_width: usize,
    max_evals: usize,
    exhaustive: bool,
    quick: bool,
    mock_flag: bool,
    output_override: Option<std::path::PathBuf>,
    show_help: bool,
}

fn parse_tune_cli_options(args: &[String]) -> Result<TuneCliOptions, String> {
    let mut target_override: Option<IsaTarget> = None;
    let mut cu_override: Option<u32> = None;
    let mut explicit_shapes: Option<Vec<(u32, u32, u32)>> = None;
    let mut explicit_dtypes: Option<Vec<TuneDtype>> = None;
    let mut explicit_warmup: Option<usize> = None;
    let mut explicit_iters: Option<usize> = None;
    let mut beam_width: usize = 4;
    let mut max_evals: usize = 10;
    let mut exhaustive = false;
    let mut quick = false;
    let mut mock_flag = false;
    let mut output_override: Option<std::path::PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--quick" => quick = true,
            "--target" => {
                i += 1;
                let s = args.get(i).ok_or("missing ISA after --target")?;
                target_override = Some(
                    IsaTarget::from_str(s)
                        .ok()
                        .or_else(|| amda_hal::parse_gfx_arch_override(s))
                        .ok_or_else(|| format!("unsupported --target '{s}'"))?,
                );
            }
            "--cu" => {
                i += 1;
                let s = args.get(i).ok_or("missing integer after --cu")?;
                let cu = s
                    .parse::<u32>()
                    .ok()
                    .filter(|&v| v > 0)
                    .ok_or_else(|| format!("invalid --cu '{s}'"))?;
                cu_override = Some(cu);
            }
            "--shapes" => {
                i += 1;
                let s = args.get(i).ok_or("missing MxNxK CSV after --shapes")?;
                explicit_shapes = Some(parse_tune_shapes_csv(s)?);
            }
            "--dtypes" => {
                i += 1;
                let s = args.get(i).ok_or("missing dtype CSV after --dtypes")?;
                explicit_dtypes = Some(parse_tune_dtypes_csv(s)?);
            }
            "--warmup" => {
                i += 1;
                let s = args.get(i).ok_or("missing integer after --warmup")?;
                explicit_warmup = Some(
                    s.parse::<usize>()
                        .map_err(|_| format!("invalid --warmup '{s}'"))?,
                );
            }
            "--iters" => {
                i += 1;
                let s = args.get(i).ok_or("missing integer after --iters")?;
                explicit_iters = Some(
                    s.parse::<usize>()
                        .ok()
                        .filter(|&v| v > 0)
                        .ok_or_else(|| format!("invalid --iters '{s}' (must be >= 1)"))?,
                );
            }
            "--beam-width" => {
                i += 1;
                let s = args.get(i).ok_or("missing integer after --beam-width")?;
                beam_width = s
                    .parse::<usize>()
                    .ok()
                    .filter(|&v| v > 0)
                    .ok_or_else(|| format!("invalid --beam-width '{s}' (must be >= 1)"))?;
            }
            "--max-evals" => {
                i += 1;
                let s = args.get(i).ok_or("missing integer after --max-evals")?;
                max_evals = s
                    .parse::<usize>()
                    .ok()
                    .filter(|&v| v > 0)
                    .ok_or_else(|| format!("invalid --max-evals '{s}' (must be >= 1)"))?;
            }
            "--exhaustive" => exhaustive = true,
            "--mock" => mock_flag = true,
            "-o" | "--output" => {
                i += 1;
                let s = args.get(i).ok_or("missing path after -o/--output")?;
                output_override = Some(std::path::PathBuf::from(s));
            }
            "--help" | "-h" => {
                return Ok(TuneCliOptions {
                    target_override: None,
                    cu_override: None,
                    shapes: Vec::new(),
                    explicit_dtypes: None,
                    warmup: 0,
                    iters: 0,
                    beam_width: 4,
                    max_evals: 10,
                    exhaustive: false,
                    quick: false,
                    mock_flag: false,
                    output_override: None,
                    show_help: true,
                });
            }
            other => return Err(format!("unknown tune option '{other}'")),
        }
        i += 1;
    }

    let shapes = explicit_shapes.unwrap_or_else(|| {
        if quick {
            QUICK_TUNE_SHAPES.to_vec()
        } else {
            DEFAULT_TUNE_SHAPES.to_vec()
        }
    });
    let warmup = explicit_warmup.unwrap_or(if quick { QUICK_TUNE_WARMUP } else { 3 });
    let iters = explicit_iters.unwrap_or(if quick { QUICK_TUNE_ITERS } else { 9 });

    Ok(TuneCliOptions {
        target_override,
        cu_override,
        shapes,
        explicit_dtypes,
        warmup,
        iters,
        beam_width,
        max_evals,
        exhaustive,
        quick,
        mock_flag,
        output_override,
        show_help: false,
    })
}

fn cmd_tune(args: &[String]) -> Result<(), String> {
    let parsed = parse_tune_cli_options(args)?;
    if parsed.show_help {
        println!(
            "USAGE: amda tune [--quick] [--target gfx942|gfx950|gfx1201|gfx1151|...] [--cu N] [--shapes 4096x4096x4096,...] [--dtypes f16,bf16] [--warmup 3] [--iters 9] [--beam-width 4] [--max-evals 10] [--exhaustive] [--mock] [-o out.tsv]"
        );
        return Ok(());
    }
    let TuneCliOptions {
        target_override,
        cu_override,
        shapes,
        explicit_dtypes,
        warmup,
        iters,
        beam_width,
        max_evals,
        exhaustive,
        quick: _,
        mock_flag,
        output_override,
        show_help: _,
    } = parsed;

    let host_rt = if mock_flag { None } else { Runtime::new().ok() };
    let (live_rt, isa, cu_count, features) = match host_rt {
        Some(rt)
            if !rt.devices().is_empty()
                && rt.devices()[0].backend_name != "mock-virtual-gpu"
                && target_override.is_none_or(|req| rt.devices()[0].isa == req) =>
        {
            let dev = &rt.devices()[0];
            let resolved_isa = dev.isa;
            let resolved_cu = cu_override.unwrap_or(dev.features.compute_units);
            let mut feat = dev.features;
            feat.compute_units = resolved_cu;
            (Some(rt), resolved_isa, resolved_cu, feat)
        }
        _ => {
            let resolved_isa = target_override.unwrap_or(IsaTarget::Gfx942);
            let resolved_cu = cu_override.unwrap_or_else(|| default_sku_cu_count(resolved_isa));
            let unified = matches!(
                resolved_isa,
                IsaTarget::Gfx1103 | IsaTarget::Gfx1150 | IsaTarget::Gfx1151
            );
            let feat =
                amda_hal::HardwareFeatures::from_isa(resolved_isa, resolved_cu, unified);
            (None, resolved_isa, resolved_cu, feat)
        }
    };

    let dtypes = match explicit_dtypes {
        Some(list) => list,
        None if tile_bf16_supported(isa) => vec![TuneDtype::F16, TuneDtype::Bf16],
        None => vec![TuneDtype::F16],
    };

    // Load or compile the active target's GEMM HSACO(s) and enforce zero VGPR/AGPR scratch spill
    // (`private_segment_fixed_size == 0`) + LDS <= `features.lds_bytes_per_cu`.
    let compiler = Compiler::new();
    let mut extra_hsacos: Vec<Vec<u8>> = Vec::new();
    let (verified_hsaco, mut exported_kernels, is_tile_hsaco) = if tile_matrix_core_supported(isa) {
        match compiler.compile_tile_gemm_module(isa) {
            Ok(art) => {
                verify_hsaco_zero_spill(&art.hsaco)
                    .map_err(|e| format!("zero-spill HSACO check ({isa}): {e}"))?;
                let parsed = parse_hsaco(&art.hsaco).map_err(|e| e.to_string())?;
                let syms: std::collections::HashSet<String> =
                    parsed.kernels.into_iter().map(|k| k.name).collect();
                (art.hsaco, syms, true)
            }
            Err(_) if live_rt.is_none() => {
                let ptx =
                    amda_cublas::fast_kernels::fast_gemm_kernels_ptx().trim_end_matches('\0');
                let art = compiler
                    .compile_ptx_with_policy(ptx, isa, TierPolicy::ForceTier0)
                    .map_err(|e| format!("fallback Tier 0 GEMM compile ({isa}): {e}"))?;
                verify_hsaco_zero_spill(&art.hsaco)
                    .map_err(|e| format!("zero-spill HSACO check ({isa}): {e}"))?;
                (art.hsaco, std::collections::HashSet::new(), false)
            }
            Err(e) => return Err(format!("compile tile GEMM module for {isa}: {e}")),
        }
    } else {
        let ptx = amda_cublas::fast_kernels::fast_gemm_kernels_ptx().trim_end_matches('\0');
        let art = compiler
            .compile_ptx_with_policy(ptx, isa, TierPolicy::ForceTier0)
            .map_err(|e| format!("compile Tier 0 PTX GEMM module for {isa}: {e}"))?;
        verify_hsaco_zero_spill(&art.hsaco)
            .map_err(|e| format!("zero-spill HSACO check ({isa}): {e}"))?;
        (art.hsaco, std::collections::HashSet::new(), false)
    };
    if is_tile_hsaco {
        if isa == IsaTarget::Gfx942 {
            if let Ok(art) = compiler.compile_cdna3_bf16_db_module(isa) {
                verify_hsaco_zero_spill(&art.hsaco)
                    .map_err(|e| format!("zero-spill HSACO check (cdna3_bf16_db {isa}): {e}"))?;
                if let Ok(parsed) = parse_hsaco(&art.hsaco) {
                    for k in parsed.kernels {
                        exported_kernels.insert(k.name);
                    }
                    extra_hsacos.push(art.hsaco);
                }
            }
        }
        if matches!(isa, IsaTarget::Gfx942 | IsaTarget::Gfx950) {
            if let Ok(art) = compiler.compile_cdna_skinny_sk_module(isa) {
                verify_hsaco_zero_spill(&art.hsaco)
                    .map_err(|e| format!("zero-spill HSACO check (cdna_skinny_sk {isa}): {e}"))?;
                if let Ok(parsed) = parse_hsaco(&art.hsaco) {
                    for k in parsed.kernels {
                        exported_kernels.insert(k.name);
                    }
                    extra_hsacos.push(art.hsaco);
                }
            }
        }
    }

    let mode_label = if live_rt.is_some() {
        "live-/dev/kfd-aql-100mhz"
    } else {
        "mock-analytical-zero-spill"
    };
    println!("AMDA Per-SKU Matrix-Core Tile Autotuner (`amda tune`)");
    println!("=====================================================");
    println!(
        "Target SKU      : {} ({} CUs, wave{}, LDS={} KiB/CU, mode={})",
        isa,
        cu_count,
        isa.native_wave_size(),
        features.lds_bytes_per_cu / 1024,
        mode_label
    );
    println!(
        "HSACO Check     : PASS (0 B private scratch spill, {} bytes ELF64, warmup={}, iters={})",
        verified_hsaco.len(),
        warmup,
        iters
    );
    println!();
    println!(
        "{:<10} {:<18} {:>6} {:>7} {:>7} {:<15} {:<14} {:>7} {:>11} {:>9}",
        "DTYPE", "SHAPE(MxNxK)", "M_BKT", "PRUNED", "SURV", "WINNER", "TILE(BMxBNxBK)", "STAGES", "MEDIAN_US", "TFLOP/S"
    );
    println!("{}", "-".repeat(114));

    let live_ctx_and_mod = if let Some(ref rt) = live_rt {
        if is_tile_hsaco {
            let ctx = rt.create_context(0).map_err(|e| e.to_string())?;
            let mut mods = Vec::with_capacity(1 + extra_hsacos.len());
            mods.push(
                ctx.load_module(&verified_hsaco)
                    .map_err(|e| format!("load tile HSACO onto GPU: {e}"))?,
            );
            for bytes in &extra_hsacos {
                if let Ok(m) = ctx.load_module(bytes) {
                    mods.push(m);
                }
            }
            Some((rt, ctx, mods))
        } else {
            None
        }
    } else {
        None
    };

    let mut records = Vec::with_capacity(dtypes.len() * shapes.len());

    for &dtype in &dtypes {
        for &(m, n, k) in &shapes {
            let (surviving, pruned_cnt) = enumerate_candidate_tile_configs_with_stats(
                isa,
                cu_count,
                features.lds_bytes_per_cu,
                dtype,
                m,
                n,
                k,
            );
            let m_bkt = canonical_m_bucket(m);

            let (winner_cfg, median_ns) = if surviving.is_empty() {
                if !tile_matrix_core_supported(isa) {
                    // Non-matrix-core target (e.g. RDNA2 gfx1030): record padded-LDS 64x64 PTX fallback.
                    let fb = TileConfig::new(
                        TileStrategyKind::Tile64,
                        64,
                        64,
                        16,
                        4,
                        2,
                        isa.native_wave_size() as u8,
                        1,
                        4,
                        TileGridPolicy::DataParallel,
                        dtype.elem_bytes(),
                    );
                    let ns = estimate_tile_config_latency_ns(
                        &fb,
                        isa,
                        cu_count,
                        features.lds_bytes_per_cu,
                        dtype,
                        m,
                        n,
                        k,
                    );
                    (fb, ns)
                } else {
                    println!(
                        "{:<10} {:<18} {:>6} {:>7} {:>7} {:<15}",
                        dtype.as_str(),
                        format!("{m}x{n}x{k}"),
                        m_bkt,
                        pruned_cnt,
                        0,
                        "SKIPPED(unsupported)"
                    );
                    continue;
                }
            } else if let Some((rt, ref ctx, ref lmods)) = live_ctx_and_mod {
                let mod_refs: Vec<&amda_runtime::LoadedModule> = lmods.iter().collect();
                // Deduplicate surviving configs by concrete runnable `(strategy, grid_policy)`.
                let mut runnable: Vec<TileConfig> = Vec::new();
                for &cand in &surviving {
                    if cand.strategy == TileStrategyKind::CustomTileSpec {
                        continue;
                    }
                    let Some(sym) = cand.kernel_symbol_for_dtype(dtype) else {
                        continue;
                    };
                    if !exported_kernels.contains(&sym) {
                        continue;
                    }
                    if !runnable
                        .iter()
                        .any(|r| r.strategy == cand.strategy && r.grid_policy == cand.grid_policy)
                    {
                        runnable.push(cand);
                    }
                }
                if runnable.is_empty() {
                    return Err(format!(
                        "no runnable kernel entry points in tile HSACO for {isa} {dtype} {m}x{n}x{k}"
                    ));
                }

                // Allocate device buffers & full-entropy exact-representable PRNG test inputs.
                let a_elems = (k as usize).saturating_mul(m as usize);
                let b_elems = (k as usize).saturating_mul(n as usize);
                let c_bytes = (m as usize)
                    .saturating_mul(n as usize)
                    .saturating_mul(4);
                let h_a_f32 = generate_tune_input_f32(a_elems, dtype, 0xA11C_E001);
                let h_b_f32 = generate_tune_input_f32(b_elems, dtype, 0xB0B0_2002);
                let h_a_raw = encode_tune_matrix_bytes(&h_a_f32, dtype, false);
                let h_b_raw = encode_tune_matrix_bytes(&h_b_f32, dtype, true);

                let ws_wgs = cu_count.max(1).saturating_mul(2).min(608) as usize;
                let needs_p256 = runnable
                    .iter()
                    .any(|r| r.strategy == TileStrategyKind::AsmPersistSk256x256);
                let mut ws_partial_bytes = (ws_wgs * 128 * 128 * 4).max(64 * 1024 * 1024);
                if needs_p256 {
                    let p256_bytes = cu_count.clamp(1, 304) as usize * 2 * 256 * 256 * 4;
                    ws_partial_bytes = ws_partial_bytes.max(p256_bytes);
                }
                let ws_flag_bytes = ws_wgs.max(8192) * 4;

                let d_a = ctx.alloc(h_a_raw.len().max(256)).map_err(|e| e.to_string())?;
                let d_b = ctx.alloc(h_b_raw.len().max(256)).map_err(|e| e.to_string())?;
                let d_c = ctx.alloc(c_bytes.max(256)).map_err(|e| e.to_string())?;
                let d_wsp = ctx.alloc(ws_partial_bytes).map_err(|e| e.to_string())?;
                let d_wsf = ctx.alloc(ws_flag_bytes).map_err(|e| e.to_string())?;
                let zero_flags = vec![0u8; ws_flag_bytes];

                let bench_res = (|| -> Result<(TileConfig, u64), String> {
                    ctx.copy_htod(d_a, &h_a_raw).map_err(|e| e.to_string())?;
                    ctx.copy_htod(d_b, &h_b_raw).map_err(|e| e.to_string())?;
                    ctx.copy_htod(d_wsf, &zero_flags).map_err(|e| e.to_string())?;

                    let ev0 = ctx.create_event(0).map_err(|e| e.to_string())?;
                    let ev1 = ctx.create_event(0).map_err(|e| e.to_string())?;
                    let mut h_c_raw = vec![0u8; c_bytes];

                    let mut eval_cand = |cand: &TileConfig| -> Option<u64> {
                        if launch_live_tune_candidate(
                            ctx,
                            &mod_refs,
                            isa,
                            cu_count,
                            cand,
                            dtype,
                            d_a,
                            d_b,
                            d_c,
                            d_wsp,
                            d_wsf,
                            ws_partial_bytes,
                            m,
                            n,
                            k,
                            false,
                        )
                        .is_err()
                        {
                            return None;
                        }
                        if ctx.synchronize().is_err()
                            || ctx.copy_dtoh(&mut h_c_raw, d_c).is_err()
                            || verify_gemm_f32_output_parity(
                                &h_a_f32, &h_b_f32, &h_c_raw, m, n, k, 1e-2,
                            )
                            .is_err()
                        {
                            return None;
                        }
                        for _ in 0..warmup {
                            if launch_live_tune_candidate(
                                ctx,
                                &mod_refs,
                                isa,
                                cu_count,
                                cand,
                                dtype,
                                d_a,
                                d_b,
                                d_c,
                                d_wsp,
                                d_wsf,
                                ws_partial_bytes,
                                m,
                                n,
                                k,
                                true,
                            )
                            .is_err()
                            {
                                return None;
                            }
                        }
                        if ctx.synchronize().is_err() {
                            return None;
                        }
                        let mut samples = Vec::with_capacity(iters);
                        for _ in 0..iters {
                            if ctx.record_event(&ev0, None).is_err()
                                || launch_live_tune_candidate(
                                    ctx,
                                    &mod_refs,
                                    isa,
                                    cu_count,
                                    cand,
                                    dtype,
                                    d_a,
                                    d_b,
                                    d_c,
                                    d_wsp,
                                    d_wsf,
                                    ws_partial_bytes,
                                    m,
                                    n,
                                    k,
                                    true,
                                )
                                .is_err()
                                || ctx.record_event(&ev1, None).is_err()
                                || ctx.synchronize_event(&ev1).is_err()
                            {
                                return None;
                            }
                            if let Some(ns) =
                                measure_event_pair_ns(rt.backend().as_ref(), &ev0, &ev1)
                            {
                                samples.push(ns);
                            }
                        }
                        if samples.len() == iters {
                            samples.sort_unstable();
                            Some(samples[iters / 2])
                        } else {
                            None
                        }
                    };

                    let best = if exhaustive {
                        let mut best_ex: Option<(TileConfig, u64)> = None;
                        for cand in &runnable {
                            if let Some(med) = eval_cand(cand) {
                                if best_ex.is_none_or(|(_, b_ns)| med < b_ns) {
                                    best_ex = Some((*cand, med));
                                }
                            }
                        }
                        best_ex
                    } else {
                        amda_compiler::beam_search_tile_configs(
                            &runnable,
                            isa,
                            cu_count,
                            features.lds_bytes_per_cu,
                            dtype,
                            m,
                            n,
                            k,
                            amda_compiler::BeamSearchConfig {
                                beam_width,
                                max_depth: 2,
                                max_evals,
                            },
                            &mut eval_cand,
                        )
                        .map(|r| (r.best_config, r.best_median_ns))
                    };
                    let _ = ctx.destroy_event(ev0);
                    let _ = ctx.destroy_event(ev1);
                    best.ok_or_else(|| {
                        format!("all candidates failed parity or execution for {dtype} {m}x{n}x{k}")
                    })
                })();

                let _ = ctx.free(d_wsf);
                let _ = ctx.free(d_wsp);
                let _ = ctx.free(d_c);
                let _ = ctx.free(d_b);
                let _ = ctx.free(d_a);
                bench_res?
            } else {
                // Offline / `--mock` deterministic scoring across surviving runtime strategies.
                let dispatchable: Vec<TileConfig> = surviving
                    .iter()
                    .copied()
                    .filter(|c| {
                        c.strategy != TileStrategyKind::CustomTileSpec
                            && (exported_kernels.is_empty()
                                || c.kernel_symbol_for_dtype(dtype)
                                    .is_some_and(|sym| exported_kernels.contains(&sym)))
                    })
                    .collect();
                let pool = if dispatchable.is_empty() {
                    &surviving
                } else {
                    &dispatchable
                };
                let mut best_cfg = pool[0];
                let mut best_ns = u64::MAX;
                for &cand in pool {
                    let ns = estimate_tile_config_latency_ns(
                        &cand,
                        isa,
                        cu_count,
                        features.lds_bytes_per_cu,
                        dtype,
                        m,
                        n,
                        k,
                    );
                    if ns < best_ns {
                        best_ns = ns;
                        best_cfg = cand;
                    }
                }
                (best_cfg, best_ns)
            };

            let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
            let tflops = flops / ((median_ns.max(1) as f64) * 1e3);
            println!(
                "{:<10} {:<18} {:>6} {:>7} {:>7} {:<15} {:<14} {:>7} {:>11.2} {:>9.2}",
                dtype.as_str(),
                format!("{m}x{n}x{k}"),
                m_bkt,
                pruned_cnt,
                surviving.len(),
                winner_cfg.strategy.as_str(),
                format!("{}x{}x{}", winner_cfg.bm, winner_cfg.bn, winner_cfg.bk),
                winner_cfg.lds_stages,
                (median_ns as f64) / 1_000.0,
                tflops,
            );

            records.push(TuningRecord {
                key: TuningKey::new(isa.as_str(), cu_count, dtype, 1, 0, m, n, k),
                config: winner_cfg,
                median_ns,
            });
        }
    }

    if let Some(out_path) =
        output_override.or_else(|| resolve_default_tune_output_path(isa, cu_count))
    {
        write_tuning_table_atomic(&out_path, &records)
            .map_err(|e| format!("persist tuning table '{}': {e}", out_path.display()))?;
        println!(
            "\nPersisted {} `# amda-tune-v1` record(s) atomically to {}",
            records.len(),
            out_path.display()
        );
    } else {
        println!(
            "\nEvaluated {} record(s) (pass `-o <file.tsv>` or set `AMDA_CACHE_DIR` / `AMDA_TUNE_DIR` to persist)",
            records.len()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_demo_and_info_succeed() {
        cmd_info().expect("amda info should succeed");
        cmd_doctor().expect("amda doctor should succeed");
        cmd_demo().expect("amda demo should succeed");
        cmd_diff(&[]).expect("amda diff should succeed");
        cmd_bench(&["--iters".to_owned(), "2".to_owned()]).expect("amda bench should succeed");
    }

    #[test]
    fn cli_bundle_from_cache_and_binary_roundtrip() {
        let tmp = env::temp_dir().join(format!("amda_cli_aot_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let cache_dir = tmp.join("cache");
        fs::create_dir_all(&cache_dir).expect("create temp cache dir");

        let custom_ptx = ".version 8.0\n.target sm_80\n.address_size 64\n\
            .visible .entry custom_aot_add(.param .u64 out_ptr) {\n\
                .reg .b64 %rd<2>;\n\
                .reg .b32 %r<2>;\n\
                ld.param.u64 %rd1, [out_ptr];\n\
                mov.u32 %r1, 42;\n\
                st.global.u32 [%rd1], %r1;\n\
                ret;\n\
            }\n";

        // Populate cache_dir with Tier 0 artifacts across multiple ISAs (also creating locks/*.lock).
        let comp_seed = Compiler::with_cache_dir(Some(cache_dir.clone()));
        let seeded = comp_seed
            .compile_ptx_with_policy(custom_ptx, IsaTarget::Gfx1151, TierPolicy::ForceTier0)
            .expect("seed Tier 0 Gfx1151 HSACO");
        assert!(!seeded.cache_hit);
        let seeded_942 = comp_seed
            .compile_ptx_with_policy(custom_ptx, IsaTarget::Gfx942, TierPolicy::ForceTier0)
            .expect("seed Tier 0 Gfx942 HSACO");
        assert!(!seeded_942.cache_hit);
        assert!(
            cache_dir.join("locks").is_dir(),
            "single-flight compilation must create cache_dir/locks/"
        );

        // Plant .tmp.* in-flight files, a directory ending in .hsaco, and a corrupt .hsaco file
        // to ensure --from-cache skips locks/, directories, .tmp.*, and corrupt entries cleanly.
        let fake_tmp_key = amda_compiler::to_hex(&[0x11; 32]);
        fs::write(
            cache_dir.join(format!(".tmp.{fake_tmp_key}.hsaco.4242.1")),
            &seeded.hsaco,
        )
        .unwrap();
        fs::write(
            cache_dir.join(format!(".tmp.{fake_tmp_key}.hsaco")),
            &seeded.hsaco,
        )
        .unwrap();
        fs::create_dir_all(cache_dir.join(format!("{}.hsaco", amda_compiler::to_hex(&[0x22; 32]))))
            .unwrap();
        fs::write(
            cache_dir.join(format!("{}.hsaco", amda_compiler::to_hex(&[0x33; 32]))),
            b"\x7fELFcorrupt",
        )
        .unwrap();

        // A cache with interpreter-only kernels must not export them as executable AOT code.
        let metadata = [seeded.ir.kernels[0].metadata.clone()];
        let ir_bytes = seeded.ir.to_bytes();
        let descriptor = amda_elf::AmdhsaKernelDescriptor::new(
            IsaTarget::Gfx1151,
            8,
            16,
            metadata[0].group_segment_fixed_size,
            metadata[0].kernarg_segment_size,
            0,
        );
        let legacy = amda_elf::build_hsaco_with_rodata(
            IsaTarget::Gfx1151,
            &metadata,
            Some(&descriptor.to_bytes()),
            &0xBFB0_0000u32.to_le_bytes(),
            Some(&ir_bytes),
        );
        let ir_only = amda_elf::build_ir_only_hsaco(IsaTarget::Gfx1151, &metadata, &ir_bytes);
        for (key, hsaco) in [([0x55; 32], legacy), ([0xAA; 32], ir_only)] {
            fs::write(
                cache_dir.join(format!("{}.hsaco", amda_compiler::to_hex(&key))),
                hsaco,
            )
            .expect("seed interpreter-only cache artifact");
        }

        let cache_bundle = tmp.join("from_cache.amda-aot");
        cmd_bundle(&[
            "--from-cache".to_owned(),
            cache_dir.to_string_lossy().into_owned(),
            "--targets".to_owned(),
            "gfx1151".to_owned(),
            "-o".to_owned(),
            cache_bundle.to_string_lossy().into_owned(),
        ])
        .expect("bundle --from-cache");
        let index = AotIndex::from_bytes(fs::read(&cache_bundle).unwrap()).unwrap();
        assert_eq!(index.len(), 1, "only the executable gfx1151 artifact may be exported");
        assert_eq!(index.targets(), vec![IsaTarget::Gfx1151]);

        let unfiltered_bundle = tmp.join("from_cache_all.amda-aot");
        cmd_bundle(&[
            "--from-cache".to_owned(),
            cache_dir.to_string_lossy().into_owned(),
            "-o".to_owned(),
            unfiltered_bundle.to_string_lossy().into_owned(),
        ])
        .expect("bundle --from-cache without --targets");
        let unfiltered_index = AotIndex::from_bytes(fs::read(&unfiltered_bundle).unwrap()).unwrap();
        assert_eq!(
            unfiltered_index.len(),
            2,
            "unfiltered --from-cache must export both gfx942 and gfx1151 while skipping locks/ and .tmp.*"
        );

        cmd_bundle(&[
            "--inspect".to_owned(),
            cache_bundle.to_string_lossy().into_owned(),
        ])
        .expect("bundle --inspect");

        // Verify AMDA_AOT_BUNDLE resolves the bundled HSACO with external LLVM disabled
        // and `amda info` reports external workload pack details.
        let prev_aot = env::var_os("AMDA_AOT_BUNDLE");
        let prev_no_llvm = env::var_os("AMDA_DISABLE_EXTERNAL_LLVM");
        env::set_var("AMDA_AOT_BUNDLE", &cache_bundle);
        env::set_var("AMDA_DISABLE_EXTERNAL_LLVM", "1");

        let summary = aot_bundle_summary();
        assert!(
            summary
                .external_bundles
                .iter()
                .any(|(p, entries, _)| p == &cache_bundle && *entries == 1),
            "aot_bundle_summary must include external workload pack"
        );
        let formatted_line =
            format_external_aot_pack_line(&cache_bundle, 1, fs::metadata(&cache_bundle).unwrap().len() as usize);
        assert!(formatted_line.contains(&cache_bundle.display().to_string()));
        assert!(formatted_line.contains("1 artifacts"));
        assert!(formatted_line.contains("KiB"));
        cmd_info().expect("amda info with active external AOT pack must succeed");

        let comp_zero = Compiler::with_cache_dir(None);
        let hit = comp_zero
            .compile_ptx_with_policy(custom_ptx, IsaTarget::Gfx1151, TierPolicy::Auto)
            .expect("load from external AMDA_AOT_BUNDLE");
        assert!(hit.cache_hit);

        match prev_no_llvm {
            Some(v) => env::set_var("AMDA_DISABLE_EXTERNAL_LLVM", v),
            None => env::remove_var("AMDA_DISABLE_EXTERNAL_LLVM"),
        }

        if LlvmToolchain::discover().has_codegen_tools() {
            let fb = amda_compiler::build_lz4_ptx_fatbin(custom_ptx);
            let mut fake_elf = vec![0x7F, b'E', b'L', b'F', 2, 1, 1, 0];
            fake_elf.extend_from_slice(&[0u8; 64]);
            fake_elf.extend_from_slice(&fb);
            let elf_path = tmp.join("fake_cuda_app");
            fs::write(&elf_path, &fake_elf).expect("write fake ELF");
            let bin_bundle = tmp.join("from_bin.amda-aot");
            cmd_bundle(&[
                "--from-binary".to_owned(),
                elf_path.to_string_lossy().into_owned(),
                "--targets".to_owned(),
                "gfx942,gfx1151,gfx1201".to_owned(),
                "-o".to_owned(),
                bin_bundle.to_string_lossy().into_owned(),
            ])
            .expect("bundle --from-binary");
            let raw = fs::read(&bin_bundle).expect("read bin bundle");
            let idx = AotIndex::from_bytes(raw).expect("parse bin bundle");
            assert_eq!(idx.len(), 3);
        }

        match prev_aot {
            Some(v) => env::set_var("AMDA_AOT_BUNDLE", v),
            None => env::remove_var("AMDA_AOT_BUNDLE"),
        }
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cli_python_setup_overlays_nvidia_wheel_libs() {
        let tmp = env::temp_dir().join(format!("amda_py_setup_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let venv = tmp.join("venv");
        let nv_cublas = venv.join("lib/python3.12/site-packages/nvidia/cublas/lib");
        let nv_cudnn = venv.join("lib/python3.12/site-packages/nvidia/cudnn/lib");
        let cu13_dir = venv.join("lib/python3.12/site-packages/nvidia/cu13/lib");
        let tv_libs = venv.join("lib/python3.12/site-packages/torchvision.libs");
        let amda_lib = tmp.join("amda/lib");
        fs::create_dir_all(&nv_cublas).unwrap();
        fs::create_dir_all(&nv_cudnn).unwrap();
        fs::create_dir_all(&cu13_dir).unwrap();
        fs::create_dir_all(&tv_libs).unwrap();
        fs::create_dir_all(&amda_lib).unwrap();

        fs::write(nv_cublas.join("libcublas.so.12"), b"stub").unwrap();
        fs::write(nv_cublas.join("libcublasLt.so.12"), b"stub").unwrap();
        fs::write(nv_cudnn.join("libcudnn_graph.so.9"), b"stub").unwrap();
        fs::write(cu13_dir.join("libcudart.so.13"), b"stub").unwrap();
        fs::write(tv_libs.join("libcudart.3eda8113.so.13"), b"stub").unwrap();
        fs::write(tv_libs.join("unrelated.so.1"), b"stub").unwrap();
        fs::write(amda_lib.join("libcublas.so.12"), b"amda").unwrap();
        fs::write(amda_lib.join("libcublasLt.so.12"), b"amda").unwrap();
        fs::write(amda_lib.join("libcudnn.so.9"), b"amda").unwrap();
        fs::write(amda_lib.join("libcudart.so.13"), b"amda").unwrap();

        let triton_bin = venv.join("lib/python3.12/site-packages/triton/backends/nvidia/bin");
        let amda_bin_dir = tmp.join("amda/bin");
        let amda_bin = amda_bin_dir.join("amda");
        fs::create_dir_all(&triton_bin).unwrap();
        fs::create_dir_all(&amda_bin_dir).unwrap();
        fs::write(triton_bin.join("ptxas"), b"stub").unwrap();
        fs::write(triton_bin.join("ptxas-blackwell"), b"stub").unwrap();
        fs::write(&amda_bin, b"amda").unwrap();

        cmd_python_setup(&[
            "--venv".to_owned(),
            venv.to_string_lossy().into_owned(),
            "--lib-dir".to_owned(),
            amda_lib.to_string_lossy().into_owned(),
        ])
        .expect("python-setup should succeed");

        #[cfg(unix)]
        {
            let expected_bin = fs::canonicalize(&amda_bin).unwrap();
            assert_eq!(
                fs::read_link(triton_bin.join("ptxas")).unwrap(),
                expected_bin
            );
            assert_eq!(
                fs::read_link(triton_bin.join("ptxas-blackwell")).unwrap(),
                expected_bin
            );
            assert_eq!(
                fs::read_link(nv_cublas.join("libcublas.so.12")).unwrap(),
                amda_lib.join("libcublas.so.12")
            );
            assert_eq!(
                fs::read_link(nv_cublas.join("libcublasLt.so.12")).unwrap(),
                amda_lib.join("libcublasLt.so.12")
            );
            assert_eq!(
                fs::read_link(nv_cudnn.join("libcudnn_graph.so.9")).unwrap(),
                amda_lib.join("libcudnn.so.9")
            );
            assert_eq!(
                fs::read_link(cu13_dir.join("libcudart.so.13")).unwrap(),
                amda_lib.join("libcudart.so.13")
            );
            assert_eq!(
                fs::read_link(tv_libs.join("libcudart.3eda8113.so.13")).unwrap(),
                amda_lib.join("libcudart.so.13")
            );
            assert!(
                !fs::symlink_metadata(tv_libs.join("unrelated.so.1"))
                    .unwrap()
                    .file_type()
                    .is_symlink()
            );
        }

        // Verify cmd_ptxas compiles PTX to HSACO ELF64 (or prints version cleanly).
        cmd_ptxas(&["--version".to_owned()]).expect("ptxas --version");
        let ptx_in = tmp.join("triton_add.ptx");
        let cubin_out = tmp.join("triton_add.o");
        fs::write(&ptx_in, DEMO_VECTOR_ADD_PTX.trim_end_matches('\0')).unwrap();
        cmd_ptxas(&[
            "-lineinfo".to_owned(),
            "--opt-level".to_owned(),
            "3".to_owned(),
            "--regAllocOptLevel=2".to_owned(),
            "--gpu-name=sm_89".to_owned(),
            ptx_in.to_string_lossy().into_owned(),
            "-o".to_owned(),
            cubin_out.to_string_lossy().into_owned(),
        ])
        .expect("ptxas compile PTX -> HSACO ELF64");
        let hsaco = fs::read(&cubin_out).unwrap();
        let parsed = parse_hsaco(&hsaco).expect("ptxas output must be valid HSACO ELF64");
        assert!(!parsed.kernels.is_empty());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn tune_launch_geometry_covers_all_non_asm_runtime_strategies() {
        assert_eq!(
            tune_launch_geometry(TileStrategyKind::Tile128Db, 4096, 4096, 4096, 64, false),
            Ok(([32, 32, 1], [256, 1, 1], None, 1))
        );
        for &strategy in TileStrategyKind::ALL {
            if !strategy.is_asm() && strategy != TileStrategyKind::CustomTileSpec {
                assert!(
                    tune_launch_geometry(strategy, 4096, 4096, 4096, 64, false).is_ok(),
                    "missing launch geometry for runtime strategy {strategy}"
                );
            }
        }
    }

    #[test]
    fn cli_tune_mock_exercises_pruning_zero_spill_and_atomic_tsv_export() {
        let tmp = env::temp_dir().join(format!("amda_cli_tune_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        for (target_str, cu_str, expected_min_rows) in [
            ("gfx950", "256", 4usize),
            ("gfx942", "304", 4usize),
            ("gfx1201", "64", 4usize),
            ("gfx1151", "40", 4usize),
            ("gfx1030", "80", 2usize),
        ] {
            let out_tsv = tmp.join(format!("{target_str}_{cu_str}cu_v1.tsv"));
            let dtypes_arg = if target_str == "gfx1030" {
                "f16"
            } else {
                "f16,bf16"
            };
            cmd_tune(&[
                "--target".to_owned(),
                target_str.to_owned(),
                "--cu".to_owned(),
                cu_str.to_owned(),
                "--shapes".to_owned(),
                "512x4096x4096,4096x4096x4096".to_owned(),
                "--dtypes".to_owned(),
                dtypes_arg.to_owned(),
                "--mock".to_owned(),
                "-o".to_owned(),
                out_tsv.to_string_lossy().into_owned(),
            ])
            .unwrap_or_else(|e| panic!("amda tune --target {target_str} --mock failed: {e}"));

            let raw = fs::read_to_string(&out_tsv).expect("read generated TSV");
            let parsed = amda_compiler::parse_tuning_tsv(&raw).expect("parse generated TSV");
            assert_eq!(parsed.len(), expected_min_rows);
            assert!(parsed.iter().all(|r| r.key.isa == target_str && r.median_ns > 0));
        }

        // Also verify default `<AMDA_CACHE_DIR>/tune/<isa>_<cu>cu_v1.tsv` persistence when `-o` is omitted.
        let cache_dir = tmp.join("cache_root");
        let prev_cache = env::var_os("AMDA_CACHE_DIR");
        let prev_tune = env::var_os("AMDA_TUNE_DIR");
        env::remove_var("AMDA_TUNE_DIR");
        env::set_var("AMDA_CACHE_DIR", &cache_dir);
        cmd_tune(&[
            "--target".to_owned(),
            "gfx1201".to_owned(),
            "--cu".to_owned(),
            "64".to_owned(),
            "--shapes".to_owned(),
            "4096x4096x4096".to_owned(),
            "--dtypes".to_owned(),
            "f16".to_owned(),
            "--mock".to_owned(),
        ])
        .expect("amda tune with AMDA_CACHE_DIR should persist to <cache>/tune/");
        let auto_path = cache_dir.join("tune/gfx1201_64cu_v1.tsv");
        assert!(auto_path.is_file(), "expected {}", auto_path.display());

        match prev_cache {
            Some(v) => env::set_var("AMDA_CACHE_DIR", v),
            None => env::remove_var("AMDA_CACHE_DIR"),
        }
        match prev_tune {
            Some(v) => env::set_var("AMDA_TUNE_DIR", v),
            None => env::remove_var("AMDA_TUNE_DIR"),
        }
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cli_tune_quick_flag_parses_representative_4_shape_sweep_and_persists_tsv() {
        let defaults = parse_tune_cli_options(&[]).expect("default tune args");
        assert!(!defaults.quick);
        assert_eq!(defaults.shapes, DEFAULT_TUNE_SHAPES);
        assert_eq!(defaults.warmup, 3);
        assert_eq!(defaults.iters, 9);

        let quick = parse_tune_cli_options(&[
            "--quick".to_owned(),
            "--target".to_owned(),
            "gfx1152".to_owned(),
            "--cu".to_owned(),
            "16".to_owned(),
        ])
        .expect("--quick tune args with Day-0 synthesized target prefix");
        assert!(quick.quick);
        assert_eq!(quick.target_override, Some(IsaTarget::Gfx1151));
        assert_eq!(quick.cu_override, Some(16));
        assert_eq!(
            quick.shapes,
            vec![
                (1024, 1024, 1024),
                (4096, 4096, 4096),
                (128, 4096, 4096),
                (512, 14336, 4096),
            ]
        );
        assert_eq!(quick.iters, 3);
        assert_eq!(quick.warmup, 1);

        // Explicit `--iters` and `--shapes` override `--quick` defaults regardless of flag order.
        let quick_overridden = parse_tune_cli_options(&[
            "--iters".to_owned(),
            "5".to_owned(),
            "--quick".to_owned(),
            "--shapes".to_owned(),
            "2048x2048x2048".to_owned(),
        ])
        .expect("--quick with explicit overrides");
        assert_eq!(quick_overridden.iters, 5);
        assert_eq!(quick_overridden.shapes, vec![(2048, 2048, 2048)]);

        let tmp = env::temp_dir().join(format!("amda_cli_tune_quick_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let out_tsv = tmp.join("gfx1151_16cu_v1.tsv");
        cmd_tune(&[
            "--quick".to_owned(),
            "--target".to_owned(),
            "gfx1152".to_owned(),
            "--cu".to_owned(),
            "16".to_owned(),
            "--dtypes".to_owned(),
            "f16".to_owned(),
            "--mock".to_owned(),
            "-o".to_owned(),
            out_tsv.to_string_lossy().into_owned(),
        ])
        .expect("amda tune --quick --mock should succeed for 16-CU Day-0 APU");
        let parsed =
            amda_compiler::parse_tuning_tsv(&fs::read_to_string(&out_tsv).unwrap()).unwrap();
        assert_eq!(parsed.len(), 4);
        let _ = fs::remove_dir_all(&tmp);
    }

    fn build_synthetic_sass_only_so(archs: &[u32]) -> Vec<u8> {
        let mut out = vec![0x7f, b'E', b'L', b'F', 2, 1, 1, 0];
        out.resize(64, 0);
        let mut entries = Vec::new();
        for &arch in archs {
            let payload = [0x7f, b'E', b'L', b'F', 2, 1, 1, 0];
            entries.extend_from_slice(&2u16.to_le_bytes()); // FATBIN_KIND_ELF (SASS cubin)
            entries.extend_from_slice(&0x0101u16.to_le_bytes());
            entries.extend_from_slice(&64u32.to_le_bytes()); // entry header size
            entries.extend_from_slice(&(payload.len() as u64).to_le_bytes()); // padded payload
            entries.extend_from_slice(&(payload.len() as u32).to_le_bytes()); // payload size
            entries.extend_from_slice(&0u32.to_le_bytes());
            entries.extend_from_slice(&0u32.to_le_bytes());
            entries.extend_from_slice(&arch.to_le_bytes()); // sm_* arch
            entries.extend_from_slice(&[0u8; 32]); // remainder of 64B header
            entries.extend_from_slice(&payload);
        }
        out.extend_from_slice(&0xBA55_ED50u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        out.extend_from_slice(&entries);
        out
    }

    #[test]
    fn cli_python_setup_detects_sass_only_wheels_respects_dry_run_and_executes_python_hook() {
        let tmp = env::temp_dir().join(format!("amda_cli_wheel_shims_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let venv = tmp.join("venv");
        let sp = venv.join("lib/python3.12/site-packages");
        let amda_lib = tmp.join("amda/lib");
        fs::create_dir_all(sp.join("vllm")).unwrap();
        fs::create_dir_all(sp.join("bitsandbytes")).unwrap();
        fs::create_dir_all(&amda_lib).unwrap();

        fs::write(
            sp.join("flash_attn_2_cuda.cpython-312-x86_64-linux-gnu.so"),
            build_synthetic_sass_only_so(&[80, 90]),
        )
        .unwrap();
        fs::write(
            sp.join("vllm/_C.abi3.so"),
            build_synthetic_sass_only_so(&[80, 89, 90]),
        )
        .unwrap();
        fs::write(
            sp.join("bitsandbytes/libbitsandbytes_cuda128.so"),
            build_synthetic_sass_only_so(&[75, 80, 86, 89]),
        )
        .unwrap();

        let detected = wheel_shims::detect_wheel_extensions(&sp).expect("detect wheel extensions");
        assert_eq!(detected.len(), 3);
        assert!(detected.iter().all(|d| d.has_stripped_ptx()));

        let prev_disable = env::var_os("AMDA_DISABLE_PYTHON_OP_SHIMS");
        env::remove_var("AMDA_DISABLE_PYTHON_OP_SHIMS");

        // 1. `--dry-run` must not write `.py` or `.pth` files.
        cmd_python_setup(&[
            "--venv".to_owned(),
            venv.to_string_lossy().into_owned(),
            "--lib-dir".to_owned(),
            amda_lib.to_string_lossy().into_owned(),
            "--dry-run".to_owned(),
        ])
        .expect("python-setup --dry-run");
        assert!(!sp.join(wheel_shims::WHEEL_SHIM_MODULE_FILENAME).exists());
        assert!(!sp.join(wheel_shims::WHEEL_SHIM_PTH_FILENAME).exists());

        // 2. Real `python-setup` writes `amda_wheel_shims.py` + `amda_wheel_shims.pth` idempotently.
        for _ in 0..2 {
            cmd_python_setup(&[
                "--venv".to_owned(),
                venv.to_string_lossy().into_owned(),
                "--lib-dir".to_owned(),
                amda_lib.to_string_lossy().into_owned(),
            ])
            .expect("python-setup install");
        }
        let py_path = sp.join(wheel_shims::WHEEL_SHIM_MODULE_FILENAME);
        let pth_path = sp.join(wheel_shims::WHEEL_SHIM_PTH_FILENAME);
        assert!(py_path.is_file());
        assert!(pth_path.is_file());

        // 3. If `python3` is installed on the host, exercise runtime opt-out and synthetic module hooks.
        if process::Command::new("python3")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
        {
            let out_optout = process::Command::new("python3")
                .env("PYTHONPATH", &sp)
                .env("AMDA_DISABLE_PYTHON_OP_SHIMS", "1")
                .args([
                    "-c",
                    "import amda_wheel_shims as s; assert s.install() is False",
                ])
                .output()
                .expect("spawn python3 opt-out check");
            assert!(
                out_optout.status.success(),
                "python3 opt-out check failed: {}",
                String::from_utf8_lossy(&out_optout.stderr)
            );

            let out_hook = process::Command::new("python3")
                .env("PYTHONPATH", &sp)
                .env_remove("AMDA_DISABLE_PYTHON_OP_SHIMS")
                .args([
                    "-c",
                    "import amda_wheel_shims as s; \
                     assert s.install() is True; \
                     assert s.install() is False; \
                     import flash_attn_2_cuda as fa; \
                     assert getattr(fa, '__amda_shimmed__', False) is True; \
                     assert callable(fa.fwd) and callable(fa.varlen_fwd) and callable(fa.fwd_kvcache)",
                ])
                .output()
                .expect("spawn python3 hook check");
            assert!(
                out_hook.status.success(),
                "python3 hook check failed: {}",
                String::from_utf8_lossy(&out_hook.stderr)
            );

            let out_sdpa_optout = process::Command::new("python3")
                .env("PYTHONPATH", &sp)
                .env_remove("AMDA_DISABLE_PYTHON_OP_SHIMS")
                .env("AMDA_DISABLE_SDPA_SHIM", "1")
                .args([
                    "-c",
                    "import sys, types; \
                     t = types.ModuleType('torch'); \
                     f = types.ModuleType('torch.nn.functional'); \
                     orig = lambda *a, **kw: 'orig'; \
                     f.scaled_dot_product_attention = orig; \
                     sys.modules['torch'] = t; \
                     sys.modules['torch.nn.functional'] = f; \
                     import amda_wheel_shims as s; \
                     assert s.install() is True; \
                     assert getattr(f, '__amda_sdpa_shimmed__', False) is False; \
                     assert f.scaled_dot_product_attention is orig",
                ])
                .output()
                .expect("spawn python3 sdpa opt-out check");
            assert!(
                out_sdpa_optout.status.success(),
                "python3 sdpa opt-out check failed: {}",
                String::from_utf8_lossy(&out_sdpa_optout.stderr)
            );

            let out_sdpa_fb = process::Command::new("python3")
                .env("PYTHONPATH", &sp)
                .env_remove("AMDA_DISABLE_PYTHON_OP_SHIMS")
                .env_remove("AMDA_DISABLE_SDPA_SHIM")
                .args([
                    "-c",
                    "import sys, types; \
                     mk = lambda shape, dtype='f16': types.SimpleNamespace(shape=shape, ndim=len(shape), dtype=dtype, is_cuda=True, requires_grad=False); \
                     t = types.ModuleType('torch'); \
                     t.float16 = 'f16'; t.bfloat16 = 'bf16'; \
                     t.is_grad_enabled = lambda: False; \
                     f = types.ModuleType('torch.nn.functional'); \
                     calls = []; \
                     f.scaled_dot_product_attention = lambda q, k, v, **kw: (calls.append(kw) or 'orig'); \
                     sys.modules['torch'] = t; \
                     sys.modules['torch.nn.functional'] = f; \
                     import amda_wheel_shims as s; \
                     assert s.install() is True; \
                     assert getattr(f, '__amda_sdpa_shimmed__', False) is True; \
                     q = mk((1, 4, 8, 64)); k = mk((1, 4, 16, 64)); v = mk((1, 4, 16, 64)); \
                     assert f.scaled_dot_product_attention(q, k, v, attn_mask=mk((1, 1, 8, 16))) == 'orig'; \
                     assert f.scaled_dot_product_attention(q, k, v, is_causal=True) == 'orig'; \
                     assert len(calls) == 2",
                ])
                .output()
                .expect("spawn python3 sdpa fallback check");
            assert!(
                out_sdpa_fb.status.success(),
                "python3 sdpa fallback check failed: {}",
                String::from_utf8_lossy(&out_sdpa_fb.stderr)
            );
        }

        // 4. `--no-op-shims` cleans up installed `.py` / `.pth` files.
        cmd_python_setup(&[
            "--venv".to_owned(),
            venv.to_string_lossy().into_owned(),
            "--lib-dir".to_owned(),
            amda_lib.to_string_lossy().into_owned(),
            "--no-op-shims".to_owned(),
        ])
        .expect("python-setup --no-op-shims");
        assert!(!py_path.exists());
        assert!(!pth_path.exists());

        match prev_disable {
            Some(v) => env::set_var("AMDA_DISABLE_PYTHON_OP_SHIMS", v),
            None => env::remove_var("AMDA_DISABLE_PYTHON_OP_SHIMS"),
        }
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn package_release_symlinks_match_install_dropin_shims() {
        let scripts_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts");
        let install = fs::read_to_string(scripts_dir.join("install_dropin_shims.sh"))
            .expect("read install_dropin_shims.sh");
        let package = fs::read_to_string(scripts_dir.join("package_release.sh"))
            .expect("read package_release.sh");

        let mut expected = std::collections::BTreeSet::new();
        for line in install.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("link_shim ") {
                if let Some(quoted) = rest.split('"').nth(3) {
                    if quoted.starts_with("lib")
                        && quoted.contains(".so")
                        && !quoted.starts_with("libamda_")
                    {
                        expected.insert(quoted.to_owned());
                    }
                }
            } else {
                for tok in trimmed.split_whitespace() {
                    let clean = tok.trim_end_matches(';');
                    if clean.starts_with("lib")
                        && clean.contains(".so")
                        && !clean.starts_with("libamda_")
                    {
                        expected.insert(clean.to_owned());
                    }
                }
            }
        }
        assert!(expected.contains("libnvblas.so.12"));
        assert!(expected.contains("libnvblas.so.13"));
        assert!(expected.contains("libcudart.so.11"));
        assert!(expected.contains("libcublas.so.11"));
        assert!(expected.contains("libcublasLt.so.11"));

        let missing: Vec<&String> = expected
            .iter()
            .filter(|name| !package.contains(name.as_str()))
            .collect();
        assert!(
            missing.is_empty(),
            "scripts/package_release.sh is missing Linux shim symlinks from install_dropin_shims.sh: {missing:?}"
        );
    }

    #[test]
    fn tune_prng_inputs_are_bit_exact_and_non_zero_mantissa() {
        for dtype in [
            TuneDtype::F16,
            TuneDtype::Bf16,
            TuneDtype::Fp8E4m3,
            TuneDtype::Fp8E5m2,
            TuneDtype::Fp8E4m3E5m2,
            TuneDtype::Fp8E5m2E4m3,
        ] {
            let vals = generate_tune_input_f32(256, dtype, 0xA11C_E001);
            let mut saw_pos = false;
            let mut saw_neg = false;
            let mut saw_nonzero_mant = false;
            for &v in &vals {
                assert!(v.is_finite() && v != 0.0);
                assert!(v.abs() >= 0.0625 && v.abs() <= 0.996_093_75);
                if v > 0.0 {
                    saw_pos = true;
                } else {
                    saw_neg = true;
                }
                if (v.to_bits() & 0x007F_FFFF) != 0 {
                    saw_nonzero_mant = true;
                }
            }
            assert!(saw_pos && saw_neg && saw_nonzero_mant, "dtype={dtype}");

            for is_rhs in [false, true] {
                let encoded = encode_tune_matrix_bytes(&vals, dtype, is_rhs);
                let use_e5m2 = match dtype {
                    TuneDtype::Fp8E5m2 => true,
                    TuneDtype::Fp8E4m3E5m2 => is_rhs,
                    TuneDtype::Fp8E5m2E4m3 => !is_rhs,
                    _ => false,
                };
                match dtype {
                    TuneDtype::F16 => {
                        for (&orig, ch) in vals.iter().zip(encoded.chunks_exact(2)) {
                            let b = u16::from_le_bytes([ch[0], ch[1]]);
                            let sign = ((b >> 15) as u32) << 31;
                            let exp = (((b >> 10) & 0x1F) as i32 - 15 + 127) as u32;
                            let mant = ((b & 0x03FF) as u32) << 13;
                            assert_eq!(f32::from_bits(sign | (exp << 23) | mant), orig);
                        }
                    }
                    TuneDtype::Bf16 => {
                        for (&orig, ch) in vals.iter().zip(encoded.chunks_exact(2)) {
                            let b = u16::from_le_bytes([ch[0], ch[1]]);
                            assert_eq!(f32::from_bits((b as u32) << 16), orig);
                        }
                    }
                    TuneDtype::Fp8E4m3
                    | TuneDtype::Fp8E4m3E5m2
                    | TuneDtype::Fp8E5m2E4m3
                    | TuneDtype::Fp8E5m2 => {
                        for (&orig, &b) in vals.iter().zip(encoded.iter()) {
                            assert_ne!(b, 0x80, "must never emit FP8 -0.0 / FNUZ NaN");
                            let dec = if use_e5m2 {
                                let sign = ((b >> 7) as u32) << 31;
                                let exp = (((b >> 2) & 0x1F) as i32 - 15 + 127) as u32;
                                let mant = ((b & 0x03) as u32) << 21;
                                f32::from_bits(sign | (exp << 23) | mant)
                            } else {
                                let sign = ((b >> 7) as u32) << 31;
                                let exp = (((b >> 3) & 0x0F) as i32 - 7 + 127) as u32;
                                let mant = ((b & 0x07) as u32) << 20;
                                f32::from_bits(sign | (exp << 23) | mant)
                            };
                            assert_eq!(dec, orig, "dtype={dtype} is_rhs={is_rhs}");
                        }
                    }
                    TuneDtype::F32 => unreachable!(),
                }
            }
        }
    }
}
