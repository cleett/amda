//! `sm_80` PTX legalization: expands Ampere asynchronous-copy and Tensor-Core warp-matrix
//! instructions into portable PTX that the AMDA lowering already supports.
//!
//! * `cp.async.{ca,cg}.shared.global [dst], [src], cp-size{, src-size}` becomes a synchronous
//!   global load + shared store (bytes `[src-size, cp-size)` are zero-filled per the PTX ISA).
//!   Because the copy completes in program order, `cp.async.commit_group`,
//!   `cp.async.wait_group N`, and `cp.async.wait_all` are no-ops for the issuing thread; the
//!   workgroup barrier the program issues before consuming the tile provides cross-thread
//!   visibility exactly as on NVIDIA hardware.
//! * `ldmatrix.sync.aligned.m8n8.{x1,x2,x4}{.trans}.shared.b16` is expanded with the PTX ISA
//!   fragment mapping: thread `8*i + r` supplies the address of row `r` of matrix `i`; each
//!   thread fetches its row address with `shfl.sync.idx` and loads its two 16-bit elements
//!   (`.trans` gathers the transposed pair from two rows).
//! * `mma.sync.aligned.{m16n8k16,m16n8k8}.row.col.f32.{f16,bf16}.{f16,bf16}.f32` is emulated with
//!   the PTX ISA fragment layouts (`groupID = lane >> 2`, `threadID_in_group = lane & 3`): every
//!   thread gathers the A row pairs and B column pairs it needs via `shfl.sync.idx` and
//!   accumulates its four f32 outputs with FMAs.
//! * `wmma.{load,store,mma}` (`m16n16k16`, `m16n16k8`) becomes memory accesses in the `mma.sync`
//!   fragment layout and two `mma.sync` per `wmma.mma` (see `wmma`).

use crate::error::CompileError;
use crate::ptx::ast::{
    PtxFunc, PtxInstruction, PtxKernel, PtxModule, PtxOperand, PtxParam, PtxPredicate, PtxRegDecl,
    PtxStatement, PtxType,
};
use std::collections::HashMap;

mod wmma;

/// PTX leaves the handling of subnormal inputs in `mma.sync` unspecified. The
/// `mma` modifier is internal and tells the lowering that these operations do
/// not require IEEE denormals.
const MMA_FMA: &[&str] = &["rn", "f32", "mma"];

/// Returns `true` if `inst` needs `sm_80` legalization.
/// Supported unpredicated `mma.sync` shapes that lower directly to hardware `MFMA` / `WMMA`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HwMmaSyncShape {
    F32F16M16N8K16,
    F32Bf16M16N8K16,
    S32S8M16N8K32,
    F32E4m3E4m3M16N8K32,
    F32E4m3E5m2M16N8K32,
    F32E5m2E4m3M16N8K32,
    F32E5m2E5m2M16N8K32,
}

/// Returns the hardware-lowerable shape when `inst` is a supported unpredicated `mma.sync`.
pub fn classify_hw_mma_sync(inst: &PtxInstruction) -> Option<HwMmaSyncShape> {
    if inst.opcode != "mma" || inst.pred.is_some() {
        return None;
    }
    let mods: Vec<&str> = inst.modifiers.iter().map(String::as_str).collect();
    if !mods.contains(&"sync")
        || !mods.contains(&"aligned")
        || !mods.contains(&"row")
        || !mods.contains(&"col")
        || mods.iter().any(|m| *m == "sp" || m.starts_with("sp::"))
    {
        return None;
    }
    if mods.contains(&"m16n8k16") {
        let ftypes: Vec<&str> = mods
            .iter()
            .copied()
            .filter(|m| matches!(*m, "f32" | "f16" | "bf16"))
            .collect();
        match ftypes.as_slice() {
            ["f32", "f16", "f16", "f32"] => Some(HwMmaSyncShape::F32F16M16N8K16),
            ["f32", "bf16", "bf16", "f32"] => Some(HwMmaSyncShape::F32Bf16M16N8K16),
            _ => None,
        }
    } else if mods.contains(&"m16n8k32") {
        let itypes: Vec<&str> = mods
            .iter()
            .copied()
            .filter(|m| matches!(*m, "s32" | "s8" | "u8"))
            .collect();
        match itypes.as_slice() {
            ["s32", "s8", "s8", "s32"] if !mods.contains(&"satfinite") => {
                Some(HwMmaSyncShape::S32S8M16N8K32)
            }
            ["s32", "s8", "s8", "s32"] => None,
            _ => {
                let fp8_types: Vec<&str> = mods
                    .iter()
                    .copied()
                    .filter(|m| matches!(*m, "f32" | "e4m3" | "e5m2"))
                    .collect();
                match fp8_types.as_slice() {
                    ["f32", "e4m3", "e4m3", "f32"] => {
                        Some(HwMmaSyncShape::F32E4m3E4m3M16N8K32)
                    }
                    ["f32", "e4m3", "e5m2", "f32"] => {
                        Some(HwMmaSyncShape::F32E4m3E5m2M16N8K32)
                    }
                    ["f32", "e5m2", "e4m3", "f32"] => {
                        Some(HwMmaSyncShape::F32E5m2E4m3M16N8K32)
                    }
                    ["f32", "e5m2", "e5m2", "f32"] => {
                        Some(HwMmaSyncShape::F32E5m2E5m2M16N8K32)
                    }
                    _ => None,
                }
            }
        }
    } else {
        None
    }
}

/// Returns `true` when `err` diagnoses a Hopper/Blackwell (`sm_90+`/`sm_100+`) silicon feature
/// (`wgmma`, `tcgen05`, TMA tensor-map, NVSwitch `multimem`, or multi-CTA distributed shared memory)
/// that is gated off at runtime when AMDA reports `sm_89` / `CLUSTER_LAUNCH = 0` / `MULTICAST_SUPPORTED = 0`.
pub fn is_sm90_plus_hardware_gated_error(err: &CompileError) -> bool {
    match err {
        CompileError::LoweringError(msg) => {
            msg.starts_with("Hopper wgmma.* is not supported on AMDA")
                || msg.starts_with("Blackwell tcgen05.* tensor-memory op is not supported on AMDA")
                || msg.starts_with("TMA tensor-map cp.async.bulk.tensor.* is not supported on AMDA")
                || msg.starts_with("TMA tensormap.* is not supported on AMDA")
                || msg.starts_with("NVSwitch multimem.* is not supported on AMDA")
                || msg.starts_with("multi-CTA ")
        }
        _ => false,
    }
}

fn needs_legalization(inst: &PtxInstruction) -> bool {
    match inst.opcode.as_str() {
        "cp" => inst.modifiers.iter().any(|m| m == "async"),
        "ldmatrix" | "stmatrix" | "mbarrier" | "mma" | "movmatrix" | "redux" | "wmma"
        | "clusterlaunchcontrol" => true,
        "mov" | "ld" | "st" => inst.modifiers.iter().any(|m| m == "b128"),
        _ => false,
    }
}

/// Hardware-lowerable `ldmatrix.sync.aligned.m8n8.{x1,x2,x4}{.trans}.b16` shape kept intact
/// in AMDA IR so CDNA/RDNA codegen can read LDS directly into MFMA/WMMA operand layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HwLdMatrixShape {
    pub count: u8,
    pub trans: bool,
}

/// Returns the hardware-lowerable shape when `inst` is a supported unpredicated `ldmatrix`.
pub fn classify_hw_ldmatrix(inst: &PtxInstruction) -> Option<HwLdMatrixShape> {
    if inst.opcode != "ldmatrix" || inst.pred.is_some() || inst.operands.len() != 2 {
        return None;
    }
    let mods: Vec<&str> = inst.modifiers.iter().map(String::as_str).collect();
    if !mods.contains(&"sync")
        || !mods.contains(&"aligned")
        || !mods.contains(&"m8n8")
        || !mods.contains(&"b16")
        || mods
            .iter()
            .any(|m| matches!(*m, "b8" | "b4x16_p64" | "b6x16_p32"))
    {
        return None;
    }
    let count = if mods.contains(&"x4") {
        4u8
    } else if mods.contains(&"x2") {
        2u8
    } else {
        1u8
    };
    let trans = mods.contains(&"trans");
    let dst_ok = match inst.operands.first() {
        Some(PtxOperand::Tuple(items)) => {
            items.len() == count as usize && items.iter().all(|o| matches!(o, PtxOperand::Reg(_)))
        }
        Some(PtxOperand::Reg(_)) => count == 1,
        _ => false,
    };
    let src_ok = matches!(inst.operands.get(1), Some(PtxOperand::Mem { .. }));
    (dst_ok && src_ok).then_some(HwLdMatrixShape { count, trans })
}

fn needs_legalization_with_options(inst: &PtxInstruction, keep_hw_mma_sync: bool) -> bool {
    needs_legalization(inst)
        && !(keep_hw_mma_sync
            && (classify_hw_mma_sync(inst).is_some() || classify_hw_ldmatrix(inst).is_some()))
}

/// Returns `true` if any kernel or function in `module` uses `cp.async`, `ldmatrix`, `mma`, or `wmma`.
pub fn module_needs_sm80_legalization(module: &PtxModule) -> bool {
    module_needs_sm80_legalization_with_options(module, false)
}

/// Returns `true` if `module` needs SM80 legalization (optionally leaving hardware `mma.sync` unexpanded).
pub fn module_needs_sm80_legalization_with_options(
    module: &PtxModule,
    keep_hw_mma_sync: bool,
) -> bool {
    let has = |stmts: &[PtxStatement]| {
        stmts
            .iter()
            .any(|s| matches!(s, PtxStatement::Instruction(i) if needs_legalization_with_options(i, keep_hw_mma_sync)))
    };
    module.kernels.iter().any(|k| {
        k.regs.iter().any(|r| r.ty == PtxType::B128) || has(&k.statements)
    }) || module.funcs.iter().any(|f| {
        f.regs.iter().any(|r| r.ty == PtxType::B128) || has(&f.statements)
    })
}

/// Expands all `sm_80` warp-matrix / async-copy instructions in `module`.
pub fn legalize_sm80(module: &PtxModule) -> Result<PtxModule, CompileError> {
    legalize_sm80_with_options(module, false)
}

/// Expands SM80 instructions in `module`, optionally leaving supported `mma.sync` shapes intact
/// so AMDA IR lowers them to hardware `MFMA`/`WMMA` intrinsics.
pub fn legalize_sm80_with_options(
    module: &PtxModule,
    keep_hw_mma_sync: bool,
) -> Result<PtxModule, CompileError> {
    let (out, gated) = legalize_sm80_partitioned(module, keep_hw_mma_sync)?;
    if out.kernels.is_empty() && !gated.is_empty() {
        return Err(CompileError::LoweringError(gated[0].1.clone()));
    }
    Ok(out)
}

/// Legalizes `module` per-entry, isolating `sm_90+`/`sm_100+` hardware-gated kernels into the
/// returned `(kernel_name, reason)` list so runnable `sm_80`/`sm_89` kernels in the same PTX
/// translation unit remain loadable.
pub fn legalize_sm80_partitioned(
    module: &PtxModule,
    keep_hw_mma_sync: bool,
) -> Result<(PtxModule, Vec<(String, String)>), CompileError> {
    let mut out = module.clone();
    let mut outlined_funcs: Vec<PtxFunc> = Vec::new();
    let allow_outline = crate::cache::tier1_has_external_llvm();
    for f in &mut out.funcs {
        let orig = f.clone();
        let res = if allow_outline {
            legalize_func(f, keep_hw_mma_sync, Some(&mut outlined_funcs))
        } else {
            legalize_func(f, keep_hw_mma_sync, None)
        };
        if let Err(e) = res {
            if is_sm90_plus_hardware_gated_error(&e) {
                *f = orig;
            } else {
                return Err(e);
            }
        }
    }
    let mut kept_kernels = Vec::with_capacity(out.kernels.len());
    let mut gated_kernels = Vec::new();
    for mut k in out.kernels {
        let res = if allow_outline {
            legalize_kernel(&mut k, keep_hw_mma_sync, Some(&mut outlined_funcs))
        } else {
            legalize_kernel(&mut k, keep_hw_mma_sync, None)
        };
        match res {
            Ok(()) => kept_kernels.push(k),
            Err(e) if is_sm90_plus_hardware_gated_error(&e) => {
                gated_kernels.push((k.name.clone(), e.to_string()));
            }
            Err(e) => return Err(e),
        }
    }
    out.funcs.extend(outlined_funcs);
    out.kernels = kept_kernels;
    Ok((out, gated_kernels))
}

fn split_b128_regs(
    regs: &[PtxRegDecl],
    reg_tys: &mut HashMap<String, PtxType>,
) -> (Vec<PtxRegDecl>, HashMap<String, (String, String)>) {
    let mut out = Vec::with_capacity(regs.len());
    let mut pairs = HashMap::new();
    for d in regs {
        if d.ty != PtxType::B128 {
            out.push(d.clone());
            continue;
        }
        let lo_prefix = format!("{}__b128_lo", d.prefix);
        let hi_prefix = format!("{}__b128_hi", d.prefix);
        out.push(PtxRegDecl {
            ty: PtxType::B64,
            prefix: lo_prefix.clone(),
            count: d.count,
        });
        out.push(PtxRegDecl {
            ty: PtxType::B64,
            prefix: hi_prefix.clone(),
            count: d.count,
        });
        match d.count {
            Some(n) => {
                for i in 0..n {
                    let lo = format!("{lo_prefix}{i}");
                    let hi = format!("{hi_prefix}{i}");
                    reg_tys.insert(lo.clone(), PtxType::B64);
                    reg_tys.insert(hi.clone(), PtxType::B64);
                    pairs.insert(format!("{}{i}", d.prefix), (lo, hi));
                }
            }
            None => {
                reg_tys.insert(lo_prefix.clone(), PtxType::B64);
                reg_tys.insert(hi_prefix.clone(), PtxType::B64);
                pairs.insert(d.prefix.clone(), (lo_prefix, hi_prefix));
            }
        }
    }
    (out, pairs)
}

fn legalize_kernel(
    k: &mut PtxKernel,
    keep_hw_mma_sync: bool,
    outlined_funcs: Option<&mut Vec<PtxFunc>>,
) -> Result<(), CompileError> {
    let mut reg_tys = reg_type_map(&k.regs);
    let (rewritten_regs, b128_pairs) = split_b128_regs(&k.regs, &mut reg_tys);
    let is_multi_cta_cluster = k
        .cluster_dim
        .is_some_and(|[x, y, z]| x.saturating_mul(y).saturating_mul(z) > 1);
    let mut b = Builder::new_with_outlining(&reg_tys, keep_hw_mma_sync, outlined_funcs);
    b.b128_pairs = b128_pairs;
    b.is_multi_cta_cluster = is_multi_cta_cluster;
    let stmts = std::mem::take(&mut k.statements);
    k.statements = b.expand_all(stmts)?;
    k.regs = rewritten_regs;
    k.regs.extend(b.new_regs);
    Ok(())
}

fn legalize_func(
    f: &mut PtxFunc,
    keep_hw_mma_sync: bool,
    outlined_funcs: Option<&mut Vec<PtxFunc>>,
) -> Result<(), CompileError> {
    let mut reg_tys = reg_type_map(&f.regs);
    let (rewritten_regs, b128_pairs) = split_b128_regs(&f.regs, &mut reg_tys);
    let mut b = Builder::new_with_outlining(&reg_tys, keep_hw_mma_sync, outlined_funcs);
    b.b128_pairs = b128_pairs;
    let stmts = std::mem::take(&mut f.statements);
    f.statements = b.expand_all(stmts)?;
    f.regs = rewritten_regs;
    f.regs.extend(b.new_regs);
    Ok(())
}

fn reg_type_map(regs: &[PtxRegDecl]) -> HashMap<String, PtxType> {
    let mut map = HashMap::new();
    for d in regs {
        match d.count {
            Some(n) => {
                for i in 0..n {
                    map.insert(format!("{}{i}", d.prefix), d.ty);
                }
            }
            None => {
                map.insert(d.prefix.clone(), d.ty);
            }
        }
    }
    map
}

fn detect_binary_cp_async_sizes(stmts: &[PtxStatement]) -> HashMap<String, i64> {
    let mut def_counts: HashMap<&str, usize> = HashMap::new();
    for st in stmts {
        let PtxStatement::Instruction(inst) = st else {
            continue;
        };
        if matches!(
            inst.opcode.as_str(),
            "st" | "bra" | "bar" | "membar" | "ret" | "exit" | "cp" | "mbarrier"
        ) {
            continue;
        }
        if let Some(first) = inst.operands.first() {
            match first {
                PtxOperand::Reg(r) => {
                    *def_counts.entry(r.as_str()).or_insert(0) += 1;
                }
                PtxOperand::Tuple(items) => {
                    for it in items {
                        if let PtxOperand::Reg(r) = it {
                            *def_counts.entry(r.as_str()).or_insert(0) += 1;
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let mut out: HashMap<String, i64> = HashMap::new();
    for st in stmts {
        let PtxStatement::Instruction(inst) = st else {
            continue;
        };
        if inst.pred.is_some() {
            continue;
        }
        let Some(PtxOperand::Reg(dst)) = inst.operands.first() else {
            continue;
        };
        if def_counts.get(dst.as_str()).copied() != Some(1) {
            continue;
        }
        match inst.opcode.as_str() {
            "selp" => {
                if let (Some(PtxOperand::ImmInt(a)), Some(PtxOperand::ImmInt(b))) =
                    (inst.operands.get(1), inst.operands.get(2))
                {
                    let hi = (*a).max(*b);
                    let lo = (*a).min(*b);
                    if lo == 0 && matches!(hi, 4 | 8 | 16) {
                        out.insert(dst.clone(), hi as i64);
                    }
                }
            }
            "and" => {
                for op in [inst.operands.get(1), inst.operands.get(2)]
                    .into_iter()
                    .flatten()
                {
                    if let PtxOperand::ImmInt(k) = op {
                        if matches!(*k, 4 | 8 | 16) {
                            out.insert(dst.clone(), *k as i64);
                        }
                    }
                }
            }
            "mov" | "cvt" => {
                if let Some(PtxOperand::Reg(src)) = inst.operands.get(1) {
                    if let Some(&k) = out.get(src.as_str()) {
                        out.insert(dst.clone(), k);
                    }
                }
            }
            _ => {}
        }
    }
    out
}

fn reg(name: &str) -> PtxOperand {
    PtxOperand::Reg(name.to_owned())
}

fn imm(v: i128) -> PtxOperand {
    PtxOperand::ImmInt(v)
}

fn err(msg: impl Into<String>) -> CompileError {
    CompileError::LoweringError(msg.into())
}

const MAX_DEFERRED_CP_ASYNC_REGS: usize = 32;

struct DeferredCpAsyncStore {
    pred: Option<PtxPredicate>,
    dst_base: String,
    dst_off: i64,
    cp_size: i64,
    val_regs: Vec<String>,
}

struct Builder<'a> {
    reg_tys: &'a HashMap<String, PtxType>,
    keep_hw_mma_sync: bool,
    new_regs: Vec<PtxRegDecl>,
    counter: usize,
    out: Vec<PtxStatement>,
    pred: Option<PtxPredicate>,
    binary_cp_sizes: HashMap<String, i64>,
    deferred_cp_async_groups: Vec<Vec<DeferredCpAsyncStore>>,
    current_cp_async_group: Vec<DeferredCpAsyncStore>,
    deferred_cp_async_regs: usize,
    outlined_funcs: Option<&'a mut Vec<PtxFunc>>,
    b128_pairs: HashMap<String, (String, String)>,
    is_multi_cta_cluster: bool,
}

impl<'a> Builder<'a> {
    fn new(reg_tys: &'a HashMap<String, PtxType>, keep_hw_mma_sync: bool) -> Self {
        Self::new_with_outlining(reg_tys, keep_hw_mma_sync, None)
    }

    fn new_with_outlining(
        reg_tys: &'a HashMap<String, PtxType>,
        keep_hw_mma_sync: bool,
        outlined_funcs: Option<&'a mut Vec<PtxFunc>>,
    ) -> Self {
        Self {
            reg_tys,
            keep_hw_mma_sync,
            new_regs: Vec::new(),
            counter: 0,
            out: Vec::new(),
            pred: None,
            binary_cp_sizes: HashMap::new(),
            deferred_cp_async_groups: Vec::new(),
            current_cp_async_group: Vec::new(),
            deferred_cp_async_regs: 0,
            outlined_funcs,
            b128_pairs: HashMap::new(),
            is_multi_cta_cluster: false,
        }
    }

    fn tmp(&mut self, ty: PtxType) -> String {
        let name = format!("%__sm80_t{}", self.counter);
        self.counter += 1;
        self.new_regs.push(PtxRegDecl {
            ty,
            prefix: name.clone(),
            count: None,
        });
        name
    }

    fn label(&mut self) -> String {
        let lbl = format!("$L__sm80_{}", self.counter);
        self.counter += 1;
        lbl
    }

    fn emit_label(&mut self, lbl: &str) {
        self.out.push(PtxStatement::Label(lbl.to_owned()));
    }

    /// Runs `f` with `self.pred` cleared, branching around the emitted block when `self.pred`
    /// was active so multi-block loop expansions remain sound under `@%p` / `@!%p` guards.
    fn with_predicated_region<F>(&mut self, f: F) -> Result<(), CompileError>
    where
        F: FnOnce(&mut Self) -> Result<(), CompileError>,
    {
        let saved = self.pred.take();
        let skip_lbl = saved.as_ref().map(|outer| {
            let lbl = self.label();
            self.emit_guarded(
                Some(PtxPredicate {
                    reg: outer.reg.clone(),
                    negated: !outer.negated,
                }),
                "bra",
                &[],
                vec![PtxOperand::Ident(lbl.clone())],
            );
            lbl
        });
        let res = f(self);
        if let Some(lbl) = skip_lbl {
            self.emit_label(&lbl);
        }
        self.pred = saved;
        res
    }

    /// Emits an instruction guarded by the predicate of the instruction being expanded.
    fn emit(&mut self, opcode: &str, mods: &[&str], operands: Vec<PtxOperand>) {
        self.emit_guarded(self.pred.clone(), opcode, mods, operands);
    }

    fn emit_guarded(
        &mut self,
        pred: Option<PtxPredicate>,
        opcode: &str,
        mods: &[&str],
        operands: Vec<PtxOperand>,
    ) {
        self.out.push(PtxStatement::Instruction(PtxInstruction {
            pred,
            opcode: opcode.to_owned(),
            modifiers: mods.iter().map(|m| (*m).to_owned()).collect(),
            operands,
        }));
    }

    fn stmt_flushes_cp_async(st: &PtxStatement) -> bool {
        match st {
            PtxStatement::Label(_) => true,
            PtxStatement::Instruction(inst) => match inst.opcode.as_str() {
                "bar" | "barrier" | "membar" | "fence" | "bra" | "brx" | "ret" | "exit"
                | "trap" | "call" | "mbarrier" | "ldmatrix" | "stmatrix" | "atom" | "red"
                | "vote" | "shfl" | "clusterlaunchcontrol" => true,
                "ld" | "st" => !inst
                    .modifiers
                    .iter()
                    .any(|m| matches!(m.as_str(), "global" | "const" | "param" | "local")),
                _ => false,
            },
        }
    }

    fn expand_all(&mut self, stmts: Vec<PtxStatement>) -> Result<Vec<PtxStatement>, CompileError> {
        self.binary_cp_sizes = detect_binary_cp_async_sizes(&stmts);
        for st in stmts {
            match st {
                PtxStatement::Instruction(inst)
                    if needs_legalization_with_options(&inst, self.keep_hw_mma_sync) =>
                {
                    if inst.opcode != "cp" {
                        self.flush_all_deferred_cp_async();
                    }
                    self.pred = inst.pred.clone();
                    match inst.opcode.as_str() {
                        "cp" => self.expand_cp_async(&inst)?,
                        "ldmatrix" => self.expand_ldmatrix(&inst)?,
                        "stmatrix" => self.expand_stmatrix(&inst)?,
                        "mbarrier" => self.expand_mbarrier(&inst)?,
                        "mma" => self.expand_mma(&inst)?,
                        "movmatrix" => self.expand_movmatrix(&inst)?,
                        "redux" => self.expand_redux(&inst)?,
                        "wmma" => self.expand_wmma(&inst)?,
                        "clusterlaunchcontrol" => self.expand_clusterlaunchcontrol(&inst)?,
                        "mov" => self.expand_mov_b128(&inst)?,
                        "ld" | "st" => self.expand_ldst_b128(&inst)?,
                        _ => unreachable!(
                            "needs_legalization covers only cp/ldmatrix/stmatrix/mbarrier/mma/movmatrix/redux/wmma/clusterlaunchcontrol/b128"
                        ),
                    }
                    self.pred = None;
                }
                other => {
                    if Self::stmt_flushes_cp_async(&other) {
                        self.flush_all_deferred_cp_async();
                    }
                    self.out.push(other);
                }
            }
        }
        self.flush_all_deferred_cp_async();
        Ok(std::mem::take(&mut self.out))
    }

    /// Returns a 32-bit register holding the (shared-window) address of `base + offset`.
    fn addr32(&mut self, base: &str, offset: i64) -> String {
        let a = self.tmp(PtxType::U32);
        let is64 = matches!(
            self.reg_tys.get(base),
            Some(PtxType::U64 | PtxType::B64 | PtxType::S64)
        );
        if is64 {
            self.emit("cvt", &["u32", "u64"], vec![reg(&a), reg(base)]);
        } else if self.reg_tys.contains_key(base) || base.starts_with('%') {
            self.emit("mov", &["u32"], vec![reg(&a), reg(base)]);
        } else {
            // Shared symbol name.
            self.emit("mov", &["u32"], vec![reg(&a), PtxOperand::Ident(base.to_owned())]);
        }
        if offset != 0 {
            self.emit("add", &["u32"], vec![reg(&a), reg(&a), imm(i128::from(offset))]);
        }
        a
    }

    fn addr64(&mut self, base: &str, offset: i64) -> String {
        let a = self.tmp(PtxType::U64);
        let is32 = matches!(
            self.reg_tys.get(base),
            Some(PtxType::U32 | PtxType::B32 | PtxType::S32)
        );
        if is32 {
            self.emit("cvt", &["u64", "u32"], vec![reg(&a), reg(base)]);
        } else if self.reg_tys.contains_key(base) || base.starts_with('%') {
            self.emit("mov", &["u64"], vec![reg(&a), reg(base)]);
        } else {
            self.emit("mov", &["u64"], vec![reg(&a), PtxOperand::Ident(base.to_owned())]);
        }
        if offset != 0 {
            self.emit("add", &["s64"], vec![reg(&a), reg(&a), imm(i128::from(offset))]);
        }
        a
    }

    fn u32_operand(&mut self, op: &PtxOperand) -> Result<String, CompileError> {
        let r = self.tmp(PtxType::U32);
        match op {
            PtxOperand::ImmInt(v) => self.emit("mov", &["u32"], vec![reg(&r), imm(*v)]),
            PtxOperand::Reg(name) => {
                let is64 = matches!(
                    self.reg_tys.get(name.as_str()),
                    Some(PtxType::U64 | PtxType::B64 | PtxType::S64)
                );
                if is64 {
                    self.emit("cvt", &["u32", "u64"], vec![reg(&r), reg(name)]);
                } else {
                    self.emit("mov", &["u32"], vec![reg(&r), reg(name)]);
                }
            }
            _ => return Err(err("expected integer or register operand")),
        }
        Ok(r)
    }

    fn u64_operand(&mut self, op: &PtxOperand) -> Result<String, CompileError> {
        let r = self.tmp(PtxType::U64);
        match op {
            PtxOperand::ImmInt(v) => self.emit("mov", &["u64"], vec![reg(&r), imm(*v)]),
            PtxOperand::Reg(name) => {
                let is32 = matches!(
                    self.reg_tys.get(name.as_str()),
                    Some(PtxType::U32 | PtxType::B32 | PtxType::S32)
                );
                if is32 {
                    self.emit("cvt", &["u64", "u32"], vec![reg(&r), reg(name)]);
                } else {
                    self.emit("mov", &["u64"], vec![reg(&r), reg(name)]);
                }
            }
            _ => return Err(err("expected integer or register operand")),
        }
        Ok(r)
    }

    fn snapshot_pred(&mut self, pred: Option<PtxPredicate>) -> Option<PtxPredicate> {
        pred.map(|p| {
            let snap = self.tmp(PtxType::Pred);
            self.emit_guarded(
                None,
                "or",
                &["pred"],
                vec![reg(&snap), reg(&p.reg), reg(&p.reg)],
            );
            PtxPredicate {
                reg: snap,
                negated: p.negated,
            }
        })
    }

    fn snapshot_dst_base(&mut self, dst_base: &str) -> String {
        if self.reg_tys.contains_key(dst_base) || dst_base.starts_with('%') {
            let is64 = matches!(
                self.reg_tys.get(dst_base),
                Some(PtxType::U64 | PtxType::B64 | PtxType::S64)
            );
            let (ty, md) = if is64 {
                (PtxType::U64, "u64")
            } else {
                (PtxType::U32, "u32")
            };
            let snap = self.tmp(ty);
            self.emit_guarded(None, "mov", &[md], vec![reg(&snap), reg(dst_base)]);
            snap
        } else {
            dst_base.to_owned()
        }
    }

    fn emit_deferred_cp_async_store(&mut self, store: DeferredCpAsyncStore) {
        let dst_mem = PtxOperand::Mem {
            base: store.dst_base,
            offset: store.dst_off,
        };
        let ops: Vec<PtxOperand> = store.val_regs.iter().map(|r| reg(r)).collect();
        match store.cp_size {
            16 => self.emit_guarded(
                store.pred,
                "st",
                &["shared", "v4", "b32"],
                vec![dst_mem, PtxOperand::Tuple(ops)],
            ),
            8 => self.emit_guarded(
                store.pred,
                "st",
                &["shared", "v2", "b32"],
                vec![dst_mem, PtxOperand::Tuple(ops)],
            ),
            _ => self.emit_guarded(
                store.pred,
                "st",
                &["shared", "b32"],
                vec![dst_mem, ops.into_iter().next().expect("b32 reg")],
            ),
        }
    }

    fn evict_for_deferred_cp_async(&mut self, needed: usize) {
        while self.deferred_cp_async_regs + needed > MAX_DEFERRED_CP_ASYNC_REGS {
            let oldest = if let Some(front) = self.deferred_cp_async_groups.first_mut() {
                let s = front.remove(0);
                if front.is_empty() {
                    self.deferred_cp_async_groups.remove(0);
                }
                s
            } else if !self.current_cp_async_group.is_empty() {
                self.current_cp_async_group.remove(0)
            } else {
                break;
            };
            self.deferred_cp_async_regs = self
                .deferred_cp_async_regs
                .saturating_sub(oldest.val_regs.len());
            self.emit_deferred_cp_async_store(oldest);
        }
    }

    fn enqueue_deferred_cp_async_store(&mut self, store: DeferredCpAsyncStore) {
        let needed = store.val_regs.len();
        self.evict_for_deferred_cp_async(needed);
        self.deferred_cp_async_regs += needed;
        self.current_cp_async_group.push(store);
    }

    fn flush_all_deferred_cp_async(&mut self) {
        let groups = std::mem::take(&mut self.deferred_cp_async_groups);
        for grp in groups {
            for store in grp {
                self.emit_deferred_cp_async_store(store);
            }
        }
        let cur = std::mem::take(&mut self.current_cp_async_group);
        for store in cur {
            self.emit_deferred_cp_async_store(store);
        }
        self.deferred_cp_async_regs = 0;
    }

    fn flush_cp_async_wait_group(&mut self, keep_groups: usize) {
        while self.deferred_cp_async_groups.len() > keep_groups {
            let grp = self.deferred_cp_async_groups.remove(0);
            for store in grp {
                self.deferred_cp_async_regs = self
                    .deferred_cp_async_regs
                    .saturating_sub(store.val_regs.len());
                self.emit_deferred_cp_async_store(store);
            }
        }
        if keep_groups == 0 && self.deferred_cp_async_groups.is_empty() {
            let cur = std::mem::take(&mut self.current_cp_async_group);
            for store in cur {
                self.deferred_cp_async_regs = self
                    .deferred_cp_async_regs
                    .saturating_sub(store.val_regs.len());
                self.emit_deferred_cp_async_store(store);
            }
        }
    }

    fn emit_cp_async_vec_copy(
        &mut self,
        pred: Option<PtxPredicate>,
        dst_base: &str,
        dst_off: i64,
        src_base: &str,
        src_off: i64,
        cp_size: i64,
    ) {
        let nregs = match cp_size {
            16 => 4,
            8 => 2,
            _ => 1,
        };
        self.evict_for_deferred_cp_async(nregs);
        let pred_snap = self.snapshot_pred(pred);
        let dst_snap = self.snapshot_dst_base(dst_base);
        let src_mem = PtxOperand::Mem {
            base: src_base.to_owned(),
            offset: src_off,
        };
        let val_regs: Vec<String> = (0..nregs).map(|_| self.tmp(PtxType::B32)).collect();
        let vec_ops: Vec<PtxOperand> = val_regs.iter().map(|r| reg(r)).collect();
        match cp_size {
            16 => {
                self.emit_guarded(
                    pred_snap.clone(),
                    "ld",
                    &["global", "v4", "b32"],
                    vec![PtxOperand::Tuple(vec_ops), src_mem],
                );
            }
            8 => {
                self.emit_guarded(
                    pred_snap.clone(),
                    "ld",
                    &["global", "v2", "b32"],
                    vec![PtxOperand::Tuple(vec_ops), src_mem],
                );
            }
            _ => {
                self.emit_guarded(
                    pred_snap.clone(),
                    "ld",
                    &["global", "b32"],
                    vec![vec_ops.into_iter().next().expect("b32 reg"), src_mem],
                );
            }
        }
        self.enqueue_deferred_cp_async_store(DeferredCpAsyncStore {
            pred: pred_snap,
            dst_base: dst_snap,
            dst_off,
            cp_size,
            val_regs,
        });
    }

    fn emit_cp_async_vec_zero(
        &mut self,
        pred: Option<PtxPredicate>,
        dst_base: &str,
        dst_off: i64,
        cp_size: i64,
    ) {
        let dst_mem = PtxOperand::Mem {
            base: dst_base.to_owned(),
            offset: dst_off,
        };
        let z = imm(0);
        match cp_size {
            16 => self.emit_guarded(
                pred,
                "st",
                &["shared", "v4", "b32"],
                vec![dst_mem, PtxOperand::Tuple(vec![z.clone(), z.clone(), z.clone(), z])],
            ),
            8 => self.emit_guarded(
                pred,
                "st",
                &["shared", "v2", "b32"],
                vec![dst_mem, PtxOperand::Tuple(vec![z.clone(), z])],
            ),
            _ => self.emit_guarded(pred, "st", &["shared", "b32"], vec![dst_mem, z]),
        }
    }

    fn emit_cp_async_byte_loop(
        &mut self,
        dst: (&str, i64),
        src: (&str, i64),
        cp_size: i64,
        szr: &str,
    ) {
        // Cold partial-tail path (`0 < szr < cp_size`): zero-fill the aligned `cp_size` destination
        // slot once, then copy `szr` bytes in a compact counted loop instead of 16x unrolling.
        let (dst_base, dst_off) = dst;
        let (src_base, src_off) = src;
        self.emit_cp_async_vec_zero(None, dst_base, dst_off, cp_size);

        let src_ptr = self.tmp(PtxType::U64);
        let is_src32 = matches!(
            self.reg_tys.get(src_base),
            Some(PtxType::U32 | PtxType::B32 | PtxType::S32)
        );
        if is_src32 {
            self.emit_guarded(
                None,
                "cvt",
                &["u64", "u32"],
                vec![reg(&src_ptr), reg(src_base)],
            );
        } else if self.reg_tys.contains_key(src_base) || src_base.starts_with('%') {
            self.emit_guarded(None, "mov", &["u64"], vec![reg(&src_ptr), reg(src_base)]);
        } else {
            self.emit_guarded(
                None,
                "mov",
                &["u64"],
                vec![reg(&src_ptr), PtxOperand::Ident(src_base.to_owned())],
            );
        }
        if src_off != 0 {
            self.emit_guarded(
                None,
                "add",
                &["s64"],
                vec![reg(&src_ptr), reg(&src_ptr), imm(i128::from(src_off))],
            );
        }

        let dst_ptr = self.tmp(PtxType::U32);
        let is_dst64 = matches!(
            self.reg_tys.get(dst_base),
            Some(PtxType::U64 | PtxType::B64 | PtxType::S64)
        );
        if is_dst64 {
            self.emit_guarded(
                None,
                "cvt",
                &["u32", "u64"],
                vec![reg(&dst_ptr), reg(dst_base)],
            );
        } else if self.reg_tys.contains_key(dst_base) || dst_base.starts_with('%') {
            self.emit_guarded(None, "mov", &["u32"], vec![reg(&dst_ptr), reg(dst_base)]);
        } else {
            self.emit_guarded(
                None,
                "mov",
                &["u32"],
                vec![reg(&dst_ptr), PtxOperand::Ident(dst_base.to_owned())],
            );
        }
        if dst_off != 0 {
            self.emit_guarded(
                None,
                "add",
                &["u32"],
                vec![reg(&dst_ptr), reg(&dst_ptr), imm(i128::from(dst_off))],
            );
        }

        let rem = self.tmp(PtxType::U32);
        let b = self.tmp(PtxType::B16);
        let p = self.tmp(PtxType::Pred);
        let loop_lbl = self.label();
        self.emit_guarded(None, "mov", &["u32"], vec![reg(&rem), reg(szr)]);
        self.out.push(PtxStatement::Label(loop_lbl.clone()));
        self.emit_guarded(
            None,
            "ld",
            &["global", "u8"],
            vec![
                reg(&b),
                PtxOperand::Mem {
                    base: src_ptr.clone(),
                    offset: 0,
                },
            ],
        );
        self.emit_guarded(
            None,
            "st",
            &["shared", "u8"],
            vec![
                PtxOperand::Mem {
                    base: dst_ptr.clone(),
                    offset: 0,
                },
                reg(&b),
            ],
        );
        self.emit_guarded(
            None,
            "add",
            &["s64"],
            vec![reg(&src_ptr), reg(&src_ptr), imm(1)],
        );
        self.emit_guarded(
            None,
            "add",
            &["u32"],
            vec![reg(&dst_ptr), reg(&dst_ptr), imm(1)],
        );
        self.emit_guarded(None, "sub", &["u32"], vec![reg(&rem), reg(&rem), imm(1)]);
        self.emit_guarded(
            None,
            "setp",
            &["ne", "u32"],
            vec![reg(&p), reg(&rem), imm(0)],
        );
        self.emit_guarded(
            Some(PtxPredicate {
                reg: p,
                negated: false,
            }),
            "bra",
            &[],
            vec![PtxOperand::Ident(loop_lbl)],
        );
    }

    fn expand_cp_async(&mut self, inst: &PtxInstruction) -> Result<(), CompileError> {
        if inst.modifiers.iter().any(|m| m == "bulk") {
            self.flush_all_deferred_cp_async();
            return self.expand_cp_async_bulk(inst);
        }
        let sub = inst.modifiers.get(1).map(String::as_str).unwrap_or("");
        if sub == "commit_group" {
            if inst.pred.is_some() {
                self.flush_all_deferred_cp_async();
            } else if !self.current_cp_async_group.is_empty() {
                let grp = std::mem::take(&mut self.current_cp_async_group);
                self.deferred_cp_async_groups.push(grp);
            }
            return Ok(());
        }
        if sub == "wait_group" {
            if inst.pred.is_some() {
                self.flush_all_deferred_cp_async();
            } else {
                let keep = match inst.operands.first() {
                    Some(PtxOperand::ImmInt(v)) if *v >= 0 => *v as usize,
                    _ => 0,
                };
                self.flush_cp_async_wait_group(keep);
            }
            return Ok(());
        }
        if sub == "wait_all" || inst.modifiers.iter().any(|m| m.starts_with("mbarrier")) {
            self.flush_all_deferred_cp_async();
            return Ok(());
        }
        let (dst_base, dst_off) = match inst.operands.first() {
            Some(PtxOperand::Mem { base, offset }) => (base.clone(), *offset),
            _ => return Err(err("cp.async expects a shared [dst] operand")),
        };
        let (src_base, src_off) = match inst.operands.get(1) {
            Some(PtxOperand::Mem { base, offset }) => (base.clone(), *offset),
            _ => return Err(err("cp.async expects a global [src] operand")),
        };
        let cp_size = match inst.operands.get(2) {
            Some(PtxOperand::ImmInt(v)) if matches!(*v, 4 | 8 | 16) => *v as i64,
            _ => return Err(err("cp.async cp-size must be 4, 8, or 16")),
        };
        let src_size = inst.operands.get(3).cloned();
        let outer = self.pred.clone();
        match src_size {
            None => {
                // Full copy: vectorized 16B/8B/4B global load + deferred shared store.
                self.emit_cp_async_vec_copy(
                    outer, &dst_base, dst_off, &src_base, src_off, cp_size,
                );
            }
            Some(PtxOperand::ImmInt(v)) if v >= i128::from(cp_size) => {
                self.emit_cp_async_vec_copy(
                    outer, &dst_base, dst_off, &src_base, src_off, cp_size,
                );
            }
            Some(PtxOperand::ImmInt(v)) if v <= 0 => {
                self.flush_all_deferred_cp_async();
                self.emit_cp_async_vec_zero(outer, &dst_base, dst_off, cp_size);
            }
            Some(sz) => {
                // Branchless fast-path when `sz` is provably `{0, cp_size}` (e.g. Triton's
                // `selp.b32 %sz, 16, 0, %mask`): zero staging regs, predicate ld.global on
                // `outer && (sz >= cp_size)`, and defer st.shared guarded by `outer`.
                let is_binary_full_or_zero = matches!(
                    &sz,
                    PtxOperand::Reg(r) if self.binary_cp_sizes.get(r.as_str()) == Some(&cp_size)
                );
                if is_binary_full_or_zero {
                    let nregs = match cp_size {
                        16 => 4,
                        8 => 2,
                        _ => 1,
                    };
                    self.evict_for_deferred_cp_async(nregs);
                    let outer_snap = self.snapshot_pred(outer);
                    let dst_snap = self.snapshot_dst_base(&dst_base);
                    let szr = self.tmp(PtxType::U32);
                    let p_full = self.tmp(PtxType::Pred);
                    match &sz {
                        PtxOperand::Reg(r)
                            if matches!(
                                self.reg_tys.get(r.as_str()),
                                Some(PtxType::U64 | PtxType::B64 | PtxType::S64)
                            ) =>
                        {
                            self.emit_guarded(
                                None,
                                "cvt",
                                &["u32", "u64"],
                                vec![reg(&szr), sz.clone()],
                            );
                        }
                        _ => self.emit_guarded(None, "mov", &["u32"], vec![reg(&szr), sz.clone()]),
                    }
                    self.emit_guarded(
                        None,
                        "setp",
                        &["ge", "u32"],
                        vec![reg(&p_full), reg(&szr), imm(i128::from(cp_size))],
                    );
                    let p_load = if let Some(ref op) = outer_snap {
                        let outer_true = if op.negated {
                            let nt = self.tmp(PtxType::Pred);
                            self.emit_guarded(
                                None,
                                "not",
                                &["pred"],
                                vec![reg(&nt), reg(&op.reg)],
                            );
                            nt
                        } else {
                            op.reg.clone()
                        };
                        let pl = self.tmp(PtxType::Pred);
                        self.emit_guarded(
                            None,
                            "and",
                            &["pred"],
                            vec![reg(&pl), reg(&outer_true), reg(&p_full)],
                        );
                        pl
                    } else {
                        p_full
                    };
                    let val_regs: Vec<String> = (0..nregs).map(|_| self.tmp(PtxType::B32)).collect();
                    for vr in &val_regs {
                        self.emit_guarded(None, "mov", &["b32"], vec![reg(vr), imm(0)]);
                    }
                    let src_mem = PtxOperand::Mem {
                        base: src_base,
                        offset: src_off,
                    };
                    let vec_ops: Vec<PtxOperand> = val_regs.iter().map(|r| reg(r)).collect();
                    let ld_pred = Some(PtxPredicate {
                        reg: p_load,
                        negated: false,
                    });
                    match cp_size {
                        16 => self.emit_guarded(
                            ld_pred,
                            "ld",
                            &["global", "v4", "b32"],
                            vec![PtxOperand::Tuple(vec_ops), src_mem],
                        ),
                        8 => self.emit_guarded(
                            ld_pred,
                            "ld",
                            &["global", "v2", "b32"],
                            vec![PtxOperand::Tuple(vec_ops), src_mem],
                        ),
                        _ => self.emit_guarded(
                            ld_pred,
                            "ld",
                            &["global", "b32"],
                            vec![vec_ops.into_iter().next().expect("b32 reg"), src_mem],
                        ),
                    }
                    self.enqueue_deferred_cp_async_store(DeferredCpAsyncStore {
                        pred: outer_snap,
                        dst_base: dst_snap,
                        dst_off,
                        cp_size,
                        val_regs,
                    });
                    return Ok(());
                }

                // Cold non-binary partial-copy path: flush pending stores before branching.
                self.flush_all_deferred_cp_async();
                let szr = self.tmp(PtxType::U32);
                let p_full = self.tmp(PtxType::Pred);
                let lbl_id = self.counter;
                self.counter += 1;
                let full_lbl = format!("$L__sm80_cp_full_{lbl_id}");
                let done_lbl = format!("$L__sm80_cp_done_{lbl_id}");

                if let Some(outer_p) = &outer {
                    self.emit_guarded(
                        Some(PtxPredicate {
                            reg: outer_p.reg.clone(),
                            negated: !outer_p.negated,
                        }),
                        "bra",
                        &[],
                        vec![PtxOperand::Ident(done_lbl.clone())],
                    );
                }

                match &sz {
                    PtxOperand::ImmInt(_) => {
                        self.emit_guarded(None, "mov", &["u32"], vec![reg(&szr), sz.clone()])
                    }
                    PtxOperand::Reg(r)
                        if matches!(
                            self.reg_tys.get(r.as_str()),
                            Some(PtxType::U64 | PtxType::B64 | PtxType::S64)
                        ) =>
                    {
                        self.emit_guarded(
                            None,
                            "cvt",
                            &["u32", "u64"],
                            vec![reg(&szr), sz.clone()],
                        );
                    }
                    _ => self.emit_guarded(None, "mov", &["u32"], vec![reg(&szr), sz.clone()]),
                }

                self.emit_guarded(
                    None,
                    "setp",
                    &["ge", "u32"],
                    vec![reg(&p_full), reg(&szr), imm(i128::from(cp_size))],
                );
                self.emit_guarded(
                    Some(PtxPredicate {
                        reg: p_full,
                        negated: false,
                    }),
                    "bra",
                    &[],
                    vec![PtxOperand::Ident(full_lbl.clone())],
                );

                // Cold masked / partial path (`src_size < cp_size`)
                let p_zero = self.tmp(PtxType::Pred);
                let part_lbl = format!("$L__sm80_cp_part_{lbl_id}");
                self.emit_guarded(
                    None,
                    "setp",
                    &["ne", "u32"],
                    vec![reg(&p_zero), reg(&szr), imm(0)],
                );
                self.emit_guarded(
                    Some(PtxPredicate {
                        reg: p_zero,
                        negated: false,
                    }),
                    "bra",
                    &[],
                    vec![PtxOperand::Ident(part_lbl.clone())],
                );
                self.emit_cp_async_vec_zero(None, &dst_base, dst_off, cp_size);
                self.emit_guarded(None, "bra", &[], vec![PtxOperand::Ident(done_lbl.clone())]);

                self.out.push(PtxStatement::Label(part_lbl));
                self.emit_cp_async_byte_loop(
                    (&dst_base, dst_off),
                    (&src_base, src_off),
                    cp_size,
                    &szr,
                );
                self.emit_guarded(None, "bra", &[], vec![PtxOperand::Ident(done_lbl.clone())]);

                // Full vector copy (`src_size >= cp_size`)
                self.out.push(PtxStatement::Label(full_lbl));
                self.emit_cp_async_vec_copy(
                    None, &dst_base, dst_off, &src_base, src_off, cp_size,
                );
                self.flush_all_deferred_cp_async();

                self.out.push(PtxStatement::Label(done_lbl));
            }
        }
        Ok(())
    }

    fn expand_cp_async_bulk(&mut self, inst: &PtxInstruction) -> Result<(), CompileError> {
        let mods: Vec<&str> = inst.modifiers.iter().map(String::as_str).collect();
        if mods.contains(&"tensor") {
            return Err(CompileError::LoweringError(
                "TMA tensor-map cp.async.bulk.tensor.* is not supported on AMDA targets".to_owned(),
            ));
        }
        if mods.iter().any(|m| m.contains("multicast")) {
            return Err(CompileError::LoweringError(
                "multi-CTA multicast cp.async.bulk is not supported on AMDA targets".to_owned(),
            ));
        }
        if mods.contains(&"commit_group") || mods.contains(&"wait_group") {
            self.emit("membar", &["cta"], Vec::new());
            return Ok(());
        }
        if mods.contains(&"reduce") {
            return self.expand_cp_reduce_async_bulk(inst, &mods);
        }

        let first_space = mods
            .iter()
            .copied()
            .find(|m| matches!(*m, "shared" | "shared::cta" | "shared::cluster" | "global"));
        let to_shared = matches!(first_space, Some("shared" | "shared::cta" | "shared::cluster"))
            && mods.contains(&"global");
        let to_global = first_space == Some("global")
            && mods.iter().any(|m| matches!(*m, "shared" | "shared::cta"));
        if !to_shared && !to_global {
            return Err(err(format!(
                "unsupported cp.async.bulk modifiers: {}",
                mods.join(".")
            )));
        }

        let (dst_base, dst_off) = match inst.operands.first() {
            Some(PtxOperand::Mem { base, offset }) => (base.clone(), *offset),
            _ => return Err(err("cp.async.bulk expects a [dst] memory operand")),
        };
        let (src_base, src_off) = match inst.operands.get(1) {
            Some(PtxOperand::Mem { base, offset }) => (base.clone(), *offset),
            _ => return Err(err("cp.async.bulk expects a [src] memory operand")),
        };
        let size_op = inst
            .operands
            .get(2)
            .cloned()
            .ok_or_else(|| err("cp.async.bulk missing byte size operand"))?;
        let has_mbar_tx = mods.iter().any(|m| m.starts_with("mbarrier::complete_tx"));
        let has_ignore_oob = mods.contains(&"ignore_oob");
        let has_cp_mask = mods.contains(&"cp_mask");
        let ignore_ops = if has_ignore_oob {
            let left = inst
                .operands
                .get(3)
                .cloned()
                .ok_or_else(|| err("cp.async.bulk.ignore_oob missing ignoreBytesLeft operand"))?;
            let right = inst
                .operands
                .get(4)
                .cloned()
                .ok_or_else(|| err("cp.async.bulk.ignore_oob missing ignoreBytesRight operand"))?;
            Some((left, right))
        } else {
            None
        };
        let cp_mask_op = if has_cp_mask {
            let idx = if has_ignore_oob { 5 } else { 3 };
            Some(
                inst.operands
                    .get(idx)
                    .cloned()
                    .ok_or_else(|| err("cp.async.bulk.cp_mask missing byteMask operand"))?,
            )
        } else {
            None
        };
        let mbar_mem = if has_mbar_tx {
            let idx = if has_ignore_oob { 5 } else { 3 };
            match inst.operands.get(idx) {
                Some(PtxOperand::Mem { base, offset }) => Some((base.clone(), *offset)),
                _ => return Err(err("cp.async.bulk expected [mbar] operand")),
            }
        } else {
            None
        };

        self.with_predicated_region(|b| {
            let total_sz = b.u32_operand(&size_op)?;
            let rem = b.tmp(PtxType::U32);
            b.emit("mov", &["u32"], vec![reg(&rem), reg(&total_sz)]);

            let (s_ptr, g_ptr) = if to_shared {
                (b.addr32(&dst_base, dst_off), b.addr64(&src_base, src_off))
            } else {
                (b.addr32(&src_base, src_off), b.addr64(&dst_base, dst_off))
            };

            if let Some((left_op, right_op)) = ignore_ops {
                let left32 = b.u32_operand(&left_op)?;
                let right32 = b.u32_operand(&right_op)?;
                let skip_sum = b.tmp(PtxType::U32);
                let p_has_bytes = b.tmp(PtxType::Pred);
                let rem_trim = b.tmp(PtxType::U32);
                let left64 = b.tmp(PtxType::U64);
                b.emit("add", &["u32"], vec![reg(&skip_sum), reg(&left32), reg(&right32)]);
                b.emit("setp", &["gt", "u32"], vec![reg(&p_has_bytes), reg(&rem), reg(&skip_sum)]);
                b.emit("sub", &["u32"], vec![reg(&rem_trim), reg(&rem), reg(&skip_sum)]);
                b.emit("selp", &["b32"], vec![reg(&rem), reg(&rem_trim), imm(0), reg(&p_has_bytes)]);
                b.emit("add", &["u32"], vec![reg(&s_ptr), reg(&s_ptr), reg(&left32)]);
                b.emit("cvt", &["u64", "u32"], vec![reg(&left64), reg(&left32)]);
                b.emit("add", &["s64"], vec![reg(&g_ptr), reg(&g_ptr), reg(&left64)]);
            }

            if let Some(mask_op) = cp_mask_op {
                let mask32 = match mask_op {
                    PtxOperand::Reg(r) => {
                        let out_r = b.tmp(PtxType::U32);
                        match b.reg_tys.get(&r).copied() {
                            Some(PtxType::U16 | PtxType::B16 | PtxType::S16) => {
                                b.emit("cvt", &["u32", "u16"], vec![reg(&out_r), reg(&r)]);
                            }
                            _ => {
                                b.emit("mov", &["u32"], vec![reg(&out_r), reg(&r)]);
                            }
                        }
                        out_r
                    }
                    PtxOperand::ImmInt(v) => {
                        let out_r = b.tmp(PtxType::U32);
                        b.emit("mov", &["u32"], vec![reg(&out_r), imm(v)]);
                        out_r
                    }
                    _ => return Err(err("cp.async.bulk.cp_mask expects register or immediate mask")),
                };
                let idx_r = b.tmp(PtxType::U32);
                b.emit("mov", &["u32"], vec![reg(&idx_r), imm(0)]);
                let lbl_mask_loop = b.label();
                let lbl_mask_skip = b.label();
                let lbl_mask_done = b.label();
                b.emit_label(&lbl_mask_loop);
                let p_m_done = b.tmp(PtxType::Pred);
                b.emit("setp", &["ge", "u32"], vec![reg(&p_m_done), reg(&idx_r), reg(&rem)]);
                b.emit_guarded(
                    Some(PtxPredicate {
                        reg: p_m_done,
                        negated: false,
                    }),
                    "bra",
                    &[],
                    vec![PtxOperand::Ident(lbl_mask_done.clone())],
                );
                let lane_bit = b.tmp(PtxType::U32);
                let shifted = b.tmp(PtxType::U32);
                let masked = b.tmp(PtxType::U32);
                let p_skip = b.tmp(PtxType::Pred);
                b.emit("and", &["b32"], vec![reg(&lane_bit), reg(&idx_r), imm(15)]);
                b.emit("shr", &["u32"], vec![reg(&shifted), reg(&mask32), reg(&lane_bit)]);
                b.emit("and", &["b32"], vec![reg(&masked), reg(&shifted), imm(1)]);
                b.emit("setp", &["eq", "u32"], vec![reg(&p_skip), reg(&masked), imm(0)]);
                b.emit_guarded(
                    Some(PtxPredicate {
                        reg: p_skip,
                        negated: false,
                    }),
                    "bra",
                    &[],
                    vec![PtxOperand::Ident(lbl_mask_skip.clone())],
                );
                let mb = b.tmp(PtxType::U16);
                if to_shared {
                    b.emit(
                        "ld",
                        &["global", "u8"],
                        vec![reg(&mb), PtxOperand::Mem { base: g_ptr.clone(), offset: 0 }],
                    );
                    b.emit(
                        "st",
                        &["shared", "u8"],
                        vec![PtxOperand::Mem { base: s_ptr.clone(), offset: 0 }, reg(&mb)],
                    );
                } else {
                    b.emit(
                        "ld",
                        &["shared", "u8"],
                        vec![reg(&mb), PtxOperand::Mem { base: s_ptr.clone(), offset: 0 }],
                    );
                    b.emit(
                        "st",
                        &["global", "u8"],
                        vec![PtxOperand::Mem { base: g_ptr.clone(), offset: 0 }, reg(&mb)],
                    );
                }
                b.emit_label(&lbl_mask_skip);
                b.emit("add", &["u32"], vec![reg(&idx_r), reg(&idx_r), imm(1)]);
                b.emit("add", &["u32"], vec![reg(&s_ptr), reg(&s_ptr), imm(1)]);
                b.emit("add", &["s64"], vec![reg(&g_ptr), reg(&g_ptr), imm(1)]);
                b.emit("bra", &[], vec![PtxOperand::Ident(lbl_mask_loop)]);
                b.emit_label(&lbl_mask_done);
                if let Some((mb_base, mb_off)) = mbar_mem {
                    let mb_addr = b.addr32(&mb_base, mb_off);
                    b.mbarrier_update_cas(&mb_addr, None, Some((&total_sz, true)), None);
                } else {
                    b.emit("membar", &["cta"], Vec::new());
                }
                return Ok(());
            }

            let g_lo = b.tmp(PtxType::U32);
            let align_or = b.tmp(PtxType::U32);
            let align16 = b.tmp(PtxType::U32);
            let p_unaligned16 = b.tmp(PtxType::Pred);
            b.emit("cvt", &["u32", "u64"], vec![reg(&g_lo), reg(&g_ptr)]);
            b.emit("or", &["b32"], vec![reg(&align_or), reg(&g_lo), reg(&s_ptr)]);
            b.emit("and", &["b32"], vec![reg(&align16), reg(&align_or), imm(15)]);
            b.emit("setp", &["ne", "u32"], vec![reg(&p_unaligned16), reg(&align16), imm(0)]);

            let lbl_v4 = b.label();
            let lbl_w4 = b.label();
            let lbl_b1 = b.label();
            let lbl_done = b.label();

            b.emit_guarded(
                Some(PtxPredicate {
                    reg: p_unaligned16,
                    negated: false,
                }),
                "bra",
                &[],
                vec![PtxOperand::Ident(lbl_w4.clone())],
            );

            // 16-byte vectorized copy loop
            b.emit_label(&lbl_v4);
            let p_lt16 = b.tmp(PtxType::Pred);
            b.emit("setp", &["lt", "u32"], vec![reg(&p_lt16), reg(&rem), imm(16)]);
            b.emit_guarded(
                Some(PtxPredicate {
                    reg: p_lt16,
                    negated: false,
                }),
                "bra",
                &[],
                vec![PtxOperand::Ident(lbl_w4.clone())],
            );
            let v0 = b.tmp(PtxType::U32);
            let v1 = b.tmp(PtxType::U32);
            let v2 = b.tmp(PtxType::U32);
            let v3 = b.tmp(PtxType::U32);
            let tup = PtxOperand::Tuple(vec![reg(&v0), reg(&v1), reg(&v2), reg(&v3)]);
            if to_shared {
                b.emit(
                    "ld",
                    &["global", "v4", "u32"],
                    vec![
                        tup.clone(),
                        PtxOperand::Mem {
                            base: g_ptr.clone(),
                            offset: 0,
                        },
                    ],
                );
                b.emit(
                    "st",
                    &["shared", "v4", "u32"],
                    vec![
                        PtxOperand::Mem {
                            base: s_ptr.clone(),
                            offset: 0,
                        },
                        tup,
                    ],
                );
            } else {
                b.emit(
                    "ld",
                    &["shared", "v4", "u32"],
                    vec![
                        tup.clone(),
                        PtxOperand::Mem {
                            base: s_ptr.clone(),
                            offset: 0,
                        },
                    ],
                );
                b.emit(
                    "st",
                    &["global", "v4", "u32"],
                    vec![
                        PtxOperand::Mem {
                            base: g_ptr.clone(),
                            offset: 0,
                        },
                        tup,
                    ],
                );
            }
            b.emit("add", &["s64"], vec![reg(&g_ptr), reg(&g_ptr), imm(16)]);
            b.emit("add", &["u32"], vec![reg(&s_ptr), reg(&s_ptr), imm(16)]);
            b.emit("sub", &["u32"], vec![reg(&rem), reg(&rem), imm(16)]);
            b.emit("bra", &[], vec![PtxOperand::Ident(lbl_v4)]);

            // 4-byte word loop (when 4B-aligned)
            b.emit_label(&lbl_w4);
            let align4 = b.tmp(PtxType::U32);
            let p_unaligned4 = b.tmp(PtxType::Pred);
            b.emit("and", &["b32"], vec![reg(&align4), reg(&align_or), imm(3)]);
            b.emit("setp", &["ne", "u32"], vec![reg(&p_unaligned4), reg(&align4), imm(0)]);
            b.emit_guarded(
                Some(PtxPredicate {
                    reg: p_unaligned4,
                    negated: false,
                }),
                "bra",
                &[],
                vec![PtxOperand::Ident(lbl_b1.clone())],
            );

            let lbl_w4_loop = b.label();
            b.emit_label(&lbl_w4_loop);
            let p_lt4 = b.tmp(PtxType::Pred);
            b.emit("setp", &["lt", "u32"], vec![reg(&p_lt4), reg(&rem), imm(4)]);
            b.emit_guarded(
                Some(PtxPredicate {
                    reg: p_lt4,
                    negated: false,
                }),
                "bra",
                &[],
                vec![PtxOperand::Ident(lbl_b1.clone())],
            );
            let w0 = b.tmp(PtxType::U32);
            if to_shared {
                b.emit(
                    "ld",
                    &["global", "u32"],
                    vec![
                        reg(&w0),
                        PtxOperand::Mem {
                            base: g_ptr.clone(),
                            offset: 0,
                        },
                    ],
                );
                b.emit(
                    "st",
                    &["shared", "u32"],
                    vec![
                        PtxOperand::Mem {
                            base: s_ptr.clone(),
                            offset: 0,
                        },
                        reg(&w0),
                    ],
                );
            } else {
                b.emit(
                    "ld",
                    &["shared", "u32"],
                    vec![
                        reg(&w0),
                        PtxOperand::Mem {
                            base: s_ptr.clone(),
                            offset: 0,
                        },
                    ],
                );
                b.emit(
                    "st",
                    &["global", "u32"],
                    vec![
                        PtxOperand::Mem {
                            base: g_ptr.clone(),
                            offset: 0,
                        },
                        reg(&w0),
                    ],
                );
            }
            b.emit("add", &["s64"], vec![reg(&g_ptr), reg(&g_ptr), imm(4)]);
            b.emit("add", &["u32"], vec![reg(&s_ptr), reg(&s_ptr), imm(4)]);
            b.emit("sub", &["u32"], vec![reg(&rem), reg(&rem), imm(4)]);
            b.emit("bra", &[], vec![PtxOperand::Ident(lbl_w4_loop)]);

            // 1-byte tail loop
            b.emit_label(&lbl_b1);
            let p_done = b.tmp(PtxType::Pred);
            b.emit("setp", &["eq", "u32"], vec![reg(&p_done), reg(&rem), imm(0)]);
            b.emit_guarded(
                Some(PtxPredicate {
                    reg: p_done,
                    negated: false,
                }),
                "bra",
                &[],
                vec![PtxOperand::Ident(lbl_done.clone())],
            );
            let b0 = b.tmp(PtxType::U16);
            if to_shared {
                b.emit(
                    "ld",
                    &["global", "u8"],
                    vec![
                        reg(&b0),
                        PtxOperand::Mem {
                            base: g_ptr.clone(),
                            offset: 0,
                        },
                    ],
                );
                b.emit(
                    "st",
                    &["shared", "u8"],
                    vec![
                        PtxOperand::Mem {
                            base: s_ptr.clone(),
                            offset: 0,
                        },
                        reg(&b0),
                    ],
                );
            } else {
                b.emit(
                    "ld",
                    &["shared", "u8"],
                    vec![
                        reg(&b0),
                        PtxOperand::Mem {
                            base: s_ptr.clone(),
                            offset: 0,
                        },
                    ],
                );
                b.emit(
                    "st",
                    &["global", "u8"],
                    vec![
                        PtxOperand::Mem {
                            base: g_ptr.clone(),
                            offset: 0,
                        },
                        reg(&b0),
                    ],
                );
            }
            b.emit("add", &["s64"], vec![reg(&g_ptr), reg(&g_ptr), imm(1)]);
            b.emit("add", &["u32"], vec![reg(&s_ptr), reg(&s_ptr), imm(1)]);
            b.emit("sub", &["u32"], vec![reg(&rem), reg(&rem), imm(1)]);
            b.emit("bra", &[], vec![PtxOperand::Ident(lbl_b1)]);

            b.emit_label(&lbl_done);
            if let Some((mb_base, mb_off)) = mbar_mem {
                let mb_addr = b.addr32(&mb_base, mb_off);
                b.mbarrier_update_cas(&mb_addr, None, Some((&total_sz, true)), None);
            } else {
                b.emit("membar", &["cta"], Vec::new());
            }
            Ok(())
        })
    }

    /// Atomically updates a 64-bit `.shared` `mbarrier` state word:
    /// `[15:0] = init_arrivals`, `[31:16] = rem_arrivals`, `[55:32] = tx_bytes (i24)`, `[63:56] = phase`.
    fn mbarrier_update_cas(
        &mut self,
        mbar_addr32: &str,
        arr_sub32: Option<&str>,
        tx_delta32: Option<(&str, bool)>,
        old_phase_dst: Option<&str>,
    ) {
        self.emit("membar", &["cta"], Vec::new());
        let lbl_cas = self.label();
        self.emit_label(&lbl_cas);

        let old = self.tmp(PtxType::U64);
        self.emit(
            "ld",
            &["volatile", "shared", "u64"],
            vec![
                reg(&old),
                PtxOperand::Mem {
                    base: mbar_addr32.to_owned(),
                    offset: 0,
                },
            ],
        );

        let init_c = self.tmp(PtxType::U64);
        let rem_sh = self.tmp(PtxType::U64);
        let rem_a = self.tmp(PtxType::U64);
        let tx_sh = self.tmp(PtxType::U64);
        let tx_cur = self.tmp(PtxType::U64);
        let ph_sh = self.tmp(PtxType::U64);
        let phase = self.tmp(PtxType::U64);

        self.emit("and", &["b64"], vec![reg(&init_c), reg(&old), imm(0xFFFF)]);
        self.emit("shr", &["u64"], vec![reg(&rem_sh), reg(&old), imm(16)]);
        self.emit("and", &["b64"], vec![reg(&rem_a), reg(&rem_sh), imm(0xFFFF)]);
        self.emit("shr", &["u64"], vec![reg(&tx_sh), reg(&old), imm(32)]);
        self.emit("and", &["b64"], vec![reg(&tx_cur), reg(&tx_sh), imm(0xFF_FFFF)]);
        self.emit("shr", &["u64"], vec![reg(&ph_sh), reg(&old), imm(56)]);
        self.emit("and", &["b64"], vec![reg(&phase), reg(&ph_sh), imm(0xFF)]);

        let rem_next = if let Some(cnt32) = arr_sub32 {
            let cnt64 = self.tmp(PtxType::U64);
            let p_ge = self.tmp(PtxType::Pred);
            let diff = self.tmp(PtxType::U64);
            let out_rem = self.tmp(PtxType::U64);
            self.emit("cvt", &["u64", "u32"], vec![reg(&cnt64), reg(cnt32)]);
            self.emit("setp", &["ge", "u64"], vec![reg(&p_ge), reg(&rem_a), reg(&cnt64)]);
            self.emit("sub", &["u64"], vec![reg(&diff), reg(&rem_a), reg(&cnt64)]);
            self.emit(
                "selp",
                &["b64"],
                vec![reg(&out_rem), reg(&diff), imm(0), reg(&p_ge)],
            );
            out_rem
        } else {
            rem_a
        };

        let tx_next = if let Some((tx32, is_sub)) = tx_delta32 {
            let txd64 = self.tmp(PtxType::U64);
            let raw = self.tmp(PtxType::U64);
            let masked = self.tmp(PtxType::U64);
            self.emit("cvt", &["u64", "u32"], vec![reg(&txd64), reg(tx32)]);
            let op = if is_sub { "sub" } else { "add" };
            self.emit(op, &["u64"], vec![reg(&raw), reg(&tx_cur), reg(&txd64)]);
            self.emit("and", &["b64"], vec![reg(&masked), reg(&raw), imm(0xFF_FFFF)]);
            masked
        } else {
            tx_cur
        };

        let rem_or_tx = self.tmp(PtxType::U64);
        let p_done = self.tmp(PtxType::Pred);
        let ph_inc = self.tmp(PtxType::U64);
        let next_rem = self.tmp(PtxType::U64);
        let next_tx = self.tmp(PtxType::U64);
        let next_ph = self.tmp(PtxType::U64);

        self.emit("or", &["b64"], vec![reg(&rem_or_tx), reg(&rem_next), reg(&tx_next)]);
        self.emit("setp", &["eq", "u64"], vec![reg(&p_done), reg(&rem_or_tx), imm(0)]);
        self.emit("add", &["u64"], vec![reg(&ph_inc), reg(&phase), imm(1)]);
        self.emit("and", &["b64"], vec![reg(&ph_inc), reg(&ph_inc), imm(0xFF)]);
        self.emit(
            "selp",
            &["b64"],
            vec![reg(&next_rem), reg(&init_c), reg(&rem_next), reg(&p_done)],
        );
        self.emit(
            "selp",
            &["b64"],
            vec![reg(&next_tx), imm(0), reg(&tx_next), reg(&p_done)],
        );
        self.emit(
            "selp",
            &["b64"],
            vec![reg(&next_ph), reg(&ph_inc), reg(&phase), reg(&p_done)],
        );

        let s_rem = self.tmp(PtxType::U64);
        let s_tx = self.tmp(PtxType::U64);
        let s_ph = self.tmp(PtxType::U64);
        let new_w = self.tmp(PtxType::U64);
        self.emit("shl", &["b64"], vec![reg(&s_rem), reg(&next_rem), imm(16)]);
        self.emit("shl", &["b64"], vec![reg(&s_tx), reg(&next_tx), imm(32)]);
        self.emit("shl", &["b64"], vec![reg(&s_ph), reg(&next_ph), imm(56)]);
        self.emit("or", &["b64"], vec![reg(&new_w), reg(&init_c), reg(&s_rem)]);
        self.emit("or", &["b64"], vec![reg(&new_w), reg(&new_w), reg(&s_tx)]);
        self.emit("or", &["b64"], vec![reg(&new_w), reg(&new_w), reg(&s_ph)]);

        let prev = self.tmp(PtxType::U64);
        let p_retry = self.tmp(PtxType::Pred);
        self.emit(
            "atom",
            &["shared", "cas", "b64"],
            vec![
                reg(&prev),
                PtxOperand::Mem {
                    base: mbar_addr32.to_owned(),
                    offset: 0,
                },
                reg(&old),
                reg(&new_w),
            ],
        );
        self.emit("setp", &["ne", "u64"], vec![reg(&p_retry), reg(&prev), reg(&old)]);
        self.emit_guarded(
            Some(PtxPredicate {
                reg: p_retry,
                negated: false,
            }),
            "bra",
            &[],
            vec![PtxOperand::Ident(lbl_cas)],
        );

        if let Some(dst) = old_phase_dst {
            let is32 = matches!(
                self.reg_tys.get(dst),
                Some(PtxType::U32 | PtxType::B32 | PtxType::S32)
            );
            if is32 {
                self.emit("cvt", &["u32", "u64"], vec![reg(dst), reg(&phase)]);
            } else {
                self.emit("mov", &["b64"], vec![reg(dst), reg(&phase)]);
            }
        }
    }

    fn expand_mov_b128(&mut self, inst: &PtxInstruction) -> Result<(), CompileError> {
        if inst.operands.len() != 2 {
            return Err(err("mov.b128 expects 2 operands (dst, src)"));
        }
        let dst = &inst.operands[0];
        let src = &inst.operands[1];
        let b128_pair = |r: &str| -> Result<(String, String), CompileError> {
            self.b128_pairs
                .get(r)
                .cloned()
                .ok_or_else(|| err(format!("mov.b128 references undeclared .b128 register '{r}'")))
        };
        match (dst, src) {
            (PtxOperand::Reg(d), PtxOperand::Reg(s)) => {
                let (d_lo, d_hi) = b128_pair(d)?;
                let (s_lo, s_hi) = b128_pair(s)?;
                self.emit("mov", &["b64"], vec![reg(&d_lo), reg(&s_lo)]);
                self.emit("mov", &["b64"], vec![reg(&d_hi), reg(&s_hi)]);
            }
            (PtxOperand::Reg(d), PtxOperand::Tuple(items)) if items.len() == 2 => {
                let (d_lo, d_hi) = b128_pair(d)?;
                self.emit("mov", &["b64"], vec![reg(&d_lo), items[0].clone()]);
                self.emit("mov", &["b64"], vec![reg(&d_hi), items[1].clone()]);
            }
            (PtxOperand::Reg(d), PtxOperand::Tuple(items)) if items.len() == 4 => {
                let (d_lo, d_hi) = b128_pair(d)?;
                self.emit(
                    "mov",
                    &["b64"],
                    vec![reg(&d_lo), PtxOperand::Tuple(vec![items[0].clone(), items[1].clone()])],
                );
                self.emit(
                    "mov",
                    &["b64"],
                    vec![reg(&d_hi), PtxOperand::Tuple(vec![items[2].clone(), items[3].clone()])],
                );
            }
            (PtxOperand::Tuple(items), PtxOperand::Reg(s)) if items.len() == 2 => {
                let (s_lo, s_hi) = b128_pair(s)?;
                self.emit("mov", &["b64"], vec![items[0].clone(), reg(&s_lo)]);
                self.emit("mov", &["b64"], vec![items[1].clone(), reg(&s_hi)]);
            }
            (PtxOperand::Tuple(items), PtxOperand::Reg(s)) if items.len() == 4 => {
                let (s_lo, s_hi) = b128_pair(s)?;
                self.emit(
                    "mov",
                    &["b64"],
                    vec![PtxOperand::Tuple(vec![items[0].clone(), items[1].clone()]), reg(&s_lo)],
                );
                self.emit(
                    "mov",
                    &["b64"],
                    vec![PtxOperand::Tuple(vec![items[2].clone(), items[3].clone()]), reg(&s_hi)],
                );
            }
            (PtxOperand::Reg(d), PtxOperand::ImmInt(v)) => {
                let (d_lo, d_hi) = b128_pair(d)?;
                let lo = (*v as u128) as u64 as i128;
                let hi = ((*v as u128) >> 64) as u64 as i128;
                self.emit("mov", &["b64"], vec![reg(&d_lo), imm(lo)]);
                self.emit("mov", &["b64"], vec![reg(&d_hi), imm(hi)]);
            }
            _ => {
                return Err(err(format!(
                    "unsupported mov.b128 operand form: dst={dst:?}, src={src:?}"
                )));
            }
        }
        Ok(())
    }

    fn expand_ldst_b128(&mut self, inst: &PtxInstruction) -> Result<(), CompileError> {
        let mut new_mods: Vec<&str> = Vec::with_capacity(inst.modifiers.len() + 1);
        for m in &inst.modifiers {
            if m == "b128" {
                new_mods.push("v2");
                new_mods.push("b64");
            } else {
                new_mods.push(m.as_str());
            }
        }
        let mut new_ops = Vec::with_capacity(inst.operands.len());
        for op in &inst.operands {
            match op {
                PtxOperand::Reg(r) => {
                    if let Some((lo, hi)) = self.b128_pairs.get(r) {
                        new_ops.push(PtxOperand::Tuple(vec![reg(lo), reg(hi)]));
                    } else {
                        new_ops.push(op.clone());
                    }
                }
                _ => new_ops.push(op.clone()),
            }
        }
        self.emit(&inst.opcode, &new_mods, new_ops);
        Ok(())
    }

    /// Lowers single-CTA `clusterlaunchcontrol.*` using valid no-cancel semantics:
    /// `try_cancel` is an optional Blackwell work-stealing hint, so writing a zeroed 16-byte
    /// response (not canceled) and completing `mbarrier` tx bytes preserves exact semantics on
    /// AMDA GPUs. Multi-CTA cluster forms remain rejected for multi-arch fatbin fallback.
    fn expand_clusterlaunchcontrol(&mut self, inst: &PtxInstruction) -> Result<(), CompileError> {
        let mods: Vec<&str> = inst.modifiers.iter().map(String::as_str).collect();
        if self.is_multi_cta_cluster
            || mods.iter().any(|m| m.contains("cluster") || *m == "multicast")
        {
            return Err(err(
                "multi-CTA cluster op 'clusterlaunchcontrol' is not supported on AMDA targets",
            ));
        }
        if mods.contains(&"try_cancel") {
            let Some(PtxOperand::Mem { base, offset }) = inst.operands.first().cloned() else {
                return Err(err("clusterlaunchcontrol.try_cancel expects [smem_addr] operand"));
            };
            let mb_mem = match inst.operands.get(1) {
                Some(PtxOperand::Mem { base, offset }) => Some((base.clone(), *offset)),
                _ => None,
            };
            let has_mbar_tx = mods.iter().any(|m| m.starts_with("mbarrier::complete_tx"));
            return self.with_predicated_region(|b| {
                let smem_a = b.addr32(&base, offset);
                let z0 = b.tmp(PtxType::B64);
                b.emit("mov", &["b64"], vec![reg(&z0), imm(0)]);
                b.emit(
                    "st",
                    &["shared", "v2", "b64"],
                    vec![
                        PtxOperand::Mem {
                            base: smem_a,
                            offset: 0,
                        },
                        PtxOperand::Tuple(vec![reg(&z0), reg(&z0)]),
                    ],
                );
                if has_mbar_tx {
                    if let Some((mb_base, mb_off)) = mb_mem {
                        let mb_a = b.addr32(&mb_base, mb_off);
                        let sz16 = b.tmp(PtxType::U32);
                        b.emit("mov", &["u32"], vec![reg(&sz16), imm(16)]);
                        b.mbarrier_update_cas(&mb_a, None, Some((&sz16, true)), None);
                    }
                } else {
                    b.emit("membar", &["cta"], Vec::new());
                }
                Ok(())
            });
        }
        if mods.contains(&"query_cancel") {
            if mods.contains(&"is_canceled") {
                let Some(dst) = inst.operands.first().cloned() else {
                    return Err(err("clusterlaunchcontrol.query_cancel.is_canceled missing dst"));
                };
                let src_lo = match inst.operands.get(1) {
                    Some(PtxOperand::Reg(r)) => self
                        .b128_pairs
                        .get(r)
                        .map(|(lo, _)| reg(lo))
                        .unwrap_or_else(|| imm(0)),
                    _ => imm(0),
                };
                self.emit("setp", &["ne", "u64"], vec![dst, src_lo, imm(0)]);
                return Ok(());
            }
            if mods.iter().any(|m| m.starts_with("get_first_ctaid")) {
                match inst.operands.first() {
                    Some(PtxOperand::Reg(d)) => {
                        self.emit("mov", &["u32"], vec![reg(d), imm(0)]);
                    }
                    Some(PtxOperand::Tuple(items)) => {
                        for item in items {
                            self.emit("mov", &["u32"], vec![item.clone(), imm(0)]);
                        }
                    }
                    _ => {
                        return Err(err(
                            "clusterlaunchcontrol.query_cancel.get_first_ctaid missing dst",
                        ));
                    }
                }
                return Ok(());
            }
        }
        Err(err(format!(
            "unsupported clusterlaunchcontrol instruction: clusterlaunchcontrol.{}",
            mods.join(".")
        )))
    }

    fn expand_mbarrier(&mut self, inst: &PtxInstruction) -> Result<(), CompileError> {
        let mods: Vec<&str> = inst.modifiers.iter().map(String::as_str).collect();
        if mods.contains(&"cluster")
            && mods.iter().any(|m| m.contains("shared::cluster"))
            && inst.operands.iter().any(|o| matches!(o, PtxOperand::Reg(r) if r.contains("cluster")))
        {
            return Err(err("multi-CTA cluster mbarrier is not supported on AMDA targets"));
        }
        let Some(&sub) = mods.first() else {
            return Err(err("mbarrier missing sub-operation modifier"));
        };
        match sub {
            "init" => {
                let (base, off) = match inst.operands.first() {
                    Some(PtxOperand::Mem { base, offset }) => (base.clone(), *offset),
                    _ => return Err(err("mbarrier.init expects [addr]")),
                };
                let cnt_op = inst
                    .operands
                    .get(1)
                    .cloned()
                    .ok_or_else(|| err("mbarrier.init expects arrival count"))?;
                let mb_addr = self.addr32(&base, off);
                let cnt32 = self.u32_operand(&cnt_op)?;
                let cnt64 = self.tmp(PtxType::U64);
                let sh = self.tmp(PtxType::U64);
                let init_w = self.tmp(PtxType::U64);
                self.emit("cvt", &["u64", "u32"], vec![reg(&cnt64), reg(&cnt32)]);
                self.emit("and", &["b64"], vec![reg(&cnt64), reg(&cnt64), imm(0xFFFF)]);
                self.emit("shl", &["b64"], vec![reg(&sh), reg(&cnt64), imm(16)]);
                self.emit("or", &["b64"], vec![reg(&init_w), reg(&cnt64), reg(&sh)]);
                self.emit(
                    "st",
                    &["volatile", "shared", "u64"],
                    vec![
                        PtxOperand::Mem {
                            base: mb_addr,
                            offset: 0,
                        },
                        reg(&init_w),
                    ],
                );
                Ok(())
            }
            "inval" => {
                let (base, off) = match inst.operands.first() {
                    Some(PtxOperand::Mem { base, offset }) => (base.clone(), *offset),
                    _ => return Err(err("mbarrier.inval expects [addr]")),
                };
                let mb_addr = self.addr32(&base, off);
                self.emit(
                    "st",
                    &["shared", "u64"],
                    vec![
                        PtxOperand::Mem {
                            base: mb_addr,
                            offset: 0,
                        },
                        imm(0),
                    ],
                );
                Ok(())
            }
            "expect_tx" | "complete_tx" => {
                let (base, off) = match inst.operands.first() {
                    Some(PtxOperand::Mem { base, offset }) => (base.clone(), *offset),
                    _ => return Err(err(format!("mbarrier.{sub} expects [addr]"))),
                };
                let tx_op = inst
                    .operands
                    .get(1)
                    .cloned()
                    .ok_or_else(|| err(format!("mbarrier.{sub} expects tx_count")))?;
                let is_sub = sub == "complete_tx";
                self.with_predicated_region(|b| {
                    let mb_addr = b.addr32(&base, off);
                    let tx32 = b.u32_operand(&tx_op)?;
                    b.mbarrier_update_cas(&mb_addr, None, Some((&tx32, is_sub)), None);
                    Ok(())
                })
            }
            "arrive" => {
                let has_expect_tx = mods.contains(&"expect_tx");
                let has_nocomplete = mods.contains(&"noComplete");
                let (state_dst, mem_idx) = match inst.operands.first() {
                    Some(PtxOperand::Mem { .. }) => (None, 0usize),
                    Some(PtxOperand::Ident(s)) if s == "_" => (None, 1usize),
                    Some(PtxOperand::Reg(r)) if r == "_" => (None, 1usize),
                    Some(PtxOperand::Reg(r)) => (Some(r.clone()), 1usize),
                    _ => return Err(err("mbarrier.arrive expects state register, '_', or [addr]")),
                };
                let (base, off) = match inst.operands.get(mem_idx) {
                    Some(PtxOperand::Mem { base, offset }) => (base.clone(), *offset),
                    _ => return Err(err("mbarrier.arrive expects [addr] operand")),
                };
                let extra_op = inst.operands.get(mem_idx + 1).cloned();
                self.with_predicated_region(|b| {
                    let mb_addr = b.addr32(&base, off);
                    if has_nocomplete {
                        if let Some(ref dst) = state_dst {
                            let cur = b.tmp(PtxType::U64);
                            let ph = b.tmp(PtxType::U64);
                            b.emit(
                                "ld",
                                &["volatile", "shared", "u64"],
                                vec![
                                    reg(&cur),
                                    PtxOperand::Mem {
                                        base: mb_addr,
                                        offset: 0,
                                    },
                                ],
                            );
                            b.emit("shr", &["u64"], vec![reg(&ph), reg(&cur), imm(56)]);
                            b.emit("and", &["b64"], vec![reg(dst), reg(&ph), imm(0xFF)]);
                        }
                        return Ok(());
                    }
                    if has_expect_tx {
                        let tx_op = extra_op
                            .ok_or_else(|| err("mbarrier.arrive.expect_tx missing tx_count"))?;
                        let one32 = b.u32_operand(&PtxOperand::ImmInt(1))?;
                        let tx32 = b.u32_operand(&tx_op)?;
                        b.mbarrier_update_cas(
                            &mb_addr,
                            Some(&one32),
                            Some((&tx32, false)),
                            state_dst.as_deref(),
                        );
                    } else {
                        let cnt_op = extra_op.unwrap_or(PtxOperand::ImmInt(1));
                        let cnt32 = b.u32_operand(&cnt_op)?;
                        b.mbarrier_update_cas(&mb_addr, Some(&cnt32), None, state_dst.as_deref());
                    }
                    Ok(())
                })
            }
            "try_wait" | "test_wait" => {
                let is_parity = mods.contains(&"parity");
                let Some(PtxOperand::Reg(wait_pred)) = inst.operands.first() else {
                    return Err(err(format!("mbarrier.{sub} expects destination predicate")));
                };
                let (base, off) = match inst.operands.get(1) {
                    Some(PtxOperand::Mem { base, offset }) => (base.clone(), *offset),
                    _ => return Err(err(format!("mbarrier.{sub} expects [addr] operand"))),
                };
                let state_or_parity = inst
                    .operands
                    .get(2)
                    .cloned()
                    .ok_or_else(|| err(format!("mbarrier.{sub} missing state/parity operand")))?;
                let mb_addr = self.addr32(&base, off);
                let cur = self.tmp(PtxType::U64);
                let ph_sh = self.tmp(PtxType::U64);
                let cur_ph = self.tmp(PtxType::U64);
                self.emit(
                    "ld",
                    &["volatile", "shared", "u64"],
                    vec![
                        reg(&cur),
                        PtxOperand::Mem {
                            base: mb_addr,
                            offset: 0,
                        },
                    ],
                );
                self.emit("shr", &["u64"], vec![reg(&ph_sh), reg(&cur), imm(56)]);
                if is_parity {
                    let cur_par = self.tmp(PtxType::U32);
                    let req_par = self.u32_operand(&state_or_parity)?;
                    let req_bit = self.tmp(PtxType::U32);
                    self.emit("cvt", &["u32", "u64"], vec![reg(&cur_par), reg(&ph_sh)]);
                    self.emit("and", &["b32"], vec![reg(&cur_par), reg(&cur_par), imm(1)]);
                    self.emit("and", &["b32"], vec![reg(&req_bit), reg(&req_par), imm(1)]);
                    self.emit(
                        "setp",
                        &["ne", "u32"],
                        vec![reg(wait_pred), reg(&cur_par), reg(&req_bit)],
                    );
                } else {
                    let st64 = self.u64_operand(&state_or_parity)?;
                    let st_ph = self.tmp(PtxType::U64);
                    self.emit("and", &["b64"], vec![reg(&cur_ph), reg(&ph_sh), imm(0xFF)]);
                    self.emit("and", &["b64"], vec![reg(&st_ph), reg(&st64), imm(0xFF)]);
                    self.emit(
                        "setp",
                        &["ne", "u64"],
                        vec![reg(wait_pred), reg(&cur_ph), reg(&st_ph)],
                    );
                }
                self.emit("membar", &["cta"], Vec::new());
                Ok(())
            }
            "pending_count" => {
                let Some(PtxOperand::Reg(dst)) = inst.operands.first() else {
                    return Err(err("mbarrier.pending_count expects destination register"));
                };
                self.emit("mov", &["u32"], vec![reg(dst), imm(0)]);
                Ok(())
            }
            _ => Err(err(format!(
                "unsupported mbarrier instruction: mbarrier.{}",
                mods.join(".")
            ))),
        }
    }

    fn lane_parts(&mut self) -> (String, String, String) {
        let lane = self.tmp(PtxType::U32);
        let g = self.tmp(PtxType::U32);
        let t = self.tmp(PtxType::U32);
        self.emit("mov", &["u32"], vec![reg(&lane), reg("%laneid")]);
        self.emit("and", &["b32"], vec![reg(&lane), reg(&lane), imm(31)]);
        self.emit("shr", &["u32"], vec![reg(&g), reg(&lane), imm(2)]);
        self.emit("and", &["b32"], vec![reg(&t), reg(&lane), imm(3)]);
        (lane, g, t)
    }

    fn shfl_idx(&mut self, dst: &str, src: &str, lane_reg: &str) {
        self.emit(
            "shfl",
            &["sync", "idx", "b32"],
            vec![reg(dst), reg(src), reg(lane_reg), imm(31), imm(0xffff_ffff)],
        );
    }

    fn expand_ldmatrix(&mut self, inst: &PtxInstruction) -> Result<(), CompileError> {
        if !inst.modifiers.iter().any(|m| m == "m8n8")
            || !inst.modifiers.iter().any(|m| m == "b16")
        {
            return Err(err(format!(
                "unsupported ldmatrix shape/type: ldmatrix.{}",
                inst.modifiers.join(".")
            )));
        }
        let count = if inst.modifiers.iter().any(|m| m == "x4") {
            4
        } else if inst.modifiers.iter().any(|m| m == "x2") {
            2
        } else {
            1
        };
        let trans = inst.modifiers.iter().any(|m| m == "trans");
        let dsts: Vec<String> = match inst.operands.first() {
            Some(PtxOperand::Tuple(items)) => items
                .iter()
                .map(|o| match o {
                    PtxOperand::Reg(r) => Ok(r.clone()),
                    _ => Err(err("ldmatrix destination must be registers")),
                })
                .collect::<Result<_, _>>()?,
            Some(PtxOperand::Reg(r)) => vec![r.clone()],
            _ => return Err(err("ldmatrix missing destination")),
        };
        if dsts.len() != count {
            return Err(err("ldmatrix destination count does not match .x1/.x2/.x4"));
        }
        let (base, off) = match inst.operands.get(1) {
            Some(PtxOperand::Mem { base, offset }) => (base.clone(), *offset),
            _ => return Err(err("ldmatrix expects a [shared address] operand")),
        };
        let addr = self.addr32(&base, off);
        let (_lane, g, t) = self.lane_parts();
        if !trans {
            // d_i = word at rowaddr_i[g] + 4*t, rowaddr_i[r] supplied by lane 8*i + r.
            let toff = self.tmp(PtxType::U32);
            self.emit("shl", &["b32"], vec![reg(&toff), reg(&t), imm(2)]);
            for (i, d) in dsts.iter().enumerate() {
                let src_lane = self.tmp(PtxType::U32);
                let ra = self.tmp(PtxType::U32);
                self.emit("add", &["u32"], vec![reg(&src_lane), reg(&g), imm(8 * i as i128)]);
                self.shfl_idx(&ra, &addr, &src_lane);
                self.emit("add", &["u32"], vec![reg(&ra), reg(&ra), reg(&toff)]);
                self.emit("ld", &["shared", "b32"], vec![reg(d), PtxOperand::Mem { base: ra, offset: 0 }]);
            }
        } else {
            // d_i = { M_i[2t][g], M_i[2t+1][g] }: rows 2t, 2t+1 of matrix i, column g.
            let t2 = self.tmp(PtxType::U32);
            let goff = self.tmp(PtxType::U32);
            self.emit("shl", &["b32"], vec![reg(&t2), reg(&t), imm(1)]);
            self.emit("shl", &["b32"], vec![reg(&goff), reg(&g), imm(1)]);
            for (i, d) in dsts.iter().enumerate() {
                let mut halves = Vec::with_capacity(2);
                for h in 0..2i128 {
                    let src_lane = self.tmp(PtxType::U32);
                    let ra = self.tmp(PtxType::U32);
                    let v16 = self.tmp(PtxType::B16);
                    let v32 = self.tmp(PtxType::U32);
                    self.emit(
                        "add",
                        &["u32"],
                        vec![reg(&src_lane), reg(&t2), imm(8 * i as i128 + h)],
                    );
                    self.shfl_idx(&ra, &addr, &src_lane);
                    self.emit("add", &["u32"], vec![reg(&ra), reg(&ra), reg(&goff)]);
                    self.emit("ld", &["shared", "b16"], vec![reg(&v16), PtxOperand::Mem { base: ra, offset: 0 }]);
                    self.emit("cvt", &["u32", "u16"], vec![reg(&v32), reg(&v16)]);
                    halves.push(v32);
                }
                let hi = self.tmp(PtxType::U32);
                self.emit("shl", &["b32"], vec![reg(&hi), reg(&halves[1]), imm(16)]);
                self.emit("or", &["b32"], vec![reg(d), reg(&halves[0]), reg(&hi)]);
            }
        }
        Ok(())
    }

    fn expand_cp_reduce_async_bulk(
        &mut self,
        inst: &PtxInstruction,
        mods: &[&str],
    ) -> Result<(), CompileError> {
        if mods.contains(&"shared::cluster") {
            return Err(CompileError::LoweringError(
                "multi-CTA multicast cp.async.bulk is not supported on AMDA targets".to_owned(),
            ));
        }
        if !mods.contains(&"global")
            || !mods.iter().any(|m| matches!(*m, "shared" | "shared::cta"))
        {
            return Err(err(format!(
                "unsupported cp.reduce.async.bulk spaces: {}",
                mods.join(".")
            )));
        }
        let red_op = mods
            .iter()
            .copied()
            .find(|m| matches!(*m, "add" | "min" | "max" | "inc" | "dec" | "and" | "or" | "xor"))
            .ok_or_else(|| {
                err(format!(
                    "unsupported cp.reduce.async.bulk op: {}",
                    mods.join(".")
                ))
            })?;
        let (ptx_ty, ty_str, elem_bytes) = if mods.contains(&"f64") {
            (PtxType::F64, "f64", 8i64)
        } else if mods.contains(&"f32") {
            (PtxType::F32, "f32", 4)
        } else if mods.contains(&"f16") {
            (PtxType::F16, "f16", 2)
        } else if mods.contains(&"bf16") {
            (PtxType::Bf16, "bf16", 2)
        } else if mods.contains(&"u64") {
            (PtxType::U64, "u64", 8)
        } else if mods.contains(&"s64") {
            (PtxType::S64, "s64", 8)
        } else if mods.contains(&"b64") {
            (PtxType::B64, "b64", 8)
        } else if mods.contains(&"s32") {
            (PtxType::S32, "s32", 4)
        } else if mods.contains(&"b32") {
            (PtxType::B32, "b32", 4)
        } else {
            (PtxType::U32, "u32", 4)
        };

        let (dst_base, dst_off) = match inst.operands.first() {
            Some(PtxOperand::Mem { base, offset }) => (base.clone(), *offset),
            _ => return Err(err("cp.reduce.async.bulk expects global [dst] operand")),
        };
        let (src_base, src_off) = match inst.operands.get(1) {
            Some(PtxOperand::Mem { base, offset }) => (base.clone(), *offset),
            _ => return Err(err("cp.reduce.async.bulk expects shared [src] operand")),
        };
        let size_op = inst
            .operands
            .get(2)
            .cloned()
            .ok_or_else(|| err("cp.reduce.async.bulk missing byte size operand"))?;
        let has_mbar_tx = mods.iter().any(|m| m.starts_with("mbarrier::complete_tx"));
        let mbar_mem = if has_mbar_tx {
            match inst.operands.get(3) {
                Some(PtxOperand::Mem { base, offset }) => Some((base.clone(), *offset)),
                _ => return Err(err("cp.reduce.async.bulk expected [mbar] operand")),
            }
        } else {
            None
        };

        self.with_predicated_region(|b| {
            let total_sz = b.u32_operand(&size_op)?;
            let rem = b.tmp(PtxType::U32);
            b.emit("mov", &["u32"], vec![reg(&rem), reg(&total_sz)]);
            let g_ptr = b.addr64(&dst_base, dst_off);
            let s_ptr = b.addr32(&src_base, src_off);
            let lbl_loop = b.label();
            let lbl_done = b.label();
            b.emit_label(&lbl_loop);
            let p_lt = b.tmp(PtxType::Pred);
            b.emit(
                "setp",
                &["lt", "u32"],
                vec![reg(&p_lt), reg(&rem), imm(i128::from(elem_bytes))],
            );
            b.emit_guarded(
                Some(PtxPredicate {
                    reg: p_lt,
                    negated: false,
                }),
                "bra",
                &[],
                vec![PtxOperand::Ident(lbl_done.clone())],
            );
            let val = b.tmp(ptx_ty);
            let old = b.tmp(ptx_ty);
            b.emit(
                "ld",
                &["shared", ty_str],
                vec![
                    reg(&val),
                    PtxOperand::Mem {
                        base: s_ptr.clone(),
                        offset: 0,
                    },
                ],
            );
            b.emit(
                "atom",
                &["global", red_op, ty_str],
                vec![
                    reg(&old),
                    PtxOperand::Mem {
                        base: g_ptr.clone(),
                        offset: 0,
                    },
                    reg(&val),
                ],
            );
            b.emit(
                "add",
                &["s64"],
                vec![reg(&g_ptr), reg(&g_ptr), imm(i128::from(elem_bytes))],
            );
            b.emit(
                "add",
                &["u32"],
                vec![reg(&s_ptr), reg(&s_ptr), imm(i128::from(elem_bytes))],
            );
            b.emit(
                "sub",
                &["u32"],
                vec![reg(&rem), reg(&rem), imm(i128::from(elem_bytes))],
            );
            b.emit("bra", &[], vec![PtxOperand::Ident(lbl_loop)]);
            b.emit_label(&lbl_done);
            if let Some((mb_base, mb_off)) = &mbar_mem {
                let mb_addr = b.addr32(mb_base, *mb_off);
                b.mbarrier_update_cas(&mb_addr, None, Some((&total_sz, true)), None);
            }
            Ok(())
        })
    }

    fn expand_stmatrix(&mut self, inst: &PtxInstruction) -> Result<(), CompileError> {
        if inst.modifiers.iter().any(|m| m == "shared::cluster") {
            return Err(CompileError::LoweringError(
                "multi-CTA distributed shared memory stmatrix.shared::cluster is not supported on AMDA targets"
                    .to_owned(),
            ));
        }
        if !inst.modifiers.iter().any(|m| m == "m8n8")
            || !inst.modifiers.iter().any(|m| m == "b16")
        {
            return Err(err(format!(
                "unsupported stmatrix shape/type: stmatrix.{}",
                inst.modifiers.join(".")
            )));
        }
        let count = if inst.modifiers.iter().any(|m| m == "x4") {
            4
        } else if inst.modifiers.iter().any(|m| m == "x2") {
            2
        } else {
            1
        };
        let trans = inst.modifiers.iter().any(|m| m == "trans");
        let (base, off) = match inst.operands.first() {
            Some(PtxOperand::Mem { base, offset }) => (base.clone(), *offset),
            _ => return Err(err("stmatrix expects a [shared address] operand")),
        };
        let srcs: Vec<String> = match inst.operands.get(1) {
            Some(PtxOperand::Tuple(items)) => items
                .iter()
                .map(|o| match o {
                    PtxOperand::Reg(r) => Ok(r.clone()),
                    _ => Err(err("stmatrix source must be registers")),
                })
                .collect::<Result<_, _>>()?,
            Some(PtxOperand::Reg(r)) => vec![r.clone()],
            _ => return Err(err("stmatrix missing source tuple")),
        };
        if srcs.len() != count {
            return Err(err("stmatrix source count does not match .x1/.x2/.x4"));
        }
        let addr = self.addr32(&base, off);
        let (_lane, g, t) = self.lane_parts();
        if !trans {
            let toff = self.tmp(PtxType::U32);
            self.emit("shl", &["b32"], vec![reg(&toff), reg(&t), imm(2)]);
            for (i, s) in srcs.iter().enumerate() {
                let src_lane = self.tmp(PtxType::U32);
                let ra = self.tmp(PtxType::U32);
                self.emit("add", &["u32"], vec![reg(&src_lane), reg(&g), imm(8 * i as i128)]);
                self.shfl_idx(&ra, &addr, &src_lane);
                self.emit("add", &["u32"], vec![reg(&ra), reg(&ra), reg(&toff)]);
                self.emit(
                    "st",
                    &["shared", "b32"],
                    vec![PtxOperand::Mem { base: ra, offset: 0 }, reg(s)],
                );
            }
        } else {
            let t2 = self.tmp(PtxType::U32);
            let goff = self.tmp(PtxType::U32);
            self.emit("shl", &["b32"], vec![reg(&t2), reg(&t), imm(1)]);
            self.emit("shl", &["b32"], vec![reg(&goff), reg(&g), imm(1)]);
            for (i, s) in srcs.iter().enumerate() {
                for h in 0..2i128 {
                    let src_lane = self.tmp(PtxType::U32);
                    let ra = self.tmp(PtxType::U32);
                    let shifted = if h == 0 {
                        s.clone()
                    } else {
                        let sh = self.tmp(PtxType::U32);
                        self.emit("shr", &["b32"], vec![reg(&sh), reg(s), imm(16)]);
                        sh
                    };
                    let v16 = self.tmp(PtxType::B16);
                    self.emit("cvt", &["u16", "u32"], vec![reg(&v16), reg(&shifted)]);
                    self.emit(
                        "add",
                        &["u32"],
                        vec![reg(&src_lane), reg(&t2), imm(8 * i as i128 + h)],
                    );
                    self.shfl_idx(&ra, &addr, &src_lane);
                    self.emit("add", &["u32"], vec![reg(&ra), reg(&ra), reg(&goff)]);
                    self.emit(
                        "st",
                        &["shared", "b16"],
                        vec![PtxOperand::Mem { base: ra, offset: 0 }, reg(&v16)],
                    );
                }
            }
        }
        Ok(())
    }

    /// Expands `movmatrix.sync.aligned.m8n8.trans.b16 dst, src` via 32-lane warp shuffle transpose.
    fn expand_movmatrix(&mut self, inst: &PtxInstruction) -> Result<(), CompileError> {
        let Some(PtxOperand::Reg(dst)) = inst.operands.first() else {
            return Err(err("movmatrix expected destination register"));
        };
        let Some(src_op) = inst.operands.get(1) else {
            return Err(err("movmatrix missing source operand"));
        };
        let src = match src_op {
            PtxOperand::Reg(r) => r.clone(),
            other => {
                let s = self.tmp(PtxType::B32);
                self.emit("mov", &["b32"], vec![reg(&s), other.clone()]);
                s
            }
        };
        let (_lane, g, t) = self.lane_parts();
        let t8 = self.tmp(PtxType::U32);
        let g_half = self.tmp(PtxType::U32);
        let lane_lo = self.tmp(PtxType::U32);
        let lane_hi = self.tmp(PtxType::U32);
        self.emit("shl", &["b32"], vec![reg(&t8), reg(&t), imm(3)]);
        self.emit("shr", &["b32"], vec![reg(&g_half), reg(&g), imm(1)]);
        self.emit("add", &["u32"], vec![reg(&lane_lo), reg(&t8), reg(&g_half)]);
        self.emit("add", &["u32"], vec![reg(&lane_hi), reg(&lane_lo), imm(4)]);

        let v_lo = self.tmp(PtxType::U32);
        let v_hi = self.tmp(PtxType::U32);
        self.shfl_idx(&v_lo, &src, &lane_lo);
        self.shfl_idx(&v_hi, &src, &lane_hi);

        let j_odd = self.tmp(PtxType::U32);
        let j_even = self.tmp(PtxType::U32);
        let sh_lo = self.tmp(PtxType::U32);
        let sh_hi = self.tmp(PtxType::U32);
        let lo_sh = self.tmp(PtxType::U32);
        let lo_16 = self.tmp(PtxType::U32);
        let hi_sh = self.tmp(PtxType::U32);
        let hi_16 = self.tmp(PtxType::U32);

        self.emit("and", &["b32"], vec![reg(&j_odd), reg(&g), imm(1)]);
        self.emit("xor", &["b32"], vec![reg(&j_even), reg(&j_odd), imm(1)]);
        self.emit("shl", &["b32"], vec![reg(&sh_lo), reg(&j_odd), imm(4)]);
        self.emit("shl", &["b32"], vec![reg(&sh_hi), reg(&j_even), imm(4)]);
        self.emit("shr", &["b32"], vec![reg(&lo_sh), reg(&v_lo), reg(&sh_lo)]);
        self.emit("and", &["b32"], vec![reg(&lo_16), reg(&lo_sh), imm(0x0000_FFFF)]);
        self.emit("shl", &["b32"], vec![reg(&hi_sh), reg(&v_hi), reg(&sh_hi)]);
        self.emit("and", &["b32"], vec![reg(&hi_16), reg(&hi_sh), imm(0xFFFF_0000)]);
        self.emit("or", &["b32"], vec![reg(dst), reg(&lo_16), reg(&hi_16)]);
        Ok(())
    }

    /// Unpacks a packed 16-bit pair register into two f32 registers.
    fn unpack_pair(&mut self, packed: &str, bf16: bool) -> (String, String) {
        let lo16 = self.tmp(PtxType::B16);
        let hi16 = self.tmp(PtxType::B16);
        let lo = self.tmp(PtxType::F32);
        let hi = self.tmp(PtxType::F32);
        self.emit(
            "mov",
            &["b32"],
            vec![PtxOperand::Tuple(vec![reg(&lo16), reg(&hi16)]), reg(packed)],
        );
        let src = if bf16 { "bf16" } else { "f16" };
        self.emit("cvt", &["f32", src], vec![reg(&lo), reg(&lo16)]);
        self.emit("cvt", &["f32", src], vec![reg(&hi), reg(&hi16)]);
        (lo, hi)
    }

    fn pack_f16_accumulators(&mut self, d: &[String], acc: &[String]) {
        for (pair_idx, dst) in d.iter().enumerate() {
            let lo16 = self.tmp(PtxType::B16);
            let hi16 = self.tmp(PtxType::B16);
            self.emit("cvt", &["rn", "f16", "f32"], vec![reg(&lo16), reg(&acc[2 * pair_idx])]);
            self.emit(
                "cvt",
                &["rn", "f16", "f32"],
                vec![reg(&hi16), reg(&acc[2 * pair_idx + 1])],
            );
            self.emit(
                "mov",
                &["b32"],
                vec![reg(dst), PtxOperand::Tuple(vec![reg(&lo16), reg(&hi16)])],
            );
        }
    }

    fn expand_mma(&mut self, inst: &PtxInstruction) -> Result<(), CompileError> {
        let mods: Vec<&str> = inst.modifiers.iter().map(String::as_str).collect();
        let is_sp = mods.iter().any(|m| *m == "sp" || m.starts_with("sp::"));
        let satfinite = mods.contains(&"satfinite");
        let int_types: Vec<&str> = mods
            .iter()
            .copied()
            .filter(|m| matches!(*m, "s32" | "s8" | "u8"))
            .collect();
        if is_sp {
            if !mods.contains(&"row") || !mods.contains(&"col") {
                return Err(err(format!("unsupported mma shape/layout: {}", mods.join("."))));
            }
            if (mods.contains(&"m16n8k64") || mods.contains(&"m16n8k32"))
                && int_types.len() == 4
                && int_types[0] == "s32"
                && int_types[3] == "s32"
                && matches!(int_types[1], "s8" | "u8")
                && matches!(int_types[2], "s8" | "u8")
            {
                let ab_n = if mods.contains(&"m16n8k64") { 4 } else { 2 };
                if self.try_outline_mma_sp(inst, &mods, PtxType::S32, 4, ab_n)? {
                    return Ok(());
                }
                return self.expand_mma_sp_int8(
                    inst,
                    mods.contains(&"m16n8k64"),
                    int_types[1] == "s8",
                    int_types[2] == "s8",
                    satfinite,
                );
            }
            let fp8_types: Vec<&str> = mods
                .iter()
                .copied()
                .filter(|m| matches!(*m, "f32" | "f16" | "e4m3" | "e5m2"))
                .collect();
            if mods.contains(&"m16n8k64")
                && fp8_types.len() == 4
                && matches!(fp8_types[0], "f32" | "f16")
                && fp8_types[0] == fp8_types[3]
                && matches!(fp8_types[1], "e4m3" | "e5m2")
                && matches!(fp8_types[2], "e4m3" | "e5m2")
            {
                let f16_acc = fp8_types[0] == "f16";
                let (cd_ty, cd_n) = if f16_acc { (PtxType::B32, 2) } else { (PtxType::F32, 4) };
                if self.try_outline_mma_sp(inst, &mods, cd_ty, cd_n, 4)? {
                    return Ok(());
                }
                return self.expand_mma_sp_fp8_m16n8k64(
                    inst,
                    f16_acc,
                    fp8_types[1] == "e5m2",
                    fp8_types[2] == "e5m2",
                );
            }
            let ftypes: Vec<&str> = mods
                .iter()
                .copied()
                .filter(|m| matches!(*m, "f32" | "f16" | "bf16" | "tf32"))
                .collect();
            if (mods.contains(&"m16n8k32") || mods.contains(&"m16n8k16"))
                && ftypes.len() == 4
                && ((ftypes[0] == "f32"
                    && ftypes[3] == "f32"
                    && matches!(ftypes[1], "f16" | "bf16")
                    && ftypes[1] == ftypes[2])
                    || ftypes == ["f16", "f16", "f16", "f16"])
            {
                let k32_sp = mods.contains(&"m16n8k32");
                let f16_acc = ftypes[0] == "f16";
                let (cd_ty, cd_n) = if f16_acc { (PtxType::B32, 2) } else { (PtxType::F32, 4) };
                let ab_n = if k32_sp { 4 } else { 2 };
                if self.try_outline_mma_sp(inst, &mods, cd_ty, cd_n, ab_n)? {
                    return Ok(());
                }
                return self.expand_mma_sp_f16_bf16(
                    inst,
                    k32_sp,
                    ftypes[1] == "bf16",
                    f16_acc,
                );
            }
            if (mods.contains(&"m16n8k16") || mods.contains(&"m16n8k8"))
                && ftypes == ["f32", "tf32", "tf32", "f32"]
            {
                let k16_sp = mods.contains(&"m16n8k16");
                let ab_n = if k16_sp { 4 } else { 2 };
                if self.try_outline_mma_sp(inst, &mods, PtxType::F32, 4, ab_n)? {
                    return Ok(());
                }
                return self.expand_mma_sp_tf32(inst, k16_sp);
            }
            return Err(err(format!("unsupported mma shape/layout: {}", mods.join("."))));
        }
        let m8n8k16 = mods.contains(&"m8n8k16");
        let k32 = mods.contains(&"m16n8k32");
        let k16 = mods.contains(&"m16n8k16");
        let k8 = mods.contains(&"m16n8k8");
        if !(m8n8k16 || k32 || k16 || k8) || !mods.contains(&"row") || !mods.contains(&"col") {
            return Err(err(format!("unsupported mma shape/layout: {}", mods.join("."))));
        }
        if int_types.len() == 4
            && int_types[0] == "s32"
            && int_types[3] == "s32"
            && matches!(int_types[1], "s8" | "u8")
            && matches!(int_types[2], "s8" | "u8")
            && (m8n8k16 || k16 || k32)
        {
            if m8n8k16 {
                return self.expand_mma_m8n8k16_int8(
                    inst,
                    int_types[1] == "s8",
                    int_types[2] == "s8",
                    satfinite,
                );
            }
            return self.expand_mma_int8(
                inst,
                k32,
                int_types[1] == "s8",
                int_types[2] == "s8",
                satfinite,
            );
        }
        if m8n8k16 {
            return Err(err(format!("unsupported mma shape/types: {}", mods.join("."))));
        }
        if k32 {
            let fp8_types: Vec<&str> = mods
                .iter()
                .copied()
                .filter(|m| matches!(*m, "f32" | "e4m3" | "e5m2"))
                .collect();
            if fp8_types.len() == 4
                && fp8_types[0] == "f32"
                && fp8_types[3] == "f32"
                && matches!(fp8_types[1], "e4m3" | "e5m2")
                && matches!(fp8_types[2], "e4m3" | "e5m2")
            {
                return self.expand_mma_fp8_m16n8k32(
                    inst,
                    fp8_types[1] == "e5m2",
                    fp8_types[2] == "e5m2",
                );
            }
            return Err(err(format!("unsupported mma shape/types: {}", mods.join("."))));
        }
        let tf32 = mods == [
            "sync", "aligned", "m16n8k8", "row", "col", "f32", "tf32", "tf32", "f32",
        ];
        let types: Vec<&str> = mods
            .iter()
            .copied()
            .filter(|m| matches!(*m, "f32" | "f16" | "bf16" | "tf32"))
            .collect();
        // Expect `.f32.{f16|bf16}.{f16|bf16}.f32` or `.f16.f16.f16.f16`.
        let f16_accum = types == ["f16", "f16", "f16", "f16"];
        let f32_accum = types.len() == 4
            && types[0] == "f32"
            && types[3] == "f32"
            && matches!(types[1], "f16" | "bf16")
            && types[1] == types[2];
        if !(tf32 || f16_accum || f32_accum) {
            return Err(err(format!("unsupported mma types: {}", mods.join("."))));
        }
        let bf16 = types[1] == "bf16";
        let regs_of = |op: Option<&PtxOperand>, n: usize, what: &str| -> Result<Vec<String>, CompileError> {
            match op {
                Some(PtxOperand::Tuple(items)) if items.len() == n => items
                    .iter()
                    .map(|o| match o {
                        PtxOperand::Reg(r) => Ok(r.clone()),
                        _ => Err(err(format!("mma {what} fragment must be registers"))),
                    })
                    .collect(),
                _ => Err(err(format!("mma {what} fragment must have {n} registers"))),
            }
        };
        let a_n = if k16 || tf32 { 4 } else { 2 };
        let b_n = if k16 || tf32 { 2 } else { 1 };
        let cd_n = if f16_accum { 2 } else { 4 };
        let d = regs_of(inst.operands.first(), cd_n, "D")?;
        let a = regs_of(inst.operands.get(1), a_n, "A")?;
        let b = regs_of(inst.operands.get(2), b_n, "B")?;
        let c = regs_of(inst.operands.get(3), cd_n, "C")?;

        // Accumulators start from C (copied/unpacked so D may alias C).
        let acc: Vec<String> = if f16_accum {
            let (c00, c01) = self.unpack_pair(&c[0], false);
            let (c10, c11) = self.unpack_pair(&c[1], false);
            vec![c00, c01, c10, c11]
        } else {
            let v: Vec<String> = (0..4).map(|_| self.tmp(PtxType::F32)).collect();
            for (dst, src) in v.iter().zip(&c) {
                self.emit("mov", &["f32"], vec![reg(dst), reg(src)]);
            }
            v
        };
        // The scalar path accumulates in f32 and rounds once per PTX MMA.
        // Preserve that boundary while reusing the existing hardware lowering.
        if self.keep_hw_mma_sync && inst.pred.is_none() && mods == [
            "sync", "aligned", "m16n8k16", "row", "col", "f16", "f16", "f16", "f16",
        ] {
            let tuple = PtxOperand::Tuple(acc.iter().map(|r| reg(r)).collect());
            self.emit(
                "mma",
                &["sync", "aligned", "m16n8k16", "row", "col", "f32", "f16", "f16", "f32"],
                vec![tuple.clone(), inst.operands[1].clone(), inst.operands[2].clone(), tuple],
            );
            self.pack_f16_accumulators(&d, &acc);
            return Ok(());
        }
        let (lane, _g, t) = self.lane_parts();
        let row_base = self.tmp(PtxType::U32); // lane & ~3
        self.emit("and", &["b32"], vec![reg(&row_base), reg(&lane), imm(!3i128 & 0xffff_ffff)]);
        let col0 = self.tmp(PtxType::U32); // (2t) << 2
        let col1 = self.tmp(PtxType::U32); // (2t + 1) << 2
        self.emit("shl", &["b32"], vec![reg(&col0), reg(&t), imm(3)]);
        self.emit("add", &["u32"], vec![reg(&col1), reg(&col0), imm(4)]);

        // TF32 has one element per register. Like packed K16, A0/A1
        // cover rows g/g+8 and A2/A3 repeat those rows for the upper K half.
        // Producers handle rounding. Ignore the low 13 bits without rounding again.
        let (mut a, mut b) = (a, b);
        if tf32 {
            for src in a.iter_mut().chain(&mut b) {
                let bits = self.tmp(PtxType::B32);
                self.emit("and", &["b32"], vec![reg(&bits), reg(src), imm(0xffff_e000)]);
                *src = bits;
            }
        }
        let steps = if k16 || tf32 { 8 } else { 4 };
        for kp in 0..steps {
            let sub = i128::from(kp & 3);
            let hi_k = kp >= 4;
            let (a_g, a_g8) = if hi_k { (&a[2], &a[3]) } else { (&a[0], &a[1]) };
            let b_reg = if hi_k { &b[1] } else { &b[0] };
            let la = self.tmp(PtxType::U32);
            let lb0 = self.tmp(PtxType::U32);
            let lb1 = self.tmp(PtxType::U32);
            self.emit("or", &["b32"], vec![reg(&la), reg(&row_base), imm(sub)]);
            self.emit("or", &["b32"], vec![reg(&lb0), reg(&col0), imm(sub)]);
            self.emit("or", &["b32"], vec![reg(&lb1), reg(&col1), imm(sub)]);
            let va = self.tmp(PtxType::B32);
            let va8 = self.tmp(PtxType::B32);
            let vb0 = self.tmp(PtxType::B32);
            let vb1 = self.tmp(PtxType::B32);
            let (a_g, a_g8, b_reg) = (a_g.clone(), a_g8.clone(), b_reg.clone());
            self.shfl_idx(&va, &a_g, &la);
            self.shfl_idx(&va8, &a_g8, &la);
            self.shfl_idx(&vb0, &b_reg, &lb0);
            self.shfl_idx(&vb1, &b_reg, &lb1);
            if tf32 {
                let values = [&va, &va8, &vb0, &vb1].map(|bits| {
                    let value = self.tmp(PtxType::F32);
                    self.emit("mov", &["b32"], vec![reg(&value), reg(bits)]);
                    value
                });
                for (i, dst) in acc.iter().enumerate() {
                    let x = &values[i / 2];
                    let y = &values[2 + i % 2];
                    self.emit("fma", MMA_FMA, vec![reg(dst), reg(x), reg(y), reg(dst)]);
                }
                continue;
            }
            let (a0, a1) = self.unpack_pair(&va, bf16);
            let (a80, a81) = self.unpack_pair(&va8, bf16);
            let (b00, b01) = self.unpack_pair(&vb0, bf16);
            let (b10, b11) = self.unpack_pair(&vb1, bf16);
            for (accr, (x0, x1), (y0, y1)) in [
                (&acc[0], (&a0, &a1), (&b00, &b01)),
                (&acc[1], (&a0, &a1), (&b10, &b11)),
                (&acc[2], (&a80, &a81), (&b00, &b01)),
                (&acc[3], (&a80, &a81), (&b10, &b11)),
            ] {
                let accr = accr.clone();
                self.emit("fma", MMA_FMA, vec![reg(&accr), reg(x0), reg(y0), reg(&accr)]);
                self.emit("fma", MMA_FMA, vec![reg(&accr), reg(x1), reg(y1), reg(&accr)]);
            }
        }
        if f16_accum {
            self.pack_f16_accumulators(&d, &acc);
        } else {
            for (dst, src) in d.iter().zip(&acc) {
                self.emit("mov", &["f32"], vec![reg(dst), reg(src)]);
            }
        }
        Ok(())
    }

    /// Expands Turing `mma.sync.aligned.m8n8k16.row.col{.satfinite}.s32.{s8,u8}.{s8,u8}.s32`
    /// (`{d0, d1}, {a0}, {b0}, {c0, c1}`) using 32-lane `shfl.sync.idx` + hardware `dp4a`.
    fn expand_mma_m8n8k16_int8(
        &mut self,
        inst: &PtxInstruction,
        a_signed: bool,
        b_signed: bool,
        satfinite: bool,
    ) -> Result<(), CompileError> {
        let regs_of =
            |op: Option<&PtxOperand>, n: usize, what: &str| -> Result<Vec<String>, CompileError> {
                match op {
                    Some(PtxOperand::Tuple(items)) if items.len() == n => items
                        .iter()
                        .map(|o| match o {
                            PtxOperand::Reg(r) => Ok(r.clone()),
                            _ => Err(err(format!("mma {what} fragment must be registers"))),
                        })
                        .collect(),
                    Some(PtxOperand::Reg(r)) if n == 1 => Ok(vec![r.clone()]),
                    _ => Err(err(format!("mma {what} fragment must have {n} registers"))),
                }
            };
        let d = regs_of(inst.operands.first(), 2, "D")?;
        let a = regs_of(inst.operands.get(1), 1, "A")?;
        let b = regs_of(inst.operands.get(2), 1, "B")?;
        let c = regs_of(inst.operands.get(3), 2, "C")?;

        let (lane, _g, t) = self.lane_parts();
        let c_saved: Vec<String> = if satfinite {
            let v: Vec<String> = (0..2).map(|_| self.tmp(PtxType::S32)).collect();
            for (dst, src) in v.iter().zip(&c) {
                self.emit("mov", &["b32"], vec![reg(dst), reg(src)]);
            }
            v
        } else {
            Vec::new()
        };
        let acc: Vec<String> = (0..2).map(|_| self.tmp(PtxType::S32)).collect();
        for (dst, src) in acc.iter().zip(&c) {
            if satfinite {
                self.emit("mov", &["b32"], vec![reg(dst), imm(0)]);
            } else {
                self.emit("mov", &["b32"], vec![reg(dst), reg(src)]);
            }
        }
        let row_base = self.tmp(PtxType::U32);
        self.emit(
            "and",
            &["b32"],
            vec![reg(&row_base), reg(&lane), imm(!3i128 & 0xffff_ffff)],
        );
        let col0 = self.tmp(PtxType::U32);
        let col1 = self.tmp(PtxType::U32);
        self.emit("shl", &["b32"], vec![reg(&col0), reg(&t), imm(3)]);
        self.emit("add", &["u32"], vec![reg(&col1), reg(&col0), imm(4)]);

        let ta = if a_signed { "s32" } else { "u32" };
        let tb = if b_signed { "s32" } else { "u32" };
        for kq in 0..4 {
            let sub = i128::from(kq);
            let la = self.tmp(PtxType::U32);
            let lb0 = self.tmp(PtxType::U32);
            let lb1 = self.tmp(PtxType::U32);
            self.emit("or", &["b32"], vec![reg(&la), reg(&row_base), imm(sub)]);
            self.emit("or", &["b32"], vec![reg(&lb0), reg(&col0), imm(sub)]);
            self.emit("or", &["b32"], vec![reg(&lb1), reg(&col1), imm(sub)]);
            let va = self.tmp(PtxType::B32);
            let vb0 = self.tmp(PtxType::B32);
            let vb1 = self.tmp(PtxType::B32);
            self.shfl_idx(&va, &a[0], &la);
            self.shfl_idx(&vb0, &b[0], &lb0);
            self.shfl_idx(&vb1, &b[0], &lb1);
            for (accr, y) in [(&acc[0], &vb0), (&acc[1], &vb1)] {
                let accr = accr.clone();
                self.emit("dp4a", &[ta, tb], vec![reg(&accr), reg(&va), reg(y), reg(&accr)]);
            }
        }
        if satfinite {
            for ((dst, cin), dot) in d.iter().zip(&c_saved).zip(&acc) {
                self.emit("add", &["sat", "s32"], vec![reg(dst), reg(cin), reg(dot)]);
            }
        } else {
            for (dst, src) in d.iter().zip(&acc) {
                self.emit("mov", &["b32"], vec![reg(dst), reg(src)]);
            }
        }
        Ok(())
    }

    /// Expands `mma.sync.aligned.{m16n8k16,m16n8k32}.row.col{.satfinite}.s32.{s8,u8}.{s8,u8}.s32`
    /// using packed 4-byte `shfl.sync.idx` + hardware `dp4a.{s32,u32}.{s32,u32}` (`v_dot4_i32_i8`).
    fn expand_mma_int8(
        &mut self,
        inst: &PtxInstruction,
        k32: bool,
        a_signed: bool,
        b_signed: bool,
        satfinite: bool,
    ) -> Result<(), CompileError> {
        let regs_of = |op: Option<&PtxOperand>, n: usize, what: &str| -> Result<Vec<String>, CompileError> {
            match op {
                Some(PtxOperand::Tuple(items)) if items.len() == n => items
                    .iter()
                    .map(|o| match o {
                        PtxOperand::Reg(r) => Ok(r.clone()),
                        _ => Err(err(format!("mma {what} fragment must be registers"))),
                    })
                    .collect(),
                Some(PtxOperand::Reg(r)) if n == 1 => Ok(vec![r.clone()]),
                _ => Err(err(format!("mma {what} fragment must have {n} registers"))),
            }
        };
        let a_n = if k32 { 4 } else { 2 };
        let b_n = if k32 { 2 } else { 1 };
        let d = regs_of(inst.operands.first(), 4, "D")?;
        let a = regs_of(inst.operands.get(1), a_n, "A")?;
        let b = regs_of(inst.operands.get(2), b_n, "B")?;
        let c = regs_of(inst.operands.get(3), 4, "C")?;

        let (lane, _g, t) = self.lane_parts();
        let c_saved: Vec<String> = if satfinite {
            let v: Vec<String> = (0..4).map(|_| self.tmp(PtxType::S32)).collect();
            for (dst, src) in v.iter().zip(&c) {
                self.emit("mov", &["b32"], vec![reg(dst), reg(src)]);
            }
            v
        } else {
            Vec::new()
        };
        let acc: Vec<String> = (0..4).map(|_| self.tmp(PtxType::S32)).collect();
        for (dst, src) in acc.iter().zip(&c) {
            if satfinite {
                self.emit("mov", &["b32"], vec![reg(dst), imm(0)]);
            } else {
                self.emit("mov", &["b32"], vec![reg(dst), reg(src)]);
            }
        }
        let row_base = self.tmp(PtxType::U32);
        self.emit("and", &["b32"], vec![reg(&row_base), reg(&lane), imm(!3i128 & 0xffff_ffff)]);
        let col0 = self.tmp(PtxType::U32);
        let col1 = self.tmp(PtxType::U32);
        self.emit("shl", &["b32"], vec![reg(&col0), reg(&t), imm(3)]);
        self.emit("add", &["u32"], vec![reg(&col1), reg(&col0), imm(4)]);

        let ta = if a_signed { "s32" } else { "u32" };
        let tb = if b_signed { "s32" } else { "u32" };
        let kquads = if k32 { 8 } else { 4 };
        for kq in 0..kquads {
            let sub = i128::from(kq & 3);
            let hi_k = kq >= 4;
            let (a_g, a_g8) = if hi_k { (&a[2], &a[3]) } else { (&a[0], &a[1]) };
            let b_reg = if hi_k { &b[1] } else { &b[0] };
            let la = self.tmp(PtxType::U32);
            let lb0 = self.tmp(PtxType::U32);
            let lb1 = self.tmp(PtxType::U32);
            self.emit("or", &["b32"], vec![reg(&la), reg(&row_base), imm(sub)]);
            self.emit("or", &["b32"], vec![reg(&lb0), reg(&col0), imm(sub)]);
            self.emit("or", &["b32"], vec![reg(&lb1), reg(&col1), imm(sub)]);
            let va = self.tmp(PtxType::B32);
            let va8 = self.tmp(PtxType::B32);
            let vb0 = self.tmp(PtxType::B32);
            let vb1 = self.tmp(PtxType::B32);
            let (a_g, a_g8, b_reg) = (a_g.clone(), a_g8.clone(), b_reg.clone());
            self.shfl_idx(&va, &a_g, &la);
            self.shfl_idx(&va8, &a_g8, &la);
            self.shfl_idx(&vb0, &b_reg, &lb0);
            self.shfl_idx(&vb1, &b_reg, &lb1);
            for (accr, x, y) in [
                (&acc[0], &va, &vb0),
                (&acc[1], &va, &vb1),
                (&acc[2], &va8, &vb0),
                (&acc[3], &va8, &vb1),
            ] {
                let accr = accr.clone();
                self.emit("dp4a", &[ta, tb], vec![reg(&accr), reg(x), reg(y), reg(&accr)]);
            }
        }
        if satfinite {
            for ((dst, cin), dot) in d.iter().zip(&c_saved).zip(&acc) {
                self.emit("add", &["sat", "s32"], vec![reg(dst), reg(cin), reg(dot)]);
            }
        } else {
            for (dst, src) in d.iter().zip(&acc) {
                self.emit("mov", &["b32"], vec![reg(dst), reg(src)]);
            }
        }
        Ok(())
    }

    fn unpack_fp8x4_to_f32(&mut self, packed_b32: &str, is_e5m2: bool) -> [String; 4] {
        let src_fmt = if is_e5m2 { "e5m2x2" } else { "e4m3x2" };
        let lo16 = self.tmp(PtxType::B16);
        let hi32 = self.tmp(PtxType::B32);
        let hi16 = self.tmp(PtxType::B16);
        let f16x2_lo = self.tmp(PtxType::B32);
        let f16x2_hi = self.tmp(PtxType::B32);
        self.emit("cvt", &["u16", "u32"], vec![reg(&lo16), reg(packed_b32)]);
        self.emit("shr", &["b32"], vec![reg(&hi32), reg(packed_b32), imm(16)]);
        self.emit("cvt", &["u16", "u32"], vec![reg(&hi16), reg(&hi32)]);
        self.emit("cvt", &["rn", "f16x2", src_fmt], vec![reg(&f16x2_lo), reg(&lo16)]);
        self.emit("cvt", &["rn", "f16x2", src_fmt], vec![reg(&f16x2_hi), reg(&hi16)]);
        let (f0, f1) = self.unpack_pair(&f16x2_lo, false);
        let (f2, f3) = self.unpack_pair(&f16x2_hi, false);
        [f0, f1, f2, f3]
    }

    /// Software expansion of `mma.sync.aligned.m16n8k32.row.col.f32.{e4m3,e5m2}.{e4m3,e5m2}.f32`
    /// for non-matrix-core or Tier-0 targets (e.g. `gfx1030` RDNA2).
    fn expand_mma_fp8_m16n8k32(
        &mut self,
        inst: &PtxInstruction,
        a_e5m2: bool,
        b_e5m2: bool,
    ) -> Result<(), CompileError> {
        let regs_of = |op: Option<&PtxOperand>, n: usize, what: &str| -> Result<Vec<String>, CompileError> {
            match op {
                Some(PtxOperand::Tuple(items)) if items.len() == n => items
                    .iter()
                    .map(|o| match o {
                        PtxOperand::Reg(r) => Ok(r.clone()),
                        _ => Err(err(format!("mma {what} fragment must be registers"))),
                    })
                    .collect(),
                _ => Err(err(format!("mma {what} fragment must have {n} registers"))),
            }
        };
        let d = regs_of(inst.operands.first(), 4, "D")?;
        let a = regs_of(inst.operands.get(1), 4, "A")?;
        let b = regs_of(inst.operands.get(2), 2, "B")?;
        let c = regs_of(inst.operands.get(3), 4, "C")?;

        let acc: Vec<String> = (0..4).map(|_| self.tmp(PtxType::F32)).collect();
        for (dst, src) in acc.iter().zip(&c) {
            self.emit("mov", &["f32"], vec![reg(dst), reg(src)]);
        }
        let (lane, _g, t) = self.lane_parts();
        let row_base = self.tmp(PtxType::U32);
        self.emit("and", &["b32"], vec![reg(&row_base), reg(&lane), imm(!3i128 & 0xffff_ffff)]);
        let col0 = self.tmp(PtxType::U32);
        let col1 = self.tmp(PtxType::U32);
        self.emit("shl", &["b32"], vec![reg(&col0), reg(&t), imm(3)]);
        self.emit("add", &["u32"], vec![reg(&col1), reg(&col0), imm(4)]);

        for kq in 0..8usize {
            let sub = (kq & 3) as i128;
            let hi_k = kq >= 4;
            let (a_g, a_g8) = if hi_k { (&a[2], &a[3]) } else { (&a[0], &a[1]) };
            let b_reg = if hi_k { &b[1] } else { &b[0] };
            let la = self.tmp(PtxType::U32);
            let lb0 = self.tmp(PtxType::U32);
            let lb1 = self.tmp(PtxType::U32);
            self.emit("or", &["b32"], vec![reg(&la), reg(&row_base), imm(sub)]);
            self.emit("or", &["b32"], vec![reg(&lb0), reg(&col0), imm(sub)]);
            self.emit("or", &["b32"], vec![reg(&lb1), reg(&col1), imm(sub)]);
            let va = self.tmp(PtxType::B32);
            let va8 = self.tmp(PtxType::B32);
            let vb0 = self.tmp(PtxType::B32);
            let vb1 = self.tmp(PtxType::B32);
            self.shfl_idx(&va, a_g, &la);
            self.shfl_idx(&va8, a_g8, &la);
            self.shfl_idx(&vb0, b_reg, &lb0);
            self.shfl_idx(&vb1, b_reg, &lb1);
            let af = self.unpack_fp8x4_to_f32(&va, a_e5m2);
            let af8 = self.unpack_fp8x4_to_f32(&va8, a_e5m2);
            let bf0 = self.unpack_fp8x4_to_f32(&vb0, b_e5m2);
            let bf1 = self.unpack_fp8x4_to_f32(&vb1, b_e5m2);
            for s in 0..4usize {
                self.emit("fma", MMA_FMA, vec![reg(&acc[0]), reg(&af[s]), reg(&bf0[s]), reg(&acc[0])]);
                self.emit("fma", MMA_FMA, vec![reg(&acc[1]), reg(&af[s]), reg(&bf1[s]), reg(&acc[1])]);
                self.emit("fma", MMA_FMA, vec![reg(&acc[2]), reg(&af8[s]), reg(&bf0[s]), reg(&acc[2])]);
                self.emit("fma", MMA_FMA, vec![reg(&acc[3]), reg(&af8[s]), reg(&bf1[s]), reg(&acc[3])]);
            }
        }
        for (dst, src) in d.iter().zip(&acc) {
            self.emit("mov", &["f32"], vec![reg(dst), reg(src)]);
        }
        Ok(())
    }

    /// Outlines an unpredicated `mma.sp` into a single shared `noinline` device helper per shape
    /// so CUTLASS sparse GEMM modules with thousands of unrolled `mma.sp` instructions emit compact
    /// LLVM IR (`~100x` smaller `.ll`, sub-second `opt`/`llc` compile time).
    fn try_outline_mma_sp(
        &mut self,
        inst: &PtxInstruction,
        mods: &[&str],
        cd_ty: PtxType,
        cd_n: usize,
        ab_n: usize,
    ) -> Result<bool, CompileError> {
        if self.pred.is_some() || self.outlined_funcs.is_none() {
            return Ok(false);
        }
        let regs_of = |op: Option<&PtxOperand>, n: usize, what: &str| -> Result<Vec<String>, CompileError> {
            match op {
                Some(PtxOperand::Tuple(items)) if items.len() == n => items
                    .iter()
                    .map(|o| match o {
                        PtxOperand::Reg(r) => Ok(r.clone()),
                        _ => Err(err(format!("mma.sp {what} fragment must be registers"))),
                    })
                    .collect(),
                _ => Err(err(format!("mma.sp {what} fragment must have {n} registers"))),
            }
        };
        let d_regs = regs_of(inst.operands.first(), cd_n, "D")?;
        let a_regs = regs_of(inst.operands.get(1), ab_n, "A")?;
        let b_regs = regs_of(inst.operands.get(2), ab_n, "B")?;
        let c_regs = regs_of(inst.operands.get(3), cd_n, "C")?;
        let meta_op = inst
            .operands
            .get(4)
            .cloned()
            .ok_or_else(|| err("mma.sp missing metadata operand E"))?;
        let sel_f: i128 = match inst.operands.get(5) {
            Some(PtxOperand::ImmInt(v)) => *v,
            _ => 0,
        };

        let mut mod_slug = String::new();
        for (idx, m) in mods.iter().enumerate() {
            if idx > 0 {
                mod_slug.push('_');
            }
            for ch in m.chars() {
                mod_slug.push(if ch.is_ascii_alphanumeric() { ch } else { '_' });
            }
        }
        let helper_name = format!("__amda_noinline_mma_sp_{mod_slug}_f{}", sel_f.clamp(0, 7));

        let need_synth = self
            .outlined_funcs
            .as_ref()
            .is_some_and(|fs| !fs.iter().any(|f| f.name == helper_name));
        if need_synth {
            let mk_param = |name: String, ty: PtxType| PtxParam {
                name,
                ty,
                count: 1,
                align: None,
                is_ptr: false,
            };
            let ret_params: Vec<PtxParam> = (0..cd_n)
                .map(|i| mk_param(format!("%__sp_d{i}"), cd_ty))
                .collect();
            let mut in_params: Vec<PtxParam> = Vec::with_capacity(2 * ab_n + cd_n + 1);
            for i in 0..ab_n {
                in_params.push(mk_param(format!("%__sp_a{i}"), PtxType::B32));
            }
            for i in 0..ab_n {
                in_params.push(mk_param(format!("%__sp_b{i}"), PtxType::B32));
            }
            for i in 0..cd_n {
                in_params.push(mk_param(format!("%__sp_c{i}"), cd_ty));
            }
            in_params.push(mk_param("%__sp_e".to_owned(), PtxType::U32));

            let mut helper_reg_tys = HashMap::new();
            for p in ret_params.iter().chain(in_params.iter()) {
                helper_reg_tys.insert(p.name.clone(), p.ty);
            }
            let synth_inst = PtxInstruction {
                pred: None,
                opcode: "mma".to_owned(),
                modifiers: inst.modifiers.clone(),
                operands: vec![
                    PtxOperand::Tuple((0..cd_n).map(|i| reg(&format!("%__sp_d{i}"))).collect()),
                    PtxOperand::Tuple((0..ab_n).map(|i| reg(&format!("%__sp_a{i}"))).collect()),
                    PtxOperand::Tuple((0..ab_n).map(|i| reg(&format!("%__sp_b{i}"))).collect()),
                    PtxOperand::Tuple((0..cd_n).map(|i| reg(&format!("%__sp_c{i}"))).collect()),
                    reg("%__sp_e"),
                    imm(sel_f),
                ],
            };
            let mut hb = Builder::new(&helper_reg_tys, false);
            hb.expand_mma(&synth_inst)?;
            hb.emit("ret", &[], Vec::new());

            if let Some(fs) = self.outlined_funcs.as_mut() {
                fs.push(PtxFunc {
                    name: helper_name.clone(),
                    visible: false,
                    ret_params,
                    in_params,
                    regs: hb.new_regs,
                    shared_decls: Vec::new(),
                    const_decls: Vec::new(),
                    local_decls: Vec::new(),
                    statements: hb.out,
                });
            }
        }

        let e_reg = self.u32_operand(&meta_op)?;
        let ret_tuple = PtxOperand::Tuple(d_regs.iter().map(|r| reg(r)).collect());
        let mut call_args: Vec<PtxOperand> = Vec::with_capacity(2 * ab_n + cd_n + 1);
        call_args.extend(a_regs.iter().map(|r| reg(r)));
        call_args.extend(b_regs.iter().map(|r| reg(r)));
        call_args.extend(c_regs.iter().map(|r| reg(r)));
        call_args.push(reg(&e_reg));
        self.emit(
            "call",
            &["uni"],
            vec![
                ret_tuple,
                PtxOperand::Ident(helper_name),
                PtxOperand::Tuple(call_args),
            ],
        );
        Ok(true)
    }

    /// Expands 2:4 structured-sparse `mma.sp{::ordered_metadata}.sync.aligned.{m16n8k32,m16n8k64}.row.col{.satfinite}.s32.{s8,u8}.{s8,u8}.s32`
    /// using the 2-bit selector metadata `E` + threadgroup selector `F` and hardware `dp4a`.
    fn expand_mma_sp_int8(
        &mut self,
        inst: &PtxInstruction,
        k64: bool,
        a_signed: bool,
        b_signed: bool,
        satfinite: bool,
    ) -> Result<(), CompileError> {
        let regs_of = |op: Option<&PtxOperand>, n: usize, what: &str| -> Result<Vec<String>, CompileError> {
            match op {
                Some(PtxOperand::Tuple(items)) if items.len() == n => items
                    .iter()
                    .map(|o| match o {
                        PtxOperand::Reg(r) => Ok(r.clone()),
                        _ => Err(err(format!("mma.sp {what} fragment must be registers"))),
                    })
                    .collect(),
                _ => Err(err(format!("mma.sp {what} fragment must have {n} registers"))),
            }
        };
        let ab_n = if k64 { 4 } else { 2 };
        let d = regs_of(inst.operands.first(), 4, "D")?;
        let a = regs_of(inst.operands.get(1), ab_n, "A")?;
        let b = regs_of(inst.operands.get(2), ab_n, "B")?;
        let c = regs_of(inst.operands.get(3), 4, "C")?;
        let meta_op = inst
            .operands
            .get(4)
            .cloned()
            .ok_or_else(|| err("mma.sp missing metadata operand E"))?;
        let sel_f: i128 = match inst.operands.get(5) {
            Some(PtxOperand::ImmInt(v)) => (*v).clamp(0, 1),
            _ => 0,
        };
        let meta_reg = self.u32_operand(&meta_op)?;

        let (lane, _g, t) = self.lane_parts();
        let c_saved: Vec<String> = if satfinite {
            let v: Vec<String> = (0..4).map(|_| self.tmp(PtxType::S32)).collect();
            for (dst, src) in v.iter().zip(&c) {
                self.emit("mov", &["b32"], vec![reg(dst), reg(src)]);
            }
            v
        } else {
            Vec::new()
        };
        let acc: Vec<String> = (0..4).map(|_| self.tmp(PtxType::S32)).collect();
        for (dst, src) in acc.iter().zip(&c) {
            if satfinite {
                self.emit("mov", &["b32"], vec![reg(dst), imm(0)]);
            } else {
                self.emit("mov", &["b32"], vec![reg(dst), reg(src)]);
            }
        }
        let row_base = self.tmp(PtxType::U32);
        self.emit("and", &["b32"], vec![reg(&row_base), reg(&lane), imm(!3i128 & 0xffff_ffff)]);
        let col0 = self.tmp(PtxType::U32);
        let col1 = self.tmp(PtxType::U32);
        self.emit("shl", &["b32"], vec![reg(&col0), reg(&t), imm(3)]);
        self.emit("add", &["u32"], vec![reg(&col1), reg(&col0), imm(4)]);

        let ta = if a_signed { "s32" } else { "u32" };
        let tb = if b_signed { "s32" } else { "u32" };

        let select_b4 = |this: &mut Self, b_lo: &str, b_hi: &str, meta_byte: &str| -> String {
            let packed = this.tmp(PtxType::U32);
            this.emit("mov", &["b32"], vec![reg(&packed), imm(0)]);
            for nz in 0..4usize {
                let idx = this.tmp(PtxType::U32);
                let bit_sh = this.tmp(PtxType::U32);
                let src_b = if nz < 2 { b_lo } else { b_hi };
                this.emit(
                    "shr",
                    &["u32"],
                    vec![reg(&idx), reg(meta_byte), imm((nz * 2) as i128)],
                );
                this.emit("and", &["b32"], vec![reg(&idx), reg(&idx), imm(3)]);
                this.emit("shl", &["b32"], vec![reg(&bit_sh), reg(&idx), imm(3)]);
                let byte_val = this.tmp(PtxType::U32);
                this.emit("shr", &["u32"], vec![reg(&byte_val), reg(src_b), reg(&bit_sh)]);
                this.emit("and", &["b32"], vec![reg(&byte_val), reg(&byte_val), imm(0xff)]);
                if nz > 0 {
                    this.emit(
                        "shl",
                        &["b32"],
                        vec![reg(&byte_val), reg(&byte_val), imm((nz * 8) as i128)],
                    );
                }
                this.emit("or", &["b32"], vec![reg(&packed), reg(&packed), reg(&byte_val)]);
            }
            packed
        };

        let kquads = if k64 { 8usize } else { 4usize };
        for kq in 0..kquads {
            let sub_a = (kq & 3) as i128;
            let hi_a = kq >= 4;
            let (a_g, a_g8) = if hi_a { (&a[2], &a[3]) } else { (&a[0], &a[1]) };
            let b_reg = &b[kq / 2];
            let sub_b0 = ((2 * kq) & 3) as i128;
            let sub_b1 = ((2 * kq + 1) & 3) as i128;
            let (meta_sub_g, meta_sub_g8) = if k64 {
                ((kq / 4) as i128, 2 + (kq / 4) as i128)
            } else {
                (2 * sel_f, 2 * sel_f + 1)
            };
            let meta_shift = ((kq & 3) * 8) as i128;

            let la = self.tmp(PtxType::U32);
            let lmeta_g = self.tmp(PtxType::U32);
            let lmeta_g8 = self.tmp(PtxType::U32);
            let lb0_lo = self.tmp(PtxType::U32);
            let lb0_hi = self.tmp(PtxType::U32);
            let lb1_lo = self.tmp(PtxType::U32);
            let lb1_hi = self.tmp(PtxType::U32);
            self.emit("or", &["b32"], vec![reg(&la), reg(&row_base), imm(sub_a)]);
            self.emit("or", &["b32"], vec![reg(&lmeta_g), reg(&row_base), imm(meta_sub_g)]);
            self.emit("or", &["b32"], vec![reg(&lmeta_g8), reg(&row_base), imm(meta_sub_g8)]);
            self.emit("or", &["b32"], vec![reg(&lb0_lo), reg(&col0), imm(sub_b0)]);
            self.emit("or", &["b32"], vec![reg(&lb0_hi), reg(&col0), imm(sub_b1)]);
            self.emit("or", &["b32"], vec![reg(&lb1_lo), reg(&col1), imm(sub_b0)]);
            self.emit("or", &["b32"], vec![reg(&lb1_hi), reg(&col1), imm(sub_b1)]);

            let va = self.tmp(PtxType::B32);
            let va8 = self.tmp(PtxType::B32);
            let vb0_lo = self.tmp(PtxType::B32);
            let vb0_hi = self.tmp(PtxType::B32);
            let vb1_lo = self.tmp(PtxType::B32);
            let vb1_hi = self.tmp(PtxType::B32);
            let m_word_g = self.tmp(PtxType::U32);
            let m_word_g8 = self.tmp(PtxType::U32);
            self.shfl_idx(&va, a_g, &la);
            self.shfl_idx(&va8, a_g8, &la);
            self.shfl_idx(&vb0_lo, b_reg, &lb0_lo);
            self.shfl_idx(&vb0_hi, b_reg, &lb0_hi);
            self.shfl_idx(&vb1_lo, b_reg, &lb1_lo);
            self.shfl_idx(&vb1_hi, b_reg, &lb1_hi);
            self.shfl_idx(&m_word_g, &meta_reg, &lmeta_g);
            self.shfl_idx(&m_word_g8, &meta_reg, &lmeta_g8);

            let (m_byte_g, m_byte_g8) = if meta_shift == 0 {
                (m_word_g, m_word_g8)
            } else {
                let sh_g = self.tmp(PtxType::U32);
                let sh_g8 = self.tmp(PtxType::U32);
                self.emit("shr", &["u32"], vec![reg(&sh_g), reg(&m_word_g), imm(meta_shift)]);
                self.emit("shr", &["u32"], vec![reg(&sh_g8), reg(&m_word_g8), imm(meta_shift)]);
                (sh_g, sh_g8)
            };

            let sb0_g = select_b4(self, &vb0_lo, &vb0_hi, &m_byte_g);
            let sb1_g = select_b4(self, &vb1_lo, &vb1_hi, &m_byte_g);
            let sb0_g8 = select_b4(self, &vb0_lo, &vb0_hi, &m_byte_g8);
            let sb1_g8 = select_b4(self, &vb1_lo, &vb1_hi, &m_byte_g8);
            for (accr, x, y) in [
                (&acc[0], &va, &sb0_g),
                (&acc[1], &va, &sb1_g),
                (&acc[2], &va8, &sb0_g8),
                (&acc[3], &va8, &sb1_g8),
            ] {
                let accr = accr.clone();
                self.emit("dp4a", &[ta, tb], vec![reg(&accr), reg(x), reg(y), reg(&accr)]);
            }
        }
        if satfinite {
            for ((dst, cin), dot) in d.iter().zip(&c_saved).zip(&acc) {
                self.emit("add", &["sat", "s32"], vec![reg(dst), reg(cin), reg(dot)]);
            }
        } else {
            for (dst, src) in d.iter().zip(&acc) {
                self.emit("mov", &["b32"], vec![reg(dst), reg(src)]);
            }
        }
        Ok(())
    }

    /// Expands 2:4 structured-sparse `mma.sp{::ordered_metadata}.sync.aligned.m16n8k64.row.col.{f32,f16}.{e4m3,e5m2}.{e4m3,e5m2}.{f32,f16}`.
    fn expand_mma_sp_fp8_m16n8k64(
        &mut self,
        inst: &PtxInstruction,
        f16_accum: bool,
        a_e5m2: bool,
        b_e5m2: bool,
    ) -> Result<(), CompileError> {
        let regs_of = |op: Option<&PtxOperand>, n: usize, what: &str| -> Result<Vec<String>, CompileError> {
            match op {
                Some(PtxOperand::Tuple(items)) if items.len() == n => items
                    .iter()
                    .map(|o| match o {
                        PtxOperand::Reg(r) => Ok(r.clone()),
                        _ => Err(err(format!("mma.sp {what} fragment must be registers"))),
                    })
                    .collect(),
                _ => Err(err(format!("mma.sp {what} fragment must have {n} registers"))),
            }
        };
        let cd_n = if f16_accum { 2 } else { 4 };
        let d = regs_of(inst.operands.first(), cd_n, "D")?;
        let a = regs_of(inst.operands.get(1), 4, "A")?;
        let b = regs_of(inst.operands.get(2), 4, "B")?;
        let c = regs_of(inst.operands.get(3), cd_n, "C")?;
        let meta_op = inst
            .operands
            .get(4)
            .cloned()
            .ok_or_else(|| err("mma.sp missing metadata operand E"))?;
        let meta_reg = self.u32_operand(&meta_op)?;

        let acc: Vec<String> = if f16_accum {
            let (c00, c01) = self.unpack_pair(&c[0], false);
            let (c10, c11) = self.unpack_pair(&c[1], false);
            vec![c00, c01, c10, c11]
        } else {
            let v: Vec<String> = (0..4).map(|_| self.tmp(PtxType::F32)).collect();
            for (dst, src) in v.iter().zip(&c) {
                self.emit("mov", &["f32"], vec![reg(dst), reg(src)]);
            }
            v
        };

        let (lane, _g, t) = self.lane_parts();
        let row_base = self.tmp(PtxType::U32);
        self.emit("and", &["b32"], vec![reg(&row_base), reg(&lane), imm(!3i128 & 0xffff_ffff)]);
        let col0 = self.tmp(PtxType::U32);
        let col1 = self.tmp(PtxType::U32);
        self.emit("shl", &["b32"], vec![reg(&col0), reg(&t), imm(3)]);
        self.emit("add", &["u32"], vec![reg(&col1), reg(&col0), imm(4)]);

        let select_b4 = |this: &mut Self, b_lo: &str, b_hi: &str, meta_byte: &str| -> String {
            let packed = this.tmp(PtxType::U32);
            this.emit("mov", &["b32"], vec![reg(&packed), imm(0)]);
            for nz in 0..4usize {
                let idx = this.tmp(PtxType::U32);
                let bit_sh = this.tmp(PtxType::U32);
                let src_b = if nz < 2 { b_lo } else { b_hi };
                this.emit(
                    "shr",
                    &["u32"],
                    vec![reg(&idx), reg(meta_byte), imm((nz * 2) as i128)],
                );
                this.emit("and", &["b32"], vec![reg(&idx), reg(&idx), imm(3)]);
                this.emit("shl", &["b32"], vec![reg(&bit_sh), reg(&idx), imm(3)]);
                let byte_val = this.tmp(PtxType::U32);
                this.emit("shr", &["u32"], vec![reg(&byte_val), reg(src_b), reg(&bit_sh)]);
                this.emit("and", &["b32"], vec![reg(&byte_val), reg(&byte_val), imm(0xff)]);
                if nz > 0 {
                    this.emit(
                        "shl",
                        &["b32"],
                        vec![reg(&byte_val), reg(&byte_val), imm((nz * 8) as i128)],
                    );
                }
                this.emit("or", &["b32"], vec![reg(&packed), reg(&packed), reg(&byte_val)]);
            }
            packed
        };

        for kq in 0..8usize {
            let sub_a = (kq & 3) as i128;
            let hi_a = kq >= 4;
            let (a_g, a_g8) = if hi_a { (&a[2], &a[3]) } else { (&a[0], &a[1]) };
            let b_reg = &b[kq / 2];
            let sub_b0 = ((2 * kq) & 3) as i128;
            let sub_b1 = ((2 * kq + 1) & 3) as i128;
            let meta_sub_g = (kq / 4) as i128;
            let meta_sub_g8 = 2 + meta_sub_g;
            let meta_shift = ((kq & 3) * 8) as i128;

            let la = self.tmp(PtxType::U32);
            let lmeta_g = self.tmp(PtxType::U32);
            let lmeta_g8 = self.tmp(PtxType::U32);
            let lb0_lo = self.tmp(PtxType::U32);
            let lb0_hi = self.tmp(PtxType::U32);
            let lb1_lo = self.tmp(PtxType::U32);
            let lb1_hi = self.tmp(PtxType::U32);
            self.emit("or", &["b32"], vec![reg(&la), reg(&row_base), imm(sub_a)]);
            self.emit("or", &["b32"], vec![reg(&lmeta_g), reg(&row_base), imm(meta_sub_g)]);
            self.emit("or", &["b32"], vec![reg(&lmeta_g8), reg(&row_base), imm(meta_sub_g8)]);
            self.emit("or", &["b32"], vec![reg(&lb0_lo), reg(&col0), imm(sub_b0)]);
            self.emit("or", &["b32"], vec![reg(&lb0_hi), reg(&col0), imm(sub_b1)]);
            self.emit("or", &["b32"], vec![reg(&lb1_lo), reg(&col1), imm(sub_b0)]);
            self.emit("or", &["b32"], vec![reg(&lb1_hi), reg(&col1), imm(sub_b1)]);

            let va = self.tmp(PtxType::B32);
            let va8 = self.tmp(PtxType::B32);
            let vb0_lo = self.tmp(PtxType::B32);
            let vb0_hi = self.tmp(PtxType::B32);
            let vb1_lo = self.tmp(PtxType::B32);
            let vb1_hi = self.tmp(PtxType::B32);
            let m_word_g = self.tmp(PtxType::U32);
            let m_word_g8 = self.tmp(PtxType::U32);
            self.shfl_idx(&va, a_g, &la);
            self.shfl_idx(&va8, a_g8, &la);
            self.shfl_idx(&vb0_lo, b_reg, &lb0_lo);
            self.shfl_idx(&vb0_hi, b_reg, &lb0_hi);
            self.shfl_idx(&vb1_lo, b_reg, &lb1_lo);
            self.shfl_idx(&vb1_hi, b_reg, &lb1_hi);
            self.shfl_idx(&m_word_g, &meta_reg, &lmeta_g);
            self.shfl_idx(&m_word_g8, &meta_reg, &lmeta_g8);

            let (m_byte_g, m_byte_g8) = if meta_shift == 0 {
                (m_word_g, m_word_g8)
            } else {
                let sh_g = self.tmp(PtxType::U32);
                let sh_g8 = self.tmp(PtxType::U32);
                self.emit("shr", &["u32"], vec![reg(&sh_g), reg(&m_word_g), imm(meta_shift)]);
                self.emit("shr", &["u32"], vec![reg(&sh_g8), reg(&m_word_g8), imm(meta_shift)]);
                (sh_g, sh_g8)
            };

            let sb0_g = select_b4(self, &vb0_lo, &vb0_hi, &m_byte_g);
            let sb1_g = select_b4(self, &vb1_lo, &vb1_hi, &m_byte_g);
            let sb0_g8 = select_b4(self, &vb0_lo, &vb0_hi, &m_byte_g8);
            let sb1_g8 = select_b4(self, &vb1_lo, &vb1_hi, &m_byte_g8);
            let af = self.unpack_fp8x4_to_f32(&va, a_e5m2);
            let af8 = self.unpack_fp8x4_to_f32(&va8, a_e5m2);
            let bf0_g = self.unpack_fp8x4_to_f32(&sb0_g, b_e5m2);
            let bf1_g = self.unpack_fp8x4_to_f32(&sb1_g, b_e5m2);
            let bf0_g8 = self.unpack_fp8x4_to_f32(&sb0_g8, b_e5m2);
            let bf1_g8 = self.unpack_fp8x4_to_f32(&sb1_g8, b_e5m2);
            for s in 0..4usize {
                self.emit("fma", MMA_FMA, vec![reg(&acc[0]), reg(&af[s]), reg(&bf0_g[s]), reg(&acc[0])]);
                self.emit("fma", MMA_FMA, vec![reg(&acc[1]), reg(&af[s]), reg(&bf1_g[s]), reg(&acc[1])]);
                self.emit("fma", MMA_FMA, vec![reg(&acc[2]), reg(&af8[s]), reg(&bf0_g8[s]), reg(&acc[2])]);
                self.emit("fma", MMA_FMA, vec![reg(&acc[3]), reg(&af8[s]), reg(&bf1_g8[s]), reg(&acc[3])]);
            }
        }
        if f16_accum {
            self.pack_f16_accumulators(&d, &acc);
        } else {
            for (dst, src) in d.iter().zip(&acc) {
                self.emit("mov", &["f32"], vec![reg(dst), reg(src)]);
            }
        }
        Ok(())
    }

    /// Expands 2:4 structured-sparse `mma.sp{::ordered_metadata}.sync.aligned.{m16n8k16,m16n8k32}.row.col.{f32,f16}.{f16,bf16}.{f16,bf16}.{f32,f16}`.
    fn expand_mma_sp_f16_bf16(
        &mut self,
        inst: &PtxInstruction,
        k32: bool,
        bf16: bool,
        f16_accum: bool,
    ) -> Result<(), CompileError> {
        let regs_of = |op: Option<&PtxOperand>, n: usize, what: &str| -> Result<Vec<String>, CompileError> {
            match op {
                Some(PtxOperand::Tuple(items)) if items.len() == n => items
                    .iter()
                    .map(|o| match o {
                        PtxOperand::Reg(r) => Ok(r.clone()),
                        _ => Err(err(format!("mma.sp {what} fragment must be registers"))),
                    })
                    .collect(),
                _ => Err(err(format!("mma.sp {what} fragment must have {n} registers"))),
            }
        };
        let ab_n = if k32 { 4 } else { 2 };
        let cd_n = if f16_accum { 2 } else { 4 };
        let d = regs_of(inst.operands.first(), cd_n, "D")?;
        let a = regs_of(inst.operands.get(1), ab_n, "A")?;
        let b = regs_of(inst.operands.get(2), ab_n, "B")?;
        let c = regs_of(inst.operands.get(3), cd_n, "C")?;
        let meta_op = inst
            .operands
            .get(4)
            .cloned()
            .ok_or_else(|| err("mma.sp missing metadata operand E"))?;
        let sel_f: i128 = match inst.operands.get(5) {
            Some(PtxOperand::ImmInt(v)) => *v,
            _ => 0,
        };
        let meta_reg = self.u32_operand(&meta_op)?;

        let acc: Vec<String> = if f16_accum {
            let (c00, c01) = self.unpack_pair(&c[0], false);
            let (c10, c11) = self.unpack_pair(&c[1], false);
            vec![c00, c01, c10, c11]
        } else {
            let v: Vec<String> = (0..4).map(|_| self.tmp(PtxType::F32)).collect();
            for (dst, src) in v.iter().zip(&c) {
                self.emit("mov", &["f32"], vec![reg(dst), reg(src)]);
            }
            v
        };

        let (lane, _g, t) = self.lane_parts();
        let row_base = self.tmp(PtxType::U32);
        self.emit("and", &["b32"], vec![reg(&row_base), reg(&lane), imm(!3i128 & 0xffff_ffff)]);
        let col0 = self.tmp(PtxType::U32);
        let col1 = self.tmp(PtxType::U32);
        self.emit("shl", &["b32"], vec![reg(&col0), reg(&t), imm(3)]);
        self.emit("add", &["u32"], vec![reg(&col1), reg(&col0), imm(4)]);

        // Hoist metadata shuffle outside the K-step loop:
        // - k32: 8 groups x 4 bits = 32 bits/row -> sub-lane `2*(sel_f & 1)` (row g) and `2*(sel_f & 1)+1` (row g+8).
        // - k16: 4 groups x 4 bits = 16 bits/row -> sub-lane `sel_f & 3`, low 16 bits (row g) and high 16 bits (row g+8).
        let (m_word_g, m_word_g8) = if k32 {
            let sub_g = 2 * (sel_f.clamp(0, 1));
            let sub_g8 = sub_g + 1;
            let lm_g = self.tmp(PtxType::U32);
            let lm_g8 = self.tmp(PtxType::U32);
            let mw_g = self.tmp(PtxType::U32);
            let mw_g8 = self.tmp(PtxType::U32);
            self.emit("or", &["b32"], vec![reg(&lm_g), reg(&row_base), imm(sub_g)]);
            self.emit("or", &["b32"], vec![reg(&lm_g8), reg(&row_base), imm(sub_g8)]);
            self.shfl_idx(&mw_g, &meta_reg, &lm_g);
            self.shfl_idx(&mw_g8, &meta_reg, &lm_g8);
            (mw_g, mw_g8)
        } else {
            let sub_g = sel_f.clamp(0, 3);
            let lm_g = self.tmp(PtxType::U32);
            let mw_g = self.tmp(PtxType::U32);
            let mw_g8 = self.tmp(PtxType::U32);
            self.emit("or", &["b32"], vec![reg(&lm_g), reg(&row_base), imm(sub_g)]);
            self.shfl_idx(&mw_g, &meta_reg, &lm_g);
            self.emit("shr", &["u32"], vec![reg(&mw_g8), reg(&mw_g), imm(16)]);
            (mw_g, mw_g8)
        };

        // Select two 16-bit elements out of a 4-element dense B group `{b_lo, b_hi}` using 4 bits
        // at `meta_word >> nib_shift` and pack them into one `.b32` (`{sel0, sel1}`).
        let select_b_pair =
            |this: &mut Self, b_lo: &str, b_hi: &str, meta_word: &str, nib_shift: i128| -> (String, String) {
                let mut halves = [String::new(), String::new()];
                for (nz, out_slot) in halves.iter_mut().enumerate() {
                    let sh = nib_shift + (nz * 2) as i128;
                    let idx = this.tmp(PtxType::U32);
                    if sh == 0 {
                        this.emit("and", &["b32"], vec![reg(&idx), reg(meta_word), imm(3)]);
                    } else {
                        this.emit("shr", &["u32"], vec![reg(&idx), reg(meta_word), imm(sh)]);
                        this.emit("and", &["b32"], vec![reg(&idx), reg(&idx), imm(3)]);
                    }
                    let p_hi = this.tmp(PtxType::Pred);
                    let src_w = this.tmp(PtxType::B32);
                    let odd = this.tmp(PtxType::U32);
                    let bit_sh = this.tmp(PtxType::U32);
                    let h32 = this.tmp(PtxType::U32);
                    this.emit("setp", &["ge", "u32"], vec![reg(&p_hi), reg(&idx), imm(2)]);
                    this.emit("selp", &["b32"], vec![reg(&src_w), reg(b_hi), reg(b_lo), reg(&p_hi)]);
                    this.emit("and", &["b32"], vec![reg(&odd), reg(&idx), imm(1)]);
                    this.emit("shl", &["b32"], vec![reg(&bit_sh), reg(&odd), imm(4)]);
                    this.emit("shr", &["b32"], vec![reg(&h32), reg(&src_w), reg(&bit_sh)]);
                    *out_slot = h32;
                }
                let lo_m = this.tmp(PtxType::B32);
                let hi_s = this.tmp(PtxType::B32);
                let packed = this.tmp(PtxType::B32);
                this.emit("and", &["b32"], vec![reg(&lo_m), reg(&halves[0]), imm(0xffff)]);
                this.emit("shl", &["b32"], vec![reg(&hi_s), reg(&halves[1]), imm(16)]);
                this.emit("or", &["b32"], vec![reg(&packed), reg(&lo_m), reg(&hi_s)]);
                this.unpack_pair(&packed, bf16)
            };

        let steps = if k32 { 8usize } else { 4usize };
        for kp in 0..steps {
            let sub_a = (kp & 3) as i128;
            let hi_a = kp >= 4;
            let (a_g, a_g8) = if hi_a { (&a[2], &a[3]) } else { (&a[0], &a[1]) };
            let b_reg = &b[kp / 2];
            let sub_b0 = ((2 * kp) & 3) as i128;
            let sub_b1 = ((2 * kp + 1) & 3) as i128;
            let nib_shift = (kp * 4) as i128;

            let la = self.tmp(PtxType::U32);
            let lb0_lo = self.tmp(PtxType::U32);
            let lb0_hi = self.tmp(PtxType::U32);
            let lb1_lo = self.tmp(PtxType::U32);
            let lb1_hi = self.tmp(PtxType::U32);
            self.emit("or", &["b32"], vec![reg(&la), reg(&row_base), imm(sub_a)]);
            self.emit("or", &["b32"], vec![reg(&lb0_lo), reg(&col0), imm(sub_b0)]);
            self.emit("or", &["b32"], vec![reg(&lb0_hi), reg(&col0), imm(sub_b1)]);
            self.emit("or", &["b32"], vec![reg(&lb1_lo), reg(&col1), imm(sub_b0)]);
            self.emit("or", &["b32"], vec![reg(&lb1_hi), reg(&col1), imm(sub_b1)]);

            let va = self.tmp(PtxType::B32);
            let va8 = self.tmp(PtxType::B32);
            let vb0_lo = self.tmp(PtxType::B32);
            let vb0_hi = self.tmp(PtxType::B32);
            let vb1_lo = self.tmp(PtxType::B32);
            let vb1_hi = self.tmp(PtxType::B32);
            self.shfl_idx(&va, a_g, &la);
            self.shfl_idx(&va8, a_g8, &la);
            self.shfl_idx(&vb0_lo, b_reg, &lb0_lo);
            self.shfl_idx(&vb0_hi, b_reg, &lb0_hi);
            self.shfl_idx(&vb1_lo, b_reg, &lb1_lo);
            self.shfl_idx(&vb1_hi, b_reg, &lb1_hi);

            let (af0, af1) = self.unpack_pair(&va, bf16);
            let (af8_0, af8_1) = self.unpack_pair(&va8, bf16);
            let (bf0_g0, bf0_g1) = select_b_pair(self, &vb0_lo, &vb0_hi, &m_word_g, nib_shift);
            let (bf1_g0, bf1_g1) = select_b_pair(self, &vb1_lo, &vb1_hi, &m_word_g, nib_shift);
            let (bf0_g8_0, bf0_g8_1) =
                select_b_pair(self, &vb0_lo, &vb0_hi, &m_word_g8, nib_shift);
            let (bf1_g8_0, bf1_g8_1) =
                select_b_pair(self, &vb1_lo, &vb1_hi, &m_word_g8, nib_shift);

            for (a_val, b0_val, b1_val, acc0, acc1) in [
                (&af0, &bf0_g0, &bf1_g0, &acc[0], &acc[1]),
                (&af1, &bf0_g1, &bf1_g1, &acc[0], &acc[1]),
                (&af8_0, &bf0_g8_0, &bf1_g8_0, &acc[2], &acc[3]),
                (&af8_1, &bf0_g8_1, &bf1_g8_1, &acc[2], &acc[3]),
            ] {
                let (acc0, acc1) = (acc0.clone(), acc1.clone());
                self.emit("fma", MMA_FMA, vec![reg(&acc0), reg(a_val), reg(b0_val), reg(&acc0)]);
                self.emit("fma", MMA_FMA, vec![reg(&acc1), reg(a_val), reg(b1_val), reg(&acc1)]);
            }
        }

        if f16_accum {
            self.pack_f16_accumulators(&d, &acc);
        } else {
            for (dst, src) in d.iter().zip(&acc) {
                self.emit("mov", &["f32"], vec![reg(dst), reg(src)]);
            }
        }
        Ok(())
    }

    /// Expands 2:4 structured-sparse `mma.sp{::ordered_metadata}.sync.aligned.{m16n8k8,m16n8k16}.row.col.f32.tf32.tf32.f32`.
    fn expand_mma_sp_tf32(
        &mut self,
        inst: &PtxInstruction,
        k16: bool,
    ) -> Result<(), CompileError> {
        let regs_of = |op: Option<&PtxOperand>, n: usize, what: &str| -> Result<Vec<String>, CompileError> {
            match op {
                Some(PtxOperand::Tuple(items)) if items.len() == n => items
                    .iter()
                    .map(|o| match o {
                        PtxOperand::Reg(r) => Ok(r.clone()),
                        _ => Err(err(format!("mma.sp {what} fragment must be registers"))),
                    })
                    .collect(),
                _ => Err(err(format!("mma.sp {what} fragment must have {n} registers"))),
            }
        };
        let ab_n = if k16 { 4 } else { 2 };
        let d = regs_of(inst.operands.first(), 4, "D")?;
        let mut a = regs_of(inst.operands.get(1), ab_n, "A")?;
        let mut b = regs_of(inst.operands.get(2), ab_n, "B")?;
        let c = regs_of(inst.operands.get(3), 4, "C")?;
        let meta_op = inst
            .operands
            .get(4)
            .cloned()
            .ok_or_else(|| err("mma.sp missing metadata operand E"))?;
        let sel_f: i128 = match inst.operands.get(5) {
            Some(PtxOperand::ImmInt(v)) => *v,
            _ => 0,
        };
        let meta_reg = self.u32_operand(&meta_op)?;

        let acc: Vec<String> = (0..4).map(|_| self.tmp(PtxType::F32)).collect();
        for (dst, src) in acc.iter().zip(&c) {
            self.emit("mov", &["f32"], vec![reg(dst), reg(src)]);
        }

        // Mask TF32 operands (discard low 13 mantissa bits) once up front.
        for src in a.iter_mut().chain(&mut b) {
            let bits = self.tmp(PtxType::B32);
            self.emit("and", &["b32"], vec![reg(&bits), reg(src), imm(0xffff_e000)]);
            *src = bits;
        }

        let (lane, _g, t) = self.lane_parts();
        let row_base = self.tmp(PtxType::U32);
        self.emit("and", &["b32"], vec![reg(&row_base), reg(&lane), imm(!3i128 & 0xffff_ffff)]);
        let col0 = self.tmp(PtxType::U32);
        let col1 = self.tmp(PtxType::U32);
        self.emit("shl", &["b32"], vec![reg(&col0), reg(&t), imm(3)]);
        self.emit("add", &["u32"], vec![reg(&col1), reg(&col0), imm(4)]);

        let (m_word_g, m_word_g8) = if k16 {
            let sub_g = 2 * sel_f.clamp(0, 1);
            let sub_g8 = sub_g + 1;
            let lm_g = self.tmp(PtxType::U32);
            let lm_g8 = self.tmp(PtxType::U32);
            let mw_g = self.tmp(PtxType::U32);
            let mw_g8 = self.tmp(PtxType::U32);
            self.emit("or", &["b32"], vec![reg(&lm_g), reg(&row_base), imm(sub_g)]);
            self.emit("or", &["b32"], vec![reg(&lm_g8), reg(&row_base), imm(sub_g8)]);
            self.shfl_idx(&mw_g, &meta_reg, &lm_g);
            self.shfl_idx(&mw_g8, &meta_reg, &lm_g8);
            (mw_g, mw_g8)
        } else {
            let sub_g = sel_f.clamp(0, 3);
            let lm_g = self.tmp(PtxType::U32);
            let mw_g = self.tmp(PtxType::U32);
            let mw_g8 = self.tmp(PtxType::U32);
            self.emit("or", &["b32"], vec![reg(&lm_g), reg(&row_base), imm(sub_g)]);
            self.shfl_idx(&mw_g, &meta_reg, &lm_g);
            self.emit("shr", &["u32"], vec![reg(&mw_g8), reg(&mw_g), imm(16)]);
            (mw_g, mw_g8)
        };

        for (gq, b_reg) in b.iter().enumerate() {
            let hi_a = gq >= 2;
            let (a_g, a_g8) = if hi_a { (&a[2], &a[3]) } else { (&a[0], &a[1]) };
            for nz in 0..2usize {
                let sub_a = ((2 * gq + nz) & 3) as i128;
                let la = self.tmp(PtxType::U32);
                let va = self.tmp(PtxType::B32);
                let va8 = self.tmp(PtxType::B32);
                self.emit("or", &["b32"], vec![reg(&la), reg(&row_base), imm(sub_a)]);
                self.shfl_idx(&va, a_g, &la);
                self.shfl_idx(&va8, a_g8, &la);

                let sh = (gq * 4 + nz * 2) as i128;
                let idx_g = self.tmp(PtxType::U32);
                let idx_g8 = self.tmp(PtxType::U32);
                if sh == 0 {
                    self.emit("and", &["b32"], vec![reg(&idx_g), reg(&m_word_g), imm(3)]);
                    self.emit("and", &["b32"], vec![reg(&idx_g8), reg(&m_word_g8), imm(3)]);
                } else {
                    self.emit("shr", &["u32"], vec![reg(&idx_g), reg(&m_word_g), imm(sh)]);
                    self.emit("and", &["b32"], vec![reg(&idx_g), reg(&idx_g), imm(3)]);
                    self.emit("shr", &["u32"], vec![reg(&idx_g8), reg(&m_word_g8), imm(sh)]);
                    self.emit("and", &["b32"], vec![reg(&idx_g8), reg(&idx_g8), imm(3)]);
                }

                let lb0_g = self.tmp(PtxType::U32);
                let lb1_g = self.tmp(PtxType::U32);
                let lb0_g8 = self.tmp(PtxType::U32);
                let lb1_g8 = self.tmp(PtxType::U32);
                self.emit("or", &["b32"], vec![reg(&lb0_g), reg(&col0), reg(&idx_g)]);
                self.emit("or", &["b32"], vec![reg(&lb1_g), reg(&col1), reg(&idx_g)]);
                self.emit("or", &["b32"], vec![reg(&lb0_g8), reg(&col0), reg(&idx_g8)]);
                self.emit("or", &["b32"], vec![reg(&lb1_g8), reg(&col1), reg(&idx_g8)]);

                let vb0_g = self.tmp(PtxType::B32);
                let vb1_g = self.tmp(PtxType::B32);
                let vb0_g8 = self.tmp(PtxType::B32);
                let vb1_g8 = self.tmp(PtxType::B32);
                self.shfl_idx(&vb0_g, b_reg, &lb0_g);
                self.shfl_idx(&vb1_g, b_reg, &lb1_g);
                self.shfl_idx(&vb0_g8, b_reg, &lb0_g8);
                self.shfl_idx(&vb1_g8, b_reg, &lb1_g8);

                let [fa, fa8, fb0_g, fb1_g, fb0_g8, fb1_g8] =
                    [&va, &va8, &vb0_g, &vb1_g, &vb0_g8, &vb1_g8].map(|bits| {
                        let f = self.tmp(PtxType::F32);
                        self.emit("mov", &["b32"], vec![reg(&f), reg(bits)]);
                        f
                    });
                self.emit("fma", MMA_FMA, vec![reg(&acc[0]), reg(&fa), reg(&fb0_g), reg(&acc[0])]);
                self.emit("fma", MMA_FMA, vec![reg(&acc[1]), reg(&fa), reg(&fb1_g), reg(&acc[1])]);
                self.emit("fma", MMA_FMA, vec![reg(&acc[2]), reg(&fa8), reg(&fb0_g8), reg(&acc[2])]);
                self.emit("fma", MMA_FMA, vec![reg(&acc[3]), reg(&fa8), reg(&fb1_g8), reg(&acc[3])]);
            }
        }

        for (dst, src) in d.iter().zip(&acc) {
            self.emit("mov", &["f32"], vec![reg(dst), reg(src)]);
        }
        Ok(())
    }

    /// Expands `redux.sync.{add,min,max,and,or,xor}{.abs}{.NaN}.{s32,u32,b32,f32} dst, src, mask`
    /// into a 5-stage `shfl.sync.bfly.b32` butterfly reduction (which lowers directly to AMDGPU
    /// single-cycle DPP + `ds_swizzle_b32`).
    fn expand_redux(&mut self, inst: &PtxInstruction) -> Result<(), CompileError> {
        let Some(PtxOperand::Reg(dst_name)) = inst.operands.first() else {
            return Err(err("redux.sync: expected destination register"));
        };
        let Some(src_op) = inst.operands.get(1).cloned() else {
            return Err(err("redux.sync: missing source operand"));
        };
        let mask_op = inst
            .operands
            .get(2)
            .cloned()
            .unwrap_or(PtxOperand::ImmInt(0xFFFF_FFFF));

        let has_mod = |m: &str| inst.modifiers.iter().any(|x| x == m);
        let (ptx_ty, ty_mod) = if has_mod("s32") {
            (PtxType::S32, "s32")
        } else if has_mod("u32") {
            (PtxType::U32, "u32")
        } else if has_mod("f32") {
            (PtxType::F32, "f32")
        } else {
            (PtxType::B32, "b32")
        };

        let red_op = if has_mod("add") {
            "add"
        } else if has_mod("min") {
            "min"
        } else if has_mod("max") {
            "max"
        } else if has_mod("and") {
            "and"
        } else if has_mod("or") {
            "or"
        } else if has_mod("xor") {
            "xor"
        } else {
            return Err(err(format!(
                "unsupported redux.sync modifiers {:?}",
                inst.modifiers
            )));
        };

        let acc = self.tmp(ptx_ty);
        let mov_ty = if ptx_ty == PtxType::F32 { "f32" } else { "b32" };
        let ftz = ptx_ty == PtxType::F32 && has_mod("ftz");
        self.emit("mov", &[mov_ty], vec![reg(&acc), src_op]);
        if ptx_ty == PtxType::F32 && has_mod("abs") {
            if ftz {
                self.emit("abs", &["ftz", "f32"], vec![reg(&acc), reg(&acc)]);
            } else {
                self.emit("abs", &["f32"], vec![reg(&acc), reg(&acc)]);
            }
        }

        let is_full_mask = matches!(
            mask_op,
            PtxOperand::ImmInt(v) if (v as u32) == 0xFFFF_FFFF
        );
        if !is_full_mask {
            let lane = self.tmp(PtxType::U32);
            let shifted = self.tmp(PtxType::U32);
            let bit = self.tmp(PtxType::U32);
            let active_p = self.tmp(PtxType::Pred);
            self.emit("mov", &["u32"], vec![reg(&lane), reg("%laneid")]);
            self.emit("and", &["b32"], vec![reg(&lane), reg(&lane), imm(31)]);
            self.emit("shr", &["b32"], vec![reg(&shifted), mask_op.clone(), reg(&lane)]);
            self.emit("and", &["b32"], vec![reg(&bit), reg(&shifted), imm(1)]);
            self.emit("setp", &["ne", "u32"], vec![reg(&active_p), reg(&bit), imm(0)]);

            let ident = match (red_op, ptx_ty) {
                ("add" | "or" | "xor", PtxType::F32) => PtxOperand::ImmFloat(0.0),
                ("add" | "or" | "xor", _) => imm(0),
                ("and", _) => imm(0xFFFF_FFFF),
                ("min", PtxType::S32) => imm(i32::MAX as i128),
                ("min", PtxType::F32) => PtxOperand::ImmFloat(f64::INFINITY),
                ("min", _) => imm(u32::MAX as i128),
                ("max", PtxType::S32) => imm(i32::MIN as i128),
                ("max", PtxType::F32) => PtxOperand::ImmFloat(f64::NEG_INFINITY),
                ("max", _) => imm(0),
                _ => imm(0),
            };
            self.emit(
                "selp",
                &[mov_ty],
                vec![reg(&acc), reg(&acc), ident, reg(&active_p)],
            );
        }

        let partner = self.tmp(ptx_ty);
        for delta in [16i128, 8, 4, 2, 1] {
            self.emit(
                "shfl",
                &["sync", "bfly", "b32"],
                vec![
                    reg(&partner),
                    reg(&acc),
                    imm(delta),
                    imm(31),
                    imm(0xFFFF_FFFF),
                ],
            );
            if ptx_ty == PtxType::F32 && has_mod("NaN") && (red_op == "min" || red_op == "max") {
                let op_mods: &[&str] = if ftz {
                    &["ftz", "NaN", ty_mod]
                } else {
                    &["NaN", ty_mod]
                };
                self.emit(
                    red_op,
                    op_mods,
                    vec![reg(&acc), reg(&acc), reg(&partner)],
                );
            } else if ftz {
                self.emit(
                    red_op,
                    &["ftz", ty_mod],
                    vec![reg(&acc), reg(&acc), reg(&partner)],
                );
            } else {
                self.emit(
                    red_op,
                    &[ty_mod],
                    vec![reg(&acc), reg(&acc), reg(&partner)],
                );
            }
        }
        self.emit("mov", &[mov_ty], vec![reg(dst_name), reg(&acc)]);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ptx::parse_ptx;

    #[test]
    fn packed_f16_mma_preserves_one_rounding_boundary_with_aliased_accumulators() {
        let src = r#"
        .version 7.8
        .target sm_80
        .address_size 64
        .visible .entry k() {
            .reg .b32 %r<8>;
            .reg .pred %p;
            mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16
                {%r0,%r1}, {%r2,%r3,%r4,%r5}, {%r6,%r7}, {%r0,%r1};
            ret;
        }
        "#;
        for (predicate, hw) in [("", true), ("", false), ("@%p ", true)] {
            let module = parse_ptx(&src.replace("mma.sync", &format!("{predicate}mma.sync"))).unwrap();
            let legal = legalize_sm80_with_options(&module, hw).unwrap();
            let insts: Vec<_> = legal.kernels[0].statements.iter().filter_map(|s| match s {
                PtxStatement::Instruction(i) => Some(i),
                _ => None,
            }).collect();
            let count = |name: &str| insts.iter().filter(|i| i.opcode == name).count();
            if hw && predicate.is_empty() {
                assert_eq!(count("mma"), 1);
                assert_eq!(count("shfl") + count("fma"), 0);
                assert_eq!(count("cvt"), 8);
                let mma = insts.iter().find(|i| i.opcode == "mma").unwrap();
                assert_eq!(classify_hw_mma_sync(mma), Some(HwMmaSyncShape::F32F16M16N8K16));
                assert_eq!(mma.operands[0], mma.operands[3]);
                assert!(!module_needs_sm80_legalization_with_options(&legal, true));
            } else {
                assert_eq!(count("mma"), 0);
                assert_eq!(count("fma"), 64);
            }
        }
    }

    #[test]
    fn tf32_mma_uses_scalar_fragments_on_gfx1030() {
        let src = r#"
        .version 7.8
        .target sm_80
        .address_size 64
        .visible .entry k() {
            .reg .b32 %r<6>;
            .reg .f32 %f<4>;
            mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
                {%f0,%f1,%f2,%f3}, {%r0,%r1,%r2,%r3}, {%r4,%r5}, {%f0,%f1,%f2,%f3};
            ret;
        }
        "#;
        let module = parse_ptx(src).unwrap();
        let legal = legalize_sm80(&module).unwrap();
        assert!(!module_needs_sm80_legalization(&legal));
        let count = |op: &str| {
            legal.kernels[0]
                .statements
                .iter()
                .filter(|s| matches!(s, PtxStatement::Instruction(i) if i.opcode == op))
                .count()
        };
        assert_eq!(count("shfl"), 32);
        assert_eq!(count("fma"), 32);
        assert_eq!(count("cvt"), 0);
        crate::lower_ptx_to_ir(&module, amda_elf::IsaTarget::Gfx1030).unwrap();

        for bad in [
            src.replace("m16n8k8", "m16n8k16"),
            src.replace("row.col", "col.row"),
            src.replace("tf32.tf32", "tf32.f16"),
            src.replace(",%r3}", "}"),
            src.replace(",%r5}", "}"),
        ] {
            assert!(legalize_sm80(&parse_ptx(&bad).unwrap()).is_err());
        }
    }

    #[test]
    fn detects_and_expands_sm80_instructions() {
        let src = r#"
        .version 7.8
        .target sm_80
        .address_size 64
        .visible .entry k(.param .u64 p)
        {
            .shared .align 16 .b8 smem[512];
            .reg .b32 %r<16>;
            .reg .f32 %f<8>;
            .reg .b64 %rd<4>;
            ld.param.u64 %rd1, [p];
            mov.u32 %r1, smem;
            cp.async.cg.shared.global.L2::128B [%r1], [%rd1], 16;
            cp.async.ca.shared.global [%r1+16], [%rd1+16], 8, %r2;
            cp.async.commit_group;
            cp.async.wait_group 0;
            ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%r3, %r4}, [%r1];
            ldmatrix.sync.aligned.m8n8.x1.trans.shared.b16 {%r5}, [%r1];
            movmatrix.sync.aligned.m8n8.trans.b16 %r6, %r5;
            mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f0,%f1,%f2,%f3}, {%r3,%r4,%r5,%r6}, {%r7,%r8}, {%f4,%f5,%f6,%f7};
            mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r1,%r2}, {%r3,%r4,%r5,%r6}, {%r7,%r8}, {%r1,%r2};
            mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%r11,%r12,%r13,%r14}, {%r3,%r4}, {%r5}, {%r11,%r12,%r13,%r14};
            redux.sync.add.s32 %r9, %r3, 0xffffffff;
            redux.sync.max.u32 %r10, %r4, %r5;
            ret;
        }
        "#;
        let module = parse_ptx(src).expect("parse");
        assert!(module_needs_sm80_legalization(&module));
        let legal = legalize_sm80(&module).expect("legalize");
        assert!(!module_needs_sm80_legalization(&legal));
        let k = &legal.kernels[0];
        let ops: Vec<&str> = k
            .statements
            .iter()
            .filter_map(|s| match s {
                PtxStatement::Instruction(i) => Some(i.opcode.as_str()),
                PtxStatement::Label(_) => None,
            })
            .collect();
        assert!(ops.contains(&"shfl"));
        assert!(ops.contains(&"fma"));
        assert!(!ops.contains(&"cp"));
        assert!(!ops.contains(&"movmatrix"));
        assert!(k.regs.iter().any(|r| r.prefix.starts_with("%__sm80_t")));
    }

    #[test]
    fn rank2_deferred_cp_async_batches_loads_branchless_binary_and_respects_cap() {
        let src = r#"
        .version 7.8
        .target sm_80
        .address_size 64
        .visible .entry k(.param .u64 p)
        {
            .shared .align 16 .b8 smem[512];
            .reg .pred %p;
            .reg .b32 %r<8>;
            .reg .b64 %rd<4>;
            ld.param.u64 %rd1, [p];
            mov.u32 %r1, smem;
            selp.b32 %r2, 16, 0, %p;
            cp.async.cg.shared.global [%r1], [%rd1], 16, %r2;
            add.u32 %r1, %r1, 16;
            cp.async.cg.shared.global [%r1], [%rd1+16], 16;
            cp.async.commit_group;
            cp.async.cg.shared.global [%r1+16], [%rd1+32], 16;
            cp.async.commit_group;
            cp.async.wait_group 1;
            ld.shared.b32 %r3, [smem];
            ret;
        }
        "#;
        let legal = legalize_sm80(&parse_ptx(src).unwrap()).unwrap();
        let stmts = &legal.kernels[0].statements;
        assert!(
            !stmts.iter().any(|s| matches!(s, PtxStatement::Label(l) if l.contains("sm80_cp_full"))),
            "binary {{0, 16}} cp.async must lower branchlessly"
        );
        let ld_positions: Vec<usize> = stmts
            .iter()
            .enumerate()
            .filter_map(|(i, s)| match s {
                PtxStatement::Instruction(inst)
                    if inst.opcode == "ld" && inst.modifiers.iter().any(|m| m == "global") =>
                {
                    Some(i)
                }
                _ => None,
            })
            .collect();
        let st_positions: Vec<usize> = stmts
            .iter()
            .enumerate()
            .filter_map(|(i, s)| match s {
                PtxStatement::Instruction(inst)
                    if inst.opcode == "st" && inst.modifiers.iter().any(|m| m == "shared") =>
                {
                    Some(i)
                }
                _ => None,
            })
            .collect();
        assert_eq!(ld_positions.len(), 3);
        assert_eq!(st_positions.len(), 3);
        assert!(ld_positions[0] < st_positions[0] && ld_positions[1] < st_positions[0]);
        assert!(ld_positions[2] < st_positions[2]);

        // Snapshotted destination bases must differ for the two stores issued before `add.u32`.
        let st0_base = match &stmts[st_positions[0]] {
            PtxStatement::Instruction(i) => match &i.operands[0] {
                PtxOperand::Mem { base, .. } => base.clone(),
                _ => panic!("expected mem"),
            },
            _ => panic!("expected inst"),
        };
        let st1_base = match &stmts[st_positions[1]] {
            PtxStatement::Instruction(i) => match &i.operands[0] {
                PtxOperand::Mem { base, .. } => base.clone(),
                _ => panic!("expected mem"),
            },
            _ => panic!("expected inst"),
        };
        assert_ne!(st0_base, "%r1", "register dst_base must be snapshotted");
        assert_ne!(st0_base, st1_base);

        // Verify lowering to LLVM IR succeeds cleanly with the new pred ops.
        let ir = crate::lower_ptx_to_ir(&parse_ptx(src).unwrap(), amda_elf::IsaTarget::Gfx942)
            .unwrap();
        let llvm = crate::emit_llvm_ir(&ir, amda_elf::IsaTarget::Gfx942);
        crate::ir::validate_llvm_ir(&llvm).unwrap();

        // > 8 x 16B cp.async copies (36 regs > MAX_DEFERRED_CP_ASYNC_REGS=32) must evict oldest.
        let mut many = String::from(
            ".version 7.8\n.target sm_80\n.address_size 64\n.visible .entry m(.param .u64 p) {\n\
             .shared .align 16 .b8 smem[512];\n.reg .b32 %r1;\n.reg .b64 %rd1;\n\
             ld.param.u64 %rd1, [p];\nmov.u32 %r1, smem;\n",
        );
        for k in 0..9 {
            many.push_str(&format!(
                "cp.async.cg.shared.global [%r1+{}], [%rd1+{}], 16;\n",
                k * 16,
                k * 16
            ));
        }
        many.push_str("cp.async.wait_all;\nret;\n}\n");
        let legal_many = legalize_sm80(&parse_ptx(&many).unwrap()).unwrap();
        let first_st = legal_many.kernels[0]
            .statements
            .iter()
            .position(|s| matches!(s, PtxStatement::Instruction(i) if i.opcode == "st" && i.modifiers.iter().any(|m| m == "shared")))
            .unwrap();
        let last_ld = legal_many.kernels[0]
            .statements
            .iter()
            .rposition(|s| matches!(s, PtxStatement::Instruction(i) if i.opcode == "ld" && i.modifiers.iter().any(|m| m == "global")))
            .unwrap();
        assert!(
            first_st < last_ld,
            "9th 16B cp.async must evict oldest store to stay within 32-reg cap"
        );
    }

    #[test]
    fn b128_and_single_cta_clusterlaunchcontrol_lower_and_preserve_multi_cta_rejection() {
        let src = r#"
        .version 9.4
        .target sm_120
        .address_size 64
        .visible .entry clc_scan_test(.param .u64 in_p, .param .u64 out_p) {
            .shared .align 16 .b8 resp[16];
            .shared .align 8 .b8 mbar[8];
            .reg .pred %p<2>;
            .reg .u32 %r<4>;
            .reg .u64 %rd<6>;
            .reg .b128 %rq<2>;
            ld.param.u64 %rd0, [in_p];
            ld.param.u64 %rd1, [out_p];
            mov.u32 %r0, resp;
            mov.u32 %r1, mbar;
            mbarrier.init.shared::cta.b64 [%r1], 1;
            clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [%r0], [%r1];
            mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 %rd2, [%r1], 16;
            ld.shared.v2.b64 {%rd2, %rd3}, [%r0];
            {
                .reg .pred P_OUT;
                .reg .b128 B128_try_cancel_response;
                mov.b128 B128_try_cancel_response, {%rd2, %rd3};
                clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 P_OUT, B128_try_cancel_response;
                clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %r2, B128_try_cancel_response;
                selp.b32 %r3, 1, 0, P_OUT;
            }
            ld.relaxed.gpu.b128 %rq0, [%rd0];
            mov.b128 {%rd4, %rd5}, %rq0;
            mov.b128 %rq1, {%rd4, %rd5};
            st.relaxed.gpu.b128 [%rd1], %rq1;
            st.global.u32 [%rd1+16], %r2;
            st.global.u32 [%rd1+20], %r3;
            ret;
        }
        "#;
        let parsed = parse_ptx(src).expect("parse sm_120 .b128 + clc");
        assert!(module_needs_sm80_legalization(&parsed));
        let ir = crate::lower_ptx_to_ir(&parsed, amda_elf::IsaTarget::Gfx942)
            .expect("lower b128 + single-cta clc");
        let llvm = crate::emit_llvm_ir(&ir, amda_elf::IsaTarget::Gfx942);
        crate::ir::validate_llvm_ir(&llvm).expect("valid LLVM IR");

        let multi = r#"
        .version 9.0
        .target sm_100a
        .address_size 64
        .visible .entry bad_clc(.param .u64 p) .cluster_dim 2, 1, 1 {
            .reg .u32 %r0;
            clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes [%r0], [%r0];
            ret;
        }
        "#;
        let err = legalize_sm80(&parse_ptx(multi).unwrap()).unwrap_err();
        assert!(
            err.to_string().contains("multi-CTA "),
            "multi-CTA cluster_dim > 1 must stay rejected for fatbin fallback: {err}"
        );

        let bulk_94 = r#"
        .version 9.4
        .target sm_120
        .address_size 64
        .visible .entry bulk94_test(.param .u64 dst_p, .param .u64 src_p) {
            .shared .align 16 .b8 buf[64];
            .shared .align 8 .b8 mbar[8];
            .reg .b16 %rs0;
            .reg .u32 %r<5>;
            .reg .u64 %rd<2>;
            ld.param.u64 %rd0, [dst_p];
            ld.param.u64 %rd1, [src_p];
            mov.u32 %r0, buf;
            mov.u32 %r1, mbar;
            mov.u32 %r2, 32;
            mov.u32 %r3, 2;
            mov.u32 %r4, 4;
            mov.b16 %rs0, 0x00ff;
            mbarrier.init.shared::cta.b64 [%r1], 1;
            cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.ignore_oob [%r0], [%rd1], %r2, %r3, %r4, [%r1];
            cp.async.bulk.global.shared::cta.bulk_group.cp_mask [%rd0], [%r0], %r2, %rs0;
            ret;
        }
        "#;
        let ir94 = crate::lower_ptx_to_ir(&parse_ptx(bulk_94).unwrap(), amda_elf::IsaTarget::Gfx942)
            .expect("lower cp.async.bulk ignore_oob + cp_mask");
        let llvm94 = crate::emit_llvm_ir(&ir94, amda_elf::IsaTarget::Gfx942);
        crate::ir::validate_llvm_ir(&llvm94).expect("valid LLVM IR for bulk94");
    }
}
