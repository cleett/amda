//! Structural `IrKernel` + generic Itanium template fingerprinter (`ArgBindingMap`) for
//! upstream `llama.cpp` / `ggml-cuda` PTX kernels (`rms_norm_f32`, `mul_mat_vec_q`,
//! `mul_mat_q`, `flash_attn_tile`, `quantize_q8_1`).
//!
//! Decouples AMDA graph interception and fusion from fragile exact mangled string prefixes
//! and fixed trailing parameter counts across `llama.cpp` revisions.

use crate::attention::ParsedGgmlFattnTileSymbol;
use crate::ir::{
    AddressSpace, BinOp, IrInst, IrKernel, IrOp, IrOperand, LlvmCustomOp, ShuffleMode, UnaryMathOp,
};
use crate::mmq::ParsedGgmlMmqSymbol;
use crate::q4_gemv::{GgmlMmQuantType, GgmlMmvqAbi, ParsedGgmlMmvqSymbol};
use amda_elf::{KernelMetadata, ValueKind};
use std::collections::HashMap;
use std::sync::OnceLock;

/// Parsed token inside an Itanium C++ template parameter list (`I...E`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ItaniumTemplateArg {
    /// Integer literal template value (`Li1024E`, `Li-1E`).
    Int(i64),
    /// Boolean template value (`Lb0E` / `Lb1E`).
    Bool(bool),
    /// Enum literal template value (`L9ggml_type2E` -> type="ggml_type", val=2).
    EnumLiteral { enum_name: String, val: i64 },
    /// Substitution enum literal (`LS0_1E` -> val=1).
    SubstLiteral { subst_idx: u32, val: i64 },
    /// Type name or compound type token (e.g., `"f"`, `"block_q8_1"`, `"PKf"`).
    TypeName(String),
}

impl ItaniumTemplateArg {
    /// Returns the integer/enum payload when this token encodes a compile-time constant.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(v) | Self::EnumLiteral { val: v, .. } | Self::SubstLiteral { val: v, .. } => {
                Some(*v)
            }
            Self::Bool(b) => Some(i64::from(*b)),
            Self::TypeName(_) => None,
        }
    }

    /// Returns `Some(bool)` when this token is `Lb0E`/`Lb1E`.
    pub const fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Returns `Some(i64)` when this token is an enum or integer literal (excluding `Bool`).
    pub const fn as_enum_val(&self) -> Option<i64> {
        match self {
            Self::EnumLiteral { val, .. } | Self::SubstLiteral { val, .. } | Self::Int(val) => {
                Some(*val)
            }
            Self::Bool(_) | Self::TypeName(_) => None,
        }
    }
}

/// Decoded Itanium C++ mangled template function header (`_Z<len><base_name>I<args>E...`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ItaniumTemplateInfo {
    /// Unmangled base identifier (e.g. `"rms_norm_f32"`, `"mul_mat_vec_q"`).
    pub base_name: String,
    /// Ordered template arguments parsed inside the top-level `I...E`.
    pub template_args: Vec<ItaniumTemplateArg>,
    /// Remaining function-parameter encoding after the closing `E`.
    pub fn_params_mangled: String,
}

fn parse_unsigned_digits(s: &str) -> Option<(usize, &str)> {
    let n = s.bytes().take_while(u8::is_ascii_digit).count();
    if n == 0 {
        return None;
    }
    let val: usize = s[..n].parse().ok()?;
    Some((val, &s[n..]))
}

fn parse_signed_i64(s: &str) -> Option<(i64, &str)> {
    let (neg, rest) = if let Some(after_n) = s.strip_prefix('n') {
        (true, after_n)
    } else {
        (false, s)
    };
    let n = rest.bytes().take_while(u8::is_ascii_digit).count();
    if n == 0 {
        return None;
    }
    let mag: i64 = rest[..n].parse().ok()?;
    let val = if neg { mag.checked_neg()? } else { mag };
    Some((val, &rest[n..]))
}

fn parse_len_ident(s: &str) -> Option<(&str, &str)> {
    let (len, rest) = parse_unsigned_digits(s)?;
    if rest.len() < len {
        return None;
    }
    Some((&rest[..len], &rest[len..]))
}

fn parse_subst_ref(s: &str) -> Option<(u32, &str)> {
    // `S_` => index 0; `S<base36>_` => index + 1.
    let rest = s.strip_prefix('S')?;
    if let Some(after) = rest.strip_prefix('_') {
        return Some((0, after));
    }
    let end = rest.find('_')?;
    let code = &rest[..end];
    if code.is_empty() {
        return Some((0, &rest[end + 1..]));
    }
    let val = u32::from_str_radix(code, 36).ok()?;
    Some((val + 1, &rest[end + 1..]))
}

fn skip_compound_type(mut s: &str) -> Option<(String, &str)> {
    let orig = s;
    let mut depth = 0usize;
    loop {
        if s.starts_with('P') || s.starts_with('K') || s.starts_with('R') || s.starts_with('V') {
            s = &s[1..];
            continue;
        }
        if let Some(after_len) = s.as_bytes().first().filter(|b| b.is_ascii_digit()) {
            let _ = after_len;
            let (ident, rem) = parse_len_ident(s)?;
            if let Some(after_i) = rem.strip_prefix('I') {
                depth += 1;
                s = after_i;
                let mut guard = 0usize;
                while depth > 0 && !s.is_empty() && guard < 128 {
                    guard += 1;
                    if let Some(after_e) = s.strip_prefix('E') {
                        depth -= 1;
                        s = after_e;
                    } else if s.starts_with('L') {
                        let (_, rem_lit) = parse_template_arg(s)?;
                        s = rem_lit;
                    } else {
                        let (_, rem_ty) = skip_compound_type(s)?;
                        s = rem_ty;
                    }
                }
                let consumed = orig.len() - s.len();
                return Some((orig[..consumed].to_owned(), s));
            }
            if depth == 0 {
                return Some((ident.to_owned(), rem));
            }
            let consumed = orig.len() - rem.len();
            return Some((orig[..consumed].to_owned(), rem));
        }
        if s.starts_with('S') {
            let (_, rem) = parse_subst_ref(s)?;
            let consumed = orig.len() - rem.len();
            return Some((orig[..consumed].to_owned(), rem));
        }
        // Single-char builtin type (`v`, `f`, `d`, `i`, `j`, `l`, `m`, `c`, `h`, `t`, `s`, `a`, `b`)
        let ch = s.chars().next()?;
        let rem = &s[ch.len_utf8()..];
        let consumed = orig.len() - rem.len();
        return Some((orig[..consumed].to_owned(), rem));
    }
}

fn parse_template_arg(s: &str) -> Option<(ItaniumTemplateArg, &str)> {
    if let Some(body) = s.strip_prefix('L') {
        if let Some(after_b) = body.strip_prefix('b') {
            let val = match after_b.as_bytes().first().copied() {
                Some(b'0') => false,
                Some(b'1') => true,
                _ => return None,
            };
            let rem = after_b.get(1..)?.strip_prefix('E')?;
            return Some((ItaniumTemplateArg::Bool(val), rem));
        }
        if let Some(after_i) = body.strip_prefix("i").or_else(|| body.strip_prefix("j"))
            .or_else(|| body.strip_prefix("l"))
            .or_else(|| body.strip_prefix("m"))
            .or_else(|| body.strip_prefix("x"))
            .or_else(|| body.strip_prefix("y"))
        {
            let (val, rem) = parse_signed_i64(after_i)?;
            let rem = rem.strip_prefix('E')?;
            return Some((ItaniumTemplateArg::Int(val), rem));
        }
        if body.as_bytes().first().is_some_and(u8::is_ascii_digit) {
            let (enum_name, after_name) = parse_len_ident(body)?;
            let (val, rem) = parse_signed_i64(after_name)?;
            let rem = rem.strip_prefix('E')?;
            return Some((
                ItaniumTemplateArg::EnumLiteral {
                    enum_name: enum_name.to_owned(),
                    val,
                },
                rem,
            ));
        }
        if body.starts_with('S') {
            let (subst_idx, after_subst) = parse_subst_ref(body)?;
            let (val, rem) = parse_signed_i64(after_subst)?;
            let rem = rem.strip_prefix('E')?;
            return Some((ItaniumTemplateArg::SubstLiteral { subst_idx, val }, rem));
        }
        // Generic `L<type><digits>E`: consume until matching `E`.
        if let Some(end_e) = body.find('E') {
            return Some((
                ItaniumTemplateArg::TypeName(body[..end_e].to_owned()),
                &body[end_e + 1..],
            ));
        }
        return None;
    }
    let (ty, rem) = skip_compound_type(s)?;
    Some((ItaniumTemplateArg::TypeName(ty), rem))
}

/// Parses an Itanium-mangled C++ template kernel name (`_Z<len><name>I...E...`).
pub fn parse_itanium_template(name: &str) -> Option<ItaniumTemplateInfo> {
    let rest = name.strip_prefix("_Z")?;
    let (base_name, after_base) = parse_len_ident(rest)?;
    let mut cursor = after_base.strip_prefix('I')?;
    let mut template_args = Vec::new();
    while !cursor.is_empty() && !cursor.starts_with('E') {
        let (arg, next) = parse_template_arg(cursor)?;
        template_args.push(arg);
        cursor = next;
    }
    let fn_params_mangled = cursor.strip_prefix('E')?.to_owned();
    Some(ItaniumTemplateInfo {
        base_name: base_name.to_owned(),
        template_args,
        fn_params_mangled,
    })
}

/// Canonical dataflow role of a kernel parameter derived from backward liveness and
/// pointer-base provenance over [`IrKernel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamRole {
    /// Zero transitive path to any live side-effecting sink (or zero `LoadParam` uses),
    /// regardless of parameter byte size.
    DeadIgnored,
    /// Live scalar parameter (`size <= 8`) not dereferenced as a global/generic memory base pointer.
    LiveScalar,
    /// Live 8-byte pointer dereferenced only by global/generic `Load` operations.
    LiveGlobalReadPtr,
    /// Live 8-byte pointer dereferenced only by global/generic `Store`/`Atomic` operations.
    LiveGlobalWritePtr,
    /// Live 8-byte pointer dereferenced by both global/generic reads and writes.
    LiveGlobalReadWritePtr,
    /// Live by-value aggregate/struct parameter (`size > 8`, e.g. `uint3` fastdiv or fusion struct).
    LiveByValueStruct,
}

impl ParamRole {
    /// Returns `true` when this parameter has at least one live transitive sink in `IrKernel`.
    pub const fn is_live(self) -> bool {
        !matches!(self, Self::DeadIgnored)
    }

    /// Returns `true` when this parameter acts as a live global/generic read (or read-write) pointer.
    pub const fn is_global_read_ptr(self) -> bool {
        matches!(self, Self::LiveGlobalReadPtr | Self::LiveGlobalReadWritePtr)
    }

    /// Returns `true` when this parameter acts as a live global/generic write (or read-write) pointer.
    pub const fn is_global_write_ptr(self) -> bool {
        matches!(
            self,
            Self::LiveGlobalWritePtr | Self::LiveGlobalReadWritePtr
        )
    }
}

/// Canonical structural dataflow signature of a lowered [`IrKernel`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IrSignature {
    pub param_roles: Vec<ParamRole>,
    /// Per parameter: bitwise OR of the element byte sizes (`1 | 2 | 4 | 8`) of all live
    /// global/generic accesses based on it; `0` when it is never dereferenced.
    pub param_access_bytes: Vec<u32>,
    pub live_param_count: usize,
    pub dead_param_count: usize,
    pub global_load_count: usize,
    pub global_store_count: usize,
    pub shared_load_count: usize,
    pub shared_store_count: usize,
    pub vec128_global_loads: usize,
    pub has_rsqrt: bool,
    pub has_rcp: bool,
    pub has_ex2: bool,
    pub has_sin_cos: bool,
    pub has_dp4a: bool,
    pub has_bfe: bool,
    pub has_mma_sync: bool,
    pub warp_shfl_bfly_count: usize,
    pub warp_shfl_down_count: usize,
    pub shared_bytes: u32,
    pub inferred_qtype: Option<GgmlMmQuantType>,
}

impl IrSignature {
    /// `true` when every live global/generic access based on parameter `idx` moves 4-byte elements
    /// (vector accesses are expanded per element), or when there is none.
    fn accesses_only_4_byte_elems(&self, idx: usize) -> bool {
        self.param_access_bytes
            .get(idx)
            .is_none_or(|&bytes| bytes & !4 == 0)
    }
}

/// `false` when the first template argument names an element type other than `float`.
/// Non-type first arguments (reordered templates) are left to the structural match.
fn leading_type_arg_is_f32_or_absent(info: &ItaniumTemplateInfo) -> bool {
    !matches!(info.template_args.first(), Some(ItaniumTemplateArg::TypeName(t)) if t != "f")
}

fn fingerprint_trace_enabled() -> bool {
    std::env::var_os("AMDA_TRACE_FINGERPRINT")
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

fn trace_fingerprint_ir_match(family: &str, sym: &str, detail: std::fmt::Arguments<'_>) {
    if fingerprint_trace_enabled() {
        eprintln!("[AMDA_TRACE_FINGERPRINT] match family={family} sym={sym} {detail}");
    }
}

fn trace_fingerprint_reject(
    family: &str,
    sym: &str,
    reason: &str,
    detail: std::fmt::Arguments<'_>,
) {
    if fingerprint_trace_enabled() {
        eprintln!(
            "[AMDA_TRACE_FINGERPRINT] reject family={family} sym={sym} reason={reason} {detail}"
        );
    }
}

#[inline]
fn bitset_test(words: &[u64], bit: usize) -> bool {
    words
        .get(bit / 64)
        .is_some_and(|w| (w & (1u64 << (bit % 64))) != 0)
}

#[inline]
fn bitset_set(words: &mut [u64], bit: usize) {
    if let Some(w) = words.get_mut(bit / 64) {
        *w |= 1u64 << (bit % 64);
    }
}

#[inline]
fn bitset_or_assign(dst: &mut [u64], src: &[u64]) -> bool {
    let mut changed = false;
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        let next = *d | s;
        if next != *d {
            *d = next;
            changed = true;
        }
    }
    changed
}

fn collect_operand_reg_and_param(
    op: &IrOperand,
    regs: &mut Vec<u32>,
    direct_params: &mut Vec<u32>,
) {
    match op {
        IrOperand::Reg(r) => regs.push(*r),
        IrOperand::Param(p) => direct_params.push(*p),
        _ => {}
    }
}

struct InstDefUse {
    defs: [u32; 4],
    def_len: u8,
    uses: Vec<u32>,
    direct_params: Vec<u32>,
    is_root_sink: bool,
}

fn analyze_inst_def_use(inst: &IrInst) -> InstDefUse {
    let mut defs = [0u32; 4];
    let mut def_len = 0u8;
    let mut uses = Vec::new();
    let mut direct_params = Vec::new();

    if let Some(pg) = inst.pred {
        uses.push(pg.reg);
    }

    let mut push_def = |d: u32| {
        defs[def_len as usize] = d;
        def_len += 1;
    };

    let is_root_sink = match &inst.op {
        IrOp::LoadParam { dst, .. } => {
            push_def(*dst);
            false
        }
        IrOp::Load { dst, base, .. } => {
            push_def(*dst);
            collect_operand_reg_and_param(base, &mut uses, &mut direct_params);
            false
        }
        IrOp::Store { base, src, .. } => {
            collect_operand_reg_and_param(base, &mut uses, &mut direct_params);
            collect_operand_reg_and_param(src, &mut uses, &mut direct_params);
            true
        }
        IrOp::CvtaToGlobal { dst, src }
        | IrOp::CvtaToShared { dst, src }
        | IrOp::Mov { dst, src, .. }
        | IrOp::Cvt { dst, src, .. }
        | IrOp::Neg { dst, src, .. }
        | IrOp::Abs { dst, src, .. }
        | IrOp::UnaryMath { dst, src, .. } => {
            push_def(*dst);
            collect_operand_reg_and_param(src, &mut uses, &mut direct_params);
            false
        }
        IrOp::Bin { dst, lhs, rhs, .. } | IrOp::Setp { dst, lhs, rhs, .. } => {
            push_def(*dst);
            collect_operand_reg_and_param(lhs, &mut uses, &mut direct_params);
            collect_operand_reg_and_param(rhs, &mut uses, &mut direct_params);
            false
        }
        IrOp::Mad { dst, a, b, c, .. } | IrOp::Dp4a { dst, a, b, c, .. } => {
            push_def(*dst);
            collect_operand_reg_and_param(a, &mut uses, &mut direct_params);
            collect_operand_reg_and_param(b, &mut uses, &mut direct_params);
            collect_operand_reg_and_param(c, &mut uses, &mut direct_params);
            false
        }
        IrOp::Selp {
            dst, a, b, pred, ..
        } => {
            push_def(*dst);
            collect_operand_reg_and_param(a, &mut uses, &mut direct_params);
            collect_operand_reg_and_param(b, &mut uses, &mut direct_params);
            uses.push(*pred);
            false
        }
        IrOp::Bfe {
            dst,
            src,
            pos,
            len,
            ..
        } => {
            push_def(*dst);
            collect_operand_reg_and_param(src, &mut uses, &mut direct_params);
            collect_operand_reg_and_param(pos, &mut uses, &mut direct_params);
            collect_operand_reg_and_param(len, &mut uses, &mut direct_params);
            false
        }
        IrOp::Bfi {
            dst,
            insert,
            base,
            pos,
            len,
        } => {
            push_def(*dst);
            collect_operand_reg_and_param(insert, &mut uses, &mut direct_params);
            collect_operand_reg_and_param(base, &mut uses, &mut direct_params);
            collect_operand_reg_and_param(pos, &mut uses, &mut direct_params);
            collect_operand_reg_and_param(len, &mut uses, &mut direct_params);
            false
        }
        IrOp::Prmt { dst, a, b, sel } => {
            push_def(*dst);
            collect_operand_reg_and_param(a, &mut uses, &mut direct_params);
            collect_operand_reg_and_param(b, &mut uses, &mut direct_params);
            collect_operand_reg_and_param(sel, &mut uses, &mut direct_params);
            false
        }
        IrOp::Atomic {
            dst,
            base,
            val,
            cmp,
            ..
        } => {
            if let Some(d) = dst {
                push_def(*d);
            }
            collect_operand_reg_and_param(base, &mut uses, &mut direct_params);
            collect_operand_reg_and_param(val, &mut uses, &mut direct_params);
            if let Some(c) = cmp {
                collect_operand_reg_and_param(c, &mut uses, &mut direct_params);
            }
            true
        }
        IrOp::WarpShuffle {
            dst,
            src,
            lane_delta,
            ..
        } => {
            push_def(*dst);
            collect_operand_reg_and_param(src, &mut uses, &mut direct_params);
            collect_operand_reg_and_param(lane_delta, &mut uses, &mut direct_params);
            false
        }
        IrOp::WarpVote { dst, pred, .. } => {
            push_def(*dst);
            uses.push(*pred);
            false
        }
        IrOp::LdMatrix { dsts, addr, .. } => {
            for &d in dsts {
                push_def(d);
            }
            collect_operand_reg_and_param(addr, &mut uses, &mut direct_params);
            false
        }
        IrOp::MmaSync { dsts, a, b, c, .. } => {
            for &d in dsts {
                push_def(d);
            }
            uses.extend_from_slice(a);
            uses.extend_from_slice(b);
            uses.extend_from_slice(c);
            false
        }
        IrOp::CvtFp8x2 { dst, a, b, .. } => {
            push_def(*dst);
            collect_operand_reg_and_param(a, &mut uses, &mut direct_params);
            if let Some(op_b) = b {
                collect_operand_reg_and_param(op_b, &mut uses, &mut direct_params);
            }
            false
        }
        IrOp::Call { dsts, args, .. } => {
            for &d in dsts {
                push_def(d);
            }
            for a in args {
                collect_operand_reg_and_param(a, &mut uses, &mut direct_params);
            }
            true
        }
        IrOp::Branch(_) | IrOp::Return | IrOp::Barrier | IrOp::MemBar => true,
        IrOp::Label(_) => false,
    };

    InstDefUse {
        defs,
        def_len,
        uses,
        direct_params,
        is_root_sink,
    }
}

fn compute_live_instructions_and_roles(
    k: &IrKernel,
    meta: &KernelMetadata,
) -> (Vec<bool>, Vec<ParamRole>, Vec<u32>) {
    let num_params = if !meta.args.is_empty() {
        meta.args.len()
    } else {
        k.params.len()
    };
    let n_insts = k.insts.len();
    if num_params == 0 || n_insts == 0 {
        return (
            vec![false; n_insts],
            vec![ParamRole::DeadIgnored; num_params],
            vec![0; num_params],
        );
    }

    let du: Vec<InstDefUse> = k.insts.iter().map(analyze_inst_def_use).collect();
    let mut max_reg = k.reg_types.len();
    for item in &du {
        for &d in &item.defs[..item.def_len as usize] {
            max_reg = max_reg.max(d as usize + 1);
        }
        for &u in &item.uses {
            max_reg = max_reg.max(u as usize + 1);
        }
    }

    // 1. Build CFG successors per PC.
    let mut label_pc: HashMap<&str, usize> = HashMap::new();
    for (pc, inst) in k.insts.iter().enumerate() {
        if let IrOp::Label(lbl) = &inst.op {
            label_pc.insert(lbl.as_str(), pc);
        }
    }
    let mut succs: Vec<[usize; 2]> = vec![[usize::MAX; 2]; n_insts];
    let mut is_block_header = vec![false; n_insts];
    is_block_header[0] = true;
    for (pc, inst) in k.insts.iter().enumerate() {
        match &inst.op {
            IrOp::Label(_) => {
                is_block_header[pc] = true;
                if pc + 1 < n_insts {
                    succs[pc][0] = pc + 1;
                }
            }
            IrOp::Return => {
                if inst.pred.is_some() && pc + 1 < n_insts {
                    succs[pc][0] = pc + 1;
                }
                if pc + 1 < n_insts {
                    is_block_header[pc + 1] = true;
                }
            }
            IrOp::Branch(target) => {
                let mut slot = 0;
                if let Some(&t_pc) = label_pc.get(target.as_str()) {
                    succs[pc][slot] = t_pc;
                    slot += 1;
                    is_block_header[t_pc] = true;
                }
                if inst.pred.is_some() && pc + 1 < n_insts {
                    succs[pc][slot] = pc + 1;
                }
                if pc + 1 < n_insts {
                    is_block_header[pc + 1] = true;
                }
            }
            _ => {
                if pc + 1 < n_insts {
                    succs[pc][0] = pc + 1;
                }
            }
        }
    }

    // Partition PCs into basic blocks `[start, end)`.
    let mut blocks: Vec<(usize, usize)> = Vec::new();
    let mut pc_to_block = vec![0usize; n_insts];
    let mut b_start = 0usize;
    for (pc, &hdr) in is_block_header.iter().enumerate().skip(1) {
        if hdr {
            let b_idx = blocks.len();
            for slot in &mut pc_to_block[b_start..pc] {
                *slot = b_idx;
            }
            blocks.push((b_start, pc));
            b_start = pc;
        }
    }
    let last_b = blocks.len();
    for slot in &mut pc_to_block[b_start..n_insts] {
        *slot = last_b;
    }
    blocks.push((b_start, n_insts));

    // Cap dense block dataflow matrices to 32 MiB (`4M * 8 B`) so pathological upstream kernels
    // (e.g. expanded `mma.sync` / FlashAttention in `libtorch_cuda.so`) can never trigger OOM.
    const MAX_DATAFLOW_WORDS: usize = 4 * 1024 * 1024;

    // Identify upward-exposed (cross-block) registers once in O(n_insts). Block-local temporaries
    // never need to be stored in `live_in` or `block_in`.
    let mut is_ue = vec![false; max_reg];
    let mut defined_in_block = vec![u32::MAX; max_reg];
    for (b_idx, &(start, end)) in blocks.iter().enumerate() {
        let stamp = b_idx as u32;
        for (pc, info) in du.iter().enumerate().take(end).skip(start) {
            for &u in &info.uses {
                let r = u as usize;
                if defined_in_block[r] != stamp {
                    is_ue[r] = true;
                }
            }
            if k.insts[pc].pred.is_none() {
                for &d in &info.defs[..info.def_len as usize] {
                    defined_in_block[d as usize] = stamp;
                }
            }
        }
    }
    drop(defined_in_block);

    let mut ue_regs: Vec<usize> = Vec::new();
    let mut reg_to_ue = vec![u32::MAX; max_reg];
    for (r, &ue) in is_ue.iter().enumerate() {
        if ue {
            reg_to_ue[r] = ue_regs.len() as u32;
            ue_regs.push(r);
        }
    }
    let ue_words = ue_regs.len().max(1).div_ceil(64);

    // 2. Backward DCE-aware liveness fixed-point pass. `live_in` stores only upward-exposed
    // registers (exact equivalence), with a sound flow-insensitive fallback past 32 MiB.
    let mut inst_is_live = vec![false; n_insts];
    let mut atomic_dst_is_live = vec![false; n_insts];

    let live_in_words = blocks.len().checked_mul(ue_words);
    if let Some(total_words) = live_in_words.filter(|&w| w <= MAX_DATAFLOW_WORDS) {
        let mut live_in = vec![0u64; total_words];
        let mut live_stamp = vec![0u32; max_reg];
        let mut cur_stamp = 0u32;
        let mut active_ue: Vec<usize> = Vec::new();
        let mut next_in = vec![0u64; ue_words];

        loop {
            let mut changed = false;
            for (b_idx, &(start, end)) in blocks.iter().enumerate().rev() {
                if cur_stamp == u32::MAX {
                    live_stamp.fill(0);
                    cur_stamp = 1;
                } else {
                    cur_stamp += 1;
                }
                active_ue.clear();
                for &s in &succs[end - 1] {
                    if s < n_insts {
                        let sb = pc_to_block[s];
                        let s_in = &live_in[sb * ue_words..(sb + 1) * ue_words];
                        for (wi, &word) in s_in.iter().enumerate() {
                            let mut w = word;
                            while w != 0 {
                                let tz = w.trailing_zeros() as usize;
                                w &= w - 1;
                                let u_idx = wi * 64 + tz;
                                let r = ue_regs[u_idx];
                                if live_stamp[r] != cur_stamp {
                                    live_stamp[r] = cur_stamp;
                                    active_ue.push(u_idx);
                                }
                            }
                        }
                    }
                }
                for pc in (start..end).rev() {
                    let info = &du[pc];
                    let defs_slice = &info.defs[..info.def_len as usize];
                    let def_live = defs_slice.iter().any(|&d| live_stamp[d as usize] == cur_stamp);
                    if let IrOp::Atomic { dst: Some(d), .. } = k.insts[pc].op {
                        atomic_dst_is_live[pc] = live_stamp[d as usize] == cur_stamp;
                    }
                    let live_now = info.is_root_sink || def_live;
                    if live_now != inst_is_live[pc] {
                        inst_is_live[pc] = live_now;
                        changed = true;
                    }
                    if k.insts[pc].pred.is_none() {
                        for &d in defs_slice {
                            let dr = d as usize;
                            if live_stamp[dr] == cur_stamp {
                                live_stamp[dr] = 0;
                            }
                        }
                    }
                    if live_now {
                        for &u in &info.uses {
                            let ur = u as usize;
                            if live_stamp[ur] != cur_stamp {
                                live_stamp[ur] = cur_stamp;
                                let u_idx = reg_to_ue[ur];
                                if u_idx != u32::MAX {
                                    active_ue.push(u_idx as usize);
                                }
                            }
                        }
                    }
                }
                next_in.fill(0);
                for &u_idx in &active_ue {
                    if live_stamp[ue_regs[u_idx]] == cur_stamp {
                        bitset_set(&mut next_in, u_idx);
                    }
                }
                let cur_in = &mut live_in[b_idx * ue_words..(b_idx + 1) * ue_words];
                if cur_in != next_in.as_slice() {
                    cur_in.copy_from_slice(&next_in);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    } else {
        // Sound flat flow-insensitive backward DCE fallback (never clears defs).
        let mut live = vec![false; max_reg];
        for _ in 0..16 {
            let mut changed = false;
            for pc in (0..n_insts).rev() {
                let info = &du[pc];
                let defs_slice = &info.defs[..info.def_len as usize];
                let def_live = defs_slice.iter().any(|&d| live[d as usize]);
                if let IrOp::Atomic { dst: Some(d), .. } = k.insts[pc].op {
                    atomic_dst_is_live[pc] = live[d as usize];
                }
                let live_now = info.is_root_sink || def_live;
                if live_now != inst_is_live[pc] {
                    inst_is_live[pc] = live_now;
                    changed = true;
                }
                if live_now {
                    for &u in &info.uses {
                        let ur = u as usize;
                        if !live[ur] {
                            live[ur] = true;
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    // 3. Flow-sensitive basic-block forward pointer-base provenance over live instructions,
    // compressed strictly to registers that may carry a 64-bit pointer base.
    let mut param_live = vec![false; num_params];
    for (pc, inst) in k.insts.iter().enumerate() {
        if !inst_is_live[pc] {
            continue;
        }
        if let IrOp::LoadParam { param_idx, .. } = inst.op {
            if let Some(slot) = param_live.get_mut(param_idx as usize) {
                *slot = true;
            }
        }
        for &p in &du[pc].direct_params {
            if let Some(slot) = param_live.get_mut(p as usize) {
                *slot = true;
            }
        }
    }

    let is_imm = |op: &IrOperand| {
        matches!(
            op,
            IrOperand::ImmU64(_) | IrOperand::ImmI64(_) | IrOperand::ImmF64(_)
        )
    };

    let mut may_be_ptr = vec![false; max_reg];
    let op_may_be_ptr = |op: &IrOperand, flags: &[bool]| -> bool {
        match op {
            IrOperand::Reg(r) => flags.get(*r as usize).copied().unwrap_or(false),
            IrOperand::Param(_) => true,
            _ => false,
        }
    };
    for _ in 0..16 {
        let mut changed = false;
        for (pc, inst) in k.insts.iter().enumerate() {
            if !inst_is_live[pc] {
                continue;
            }
            let produces_ptr = match &inst.op {
                IrOp::LoadParam { ty, .. } if ty.byte_size() == 8 => true,
                IrOp::Mov { ty, src, .. } if ty.byte_size() == 8 => op_may_be_ptr(src, &may_be_ptr),
                IrOp::CvtaToGlobal { src, .. } => op_may_be_ptr(src, &may_be_ptr),
                IrOp::Cvt {
                    dst_ty,
                    src_ty,
                    src,
                    ..
                } if dst_ty.byte_size() == 8 && src_ty.byte_size() == 8 => {
                    op_may_be_ptr(src, &may_be_ptr)
                }
                IrOp::Bin {
                    op: BinOp::Add | BinOp::Sub,
                    ty,
                    lhs,
                    rhs,
                    ..
                } if ty.byte_size() == 8 => {
                    op_may_be_ptr(lhs, &may_be_ptr) || op_may_be_ptr(rhs, &may_be_ptr)
                }
                IrOp::Bin {
                    op: BinOp::And | BinOp::Or | BinOp::Xor,
                    ty,
                    lhs,
                    rhs,
                    ..
                } if ty.byte_size() == 8 => {
                    (is_imm(rhs) && op_may_be_ptr(lhs, &may_be_ptr))
                        || (is_imm(lhs) && op_may_be_ptr(rhs, &may_be_ptr))
                }
                IrOp::Mad { ty, c, .. } if ty.byte_size() == 8 => op_may_be_ptr(c, &may_be_ptr),
                IrOp::Selp { ty, a, b, .. } if ty.byte_size() == 8 => {
                    op_may_be_ptr(a, &may_be_ptr) || op_may_be_ptr(b, &may_be_ptr)
                }
                _ => false,
            };
            if produces_ptr {
                let info = &du[pc];
                for &d in &info.defs[..info.def_len as usize] {
                    let dr = d as usize;
                    if dr < max_reg && !may_be_ptr[dr] {
                        may_be_ptr[dr] = true;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut ptr_regs: Vec<usize> = Vec::new();
    let mut reg_to_ptr = vec![u32::MAX; max_reg];
    for (r, &mp) in may_be_ptr.iter().enumerate() {
        if mp {
            reg_to_ptr[r] = ptr_regs.len() as u32;
            ptr_regs.push(r);
        }
    }
    let mut ptr_ue_regs: Vec<usize> = Vec::new();
    for (pi, &r) in ptr_regs.iter().enumerate() {
        if is_ue[r] {
            ptr_ue_regs.push(pi);
        }
    }
    drop(may_be_ptr);
    drop(is_ue);
    drop(ue_regs);
    drop(reg_to_ue);

    let param_words = num_params.div_ceil(64);
    let mut tmp_prov = vec![0u64; param_words];
    let mut rhs_prov = vec![0u64; param_words];

    let read_op_prov = |op: &IrOperand, prov: &[u64], out: &mut [u64]| {
        out.fill(0);
        match op {
            IrOperand::Reg(r) => {
                let idx = *r as usize;
                if idx < max_reg {
                    let pi = reg_to_ptr[idx];
                    if pi != u32::MAX {
                        let p_idx = pi as usize;
                        out.copy_from_slice(&prov[p_idx * param_words..(p_idx + 1) * param_words]);
                    }
                }
            }
            IrOperand::Param(p) => {
                let idx = *p as usize;
                if idx < num_params {
                    bitset_set(out, idx);
                }
            }
            _ => {}
        }
    };

    struct ParamAccessRecorder<'a> {
        read: &'a mut [bool],
        write: &'a mut [bool],
        bytes: &'a mut [u32],
    }
    impl ParamAccessRecorder<'_> {
        fn mark(&mut self, mask: &[u64], elem_bytes: u32, is_rd: bool, is_wr: bool) {
            for p in 0..self.read.len() {
                if bitset_test(mask, p) {
                    self.bytes[p] |= elem_bytes;
                    if is_rd {
                        self.read[p] = true;
                    }
                    if is_wr {
                        self.write[p] = true;
                    }
                }
            }
        }
    }

    let step_inst_prov = |pc: usize,
                          cur: &mut [u64],
                          t1: &mut [u64],
                          t2: &mut [u64],
                          monotone: bool,
                          mut record_access: Option<&mut ParamAccessRecorder<'_>>|
     -> bool {
        if !inst_is_live[pc] {
            return false;
        }
        let inst = &k.insts[pc];
        if let Some(rec) = record_access.as_deref_mut() {
            match &inst.op {
                IrOp::Load {
                    ty,
                    space: AddressSpace::Global | AddressSpace::Generic,
                    base,
                    ..
                } => {
                    read_op_prov(base, cur, t1);
                    rec.mark(t1, ty.byte_size(), true, false);
                }
                IrOp::Store {
                    ty,
                    space: AddressSpace::Global | AddressSpace::Generic,
                    base,
                    ..
                } => {
                    read_op_prov(base, cur, t1);
                    rec.mark(t1, ty.byte_size(), false, true);
                }
                IrOp::Atomic {
                    ty,
                    space: AddressSpace::Global | AddressSpace::Generic,
                    base,
                    ..
                } => {
                    read_op_prov(base, cur, t1);
                    rec.mark(t1, ty.byte_size(), atomic_dst_is_live[pc], true);
                }
                _ => {}
            }
        }

        t1.fill(0);
        match &inst.op {
            IrOp::LoadParam {
                ty, param_idx, ..
            } if ty.byte_size() == 8 => {
                let p = *param_idx as usize;
                if p < num_params {
                    bitset_set(t1, p);
                }
            }
            IrOp::Mov { ty, src, .. } if ty.byte_size() == 8 => {
                read_op_prov(src, cur, t1);
            }
            IrOp::CvtaToGlobal { src, .. } => {
                read_op_prov(src, cur, t1);
            }
            IrOp::Cvt {
                dst_ty,
                src_ty,
                src,
                ..
            } if dst_ty.byte_size() == 8 && src_ty.byte_size() == 8 => {
                read_op_prov(src, cur, t1);
            }
            IrOp::Bin {
                op: BinOp::Add,
                ty,
                lhs,
                rhs,
                ..
            } if ty.byte_size() == 8 => {
                read_op_prov(lhs, cur, t1);
                read_op_prov(rhs, cur, t2);
                bitset_or_assign(t1, t2);
            }
            IrOp::Bin {
                op: BinOp::Sub,
                ty,
                lhs,
                rhs,
                ..
            } if ty.byte_size() == 8 => {
                read_op_prov(lhs, cur, t1);
                read_op_prov(rhs, cur, t2);
                // `ptr1 - ptr2` produces a scalar byte delta, whereas `ptr - offset` preserves `ptr`.
                if t2.iter().any(|&w| w != 0) {
                    t1.fill(0);
                }
            }
            IrOp::Bin {
                op: BinOp::And | BinOp::Or | BinOp::Xor,
                ty,
                lhs,
                rhs,
                ..
            } if ty.byte_size() == 8 => {
                if is_imm(rhs) {
                    read_op_prov(lhs, cur, t1);
                } else if is_imm(lhs) {
                    read_op_prov(rhs, cur, t1);
                }
            }
            IrOp::Mad { ty, c, .. } if ty.byte_size() == 8 => {
                // `a * b + c`: multiplicands `a` and `b` are index/stride scalars; addend `c` is base ptr.
                read_op_prov(c, cur, t1);
            }
            IrOp::Selp { ty, a, b, .. } if ty.byte_size() == 8 => {
                read_op_prov(a, cur, t1);
                read_op_prov(b, cur, t2);
                bitset_or_assign(t1, t2);
            }
            _ => {}
        }

        let mut changed = false;
        let info = &du[pc];
        for &d in &info.defs[..info.def_len as usize] {
            let d_idx = d as usize;
            if d_idx < max_reg {
                let pi = reg_to_ptr[d_idx];
                if pi != u32::MAX {
                    let p_idx = pi as usize;
                    let slot = &mut cur[p_idx * param_words..(p_idx + 1) * param_words];
                    if monotone || inst.pred.is_some() {
                        if bitset_or_assign(slot, t1) {
                            changed = true;
                        }
                    } else if slot != &*t1 {
                        slot.copy_from_slice(t1);
                        changed = true;
                    }
                }
            }
        }
        changed
    };

    let mut global_read = vec![false; num_params];
    let mut global_write = vec![false; num_params];
    let mut access_bytes = vec![0u32; num_params];
    let mut recorder = ParamAccessRecorder {
        read: &mut global_read,
        write: &mut global_write,
        bytes: &mut access_bytes,
    };

    let cur_prov_words = ptr_regs.len().checked_mul(param_words);
    let block_in_words = blocks
        .len()
        .checked_mul(ptr_ue_regs.len())
        .and_then(|v| v.checked_mul(param_words));

    if ptr_regs.is_empty() {
        let mut empty_prov: Vec<u64> = Vec::new();
        for pc in 0..n_insts {
            let _ = step_inst_prov(
                pc,
                &mut empty_prov,
                &mut tmp_prov,
                &mut rhs_prov,
                false,
                Some(&mut recorder),
            );
        }
    } else if let (Some(cp_words), Some(bi_words)) = (
        cur_prov_words.filter(|&w| w <= MAX_DATAFLOW_WORDS),
        block_in_words.filter(|&w| w <= MAX_DATAFLOW_WORDS),
    ) {
        let ptr_ue_stride = ptr_ue_regs.len() * param_words;
        let mut block_in = vec![0u64; bi_words];
        let mut cur_prov = vec![0u64; cp_words];

        for _ in 0..8 {
            let mut changed = false;
            for (b_idx, &(start, end)) in blocks.iter().enumerate() {
                cur_prov.fill(0);
                if ptr_ue_stride > 0 {
                    let b_slice = &block_in[b_idx * ptr_ue_stride..(b_idx + 1) * ptr_ue_stride];
                    for (u_idx, &pi) in ptr_ue_regs.iter().enumerate() {
                        cur_prov[pi * param_words..(pi + 1) * param_words].copy_from_slice(
                            &b_slice[u_idx * param_words..(u_idx + 1) * param_words],
                        );
                    }
                }
                for pc in start..end {
                    let _ = step_inst_prov(
                        pc,
                        &mut cur_prov,
                        &mut tmp_prov,
                        &mut rhs_prov,
                        false,
                        None,
                    );
                }
                if ptr_ue_stride > 0 {
                    let last_pc = end - 1;
                    for &s in &succs[last_pc] {
                        if s < n_insts {
                            let sb = pc_to_block[s];
                            let dst_in = &mut block_in[sb * ptr_ue_stride..(sb + 1) * ptr_ue_stride];
                            for (u_idx, &pi) in ptr_ue_regs.iter().enumerate() {
                                if bitset_or_assign(
                                    &mut dst_in[u_idx * param_words..(u_idx + 1) * param_words],
                                    &cur_prov[pi * param_words..(pi + 1) * param_words],
                                ) {
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }

        for (b_idx, &(start, end)) in blocks.iter().enumerate() {
            cur_prov.fill(0);
            if ptr_ue_stride > 0 {
                let b_slice = &block_in[b_idx * ptr_ue_stride..(b_idx + 1) * ptr_ue_stride];
                for (u_idx, &pi) in ptr_ue_regs.iter().enumerate() {
                    cur_prov[pi * param_words..(pi + 1) * param_words]
                        .copy_from_slice(&b_slice[u_idx * param_words..(u_idx + 1) * param_words]);
                }
            }
            for pc in start..end {
                let _ = step_inst_prov(
                    pc,
                    &mut cur_prov,
                    &mut tmp_prov,
                    &mut rhs_prov,
                    false,
                    Some(&mut recorder),
                );
            }
        }
    } else if let Some(cp_words) = cur_prov_words.filter(|&w| w <= MAX_DATAFLOW_WORDS) {
        // Sound flow-insensitive monotone provenance fallback when `blocks * ptr_ue_regs * P > 32 MiB`.
        let mut cur_prov = vec![0u64; cp_words];
        for _ in 0..8 {
            let mut changed = false;
            for pc in 0..n_insts {
                if step_inst_prov(
                    pc,
                    &mut cur_prov,
                    &mut tmp_prov,
                    &mut rhs_prov,
                    true,
                    None,
                ) {
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        for pc in 0..n_insts {
            let _ = step_inst_prov(
                pc,
                &mut cur_prov,
                &mut tmp_prov,
                &mut rhs_prov,
                true,
                Some(&mut recorder),
            );
        }
    } else {
        // Extreme fallback if even `ptr_regs * param_words > 32 MiB`: conservatively treat every
        // live 8-byte parameter as read/write global pointer so it is never misclassified as scalar.
        for (p, &is_live) in param_live.iter().enumerate().take(num_params) {
            let arg_size = meta
                .args
                .get(p)
                .map(|a| a.size)
                .or_else(|| k.params.get(p).map(|ip| ip.size))
                .unwrap_or(8);
            if is_live && arg_size == 8 {
                recorder.read[p] = true;
                recorder.write[p] = true;
            }
        }
    }

    let mut roles = Vec::with_capacity(num_params);
    for p in 0..num_params {
        if !param_live[p] {
            roles.push(ParamRole::DeadIgnored);
            continue;
        }
        let arg_size = meta
            .args
            .get(p)
            .map(|a| a.size)
            .or_else(|| k.params.get(p).map(|ip| ip.size))
            .unwrap_or(8);
        if arg_size > 8 {
            roles.push(ParamRole::LiveByValueStruct);
        } else if arg_size == 8 && (global_read[p] || global_write[p]) {
            let role = match (global_read[p], global_write[p]) {
                (true, true) => ParamRole::LiveGlobalReadWritePtr,
                (true, false) => ParamRole::LiveGlobalReadPtr,
                (false, true) => ParamRole::LiveGlobalWritePtr,
                (false, false) => ParamRole::LiveScalar,
            };
            roles.push(role);
        } else {
            roles.push(ParamRole::LiveScalar);
        }
    }

    (inst_is_live, roles, access_bytes)
}

/// Classifies every parameter of `k` / `meta` into its canonical [`ParamRole`] using
/// backward DCE-aware liveness and flow-sensitive pointer-base provenance.
pub fn classify_ir_param_roles(k: &IrKernel, meta: &KernelMetadata) -> Vec<ParamRole> {
    compute_live_instructions_and_roles(k, meta).1
}

fn imm_positive_u64(op: &IrOperand) -> Option<u64> {
    match *op {
        IrOperand::ImmU64(c) if c > 0 => Some(c),
        IrOperand::ImmI64(c) if c > 0 => Some(c as u64),
        _ => None,
    }
}

fn stride_const_to_qtype(c: u64) -> Option<GgmlMmQuantType> {
    match c {
        210 => Some(GgmlMmQuantType::Q6K),
        176 => Some(GgmlMmQuantType::Q5K),
        144 => Some(GgmlMmQuantType::Q4K),
        136 => Some(GgmlMmQuantType::Iq4Xs),
        34 => Some(GgmlMmQuantType::Q8_0),
        20 => Some(GgmlMmQuantType::Q4_1),
        18 => Some(GgmlMmQuantType::Q4_0),
        _ => None,
    }
}

fn qtype_priority(qt: GgmlMmQuantType) -> u8 {
    match qt {
        GgmlMmQuantType::Q6K => 7,
        GgmlMmQuantType::Q5K => 6,
        GgmlMmQuantType::Q4K => 5,
        GgmlMmQuantType::Iq4Xs => 4,
        GgmlMmQuantType::Q8_0 => 3,
        GgmlMmQuantType::Q4_1 => 2,
        GgmlMmQuantType::Q4_0 | GgmlMmQuantType::Iq4Nl => 1,
    }
}

/// Computes the canonical structural [`IrSignature`] of `k` and `meta`.
///
/// Graph instantiation asks for it once per node, so the result is kept in the kernel.
pub fn compute_ir_signature(k: &IrKernel, meta: &KernelMetadata) -> IrSignature {
    let (cached_meta, sig) = k
        .signature
        .0
        .get_or_init(|| Box::new((meta.clone(), analyze_ir_signature(k, meta))))
        .as_ref();
    if cached_meta == meta {
        sig.clone()
    } else {
        analyze_ir_signature(k, meta)
    }
}

/// Memo of [`compute_ir_signature`]. It is not part of the kernel's value: clones, which may be
/// edited, start empty.
#[derive(Debug, Default)]
pub(crate) struct SignatureCache(OnceLock<Box<(KernelMetadata, IrSignature)>>);

impl Clone for SignatureCache {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl PartialEq for SignatureCache {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

fn analyze_ir_signature(k: &IrKernel, meta: &KernelMetadata) -> IrSignature {
    let (inst_is_live, param_roles, param_access_bytes) =
        compute_live_instructions_and_roles(k, meta);
    let live_param_count = param_roles.iter().filter(|r| r.is_live()).count();
    let dead_param_count = param_roles.len() - live_param_count;

    let mut global_load_count = 0usize;
    let mut global_store_count = 0usize;
    let mut shared_load_count = 0usize;
    let mut shared_store_count = 0usize;
    let mut has_rsqrt = false;
    let mut has_rcp = false;
    let mut has_ex2 = false;
    let mut has_sin_cos = false;
    let mut has_dp4a = false;
    let mut has_bfe = false;
    let mut has_mma_sync = false;
    let mut warp_shfl_bfly_count = 0usize;
    let mut warp_shfl_down_count = 0usize;
    let mut best_stride_qtype: Option<GgmlMmQuantType> = None;

    let mut consider_stride = |op: &IrOperand| {
        if let Some(qt) = imm_positive_u64(op).and_then(stride_const_to_qtype) {
            if best_stride_qtype.is_none_or(|cur| qtype_priority(qt) > qtype_priority(cur)) {
                best_stride_qtype = Some(qt);
            }
        }
    };

    for (pc, inst) in k.insts.iter().enumerate() {
        let is_live = inst_is_live.get(pc).copied().unwrap_or(true);
        if !is_live {
            continue;
        }
        match &inst.op {
            IrOp::Load { space, .. } => match space {
                AddressSpace::Global | AddressSpace::Generic => global_load_count += 1,
                AddressSpace::Shared => shared_load_count += 1,
                _ => {}
            },
            IrOp::Store { space, .. } | IrOp::Atomic { space, .. } => match space {
                AddressSpace::Global | AddressSpace::Generic => global_store_count += 1,
                AddressSpace::Shared => shared_store_count += 1,
                _ => {}
            },
            IrOp::UnaryMath { op, .. } => match op {
                UnaryMathOp::Rsqrt => has_rsqrt = true,
                UnaryMathOp::Rcp => has_rcp = true,
                UnaryMathOp::Ex2 => has_ex2 = true,
                UnaryMathOp::Sin | UnaryMathOp::Cos => has_sin_cos = true,
                _ => {}
            },
            IrOp::Dp4a { .. } => has_dp4a = true,
            IrOp::Bfe { .. } => has_bfe = true,
            IrOp::LdMatrix { .. } | IrOp::MmaSync { .. } => has_mma_sync = true,
            IrOp::WarpShuffle { mode, .. } => match mode {
                ShuffleMode::Bfly => warp_shfl_bfly_count += 1,
                ShuffleMode::Down => warp_shfl_down_count += 1,
                _ => {}
            },
            IrOp::Bin {
                op:
                    BinOp::Mul
                    | BinOp::MulWide
                    | BinOp::Add
                    | BinOp::Sub
                    | BinOp::Div
                    | BinOp::Rem,
                lhs,
                rhs,
                ..
            } => {
                consider_stride(lhs);
                consider_stride(rhs);
            }
            IrOp::Mad { a, b, .. } => {
                consider_stride(a);
                consider_stride(b);
            }
            _ => {}
        }
    }

    let mut vec128_global_loads = k
        .vec4_global_pcs
        .iter()
        .filter(|&&pc| {
            let idx = pc as usize;
            inst_is_live.get(idx).copied().unwrap_or(false)
                && matches!(
                    k.insts.get(idx).map(|i| &i.op),
                    Some(IrOp::Load {
                        space: AddressSpace::Global | AddressSpace::Generic,
                        ..
                    })
                )
        })
        .count();
    for span in &k.llvm_spans {
        if inst_is_live
            .get(span.start_pc as usize)
            .copied()
            .unwrap_or(false)
        {
            if let LlvmCustomOp::VolatileVecLoad {
                dsts,
                ty,
                space: AddressSpace::Global | AddressSpace::Generic,
                ..
            } = &span.op
            {
                if dsts.len() as u32 * ty.byte_size() == 16 {
                    vec128_global_loads += 1;
                }
            }
        }
    }

    let shared_bytes = k.shared_bytes.max(meta.group_segment_fixed_size);
    let inferred_qtype = if has_dp4a || has_bfe || has_mma_sync {
        best_stride_qtype
    } else {
        None
    };

    IrSignature {
        param_roles,
        param_access_bytes,
        live_param_count,
        dead_param_count,
        global_load_count,
        global_store_count,
        shared_load_count,
        shared_store_count,
        vec128_global_loads,
        has_rsqrt,
        has_rcp,
        has_ex2,
        has_sin_cos,
        has_dp4a,
        has_bfe,
        has_mma_sync,
        warp_shfl_bfly_count,
        warp_shfl_down_count,
        shared_bytes,
        inferred_qtype,
    }
}

/// Verified argument binding map for `rms_norm_f32` (with optional fused `convert_dst<block_q8_1>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RmsNormArgMap {
    pub x_idx: usize,
    pub dst_idx: usize,
    pub ncols_idx: usize,
    pub nchannels_idx: usize,
    pub nsamples_idx: usize,
    pub stride_row_idx: usize,
    pub eps_idx: usize,
    pub mul_ptr_idx: usize,
    pub mul_stride_row_idx: usize,
    pub mul_ncols_u3_idx: usize,
    pub mul_nrows_u3_idx: usize,
    pub add_ptr_idx: usize,
    pub add_stride_row_idx: usize,
    pub add_ncols_u3_idx: usize,
    pub add_nrows_u3_idx: usize,
    pub scale_out_idx: usize,
    pub convert_dst_idx: Option<usize>,
    pub do_mul: bool,
    pub do_add: bool,
    pub do_scale: bool,
}

/// Structural fingerprinter for `ggml-cuda` `rms_norm_f32` kernels.
///
/// Works with exact or extended trailing template parameters (e.g. `rms_norm_f32<1024, 4, ...>`),
/// AND via `IrKernel` body structure (`Rsqrt` + warp/shared reduction + `4 x 12B uint3` fastdiv blocks)
/// if symbol mangling changes completely.
pub fn fingerprint_ggml_rms_norm_f32(
    name: &str,
    meta: &KernelMetadata,
    ir: Option<&IrKernel>,
) -> Option<RmsNormArgMap> {
    let a = &meta.args;
    if a.len() < 26 {
        return None;
    }

    let (mut do_mul, mut do_add, mut do_scale, mut expect_convert) = (false, false, false, false);
    let mut matched_name = false;

    if let Some(info) = parse_itanium_template(name) {
        if info.base_name == "rms_norm_f32" && info.template_args.len() >= 7 {
            // Newer `ggml-cuda` also instantiates `rms_norm_f32<nv_bfloat16, ...>` with the same ABI;
            // the native kernel reads and writes `float` rows only.
            if !leading_type_arg_is_f32_or_absent(&info) {
                trace_fingerprint_reject(
                    "rms_norm_f32",
                    name,
                    "elem_type_not_f32",
                    format_args!("t0={:?}", info.template_args[0]),
                );
                return None;
            }
            let is_f32 =
                matches!(&info.template_args[0], ItaniumTemplateArg::TypeName(t) if t == "f");
            let has_bs = info.template_args[1].as_i64().is_some_and(|v| v > 0);
            let has_vpt = info.template_args[2].as_i64().is_some_and(|v| v > 0);
            let b_norm = info.template_args[3].as_bool().is_some();
            if is_f32 && has_bs && has_vpt && b_norm {
                if let (Some(m), Some(ad), Some(sc)) = (
                    info.template_args[4].as_bool(),
                    info.template_args[5].as_bool(),
                    info.template_args[6].as_bool(),
                ) {
                    do_mul = m;
                    do_add = ad;
                    do_scale = sc;
                    expect_convert = info
                        .template_args
                        .iter()
                        .skip(7)
                        .any(|t| matches!(t, ItaniumTemplateArg::TypeName(s) if s == "block_q8_1"));
                    matched_name = true;
                }
            }
        }
    }

    let sig = ir.map(|k| compute_ir_signature(k, meta));

    // Structural fallback via `IrKernel` when symbol name was stripped, renamed, or template-reordered.
    if !matched_name {
        let k = ir?;
        let s = sig.as_ref()?;
        if !ir_looks_like_rms_norm_sig(k, s) {
            return None;
        }
        expect_convert = a.len() >= 27 && a.last().is_some_and(|last| last.size >= 32);
    }

    let is_dead = |idx: usize| -> bool {
        sig.as_ref()
            .and_then(|s| s.param_roles.get(idx))
            .copied()
            == Some(ParamRole::DeadIgnored)
    };
    let has_ir_io_ptrs = sig.as_ref().is_some_and(|s| {
        s.param_roles.iter().any(|r| r.is_global_write_ptr())
            && s.param_roles.iter().any(|r| r.is_global_read_ptr())
    });

    // 1. Locate `x_idx` and `dst_idx` (deriving from `ParamRole` provenance when complete IR is available).
    let (x_idx, dst_idx) = if has_ir_io_ptrs {
        let s = sig.as_ref()?;
        let write_ptrs: Vec<usize> = s
            .param_roles
            .iter()
            .enumerate()
            .filter_map(|(idx, role)| role.is_global_write_ptr().then_some(idx))
            .collect();
        if write_ptrs.len() != 1 {
            trace_fingerprint_reject(
                "rms_norm_f32",
                name,
                "unexpected_live_global_write_ptr",
                format_args!("write_ptrs={write_ptrs:?}"),
            );
            return None;
        }
        let d_idx = write_ptrs[0];
        if a.get(d_idx).is_none_or(|arg| arg.size != 8) {
            return None;
        }
        let x_cand = s
            .param_roles
            .iter()
            .enumerate()
            .find_map(|(idx, role)| {
                (idx != d_idx && a.get(idx).is_some_and(|arg| arg.size == 8) && role.is_global_read_ptr())
                    .then_some(idx)
            })?;
        for idx in 0..x_cand.max(d_idx) {
            if idx != x_cand && idx != d_idx && !is_dead(idx) {
                return None;
            }
        }
        (x_cand, d_idx)
    } else {
        if a[0].size != 8 || a[1].size != 8 {
            return None;
        }
        (0, 1)
    };

    // 2. Locate head scalars/strides (`ncols`, `nchannels`, `nsamples`, `stride_row..`, `eps`),
    // tolerating interleaved `DeadIgnored` structs/args when `IrSignature` is present.
    let head_start = x_idx.max(dst_idx) + 1;
    let (ncols_idx, nchannels_idx, nsamples_idx, stride_row_idx, eps_idx, after_eps) =
        if head_start + 6 < a.len()
            && a[head_start].size == 4
            && a[head_start + 1].size == 4
            && a[head_start + 2].size == 4
            && a[head_start + 3].size == 8
            && a[head_start + 4].size == 8
            && a[head_start + 5].size == 8
            && a[head_start + 6].size == 4
        {
            (
                head_start,
                head_start + 1,
                head_start + 2,
                head_start + 3,
                head_start + 6,
                head_start + 7,
            )
        } else if sig.is_some() {
            let next_matching = |mut cur: usize, sz: u32| -> Option<usize> {
                while cur < a.len() {
                    if a[cur].size == sz {
                        return Some(cur);
                    }
                    if is_dead(cur) {
                        cur += 1;
                    } else {
                        return None;
                    }
                }
                None
            };
            let nc = next_matching(head_start, 4)?;
            let nch = next_matching(nc + 1, 4)?;
            let ns = next_matching(nch + 1, 4)?;
            let sr = next_matching(ns + 1, 8)?;
            // `graph.rs` reads `stride_ch` at `stride_row_idx + 1`, so `sr` and `sr + 1` must both be 8B.
            if sr + 1 >= a.len() || a[sr + 1].size != 8 {
                return None;
            }
            let ss = next_matching(sr + 2, 8)?;
            let ep = next_matching(ss + 1, 4)?;
            (nc, nch, ns, sr, ep, ep + 1)
        } else {
            return None;
        };

    // 3. Find runs of 4 `12`-byte `uint3` fastdiv args: first group = mul dims, second = add dims.
    let mut u3_groups = Vec::new();
    let mut i = after_eps;
    while i + 3 < a.len() {
        if a[i].size == 12
            && a[i + 1].size == 12
            && a[i + 2].size == 12
            && a[i + 3].size == 12
        {
            u3_groups.push(i);
            i += 4;
        } else {
            i += 1;
        }
    }
    if u3_groups.len() < 2 {
        return None;
    }
    let mul_u3_start = u3_groups[0];
    let add_u3_start = u3_groups[1];
    if mul_u3_start < after_eps + 4 || add_u3_start < mul_u3_start + 8 {
        return None;
    }

    let locate_4x8_before = |window_start: usize, u3_pos: usize| -> Option<(usize, usize)> {
        if a[u3_pos - 4..u3_pos].iter().all(|arg| arg.size == 8)
            && (window_start..u3_pos - 4).all(&is_dead)
        {
            return Some((u3_pos - 4, u3_pos - 3));
        }
        if sig.is_some() {
            let candidates: Vec<usize> = (window_start..u3_pos)
                .filter(|&idx| a[idx].size == 8 || !is_dead(idx))
                .collect();
            if candidates.len() == 4
                && candidates[1] == candidates[0] + 1
                && candidates.iter().all(|&idx| a[idx].size == 8)
            {
                return Some((candidates[0], candidates[1]));
            }
        }
        None
    };

    let (mul_ptr_idx, mul_stride_row_idx) = locate_4x8_before(after_eps, mul_u3_start)?;
    let mul_ncols_u3_idx = mul_u3_start;
    let mul_nrows_u3_idx = mul_u3_start + 1;

    let (add_ptr_idx, add_stride_row_idx) = locate_4x8_before(mul_u3_start + 4, add_u3_start)?;
    let add_ncols_u3_idx = add_u3_start;
    let add_nrows_u3_idx = add_u3_start + 1;

    let mut scale_out_idx = add_u3_start + 4;
    if sig.is_some() {
        while scale_out_idx < a.len() && a[scale_out_idx].size != 4 && is_dead(scale_out_idx) {
            scale_out_idx += 1;
        }
    }
    if scale_out_idx >= a.len() || a[scale_out_idx].size != 4 {
        return None;
    }

    let convert_dst_idx = if has_ir_io_ptrs {
        let s = sig.as_ref()?;
        let mut live_convert: Option<usize> = None;
        for (idx, arg) in a.iter().enumerate().skip(scale_out_idx + 1) {
            if s.param_roles[idx].is_live() {
                if arg.size >= 32 && live_convert.is_none() {
                    live_convert = Some(idx);
                } else {
                    trace_fingerprint_reject(
                        "rms_norm_f32",
                        name,
                        "unexpected_live_trailing_param",
                        format_args!("param_idx={idx} size={} role={:?}", arg.size, s.param_roles[idx]),
                    );
                    return None;
                }
            }
        }
        for (idx, role) in s.param_roles.iter().enumerate() {
            if role.is_global_read_ptr()
                && idx != x_idx
                && idx != mul_ptr_idx
                && idx != add_ptr_idx
            {
                trace_fingerprint_reject(
                    "rms_norm_f32",
                    name,
                    "unexpected_live_global_read_ptr",
                    format_args!("param_idx={idx}"),
                );
                return None;
            }
        }
        // `x`, `dst`, `mul` and `add` must be accessed as 4-byte elements: a 16-bit element type
        // shares the ABI and the reduction structure, but not the row layout.
        for idx in [x_idx, dst_idx, mul_ptr_idx, add_ptr_idx] {
            if !s.accesses_only_4_byte_elems(idx) {
                trace_fingerprint_reject(
                    "rms_norm_f32",
                    name,
                    "elem_size_not_4",
                    format_args!("param_idx={idx} bytes={:#x}", s.param_access_bytes[idx]),
                );
                return None;
            }
        }
        do_mul = s.param_roles[mul_ptr_idx].is_live();
        do_add = s.param_roles[add_ptr_idx].is_live();
        do_scale = s.param_roles[scale_out_idx].is_live();
        live_convert
    } else {
        let c_idx = if matched_name && !expect_convert {
            None
        } else {
            a.iter()
                .enumerate()
                .skip(scale_out_idx + 1)
                .find(|(_, arg)| arg.size >= 32)
                .map(|(idx, _)| idx)
        };
        if matched_name && expect_convert && c_idx.is_none() {
            return None;
        }
        if !matched_name {
            if let Some(k) = ir {
                let uses_param = |pidx: usize| -> bool {
                    k.insts.iter().any(|inst| {
                        matches!(inst.op, IrOp::LoadParam { param_idx, .. } if param_idx as usize == pidx)
                    })
                };
                do_mul = uses_param(mul_ptr_idx);
                do_add = uses_param(add_ptr_idx);
                do_scale = uses_param(scale_out_idx);
            }
        }
        c_idx
    };

    if !matched_name {
        trace_fingerprint_ir_match(
            "rms_norm_f32",
            name,
            format_args!(
                "x={x_idx} dst={dst_idx} mul={do_mul} add={do_add} scale={do_scale} convert={convert_dst_idx:?}"
            ),
        );
    }

    Some(RmsNormArgMap {
        x_idx,
        dst_idx,
        ncols_idx,
        nchannels_idx,
        nsamples_idx,
        stride_row_idx,
        eps_idx,
        mul_ptr_idx,
        mul_stride_row_idx,
        mul_ncols_u3_idx,
        mul_nrows_u3_idx,
        add_ptr_idx,
        add_stride_row_idx,
        add_ncols_u3_idx,
        add_nrows_u3_idx,
        scale_out_idx,
        convert_dst_idx,
        do_mul,
        do_add,
        do_scale,
    })
}

/// Verified argument binding map for `quantize_q8_1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantizeQ8ArgMap {
    pub x_idx: usize,
    pub vy_idx: usize,
    pub ne00_idx: usize,
    pub ne0_idx: usize,
    pub ne1_idx: usize,
    pub ne2_u3_idx: usize,
}

/// Structural fingerprinter for `ggml-cuda` `quantize_q8_1<float>`.
pub fn fingerprint_ggml_quantize_q8_1(
    name: &str,
    meta: &KernelMetadata,
    ir: Option<&IrKernel>,
) -> Option<QuantizeQ8ArgMap> {
    let a = &meta.args;
    if a.len() < 9 {
        return None;
    }
    if a[0].size != 8
        || a[1].size != 8
        || a[2].size != 8
        || a[3].size != 8
        || a[4].size != 8
        || a[5].size != 8
        || a[6].size != 8
        || a[7].size != 4
        || a[8].size != 12
    {
        return None;
    }
    let info = parse_itanium_template(name).filter(|info| info.base_name == "quantize_q8_1");
    if let Some(info) = &info {
        // `quantize_q8_1<nv_bfloat16>` has the same ABI, but `x` holds 16-bit elements.
        if !leading_type_arg_is_f32_or_absent(info) {
            trace_fingerprint_reject(
                "quantize_q8_1",
                name,
                "elem_type_not_f32",
                format_args!("t0={:?}", info.template_args.first()),
            );
            return None;
        }
    }
    let matched_name = info.is_some_and(
        |info| matches!(info.template_args.first(), Some(ItaniumTemplateArg::TypeName(t)) if t == "f"),
    );

    if let Some(k) = ir {
        let sig = compute_ir_signature(k, meta);
        for (idx, role) in sig.param_roles.iter().enumerate().skip(9) {
            if role.is_live() {
                trace_fingerprint_reject(
                    "quantize_q8_1",
                    name,
                    "live_trailing_param",
                    format_args!("param_idx={idx} role={role:?}"),
                );
                return None;
            }
        }
        let has_io = sig
            .param_roles
            .iter()
            .any(|r| r.is_global_read_ptr() || r.is_global_write_ptr());
        if has_io {
            if sig.param_roles[0] != ParamRole::LiveGlobalReadPtr
                || sig.param_roles[1] != ParamRole::LiveGlobalWritePtr
            {
                trace_fingerprint_reject(
                    "quantize_q8_1",
                    name,
                    "io_ptr_role_mismatch",
                    format_args!(
                        "p0={:?} p1={:?}",
                        sig.param_roles[0], sig.param_roles[1]
                    ),
                );
                return None;
            }
            if !sig.accesses_only_4_byte_elems(0) {
                trace_fingerprint_reject(
                    "quantize_q8_1",
                    name,
                    "elem_size_not_4",
                    format_args!("param_idx=0 bytes={:#x}", sig.param_access_bytes[0]),
                );
                return None;
            }
            for (idx, role) in sig.param_roles[2..9].iter().enumerate() {
                if role.is_global_read_ptr() || role.is_global_write_ptr() {
                    trace_fingerprint_reject(
                        "quantize_q8_1",
                        name,
                        "unexpected_global_ptr",
                        format_args!("param_idx={} role={role:?}", idx + 2),
                    );
                    return None;
                }
            }
        } else if !matched_name {
            return None;
        }
        if !matched_name {
            if !ir_looks_like_quantize_q8_1_sig(k, &sig) {
                return None;
            }
            trace_fingerprint_ir_match(
                "quantize_q8_1",
                name,
                format_args!("argc={} dead={}", a.len(), sig.dead_param_count),
            );
        }
    } else if a.len() != 9 || !matched_name {
        return None;
    }

    Some(QuantizeQ8ArgMap {
        x_idx: 0,
        vy_idx: 1,
        ne00_idx: 2,
        ne0_idx: 6,
        ne1_idx: 7,
        ne2_u3_idx: 8,
    })
}

enum SymbolHint<T> {
    Matched(T),
    ExplicitUnsupported,
    Unrecognized,
}

fn try_parse_mmvq_symbol_hint(
    name: &str,
    meta: &KernelMetadata,
    sig: Option<&IrSignature>,
) -> SymbolHint<ParsedGgmlMmvqSymbol> {
    let Some(info) = parse_itanium_template(name) else {
        return SymbolHint::Unrecognized;
    };
    if info.base_name != "mul_mat_vec_q" || info.template_args.len() < 2 {
        return SymbolHint::Unrecognized;
    }
    let Some(raw_tid) = info.template_args[0].as_enum_val() else {
        return SymbolHint::Unrecognized;
    };
    let Some(ncols_dst) = info.template_args[1].as_enum_val() else {
        return SymbolHint::Unrecognized;
    };
    let Ok(type_id) = u32::try_from(raw_tid) else {
        return SymbolHint::ExplicitUnsupported;
    };
    let Some(qtype) = GgmlMmQuantType::from_ggml_type_id(type_id) else {
        return SymbolHint::ExplicitUnsupported;
    };
    if ncols_dst != 1 {
        return SymbolHint::ExplicitUnsupported;
    }
    let a = &meta.args;
    if info.template_args.len() == 2 && a.len() >= 7 {
        let sizes_ok = a[0..3].iter().all(|x| x.size == 8)
            && a[3..7].iter().all(|x| x.size == 4)
            && trailing_params_all_dead(7, a.len(), sig);
        if sizes_ok {
            return SymbolHint::Matched(ParsedGgmlMmvqSymbol {
                qtype,
                abi: GgmlMmvqAbi::V1B5062,
            });
        }
    }
    if info.template_args.len() >= 3 {
        let Some(has_fusion) = info.template_args[2].as_bool() else {
            return SymbolHint::Unrecognized;
        };
        let small_k = info
            .template_args
            .get(3)
            .and_then(ItaniumTemplateArg::as_bool)
            .unwrap_or(false);
        if let Some(abi) = classify_mmvq_master_abi(meta, has_fusion, small_k, sig, name) {
            return SymbolHint::Matched(ParsedGgmlMmvqSymbol { qtype, abi });
        }
    }
    SymbolHint::Unrecognized
}

fn trailing_params_all_dead(base_len: usize, total_len: usize, sig: Option<&IrSignature>) -> bool {
    if total_len == base_len {
        return true;
    }
    let Some(s) = sig else {
        return false;
    };
    s.param_roles
        .get(base_len..total_len)
        .is_some_and(|tail| tail.iter().all(|r| *r == ParamRole::DeadIgnored))
}

/// Structural + generic Itanium fingerprinter for `mul_mat_vec_q` (`ncols_dst == 1`).
pub fn fingerprint_ggml_mmvq(
    name: &str,
    meta: &KernelMetadata,
    ir: Option<&IrKernel>,
) -> Option<ParsedGgmlMmvqSymbol> {
    let a = &meta.args;
    let maybe_v1 = a.len() >= 7
        && a[0..3].iter().all(|x| x.size == 8)
        && a[3..7].iter().all(|x| x.size == 4);
    let maybe_master = a.len() >= 19
        && a[0].size == 8
        && a[1].size == 8
        && a[2].size == 8
        && a[3].size >= 76
        && a[4].size == 8;
    if !maybe_v1 && !maybe_master {
        return None;
    }

    let sig = ir.map(|k| compute_ir_signature(k, meta));
    match try_parse_mmvq_symbol_hint(name, meta, sig.as_ref()) {
        SymbolHint::Matched(parsed) => return Some(parsed),
        SymbolHint::ExplicitUnsupported => return None,
        SymbolHint::Unrecognized => {}
    }

    // Structural `IrKernel` path: matches renamed symbols, reordered template args, and dead trailing structs.
    let k = ir?;
    let s = sig.as_ref()?;
    let qtype = infer_qtype_from_sig_and_name(name, s)?;
    if ir_looks_like_mmvq_sig(k, meta, s) {
        let has_fusion = s.param_roles.get(3).is_some_and(|r| r.is_live());
        if let Some(abi) = classify_mmvq_master_abi(meta, has_fusion, false, Some(s), name) {
            trace_fingerprint_ir_match(
                "mmvq",
                name,
                format_args!("qtype={qtype:?} abi={abi:?}"),
            );
            return Some(ParsedGgmlMmvqSymbol { qtype, abi });
        }
    }
    None
}

fn classify_mmvq_master_abi(
    meta: &KernelMetadata,
    has_fusion: bool,
    small_k: bool,
    sig: Option<&IrSignature>,
    name: &str,
) -> Option<GgmlMmvqAbi> {
    let a = &meta.args;
    let common_head_ok = a.len() >= 19
        && a[0].size == 8
        && a[1].size == 8
        && a[2].size == 8
        && a[3].size >= 76
        && a[4].size == 8;
    if !common_head_ok {
        return None;
    }
    let check_nch_tail = |nch_base: usize| -> bool {
        let end = nch_base + 13;
        if a.len() < end
            || a[nch_base].size != 12
            || a[nch_base + 1].size != 4
            || a[nch_base + 2].size != 4
            || a[nch_base + 3].size != 4
            || a[nch_base + 4].size != 12
            || a[nch_base + 5].size != 4
            || a[nch_base + 6].size != 4
            || a[nch_base + 7].size != 4
            || a[nch_base + 8].size != 12
            || a[nch_base + 9].size != 4
            || a[nch_base + 10].size != 4
            || a[nch_base + 11].size != 4
            || a[nch_base + 12].size != 4
        {
            return false;
        }
        if a.len() > end {
            if let Some(s) = sig {
                if let Some(live_idx) = (end..a.len()).find(|&idx| s.param_roles[idx].is_live()) {
                    trace_fingerprint_reject(
                        "mmvq",
                        name,
                        "live_trailing_param",
                        format_args!("param_idx={live_idx} role={:?}", s.param_roles[live_idx]),
                    );
                    return false;
                }
            }
        }
        true
    };
    if a[5].size == 4 && check_nch_tail(6) && (a.len() == 19 || sig.is_some()) {
        return Some(GgmlMmvqAbi::V2Master {
            has_fusion,
            small_k,
        });
    }
    if a.len() >= 20 && a[5].size == 4 && a[6].size == 4 && check_nch_tail(7) {
        return Some(GgmlMmvqAbi::V3Master {
            has_fusion,
            small_k,
        });
    }
    // `b13603+`: `type_dst` (a[5]), `ncols_x` (a[6]), `nrows_dst` (a[7]), `nchannels_y..` (a[8..]).
    if a.len() >= 21 && a[5].size == 4 && a[6].size == 4 && a[7].size == 4 && check_nch_tail(8) {
        return Some(GgmlMmvqAbi::V4Master {
            has_fusion,
            small_k,
        });
    }
    None
}

/// Parsed template specialization metadata for `ggml-cuda` `mul_mat_q_few`
/// (`mmq-few.cu:735`, `<ggml_type type, int ncg, int nmt, bool has_ids, bool fp4>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParsedGgmlMmqFewSymbol {
    pub qtype: GgmlMmQuantType,
    pub ncg: u32,
    pub nmt: u32,
    pub has_ids: bool,
}

fn is_supported_mmq_few_qtype(qtype: GgmlMmQuantType) -> bool {
    matches!(
        qtype,
        GgmlMmQuantType::Q8_0
            | GgmlMmQuantType::Q4K
            | GgmlMmQuantType::Q5K
            | GgmlMmQuantType::Q6K
            | GgmlMmQuantType::Iq4Xs
    )
}

fn try_parse_mmq_few_symbol_hint(name: &str) -> SymbolHint<ParsedGgmlMmqFewSymbol> {
    let Some(info) = parse_itanium_template(name) else {
        return SymbolHint::Unrecognized;
    };
    if info.base_name != "mul_mat_q_few" || info.template_args.len() < 5 {
        return SymbolHint::Unrecognized;
    }
    let t = &info.template_args;
    let (Some(raw_tid), Some(raw_ncg), Some(raw_nmt), Some(has_ids), Some(fp4)) = (
        t[0].as_enum_val(),
        t[1].as_enum_val(),
        t[2].as_enum_val(),
        t[3].as_bool(),
        t[4].as_bool(),
    ) else {
        return SymbolHint::Unrecognized;
    };
    let Ok(type_id) = u32::try_from(raw_tid) else {
        return SymbolHint::ExplicitUnsupported;
    };
    let Some(qtype) = GgmlMmQuantType::from_ggml_type_id(type_id) else {
        return SymbolHint::ExplicitUnsupported;
    };
    let (Ok(ncg), Ok(nmt)) = (u32::try_from(raw_ncg), u32::try_from(raw_nmt)) else {
        return SymbolHint::ExplicitUnsupported;
    };
    if !is_supported_mmq_few_qtype(qtype)
        || !(1..=3).contains(&ncg)
        || !(1..=2).contains(&nmt)
        || fp4
        || (has_ids && (ncg != 1 || nmt != 1))
    {
        return SymbolHint::ExplicitUnsupported;
    }
    SymbolHint::Matched(ParsedGgmlMmqFewSymbol {
        qtype,
        ncg,
        nmt,
        has_ids,
    })
}

/// Fingerprinter for `ggml-cuda` `mul_mat_q_few<type, ncg, nmt, has_ids, fp4>` (`19` args, `120` B).
pub fn fingerprint_ggml_mmq_few(
    name: &str,
    meta: &KernelMetadata,
) -> Option<ParsedGgmlMmqFewSymbol> {
    fingerprint_ggml_mmq_few_with_ir(name, meta, None)
}

/// IR-first fingerprinter for `ggml-cuda` `mul_mat_q_few` tolerating renamed symbols,
/// reordered template arguments, and trailing [`ParamRole::DeadIgnored`] parameters.
pub fn fingerprint_ggml_mmq_few_with_ir(
    name: &str,
    meta: &KernelMetadata,
    ir: Option<&IrKernel>,
) -> Option<ParsedGgmlMmqFewSymbol> {
    const EXPECTED_SIZES: [u32; 19] = [
        8, 8, 8, 8, 8, 4, 4, 4, 8, 4, 4, 8, 4, 4, 8, 4, 1, 8, 4,
    ];
    let a = &meta.args;
    if a.len() < EXPECTED_SIZES.len()
        || !a[..EXPECTED_SIZES.len()]
            .iter()
            .zip(EXPECTED_SIZES)
            .all(|(arg, sz)| arg.size == sz)
    {
        return None;
    }

    let sig = ir.map(|k| compute_ir_signature(k, meta));
    if a.len() > EXPECTED_SIZES.len() {
        let s = sig.as_ref()?;
        if let Some(live_idx) =
            (EXPECTED_SIZES.len()..a.len()).find(|&idx| s.param_roles[idx].is_live())
        {
            trace_fingerprint_reject(
                "mmq_few",
                name,
                "live_trailing_param",
                format_args!("param_idx={live_idx} role={:?}", s.param_roles[live_idx]),
            );
            return None;
        }
    }

    // When `y_scale` (`a[2]`) and `x_scale` (`a[3]`) are both live, the kernel is `fp4 = true`.
    if let Some(s) = sig.as_ref() {
        if s.param_roles[2].is_live() && s.param_roles[3].is_live() {
            trace_fingerprint_reject(
                "mmq_few",
                name,
                "live_fp4_scale_ptrs",
                format_args!("p2={:?} p3={:?}", s.param_roles[2], s.param_roles[3]),
            );
            return None;
        }
    }

    match try_parse_mmq_few_symbol_hint(name) {
        SymbolHint::Matched(parsed) => return Some(parsed),
        SymbolHint::ExplicitUnsupported => return None,
        SymbolHint::Unrecognized => {}
    }

    let s = sig.as_ref()?;
    if !(s.has_mma_sync || s.has_dp4a) || s.global_load_count == 0 || s.global_store_count == 0 {
        return None;
    }
    let qtype = infer_qtype_from_sig_and_name(name, s)?;
    if !is_supported_mmq_few_qtype(qtype) {
        return None;
    }
    // `mmq-few.cu:735` places MoE `pairs` at `a[17]`; also recognize `a[3]` liveness when `y_scale` (`a[2]`) is dead.
    let has_ids =
        s.param_roles[17].is_live() || (!s.param_roles[2].is_live() && s.param_roles[3].is_live());
    trace_fingerprint_ir_match(
        "mmq_few",
        name,
        format_args!("qtype={qtype:?} has_ids={has_ids}"),
    );
    Some(ParsedGgmlMmqFewSymbol {
        qtype,
        ncg: 1,
        nmt: 1,
        has_ids,
    })
}

fn try_parse_mmq_symbol_hint(name: &str) -> SymbolHint<ParsedGgmlMmqSymbol> {
    let Some(info) = parse_itanium_template(name) else {
        return SymbolHint::Unrecognized;
    };
    if info.base_name != "mul_mat_q" || info.template_args.len() < 5 {
        return SymbolHint::Unrecognized;
    }
    let (Some(raw_tid), Some(raw_j), Some(_fixup_bool), Some(_prec), Some(has_fusion)) = (
        info.template_args[0].as_enum_val(),
        info.template_args[1].as_enum_val(),
        info.template_args[2].as_bool(),
        info.template_args[3].as_enum_val(),
        info.template_args[4].as_bool(),
    ) else {
        return SymbolHint::Unrecognized;
    };
    let (Ok(type_id), Ok(upstream_j)) = (u32::try_from(raw_tid), u32::try_from(raw_j)) else {
        return SymbolHint::ExplicitUnsupported;
    };
    let Some(qtype) = GgmlMmQuantType::from_ggml_type_id(type_id) else {
        return SymbolHint::ExplicitUnsupported;
    };
    SymbolHint::Matched(ParsedGgmlMmqSymbol {
        qtype,
        upstream_j,
        has_fusion,
    })
}

/// Structural + generic Itanium fingerprinter for `mul_mat_q`.
pub fn fingerprint_ggml_mmq(
    name: &str,
    meta: &KernelMetadata,
    ir: Option<&IrKernel>,
) -> Option<ParsedGgmlMmqSymbol> {
    let a = &meta.args;
    if !check_mmq_30_prefix_sizes(a) {
        return None;
    }
    let base_len = if a.len() >= 31 && a[30].size == 4 {
        31
    } else {
        30
    };

    let sig = ir.map(|k| compute_ir_signature(k, meta));
    if a.len() > base_len {
        let s = sig.as_ref()?;
        if let Some(live_idx) = (base_len..a.len()).find(|&idx| s.param_roles[idx].is_live()) {
            trace_fingerprint_reject(
                "mmq",
                name,
                "live_trailing_param",
                format_args!("param_idx={live_idx} role={:?}", s.param_roles[live_idx]),
            );
            return None;
        }
    }
    if let Some(s) = sig.as_ref() {
        for scale_idx in [7usize, 10, 11] {
            if s.param_roles[scale_idx].is_live() {
                trace_fingerprint_reject(
                    "mmq",
                    name,
                    "live_fp4_scale_ptr",
                    format_args!("param_idx={scale_idx} role={:?}", s.param_roles[scale_idx]),
                );
                return None;
            }
        }
    }

    match try_parse_mmq_symbol_hint(name) {
        SymbolHint::Matched(parsed) => return Some(parsed),
        SymbolHint::ExplicitUnsupported => return None,
        SymbolHint::Unrecognized => {}
    }

    let s = sig.as_ref()?;
    if ir_looks_like_mmq_sig(s) {
        let qtype = infer_qtype_from_sig_and_name(name, s)?;
        let has_fusion = s.param_roles[1].is_live() || s.param_roles[8].is_live();
        trace_fingerprint_ir_match(
            "mmq",
            name,
            format_args!("qtype={qtype:?} has_fusion={has_fusion}"),
        );
        return Some(ParsedGgmlMmqSymbol {
            qtype,
            upstream_j: 1,
            has_fusion,
        });
    }
    None
}

fn check_mmq_30_prefix_sizes(a: &[amda_elf::KernelArgMetadata]) -> bool {
    if a.len() < 30 {
        return false;
    }
    if a[0..8].iter().any(|arg| arg.size != 8) {
        return false;
    }
    if a[8].size != 4
        || a[9].size != 4
        || a[10].size != 8
        || a[11].size != 8
        || a[12].size != 12
        || a[18].size != 12
        || a[19].size != 12
        || a[23].size != 12
        || a[24].size != 12
        || a[28].size != 12
        || a[29].size != 12
    {
        return false;
    }
    [13, 14, 15, 16, 17, 20, 21, 22, 25, 26, 27]
        .iter()
        .all(|&idx| a[idx].size == 4)
}

fn try_parse_fattn_symbol_hint(name: &str) -> SymbolHint<ParsedGgmlFattnTileSymbol> {
    let Some(info) = parse_itanium_template(name) else {
        return SymbolHint::Unrecognized;
    };
    if info.base_name == "flash_attn_tile" && info.template_args.len() >= 10 {
        let (
            Some(r_dkq),
            Some(r_dv),
            Some(r_nc1),
            Some(r_nc2),
            Some(softcap),
            Some(sparse),
            Some(tk),
            Some(tv),
            Some(kv_rows),
            Some(bias_idx),
        ) = (
            info.template_args[0].as_enum_val(),
            info.template_args[1].as_enum_val(),
            info.template_args[2].as_enum_val(),
            info.template_args[3].as_enum_val(),
            info.template_args[4].as_bool(),
            info.template_args[5].as_bool(),
            info.template_args[6].as_enum_val(),
            info.template_args[7].as_enum_val(),
            info.template_args[8].as_bool(),
            info.template_args[9].as_bool(),
        )
        else {
            return SymbolHint::Unrecognized;
        };
        let (Ok(dkq), Ok(dv), Ok(ncols1), Ok(ncols2)) = (
            u32::try_from(r_dkq),
            u32::try_from(r_dv),
            u32::try_from(r_nc1),
            u32::try_from(r_nc2),
        ) else {
            return SymbolHint::ExplicitUnsupported;
        };
        if dkq != dv
            || !matches!(dkq, 64 | 128 | 256)
            || softcap
            || sparse
            || tk != 1
            || tv != 1
            || kv_rows
            || bias_idx
        {
            return SymbolHint::ExplicitUnsupported;
        }
        return SymbolHint::Matched(ParsedGgmlFattnTileSymbol {
            dkq,
            dv,
            ncols1,
            ncols2,
        });
    }
    // `flash_attn_ext_f16`:
    // - 9-arg (`b13146`–`b13603`): `<DKQ, DV, ncols1, ncols2, use_logit_softcap, V_is_K_view, use_sparse, type_K, type_V>`
    // - 10-arg (`master`):         `<DKQ, DV, ncols1, ncols2, use_logit_softcap, bias_indexed, V_is_K_view, use_sparse, type_K, type_V>`
    if info.base_name == "flash_attn_ext_f16" && info.template_args.len() >= 9 {
        let (Some(r_dkq), Some(r_dv), Some(r_nc1), Some(r_nc2), Some(softcap)) = (
            info.template_args[0].as_enum_val(),
            info.template_args[1].as_enum_val(),
            info.template_args[2].as_enum_val(),
            info.template_args[3].as_enum_val(),
            info.template_args[4].as_bool(),
        ) else {
            return SymbolHint::Unrecognized;
        };
        let tail = if info.template_args.len() >= 10 && info.template_args[7].as_bool().is_some() {
            match (
                info.template_args[5].as_bool(),
                info.template_args[6].as_bool(),
                info.template_args[7].as_bool(),
                info.template_args[8].as_enum_val(),
                info.template_args[9].as_enum_val(),
            ) {
                (Some(b), Some(v), Some(sp), Some(tk), Some(tv)) => Some((b, v, sp, tk, tv)),
                _ => None,
            }
        } else {
            match (
                info.template_args[5].as_bool(),
                info.template_args[6].as_bool(),
                info.template_args[7].as_enum_val(),
                info.template_args[8].as_enum_val(),
            ) {
                (Some(v), Some(sp), Some(tk), Some(tv)) => Some((false, v, sp, tk, tv)),
                _ => None,
            }
        };
        let Some((bias_idx, v_is_k_view, sparse, tk, tv)) = tail else {
            return SymbolHint::Unrecognized;
        };
        let (Ok(dkq), Ok(dv), Ok(ncols1), Ok(ncols2)) = (
            u32::try_from(r_dkq),
            u32::try_from(r_dv),
            u32::try_from(r_nc1),
            u32::try_from(r_nc2),
        ) else {
            return SymbolHint::ExplicitUnsupported;
        };
        if dkq != dv
            || !matches!(dkq, 64 | 128 | 256)
            || softcap
            || bias_idx
            || v_is_k_view
            || sparse
            || tk != 1
            || tv != 1
        {
            return SymbolHint::ExplicitUnsupported;
        }
        return SymbolHint::Matched(ParsedGgmlFattnTileSymbol {
            dkq,
            dv,
            ncols1,
            ncols2,
        });
    }
    SymbolHint::Unrecognized
}

/// Structural + generic Itanium fingerprinter for `flash_attn_tile` and `flash_attn_ext_f16`.
///
/// Both upstream `llama.cpp` kernels share the exact 39-argument parameter layout
/// (`fattn-tile.cuh` and `fattn-mma-f16.cuh`). Callers must check
/// `crate::attention::is_ggml_fattn_stream_k_symbol` to handle stream-K fixup elision for
/// `flash_attn_ext_f16`.
pub fn fingerprint_ggml_fattn_tile(
    name: &str,
    meta: &KernelMetadata,
    ir: Option<&IrKernel>,
) -> Option<ParsedGgmlFattnTileSymbol> {
    let a = &meta.args;
    if a.len() < 39
        || a[0..9].iter().any(|x| x.size != 8)
        || a[16].size != 12
        || a[28].size != 8
        || a[31].size != 8
        || a[36].size != 8
        || a[37].size != 8
    {
        return None;
    }

    let sig = ir.map(|k| compute_ir_signature(k, meta));

    let hint = try_parse_fattn_symbol_hint(name);

    // Strict live-parameter safety gate when `IrKernel` is available:
    // - `param_6` (`kv_rows`, the list of K/V rows to read) may be live only as a read-only pointer
    //   of a kernel recognized by its symbol. `flash_attn_ext_f16` has no template argument for it
    //   and tests the pointer at run time, so `decode_ggml_fattn_tile_launch` decides per launch:
    //   null takes the native kernel, anything else runs the translated one.
    // - Refuse substitution if `param_38` (`fattn_bias_indexed`) or any trailing `param_39+` is live.
    if let Some(s) = sig.as_ref() {
        let kv_rows = s.param_roles[6];
        let decided_at_launch = kv_rows == ParamRole::LiveGlobalReadPtr
            && matches!(hint, SymbolHint::Matched(_));
        if kv_rows.is_live() && !decided_at_launch {
            trace_fingerprint_reject(
                "fattn_tile",
                name,
                "live_kv_rows_param_6",
                format_args!("role={kv_rows:?}"),
            );
            return None;
        }
        if s.param_roles[38].is_live() {
            trace_fingerprint_reject(
                "fattn_tile",
                name,
                "live_bias_indexed_param_38",
                format_args!("role={:?}", s.param_roles[38]),
            );
            return None;
        }
        if let Some(live_idx) = (39..a.len()).find(|&idx| s.param_roles[idx].is_live()) {
            trace_fingerprint_reject(
                "fattn_tile",
                name,
                "live_trailing_param",
                format_args!("param_idx={live_idx} role={:?}", s.param_roles[live_idx]),
            );
            return None;
        }
    } else if a.len() > 39 {
        return None;
    }

    match hint {
        SymbolHint::Matched(parsed) => return Some(parsed),
        SymbolHint::ExplicitUnsupported => return None,
        SymbolHint::Unrecognized => {}
    }

    let k = ir?;
    let s = sig.as_ref()?;
    if ir_looks_like_fattn_tile_sig(k, s) {
        let dkq = infer_fattn_head_dim(name, k, s);
        trace_fingerprint_ir_match(
            "fattn_tile",
            name,
            format_args!("dkq={dkq} shared_bytes={}", s.shared_bytes),
        );
        return Some(ParsedGgmlFattnTileSymbol {
            dkq,
            dv: dkq,
            ncols1: 1,
            ncols2: 1,
        });
    }
    None
}

fn kernel_has_any_warp_shuffle(k: &IrKernel, sig: &IrSignature) -> bool {
    sig.warp_shfl_bfly_count > 0
        || sig.warp_shfl_down_count > 0
        || k.insts
            .iter()
            .any(|i| matches!(i.op, IrOp::WarpShuffle { .. }))
}

fn ir_looks_like_rms_norm_sig(k: &IrKernel, sig: &IrSignature) -> bool {
    sig.has_rsqrt
        && (kernel_has_any_warp_shuffle(k, sig) || sig.shared_bytes > 0)
        && sig.global_load_count > 0
        && sig.global_store_count > 0
}

fn ir_looks_like_quantize_q8_1_sig(k: &IrKernel, sig: &IrSignature) -> bool {
    let has_f32_div = k.insts.iter().any(|i| {
        matches!(
            i.op,
            IrOp::Bin {
                op: BinOp::Div,
                ty: crate::ir::IrType::F32,
                ..
            }
        )
    });
    kernel_has_any_warp_shuffle(k, sig)
        && (sig.has_rcp || has_f32_div)
        && !sig.has_rsqrt
        && !sig.has_ex2
        && !sig.has_mma_sync
        && !sig.has_dp4a
}

fn ir_looks_like_mmvq_sig(k: &IrKernel, meta: &KernelMetadata, sig: &IrSignature) -> bool {
    let has_fusion_struct = meta
        .args
        .iter()
        .any(|a| a.size >= 76 && a.value_kind == ValueKind::ByValue);
    (sig.has_dp4a || sig.has_bfe) && kernel_has_any_warp_shuffle(k, sig) && has_fusion_struct
}

fn ir_looks_like_mmq_sig(sig: &IrSignature) -> bool {
    (sig.has_dp4a || sig.has_mma_sync) && sig.shared_bytes >= 1024
}

fn ir_looks_like_fattn_tile_sig(k: &IrKernel, sig: &IrSignature) -> bool {
    sig.has_ex2 && sig.has_rcp && kernel_has_any_warp_shuffle(k, sig) && sig.shared_bytes >= 1024
}

fn infer_fattn_head_dim(name: &str, k: &IrKernel, sig: &IrSignature) -> u32 {
    let mut setp_dim: Option<u32> = None;
    for inst in &k.insts {
        if let IrOp::Setp { lhs, rhs, .. } = &inst.op {
            for op in [lhs, rhs] {
                if let Some(c) = imm_positive_u64(op) {
                    if matches!(c, 64 | 128 | 256) {
                        let d = c as u32;
                        setp_dim = Some(setp_dim.map_or(d, |prev| prev.max(d)));
                    }
                }
            }
        }
    }
    if let Some(d) = setp_dim {
        return d;
    }
    let lower = name.to_ascii_lowercase();
    if lower.contains("d256") || lower.contains("_256") {
        return 256;
    }
    if lower.contains("d64") || lower.contains("_64") {
        return 64;
    }
    if lower.contains("d128") || lower.contains("_128") {
        return 128;
    }
    if sig.shared_bytes >= 49_152 {
        256
    } else if sig.shared_bytes >= 24_576 {
        128
    } else if (4_096..=20_480).contains(&sig.shared_bytes) {
        64
    } else {
        128
    }
}

fn infer_qtype_from_name(name: &str) -> Option<GgmlMmQuantType> {
    if name.contains("iq4_nl") || name.contains("IQ4_NL") || name.contains("type20E") {
        return Some(GgmlMmQuantType::Iq4Nl);
    }
    if name.contains("iq4_xs") || name.contains("IQ4_XS") || name.contains("type23E") {
        return Some(GgmlMmQuantType::Iq4Xs);
    }
    if name.contains("q4_0") || name.contains("Q4_0") || name.contains("type2E") {
        return Some(GgmlMmQuantType::Q4_0);
    }
    if name.contains("q4_1") || name.contains("Q4_1") || name.contains("type3E") {
        return Some(GgmlMmQuantType::Q4_1);
    }
    if name.contains("q8_0") || name.contains("Q8_0") || name.contains("type8E") {
        return Some(GgmlMmQuantType::Q8_0);
    }
    if name.contains("q4_K") || name.contains("q4_k") || name.contains("Q4_K") || name.contains("type12E") {
        return Some(GgmlMmQuantType::Q4K);
    }
    if name.contains("q5_K") || name.contains("q5_k") || name.contains("Q5_K") || name.contains("type13E") {
        return Some(GgmlMmQuantType::Q5K);
    }
    if name.contains("q6_K") || name.contains("q6_k") || name.contains("Q6_K") || name.contains("type14E") {
        return Some(GgmlMmQuantType::Q6K);
    }
    None
}

fn infer_qtype_from_sig_and_name(name: &str, sig: &IrSignature) -> Option<GgmlMmQuantType> {
    // `block_iq4_nl` and `block_q4_0` share an 18-byte block stride; let an explicit `iq4_nl` hint disambiguate.
    if sig.inferred_qtype == Some(GgmlMmQuantType::Q4_0)
        && infer_qtype_from_name(name) == Some(GgmlMmQuantType::Iq4Nl)
    {
        return Some(GgmlMmQuantType::Iq4Nl);
    }
    sig.inferred_qtype.or_else(|| infer_qtype_from_name(name))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{BinOp, IrOperand, IrParam, IrPredGuard, IrType, ShuffleMode, WaveMode};
    use amda_elf::KernelArgMetadata;

    fn arg(size: u32, offset: u32, is_ptr: bool) -> KernelArgMetadata {
        KernelArgMetadata {
            name: String::new(),
            offset,
            size,
            value_kind: if is_ptr {
                ValueKind::GlobalBuffer
            } else {
                ValueKind::ByValue
            },
        }
    }

    fn rms_norm_test_meta(with_convert: bool, extra_scalar_before_convert: bool) -> KernelMetadata {
        let mut off = 0u32;
        let mut args = Vec::new();
        let sizes = [
            8, 8, 4, 4, 4, 8, 8, 8, 4, // 0..8
            8, 8, 8, 8, 12, 12, 12, 12, // 9..16 (mul + 4xu3)
            8, 8, 8, 8, 12, 12, 12, 12, // 17..24 (add + 4xu3)
            4, // 25: scale
        ];
        for (i, &sz) in sizes.iter().enumerate() {
            let align = if sz >= 8 { 8 } else { 4 };
            off = off.div_ceil(align) * align;
            args.push(arg(sz, off, matches!(i, 0 | 1 | 9 | 17)));
            off += sz;
        }
        if extra_scalar_before_convert {
            args.push(arg(4, off, false));
            off += 4;
        }
        if with_convert {
            off = off.div_ceil(8) * 8;
            args.push(arg(32, off, false));
            off += 32;
        }
        KernelMetadata {
            name: "test".to_owned(),
            symbol: "test.kd".to_owned(),
            kernarg_segment_size: off,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: 256,
            args,
        }
    }

    #[test]
    fn rms_norm_matches_upstream_and_future_trailing_templates() {
        let meta26 = rms_norm_test_meta(false, false);
        let sym26 = "_Z12rms_norm_f32IfLi1024ELi4ELb1ELb1ELb0ELb0EfEvPKT_PS1_iiilllfPKflll5uint3S7_S7_S7_PKT0_lllS7_S7_S7_S7_f";
        let m26 = fingerprint_ggml_rms_norm_f32(sym26, &meta26, None).expect("26-arg must match");
        assert!(m26.do_mul && !m26.do_add && !m26.do_scale && m26.convert_dst_idx.is_none());

        let meta27 = rms_norm_test_meta(true, false);
        let sym27 = "_Z12rms_norm_f32IfLi256ELi1ELb1ELb1ELb1ELb1Ef10block_q8_1EvPKT_PS1_...";
        let m27 = fingerprint_ggml_rms_norm_f32(sym27, &meta27, None).expect("27-arg must match");
        assert_eq!(m27.convert_dst_idx, Some(26));
        assert!(m27.do_scale);

        // Synthetic future version adding trailing `ELb1ELi8E` and an extra i32 param before convert_dst
        let meta28 = rms_norm_test_meta(true, true);
        let sym_future = "_Z12rms_norm_f32IfLi256ELi1ELb1ELb0ELb0ELb0Ef10block_q8_1Lb1ELi8EEv...";
        let m28 = fingerprint_ggml_rms_norm_f32(sym_future, &meta28, None).expect("future must match");
        assert_eq!(m28.convert_dst_idx, Some(27));

        // Exact live Qwen4-35B-A3B Q8_0 pp512 signatures from `prof_v27b.txt`.
        let live_1 = "_Z12rms_norm_f32IfLi512ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f";
        let live_2 = "_Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f";
        let live_3 = "_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f";
        let ml1 = fingerprint_ggml_rms_norm_f32(live_1, &meta26, None).expect("live #1 must match");
        assert!(ml1.do_mul && !ml1.do_add && !ml1.do_scale && ml1.convert_dst_idx.is_none());
        let ml2 = fingerprint_ggml_rms_norm_f32(live_2, &meta26, None).expect("live #2 must match");
        assert!(!ml2.do_mul && !ml2.do_add && ml2.do_scale && ml2.convert_dst_idx.is_none());
        let ml3 = fingerprint_ggml_rms_norm_f32(live_3, &meta26, None).expect("live #3 must match");
        assert!(ml3.do_mul && !ml3.do_add && !ml3.do_scale && ml3.convert_dst_idx.is_none());
        assert_eq!(ml2.scale_out_idx, 25);
    }

    #[test]
    fn renamed_kernel_matches_via_ir_structural_fingerprint() {
        let meta = rms_norm_test_meta(true, false);
        let dummy_inst = |op| crate::ir::IrInst { pred: None, op };
        let k = IrKernel {
            name: "completely_renamed_norm_q8".to_owned(),
            params: vec![
                IrParam {
                    name: "p0".to_owned(),
                    ty: IrType::U64,
                    size: 8,
                    align: 8,
                    offset: 0,
                    is_global_ptr: true,
                },
                IrParam {
                    name: "p1".to_owned(),
                    ty: IrType::U64,
                    size: 8,
                    align: 8,
                    offset: 8,
                    is_global_ptr: true,
                },
            ],
            reg_types: vec![IrType::F32; 8],
            shared_bytes: 128,
            private_bytes: 0,
            wave_mode: WaveMode::NativeWave64,
            insts: vec![
                dummy_inst(IrOp::LoadParam {
                    dst: 1,
                    ty: IrType::U64,
                    param_idx: 25,
                    offset: meta.args[25].offset,
                }),
                dummy_inst(IrOp::Load {
                    dst: 0,
                    ty: IrType::F32,
                    space: AddressSpace::Global,
                    base: IrOperand::Reg(1),
                    offset: 0,
                }),
                dummy_inst(IrOp::WarpShuffle {
                    dst: 2,
                    mode: ShuffleMode::Bfly,
                    src: IrOperand::Reg(0),
                    lane_delta: IrOperand::ImmU64(16),
                    width: 32,
                }),
                dummy_inst(IrOp::UnaryMath {
                    op: UnaryMathOp::Rsqrt,
                    dst: 3,
                    ty: IrType::F32,
                    src: IrOperand::Reg(2),
                }),
                dummy_inst(IrOp::Bin {
                    op: BinOp::Mul,
                    dst: 4,
                    ty: IrType::F32,
                    lhs: IrOperand::Reg(0),
                    rhs: IrOperand::Reg(3),
                }),
                dummy_inst(IrOp::Store {
                    ty: IrType::F32,
                    space: AddressSpace::Global,
                    base: IrOperand::Reg(5),
                    offset: 0,
                    src: IrOperand::Reg(4),
                }),
            ],
            metadata: meta.clone(),
            const_data: Vec::new(),
            global_vars: Vec::new(),
            funcs: Vec::new(),
            llvm_spans: Vec::new(),
            vec4_global_pcs: Vec::new(),
            atomic_modes: Vec::new(),
            nc_load_pcs: Vec::new(),
            signature: Default::default(),
        };
        let matched = fingerprint_ggml_rms_norm_f32("completely_renamed_norm_q8", &meta, Some(&k))
            .expect("IR structural match must succeed on renamed kernel");
        assert_eq!(matched.convert_dst_idx, Some(26));
        assert_eq!(matched.scale_out_idx, 25);
        assert!(matched.do_scale && !matched.do_mul && !matched.do_add);

        // `b13603`: `rms_norm_f32<..., void>` appends a trailing `rms_norm_convert_dst<void>` arg
        // even when `do_convert == false`; `convert_dst_idx` must stay `None`.
        let void_conv_meta = meta.clone();
        let void_conv_sym =
            "_Z12rms_norm_f32IfLi512ELi1ELb1ELb1ELb0ELb0EfvEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f20rms_norm_convert_dstIT7_E";
        let matched_void =
            fingerprint_ggml_rms_norm_f32(void_conv_sym, &void_conv_meta, None).expect("b13603 void convert");
        assert!(matched_void.do_mul && !matched_void.do_add && !matched_void.do_scale);
        assert!(matched_void.convert_dst_idx.is_none());
    }

    #[test]
    fn mmvq_mmq_and_fattn_tolerate_extended_template_params() {
        let mut mmvq_args = Vec::new();
        for sz in [8, 8, 8, 80, 8, 4, 4, 12, 4, 4, 4, 12, 4, 4, 4, 12, 4, 4, 4, 4] {
            mmvq_args.push(arg(sz, 0, false));
        }
        let mmvq_meta = KernelMetadata {
            name: String::new(),
            symbol: "k.kd".to_owned(),
            kernarg_segment_size: 200,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: 64,
            args: mmvq_args,
        };
        let sym_ext = "_Z13mul_mat_vec_qIL9ggml_type2ELi1ELb1ELb0ELb1ELi4ELb0EEvPKv";
        let parsed = fingerprint_ggml_mmvq(sym_ext, &mmvq_meta, None).expect("extended mmvq");
        assert_eq!(parsed.qtype, GgmlMmQuantType::Q4_0);
        assert_eq!(
            parsed.abi,
            GgmlMmvqAbi::V3Master {
                has_fusion: true,
                small_k: false
            }
        );

        // `b13603+` `V4Master`: 21 args adding `nrows_dst` (`a[7]`).
        let mmvq_v4_meta = KernelMetadata {
            args: [8, 8, 8, 80, 8, 4, 4, 4, 12, 4, 4, 4, 12, 4, 4, 4, 12, 4, 4, 4, 4]
                .into_iter()
                .map(|sz| arg(sz, 0, false))
                .collect(),
            ..mmvq_meta.clone()
        };
        let sym_v4 = "_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKv";
        let parsed_v4 = fingerprint_ggml_mmvq(sym_v4, &mmvq_v4_meta, None).expect("v4 mmvq");
        assert_eq!(parsed_v4.qtype, GgmlMmQuantType::Q8_0);
        assert_eq!(
            parsed_v4.abi,
            GgmlMmvqAbi::V4Master {
                has_fusion: false,
                small_k: false
            }
        );

        let mmq_sizes = [
            8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 8, 8, 12, 4, 4, 4, 4, 4, 12, 12, 4, 4, 4, 12, 12, 4, 4,
            4, 12, 12,
        ];
        let mmq_meta = KernelMetadata {
            args: mmq_sizes.iter().map(|&sz| arg(sz, 0, sz == 8)).collect(),
            ..mmvq_meta.clone()
        };
        let mmq_sym_ext = "_Z9mul_mat_qIL9ggml_type2ELi1ELb1EL9ggml_prec0ELb1ELb0EEv";
        let parsed_mmq = fingerprint_ggml_mmq(mmq_sym_ext, &mmq_meta, None).expect("extended mmq");
        assert_eq!(parsed_mmq.qtype, GgmlMmQuantType::Q4_0);
        assert_eq!(parsed_mmq.upstream_j, 1);
        assert!(parsed_mmq.has_fusion);
    }

    #[test]
    fn fattn_ext_f16_b13146_matches_and_rejects_unsupported_variants() {
        let mut sizes = [4u32; 39];
        for item in sizes.iter_mut().take(9) {
            *item = 8;
        }
        sizes[16] = 12;
        sizes[28] = 8;
        sizes[31] = 8;
        sizes[36] = 8;
        sizes[37] = 8;
        sizes[38] = 40;
        let meta = KernelMetadata {
            name: String::new(),
            symbol: "fa.kd".to_owned(),
            kernarg_segment_size: 320,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: 256,
            args: sizes.iter().map(|&sz| arg(sz, 0, sz == 8)).collect(),
        };

        // Exact b13146 sm_89 symbol (D=256, ncols1=8, ncols2=8, softcap=0, V_is_K_view=0, sparse=0, F16/F16)
        let sym_ok = "_Z18flash_attn_ext_f16ILi256ELi256ELi8ELi8ELb0ELb0ELb0EL9ggml_type1ELS0_1EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed";
        let parsed = fingerprint_ggml_fattn_tile(sym_ok, &meta, None).expect("b13146 ext_f16 match");
        assert_eq!(
            parsed,
            ParsedGgmlFattnTileSymbol {
                dkq: 256,
                dv: 256,
                ncols1: 8,
                ncols2: 8,
            }
        );

        // Reject V_is_K_view=true, use_sparse=true, softcap=true, non-F16 KV types.
        for bad in [
            "_Z18flash_attn_ext_f16ILi256ELi256ELi8ELi8ELb0ELb1ELb0EL9ggml_type1ELS0_1EEv",
            "_Z18flash_attn_ext_f16ILi256ELi256ELi8ELi8ELb0ELb0ELb1EL9ggml_type1ELS0_1EEv",
            "_Z18flash_attn_ext_f16ILi256ELi256ELi8ELi8ELb1ELb0ELb0EL9ggml_type1ELS0_1EEv",
            "_Z18flash_attn_ext_f16ILi256ELi256ELi8ELi8ELb0ELb0ELb0EL9ggml_type8ELS0_8EEv",
        ] {
            assert!(
                fingerprint_ggml_fattn_tile(bad, &meta, None).is_none(),
                "must reject {bad}"
            );
        }

        // 10-arg master symbol (`bias_indexed` at template arg index 5): accept false, reject true.
        let sym_10_ok = "_Z18flash_attn_ext_f16ILi128ELi128ELi8ELi4ELb0ELb0ELb0ELb0EL9ggml_type1ELS0_1EEv";
        assert_eq!(
            fingerprint_ggml_fattn_tile(sym_10_ok, &meta, None),
            Some(ParsedGgmlFattnTileSymbol {
                dkq: 128,
                dv: 128,
                ncols1: 8,
                ncols2: 4,
            })
        );
        let sym_10_bias = "_Z18flash_attn_ext_f16ILi128ELi128ELi8ELi4ELb0ELb1ELb0ELb0EL9ggml_type1ELS0_1EEv";
        assert!(fingerprint_ggml_fattn_tile(sym_10_bias, &meta, None).is_none());
    }

    #[test]
    fn mmq_few_fingerprint_matches_supported_types_and_rejects_invalid() {
        const SIZES: [u32; 19] = [8, 8, 8, 8, 8, 4, 4, 4, 8, 4, 4, 8, 4, 4, 8, 4, 1, 8, 4];
        let mut off = 0u32;
        let args: Vec<KernelArgMetadata> = SIZES
            .iter()
            .map(|&sz| {
                let a = arg(sz, off, sz == 8);
                off += sz;
                a
            })
            .collect();
        let meta = KernelMetadata {
            name: String::new(),
            symbol: "few.kd".to_owned(),
            kernarg_segment_size: off,
            group_segment_fixed_size: 69_632,
            private_segment_fixed_size: 0,
            wavefront_size: 32,
            max_flat_workgroup_size: 128,
            args,
        };
        // Q8_0=8, Q4_K=12, Q5_K=13, Q6_K=14, IQ4_XS=23
        for (tid, expected_qt) in [
            (8, GgmlMmQuantType::Q8_0),
            (12, GgmlMmQuantType::Q4K),
            (13, GgmlMmQuantType::Q5K),
            (14, GgmlMmQuantType::Q6K),
            (23, GgmlMmQuantType::Iq4Xs),
        ] {
            let sym = format!("_Z13mul_mat_q_fewIL9ggml_type{tid}ELi2ELi1ELb0ELb0EEv");
            assert_eq!(
                fingerprint_ggml_mmq_few(&sym, &meta),
                Some(ParsedGgmlMmqFewSymbol {
                    qtype: expected_qt,
                    ncg: 2,
                    nmt: 1,
                    has_ids: false,
                })
            );
        }
        // MoE has_ids=true, ncg=1, nmt=1
        assert_eq!(
            fingerprint_ggml_mmq_few("_Z13mul_mat_q_fewIL9ggml_type8ELi1ELi1ELb1ELb0EEv", &meta),
            Some(ParsedGgmlMmqFewSymbol {
                qtype: GgmlMmQuantType::Q8_0,
                ncg: 1,
                nmt: 1,
                has_ids: true,
            })
        );
        // Reject fp4=true, unsupported Q4_0=2, has_ids with ncg=2, ncg=4, wrong nmt=3.
        for bad in [
            "_Z13mul_mat_q_fewIL9ggml_type8ELi1ELi1ELb0ELb1EEv",
            "_Z13mul_mat_q_fewIL9ggml_type2ELi1ELi1ELb0ELb0EEv",
            "_Z13mul_mat_q_fewIL9ggml_type8ELi2ELi1ELb1ELb0EEv",
            "_Z13mul_mat_q_fewIL9ggml_type8ELi4ELi1ELb0ELb0EEv",
            "_Z13mul_mat_q_fewIL9ggml_type8ELi1ELi3ELb0ELb0EEv",
        ] {
            assert!(
                fingerprint_ggml_mmq_few(bad, &meta).is_none(),
                "must reject {bad}"
            );
        }
    }

    fn build_meta_from_sizes(name: &str, sizes: &[u32], shared_bytes: u32) -> KernelMetadata {
        let mut off = 0u32;
        let mut args = Vec::with_capacity(sizes.len());
        for &sz in sizes {
            let align = sz.clamp(1, 8).next_power_of_two();
            off = off.div_ceil(align) * align;
            args.push(arg(sz, off, sz == 8));
            off += sz;
        }
        KernelMetadata {
            name: name.to_owned(),
            symbol: format!("{name}.kd"),
            kernarg_segment_size: off.div_ceil(8) * 8,
            group_segment_fixed_size: shared_bytes,
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: 256,
            args,
        }
    }

    fn build_ir_kernel(meta: &KernelMetadata, reg_count: usize, insts: Vec<IrInst>) -> IrKernel {
        let params = meta
            .args
            .iter()
            .enumerate()
            .map(|(i, a)| IrParam {
                name: format!("p{i}"),
                ty: if a.size >= 8 {
                    IrType::U64
                } else if a.size == 1 {
                    IrType::U8
                } else {
                    IrType::U32
                },
                offset: a.offset,
                size: a.size,
                align: a.size.clamp(1, 8).next_power_of_two(),
                is_global_ptr: a.size == 8,
            })
            .collect();
        IrKernel {
            name: meta.name.clone(),
            params,
            reg_types: vec![IrType::U64; reg_count],
            shared_bytes: meta.group_segment_fixed_size,
            private_bytes: 0,
            wave_mode: WaveMode::NativeWave64,
            insts,
            metadata: meta.clone(),
            const_data: Vec::new(),
            global_vars: Vec::new(),
            funcs: Vec::new(),
            llvm_spans: Vec::new(),
            vec4_global_pcs: Vec::new(),
            atomic_modes: Vec::new(),
            nc_load_pcs: Vec::new(),
            signature: Default::default(),
        }
    }

    fn unpred(op: IrOp) -> IrInst {
        IrInst { pred: None, op }
    }

    /// Per-instruction data flow over register sets, the textbook form of what
    /// `compute_live_instructions_and_roles` does per block.
    fn reference_liveness(k: &IrKernel) -> Vec<bool> {
        let n = k.insts.len();
        let label = |name: &str| {
            k.insts
                .iter()
                .position(|i| matches!(&i.op, IrOp::Label(l) if l == name))
                .expect("label")
        };
        let mut live_in = vec![std::collections::BTreeSet::<u32>::new(); n + 1];
        let mut is_live = vec![false; n];
        loop {
            let before = (live_in.clone(), is_live.clone());
            for pc in (0..n).rev() {
                let inst = &k.insts[pc];
                let falls_through =
                    inst.pred.is_some() || !matches!(inst.op, IrOp::Branch(_) | IrOp::Return);
                let mut set = if falls_through {
                    live_in[pc + 1].clone()
                } else {
                    Default::default()
                };
                if let IrOp::Branch(t) = &inst.op {
                    set.extend(live_in[label(t)].iter().copied());
                }
                let du = analyze_inst_def_use(inst);
                let defs = &du.defs[..du.def_len as usize];
                is_live[pc] = du.is_root_sink || defs.iter().any(|d| set.contains(d));
                if inst.pred.is_none() {
                    set.retain(|r| !defs.contains(r));
                }
                if is_live[pc] {
                    set.extend(du.uses.iter().copied());
                }
                live_in[pc] = set;
            }
            if before == (live_in.clone(), is_live.clone()) {
                return is_live;
            }
        }
    }

    #[test]
    fn block_liveness_matches_the_per_instruction_reference_on_random_control_flow() {
        const REGS: u64 = 70;
        let meta = build_meta_from_sizes("random_cfg", &[8, 8], 0);
        let mut seed = 1u64;
        let mut next = move |n: u64| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) % n
        };
        let mut dead = 0usize;
        for _ in 0..200 {
            let n_blocks = 1 + next(8);
            let mut insts = Vec::new();
            for b in 0..n_blocks {
                insts.push(unpred(IrOp::Label(format!("L{b}"))));
                for _ in 0..next(12) {
                    let pred = (next(4) == 0).then(|| IrPredGuard {
                        reg: next(REGS) as u32,
                        negated: false,
                    });
                    let mut reg = || next(REGS) as u32;
                    let (dst, x, y) = (reg(), reg(), reg());
                    let op = match next(8) {
                        0 => IrOp::Store {
                            ty: IrType::U32,
                            space: AddressSpace::Global,
                            base: IrOperand::Reg(x),
                            offset: 0,
                            src: IrOperand::Reg(y),
                        },
                        1 => IrOp::Load {
                            dst,
                            ty: IrType::U64,
                            space: AddressSpace::Global,
                            base: IrOperand::Reg(x),
                            offset: 0,
                        },
                        _ => IrOp::Bin {
                            op: BinOp::Add,
                            dst,
                            ty: IrType::U64,
                            lhs: IrOperand::Reg(x),
                            rhs: IrOperand::Reg(y),
                        },
                    };
                    insts.push(IrInst { pred, op });
                }
                let pred = (next(3) != 0).then(|| IrPredGuard {
                    reg: next(REGS) as u32,
                    negated: false,
                });
                match next(4) {
                    0 => insts.push(IrInst { pred, op: IrOp::Return }),
                    1 | 2 => insts.push(IrInst {
                        pred,
                        op: IrOp::Branch(format!("L{}", next(n_blocks))),
                    }),
                    _ => {}
                }
            }
            let k = build_ir_kernel(&meta, REGS as usize, insts);
            let (is_live, _, _) = compute_live_instructions_and_roles(&k, &meta);
            assert_eq!(is_live, reference_liveness(&k), "{:#?}", k.insts);
            dead += is_live.iter().filter(|l| !**l).count();
        }
        assert!(dead > 0, "the kernels must contain dead code");
    }

    #[test]
    fn classify_ir_param_roles_distinguishes_dead_dce_read_write_and_scalars() {
        // p0 (8B): live read ptr (reuses %r0 before %r0 is overwritten with p1!)
        // p1 (8B): live write ptr
        // p2 (8B): live read-write ptr
        // p3 (8B): live int64 stride multiplied into offset (must be LiveScalar, NOT pointer!)
        // p4 (4B): live scalar float
        // p5 (12B): live by-value struct
        // p6 (8B): loaded + arithmetic + dead load, but DCE-dead (never reaches any sink)
        // p7 (56B): 0-use trailing struct
        let meta = build_meta_from_sizes("role_test", &[8, 8, 8, 8, 4, 12, 8, 56], 0);
        let insts = vec![
            // Load p0 into reg 0, convert to global in reg 1
            unpred(IrOp::LoadParam {
                dst: 0,
                ty: IrType::U64,
                param_idx: 0,
                offset: meta.args[0].offset,
            }),
            unpred(IrOp::CvtaToGlobal {
                dst: 1,
                src: IrOperand::Reg(0),
            }),
            // Reuse reg 0 for p1, convert to global in reg 2 (flow-sensitive kill of reg 0!)
            unpred(IrOp::LoadParam {
                dst: 0,
                ty: IrType::U64,
                param_idx: 1,
                offset: meta.args[1].offset,
            }),
            unpred(IrOp::CvtaToGlobal {
                dst: 2,
                src: IrOperand::Reg(0),
            }),
            // Load p3 (int64 stride) and compute `mad(row=3, stride, base=reg 1)` -> reg 3
            unpred(IrOp::LoadParam {
                dst: 4,
                ty: IrType::U64,
                param_idx: 3,
                offset: meta.args[3].offset,
            }),
            unpred(IrOp::Mad {
                dst: 3,
                ty: IrType::U64,
                a: IrOperand::ImmU64(3),
                b: IrOperand::Reg(4),
                c: IrOperand::Reg(1),
            }),
            unpred(IrOp::Load {
                dst: 5,
                ty: IrType::F32,
                space: AddressSpace::Global,
                base: IrOperand::Reg(3),
                offset: 0,
            }),
            // Load p4 (4B scalar) and p5 (12B struct field) and combine into reg 6
            unpred(IrOp::LoadParam {
                dst: 6,
                ty: IrType::F32,
                param_idx: 4,
                offset: meta.args[4].offset,
            }),
            unpred(IrOp::LoadParam {
                dst: 7,
                ty: IrType::U32,
                param_idx: 5,
                offset: meta.args[5].offset,
            }),
            unpred(IrOp::Cvt {
                dst: 8,
                dst_ty: IrType::F32,
                src_ty: IrType::U32,
                src: IrOperand::Reg(7),
            }),
            unpred(IrOp::Bin {
                op: BinOp::Add,
                dst: 9,
                ty: IrType::F32,
                lhs: IrOperand::Reg(5),
                rhs: IrOperand::Reg(6),
            }),
            unpred(IrOp::Bin {
                op: BinOp::Add,
                dst: 9,
                ty: IrType::F32,
                lhs: IrOperand::Reg(9),
                rhs: IrOperand::Reg(8),
            }),
            // Store to p1 (reg 2)
            unpred(IrOp::Store {
                ty: IrType::F32,
                space: AddressSpace::Global,
                base: IrOperand::Reg(2),
                offset: 0,
                src: IrOperand::Reg(9),
            }),
            // Load + Store on p2 -> LiveGlobalReadWritePtr
            unpred(IrOp::LoadParam {
                dst: 10,
                ty: IrType::U64,
                param_idx: 2,
                offset: meta.args[2].offset,
            }),
            unpred(IrOp::Load {
                dst: 11,
                ty: IrType::F32,
                space: AddressSpace::Global,
                base: IrOperand::Reg(10),
                offset: 0,
            }),
            unpred(IrOp::Store {
                ty: IrType::F32,
                space: AddressSpace::Global,
                base: IrOperand::Reg(10),
                offset: 4,
                src: IrOperand::Reg(11),
            }),
            // DCE-dead chain on p6 (never reaches Store/Atomic/predicated control flow)
            unpred(IrOp::LoadParam {
                dst: 12,
                ty: IrType::U64,
                param_idx: 6,
                offset: meta.args[6].offset,
            }),
            unpred(IrOp::Bin {
                op: BinOp::Add,
                dst: 13,
                ty: IrType::U64,
                lhs: IrOperand::Reg(12),
                rhs: IrOperand::ImmU64(64),
            }),
            unpred(IrOp::Load {
                dst: 14,
                ty: IrType::F32,
                space: AddressSpace::Global,
                base: IrOperand::Reg(13),
                offset: 0,
            }),
            unpred(IrOp::Return),
        ];
        let k = build_ir_kernel(&meta, 16, insts);
        let roles = classify_ir_param_roles(&k, &meta);
        assert_eq!(
            roles,
            vec![
                ParamRole::LiveGlobalReadPtr,
                ParamRole::LiveGlobalWritePtr,
                ParamRole::LiveGlobalReadWritePtr,
                ParamRole::LiveScalar,
                ParamRole::LiveScalar,
                ParamRole::LiveByValueStruct,
                ParamRole::DeadIgnored,
                ParamRole::DeadIgnored,
            ]
        );
        let sig = compute_ir_signature(&k, &meta);
        assert_eq!(sig.live_param_count, 6);
        assert_eq!(sig.dead_param_count, 2);
        assert_eq!(sig.global_load_count, 2);
        assert_eq!(sig.global_store_count, 2);
    }

    #[test]
    fn ir_first_rms_norm_handles_renamed_reordered_and_dead_56b_structs() {
        // Canonical 26 args + dead 32B `convert_dst<void>` + dead 56B trailing struct, plus interleaved dead 56B struct.
        let mut sizes = vec![
            8, 8, // 0: x, 1: dst
            56, // 2: interleaved dead 56B struct
            4, 4, 4, 8, 8, 8, 4, // 3..=9: ncols..eps
            8, 8, 8, 8, 12, 12, 12, 12, // 10..=17: mul + 4x uint3
            8, 8, 8, 8, 12, 12, 12, 12, // 18..=25: add + 4x uint3
            4,  // 26: scale_out
            32, // 27: dead convert_dst<void>
            56, // 28: injected dead 56B trailing struct
        ];
        let sym = "_Z16my_custom_norm_kILb1ELi512EEvPKfPf";
        let meta = build_meta_from_sizes(sym, &sizes, 128);
        let base_insts = vec![
            // x (0) + mul (10) live read pointers, eps (9) + scale (26) live scalars, dst (1) live write pointer
            unpred(IrOp::LoadParam {
                dst: 0,
                ty: IrType::U64,
                param_idx: 0,
                offset: meta.args[0].offset,
            }),
            unpred(IrOp::LoadParam {
                dst: 1,
                ty: IrType::U64,
                param_idx: 1,
                offset: meta.args[1].offset,
            }),
            unpred(IrOp::LoadParam {
                dst: 2,
                ty: IrType::U64,
                param_idx: 10,
                offset: meta.args[10].offset,
            }),
            unpred(IrOp::LoadParam {
                dst: 3,
                ty: IrType::F32,
                param_idx: 26,
                offset: meta.args[26].offset,
            }),
            // DCE-dead load on trailing 56B struct (param 28) -> must remain DeadIgnored!
            unpred(IrOp::LoadParam {
                dst: 10,
                ty: IrType::U64,
                param_idx: 28,
                offset: meta.args[28].offset,
            }),
            unpred(IrOp::Load {
                dst: 4,
                ty: IrType::F32,
                space: AddressSpace::Global,
                base: IrOperand::Reg(0),
                offset: 0,
            }),
            unpred(IrOp::Load {
                dst: 5,
                ty: IrType::F32,
                space: AddressSpace::Global,
                base: IrOperand::Reg(2),
                offset: 0,
            }),
            unpred(IrOp::WarpShuffle {
                dst: 6,
                mode: ShuffleMode::Bfly,
                src: IrOperand::Reg(4),
                lane_delta: IrOperand::ImmU64(16),
                width: 32,
            }),
            unpred(IrOp::UnaryMath {
                op: UnaryMathOp::Rsqrt,
                dst: 7,
                ty: IrType::F32,
                src: IrOperand::Reg(6),
            }),
            unpred(IrOp::Bin {
                op: BinOp::Mul,
                dst: 8,
                ty: IrType::F32,
                lhs: IrOperand::Reg(5),
                rhs: IrOperand::Reg(7),
            }),
            unpred(IrOp::Bin {
                op: BinOp::Mul,
                dst: 9,
                ty: IrType::F32,
                lhs: IrOperand::Reg(8),
                rhs: IrOperand::Reg(3),
            }),
            unpred(IrOp::Store {
                ty: IrType::F32,
                space: AddressSpace::Global,
                base: IrOperand::Reg(1),
                offset: 0,
                src: IrOperand::Reg(9),
            }),
        ];
        let k = build_ir_kernel(&meta, 12, base_insts.clone());
        let map = fingerprint_ggml_rms_norm_f32(sym, &meta, Some(&k))
            .expect("renamed rms_norm with dead 56B structs must match");
        assert_eq!(map.x_idx, 0);
        assert_eq!(map.dst_idx, 1);
        assert_eq!(map.ncols_idx, 3);
        assert_eq!(map.eps_idx, 9);
        assert_eq!(map.mul_ptr_idx, 10);
        assert_eq!(map.add_ptr_idx, 18);
        assert_eq!(map.scale_out_idx, 26);
        assert_eq!(map.convert_dst_idx, None);
        assert!(map.do_mul && !map.do_add && map.do_scale);

        // Reordered template args on `rms_norm_f32` base name must also fall through to IR and succeed.
        let reordered_sym = "_Z12rms_norm_f32ILi512ELb1EfLb0ELb1ELi1ELb1EEvPKfPf";
        assert_eq!(
            fingerprint_ggml_rms_norm_f32(reordered_sym, &meta, Some(&k)),
            Some(map)
        );

        // Making `convert_dst` (param 27, 32B) live resolves `convert_dst_idx == Some(27)` while still ignoring dead param 28 (56B).
        let mut live_conv_insts = base_insts.clone();
        live_conv_insts.push(unpred(IrOp::LoadParam {
            dst: 11,
            ty: IrType::U64,
            param_idx: 27,
            offset: meta.args[27].offset,
        }));
        live_conv_insts.push(unpred(IrOp::Store {
            ty: IrType::U32,
            space: AddressSpace::Global,
            base: IrOperand::Reg(11),
            offset: 0,
            src: IrOperand::ImmU64(0),
        }));
        let k_conv = build_ir_kernel(&meta, 12, live_conv_insts);
        let map_conv = fingerprint_ggml_rms_norm_f32(sym, &meta, Some(&k_conv))
            .expect("live 32B convert_dst must match");
        assert_eq!(map_conv.convert_dst_idx, Some(27));

        // Safety gate: an unexpected extra 8-byte LiveGlobalWritePtr must be rejected!
        sizes.push(8);
        let meta_bad = build_meta_from_sizes(sym, &sizes, 128);
        let mut bad_insts = base_insts;
        bad_insts.push(unpred(IrOp::LoadParam {
            dst: 11,
            ty: IrType::U64,
            param_idx: 29,
            offset: meta_bad.args[29].offset,
        }));
        bad_insts.push(unpred(IrOp::Store {
            ty: IrType::F32,
            space: AddressSpace::Global,
            base: IrOperand::Reg(11),
            offset: 0,
            src: IrOperand::Reg(9),
        }));
        let k_bad = build_ir_kernel(&meta_bad, 12, bad_insts);
        assert!(fingerprint_ggml_rms_norm_f32(sym, &meta_bad, Some(&k_bad)).is_none());
    }

    /// `ld.global.<ty> [x]` -> reduction -> `st.global.<ty> [dst]`, with the element types of `x`/`dst` as given.
    fn rms_norm_like_kernel(sym: &str, x_ty: IrType, dst_ty: IrType) -> (KernelMetadata, IrKernel) {
        let meta = build_meta_from_sizes(
            sym,
            &[
                8, 8, 4, 4, 4, 8, 8, 8, 4, // x, dst, ncols..eps
                8, 8, 8, 8, 12, 12, 12, 12, // mul + 4x uint3
                8, 8, 8, 8, 12, 12, 12, 12, // add + 4x uint3
                4,  // scale_out
            ],
            128,
        );
        let load_param = |dst: u32, param_idx: u32| {
            unpred(IrOp::LoadParam {
                dst,
                ty: IrType::U64,
                param_idx,
                offset: meta.args[param_idx as usize].offset,
            })
        };
        let insts = vec![
            load_param(0, 0),
            load_param(1, 1),
            unpred(IrOp::Load {
                dst: 2,
                ty: x_ty,
                space: AddressSpace::Global,
                base: IrOperand::Reg(0),
                offset: 0,
            }),
            unpred(IrOp::WarpShuffle {
                dst: 3,
                mode: ShuffleMode::Bfly,
                src: IrOperand::Reg(2),
                lane_delta: IrOperand::ImmU64(16),
                width: 32,
            }),
            unpred(IrOp::UnaryMath {
                op: UnaryMathOp::Rsqrt,
                dst: 4,
                ty: IrType::F32,
                src: IrOperand::Reg(3),
            }),
            unpred(IrOp::Store {
                ty: dst_ty,
                space: AddressSpace::Global,
                base: IrOperand::Reg(1),
                offset: 0,
                src: IrOperand::Reg(4),
            }),
        ];
        let k = build_ir_kernel(&meta, 5, insts);
        (meta, k)
    }

    #[test]
    fn rms_norm_with_16_bit_elements_is_not_replaced_by_the_f32_kernel() {
        // Same 26/27-argument ABI and structure as the `float` instantiation (llama.cpp `norm.cu`).
        let bf16_sym =
            "_Z12rms_norm_f32I13__nv_bfloat16Li32ELi1ELb1ELb0ELb0ELb0EfvEvPKT_PS1_iiilllf";
        let (meta, k) = rms_norm_like_kernel(bf16_sym, IrType::U64, IrType::U64);
        assert_eq!(fingerprint_ggml_rms_norm_f32(bf16_sym, &meta, None), None);
        assert_eq!(
            fingerprint_ggml_rms_norm_f32(bf16_sym, &meta, Some(&k)),
            None
        );

        // Without a usable symbol the accessed element size decides: scalar path (16 bit) and
        // `float4`-like path (four 16-bit elements moved as one 64-bit value).
        let stripped = "stripped_norm";
        for (x_ty, dst_ty) in [
            (IrType::U16, IrType::U16),
            (IrType::U64, IrType::U64),
            (IrType::F32, IrType::U16),
            (IrType::U16, IrType::F32),
        ] {
            let (meta, k) = rms_norm_like_kernel(stripped, x_ty, dst_ty);
            assert_eq!(
                fingerprint_ggml_rms_norm_f32(stripped, &meta, Some(&k)),
                None,
                "x={x_ty:?} dst={dst_ty:?}"
            );
        }
        let (meta, k) = rms_norm_like_kernel(stripped, IrType::F32, IrType::F32);
        assert!(fingerprint_ggml_rms_norm_f32(stripped, &meta, Some(&k)).is_some());
    }

    #[test]
    fn quantize_q8_1_with_16_bit_elements_is_not_replaced_by_the_f32_kernel() {
        let kernel = |sym: &str, x_ty: IrType| {
            let meta = build_meta_from_sizes(sym, &[8, 8, 8, 8, 8, 8, 8, 4, 12], 0);
            let load_param = |dst: u32, param_idx: u32| {
                unpred(IrOp::LoadParam {
                    dst,
                    ty: IrType::U64,
                    param_idx,
                    offset: meta.args[param_idx as usize].offset,
                })
            };
            let insts = vec![
                load_param(0, 0),
                load_param(1, 1),
                unpred(IrOp::Load {
                    dst: 2,
                    ty: x_ty,
                    space: AddressSpace::Global,
                    base: IrOperand::Reg(0),
                    offset: 0,
                }),
                unpred(IrOp::WarpShuffle {
                    dst: 3,
                    mode: ShuffleMode::Bfly,
                    src: IrOperand::Reg(2),
                    lane_delta: IrOperand::ImmU64(4),
                    width: 32,
                }),
                unpred(IrOp::Bin {
                    op: BinOp::Div,
                    dst: 4,
                    ty: IrType::F32,
                    lhs: IrOperand::Reg(3),
                    rhs: IrOperand::ImmF64(127.0),
                }),
                unpred(IrOp::Store {
                    ty: IrType::U32,
                    space: AddressSpace::Global,
                    base: IrOperand::Reg(1),
                    offset: 0,
                    src: IrOperand::Reg(4),
                }),
            ];
            let k = build_ir_kernel(&meta, 5, insts);
            (meta, k)
        };
        let bf16_sym = "_Z13quantize_q8_1I13__nv_bfloat16EvPKT_Pvlllllj5uint3";
        let (meta, k) = kernel(bf16_sym, IrType::U64);
        assert_eq!(fingerprint_ggml_quantize_q8_1(bf16_sym, &meta, None), None);
        assert_eq!(
            fingerprint_ggml_quantize_q8_1(bf16_sym, &meta, Some(&k)),
            None
        );
        let (meta, k) = kernel("stripped_quant", IrType::U64);
        assert_eq!(
            fingerprint_ggml_quantize_q8_1("stripped_quant", &meta, Some(&k)),
            None
        );
        let (meta, k) = kernel("stripped_quant", IrType::F32);
        assert!(fingerprint_ggml_quantize_q8_1("stripped_quant", &meta, Some(&k)).is_some());
    }

    #[test]
    fn ir_first_quantize_q8_1_mmvq_mmq_and_mmq_few_match_renamed_and_dead_trailing_structs() {
        // 1. Renamed `stripped_quant_q8` + trailing dead 56B struct
        let q_meta = build_meta_from_sizes(
            "stripped_quant_q8",
            &[8, 8, 8, 8, 8, 8, 8, 4, 12, 56],
            0,
        );
        let q_insts = vec![
            unpred(IrOp::LoadParam {
                dst: 0,
                ty: IrType::U64,
                param_idx: 0,
                offset: q_meta.args[0].offset,
            }),
            unpred(IrOp::LoadParam {
                dst: 1,
                ty: IrType::U64,
                param_idx: 1,
                offset: q_meta.args[1].offset,
            }),
            unpred(IrOp::Load {
                dst: 2,
                ty: IrType::F32,
                space: AddressSpace::Global,
                base: IrOperand::Reg(0),
                offset: 0,
            }),
            unpred(IrOp::WarpShuffle {
                dst: 3,
                mode: ShuffleMode::Bfly,
                src: IrOperand::Reg(2),
                lane_delta: IrOperand::ImmU64(16),
                width: 32,
            }),
            unpred(IrOp::UnaryMath {
                op: UnaryMathOp::Rcp,
                dst: 4,
                ty: IrType::F32,
                src: IrOperand::Reg(3),
            }),
            unpred(IrOp::Store {
                ty: IrType::F32,
                space: AddressSpace::Global,
                base: IrOperand::Reg(1),
                offset: 0,
                src: IrOperand::Reg(4),
            }),
        ];
        let q_ir = build_ir_kernel(&q_meta, 8, q_insts);
        let q_map = fingerprint_ggml_quantize_q8_1("stripped_quant_q8", &q_meta, Some(&q_ir))
            .expect("renamed quantize_q8_1 with dead 56B struct must match");
        assert_eq!(q_map.x_idx, 0);
        assert_eq!(q_map.vy_idx, 1);

        // 2. Renamed `custom_mmvq_q8` + reordered template + 22nd dead 56B struct + Q8_0 stride (34)
        let mmvq_sizes = [
            8, 8, 8, 80, 8, 4, 4, 4, 12, 4, 4, 4, 12, 4, 4, 4, 12, 4, 4, 4, 4, 56,
        ];
        let mmvq_meta = build_meta_from_sizes("custom_mmvq_alias", &mmvq_sizes, 0);
        let make_mmvq_ir = |use_fusion_struct: bool| {
            let mut insts = vec![
                unpred(IrOp::LoadParam {
                    dst: 0,
                    ty: IrType::U64,
                    param_idx: 0,
                    offset: mmvq_meta.args[0].offset,
                }),
                unpred(IrOp::LoadParam {
                    dst: 1,
                    ty: IrType::U64,
                    param_idx: 2,
                    offset: mmvq_meta.args[2].offset,
                }),
                // Byte stride 34 -> Q8_0
                unpred(IrOp::Mad {
                    dst: 2,
                    ty: IrType::U64,
                    a: IrOperand::ImmU64(1),
                    b: IrOperand::ImmU64(34),
                    c: IrOperand::Reg(0),
                }),
                unpred(IrOp::Load {
                    dst: 3,
                    ty: IrType::U32,
                    space: AddressSpace::Global,
                    base: IrOperand::Reg(2),
                    offset: 0,
                }),
                unpred(IrOp::Dp4a {
                    dst: 4,
                    a_signed: true,
                    b_signed: true,
                    a: IrOperand::Reg(3),
                    b: IrOperand::Reg(3),
                    c: IrOperand::ImmI64(0),
                }),
                unpred(IrOp::WarpShuffle {
                    dst: 5,
                    mode: ShuffleMode::Down,
                    src: IrOperand::Reg(4),
                    lane_delta: IrOperand::ImmU64(16),
                    width: 32,
                }),
            ];
            if use_fusion_struct {
                insts.push(unpred(IrOp::LoadParam {
                    dst: 6,
                    ty: IrType::U32,
                    param_idx: 3,
                    offset: mmvq_meta.args[3].offset + 24,
                }));
                insts.push(unpred(IrOp::Bin {
                    op: BinOp::Add,
                    dst: 5,
                    ty: IrType::U32,
                    lhs: IrOperand::Reg(5),
                    rhs: IrOperand::Reg(6),
                }));
            }
            insts.push(unpred(IrOp::Store {
                ty: IrType::U32,
                space: AddressSpace::Global,
                base: IrOperand::Reg(1),
                offset: 0,
                src: IrOperand::Reg(5),
            }));
            build_ir_kernel(&mmvq_meta, 8, insts)
        };
        let mmvq_ir_nofuse = make_mmvq_ir(false);
        let parsed_mmvq =
            fingerprint_ggml_mmvq("custom_mmvq_alias", &mmvq_meta, Some(&mmvq_ir_nofuse))
                .expect("renamed mmvq without fusion");
        assert_eq!(
            parsed_mmvq,
            ParsedGgmlMmvqSymbol {
                qtype: GgmlMmQuantType::Q8_0,
                abi: GgmlMmvqAbi::V4Master {
                    has_fusion: false,
                    small_k: false,
                },
            }
        );
        // Reordered template args on `mul_mat_vec_q` base name fall through to IR cleanly.
        assert_eq!(
            fingerprint_ggml_mmvq(
                "_Z13mul_mat_vec_qILb0ELb0ELi1EL9ggml_type8EEvPKv",
                &mmvq_meta,
                Some(&mmvq_ir_nofuse)
            ),
            Some(parsed_mmvq)
        );
        let mmvq_ir_fuse = make_mmvq_ir(true);
        assert_eq!(
            fingerprint_ggml_mmvq("custom_mmvq_alias", &mmvq_meta, Some(&mmvq_ir_fuse)),
            Some(ParsedGgmlMmvqSymbol {
                qtype: GgmlMmQuantType::Q8_0,
                abi: GgmlMmvqAbi::V4Master {
                    has_fusion: true,
                    small_k: false,
                },
            })
        );

        // 3. Renamed `mul_mat_q` + 32nd dead 56B struct + Q4_K stride (144) + `has_fusion` inferred from `x_gate` (`a[1]`)
        let mmq_sizes = [
            8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 8, 8, 12, 4, 4, 4, 4, 4, 12, 12, 4, 4, 4, 12, 12, 4, 4,
            4, 12, 12, 4, 56,
        ];
        let mmq_meta = build_meta_from_sizes("custom_mmq_alias", &mmq_sizes, 8192);
        let mmq_insts = vec![
            unpred(IrOp::LoadParam {
                dst: 0,
                ty: IrType::U64,
                param_idx: 0,
                offset: mmq_meta.args[0].offset,
            }),
            unpred(IrOp::LoadParam {
                dst: 1,
                ty: IrType::U64,
                param_idx: 1, // x_gate_ptr -> makes has_fusion = true
                offset: mmq_meta.args[1].offset,
            }),
            unpred(IrOp::LoadParam {
                dst: 2,
                ty: IrType::U64,
                param_idx: 5, // dst_ptr
                offset: mmq_meta.args[5].offset,
            }),
            unpred(IrOp::Bin {
                op: BinOp::Mul,
                dst: 3,
                ty: IrType::U64,
                lhs: IrOperand::ImmU64(2),
                rhs: IrOperand::ImmU64(144),
            }),
            unpred(IrOp::Bin {
                op: BinOp::Add,
                dst: 0,
                ty: IrType::U64,
                lhs: IrOperand::Reg(0),
                rhs: IrOperand::Reg(3),
            }),
            unpred(IrOp::Load {
                dst: 4,
                ty: IrType::U32,
                space: AddressSpace::Global,
                base: IrOperand::Reg(0),
                offset: 0,
            }),
            unpred(IrOp::Load {
                dst: 5,
                ty: IrType::U32,
                space: AddressSpace::Global,
                base: IrOperand::Reg(1),
                offset: 0,
            }),
            unpred(IrOp::Dp4a {
                dst: 6,
                a_signed: true,
                b_signed: true,
                a: IrOperand::Reg(4),
                b: IrOperand::Reg(5),
                c: IrOperand::ImmI64(0),
            }),
            unpred(IrOp::Store {
                ty: IrType::U32,
                space: AddressSpace::Global,
                base: IrOperand::Reg(2),
                offset: 0,
                src: IrOperand::Reg(6),
            }),
        ];
        let mmq_ir = build_ir_kernel(&mmq_meta, 8, mmq_insts);
        assert_eq!(
            fingerprint_ggml_mmq("custom_mmq_alias", &mmq_meta, Some(&mmq_ir)),
            Some(ParsedGgmlMmqSymbol {
                qtype: GgmlMmQuantType::Q4K,
                upstream_j: 1,
                has_fusion: true,
            })
        );

        // 4. Renamed `mul_mat_q_few` + 20th dead 56B struct + Q6_K stride (210) + MoE `has_ids`
        let few_sizes = [
            8, 8, 8, 8, 8, 4, 4, 4, 8, 4, 4, 8, 4, 4, 8, 4, 1, 8, 4, 56,
        ];
        let few_meta = build_meta_from_sizes("custom_mmq_few_alias", &few_sizes, 32_768);
        let few_insts = vec![
            unpred(IrOp::LoadParam {
                dst: 0,
                ty: IrType::U64,
                param_idx: 0,
                offset: few_meta.args[0].offset,
            }),
            unpred(IrOp::LoadParam {
                dst: 1,
                ty: IrType::U64,
                param_idx: 4,
                offset: few_meta.args[4].offset,
            }),
            unpred(IrOp::LoadParam {
                dst: 2,
                ty: IrType::U64,
                param_idx: 17, // pairs_ptr -> has_ids = true
                offset: few_meta.args[17].offset,
            }),
            unpred(IrOp::Mad {
                dst: 0,
                ty: IrType::U64,
                a: IrOperand::ImmU64(1),
                b: IrOperand::ImmU64(210),
                c: IrOperand::Reg(0),
            }),
            unpred(IrOp::Load {
                dst: 3,
                ty: IrType::U32,
                space: AddressSpace::Global,
                base: IrOperand::Reg(0),
                offset: 0,
            }),
            unpred(IrOp::Load {
                dst: 4,
                ty: IrType::U32,
                space: AddressSpace::Global,
                base: IrOperand::Reg(2),
                offset: 0,
            }),
            unpred(IrOp::Dp4a {
                dst: 5,
                a_signed: true,
                b_signed: true,
                a: IrOperand::Reg(3),
                b: IrOperand::Reg(4),
                c: IrOperand::ImmI64(0),
            }),
            unpred(IrOp::Store {
                ty: IrType::U32,
                space: AddressSpace::Global,
                base: IrOperand::Reg(1),
                offset: 0,
                src: IrOperand::Reg(5),
            }),
        ];
        let few_ir = build_ir_kernel(&few_meta, 8, few_insts);
        assert_eq!(
            fingerprint_ggml_mmq_few_with_ir("custom_mmq_few_alias", &few_meta, Some(&few_ir)),
            Some(ParsedGgmlMmqFewSymbol {
                qtype: GgmlMmQuantType::Q6K,
                ncg: 1,
                nmt: 1,
                has_ids: true,
            })
        );
    }

    #[test]
    fn fattn_ir_first_matches_dead_trailing_structs_and_strictly_rejects_live_bias() {
        let mut sizes = vec![4u32; 40];
        for s in sizes.iter_mut().take(9) {
            *s = 8;
        }
        sizes[16] = 12;
        sizes[28] = 8;
        sizes[31] = 8;
        sizes[36] = 8;
        sizes[37] = 8;
        sizes[38] = 56; // `fattn_bias_indexed` (56B)
        sizes[39] = 56; // extra trailing dead 56B struct
        let meta = build_meta_from_sizes("custom_fattn_kernel", &sizes, 42_048);

        let base_insts = vec![
            unpred(IrOp::LoadParam {
                dst: 0,
                ty: IrType::U64,
                param_idx: 0,
                offset: meta.args[0].offset,
            }),
            unpred(IrOp::LoadParam {
                dst: 1,
                ty: IrType::U64,
                param_idx: 7,
                offset: meta.args[7].offset,
            }),
            unpred(IrOp::Setp {
                cmp: crate::ir::CmpOp::Lt,
                dst: 2,
                ty: IrType::U32,
                lhs: IrOperand::ImmU64(0),
                rhs: IrOperand::ImmU64(128),
            }),
            unpred(IrOp::Load {
                dst: 3,
                ty: IrType::F32,
                space: AddressSpace::Global,
                base: IrOperand::Reg(0),
                offset: 0,
            }),
            unpred(IrOp::UnaryMath {
                op: UnaryMathOp::Ex2,
                dst: 4,
                ty: IrType::F32,
                src: IrOperand::Reg(3),
            }),
            unpred(IrOp::WarpShuffle {
                dst: 5,
                mode: ShuffleMode::Bfly,
                src: IrOperand::Reg(4),
                lane_delta: IrOperand::ImmU64(16),
                width: 32,
            }),
            unpred(IrOp::UnaryMath {
                op: UnaryMathOp::Rcp,
                dst: 6,
                ty: IrType::F32,
                src: IrOperand::Reg(5),
            }),
            unpred(IrOp::Store {
                ty: IrType::F32,
                space: AddressSpace::Global,
                base: IrOperand::Reg(1),
                offset: 0,
                src: IrOperand::Reg(6),
            }),
        ];
        let k_clean = build_ir_kernel(&meta, 10, base_insts.clone());

        // 1. Renamed kernel + dead 56B `param_38` + dead 56B `param_39` matches cleanly!
        assert_eq!(
            fingerprint_ggml_fattn_tile("custom_fattn_kernel", &meta, Some(&k_clean)),
            Some(ParsedGgmlFattnTileSymbol {
                dkq: 128,
                dv: 128,
                ncols1: 1,
                ncols2: 1,
            })
        );
        // Reordered template args on `flash_attn_tile` base name also match via IR!
        assert_eq!(
            fingerprint_ggml_fattn_tile(
                "_Z15flash_attn_tileILb0ELb0ELi128ELi128EEvPKv",
                &meta,
                Some(&k_clean)
            ),
            Some(ParsedGgmlFattnTileSymbol {
                dkq: 128,
                dv: 128,
                ncols1: 1,
                ncols2: 1,
            })
        );

        // 2. Strict safety gate: injecting a LIVE `LoadParam` + `Global` `Load` on `param_38`
        // (`bias_indexed`) MUST refuse substitution (even with an otherwise-valid 10-arg mangled name)!
        let valid_10_sym =
            "_Z18flash_attn_ext_f16ILi128ELi128ELi8ELi4ELb0ELb0ELb0ELb0EL9ggml_type1ELS0_1EEv";
        assert!(fingerprint_ggml_fattn_tile(valid_10_sym, &meta, Some(&k_clean)).is_some());

        for live_unsupported_param in [38u32, 6u32, 39u32] {
            let mut unsafe_insts = base_insts.clone();
            // Remove final Store and replace with Store consuming the loaded unsupported param.
            let _ = unsafe_insts.pop();
            unsafe_insts.push(unpred(IrOp::LoadParam {
                dst: 7,
                ty: IrType::U64,
                param_idx: live_unsupported_param,
                offset: meta.args[live_unsupported_param as usize].offset,
            }));
            unsafe_insts.push(unpred(IrOp::Load {
                dst: 8,
                ty: IrType::F32,
                space: AddressSpace::Global,
                base: IrOperand::Reg(7),
                offset: 0,
            }));
            unsafe_insts.push(unpred(IrOp::Bin {
                op: BinOp::Add,
                dst: 9,
                ty: IrType::F32,
                lhs: IrOperand::Reg(6),
                rhs: IrOperand::Reg(8),
            }));
            unsafe_insts.push(unpred(IrOp::Store {
                ty: IrType::F32,
                space: AddressSpace::Global,
                base: IrOperand::Reg(1),
                offset: 0,
                src: IrOperand::Reg(9),
            }));
            let k_unsafe = build_ir_kernel(&meta, 10, unsafe_insts);
            assert!(
                fingerprint_ggml_fattn_tile("custom_fattn_kernel", &meta, Some(&k_unsafe))
                    .is_none(),
                "must reject live param_{live_unsupported_param} on renamed symbol"
            );
            // `flash_attn_ext_f16` tests `kv_rows` (`param_6`) at run time, so its value decides at launch.
            assert_eq!(
                fingerprint_ggml_fattn_tile(valid_10_sym, &meta, Some(&k_unsafe)).is_some(),
                live_unsupported_param == 6,
                "live param_{live_unsupported_param} on valid mangled symbol"
            );
        }

        // Writing through `kv_rows` is not the upstream kernel, whatever the symbol says.
        let mut write_insts = base_insts;
        write_insts.push(unpred(IrOp::LoadParam {
            dst: 7,
            ty: IrType::U64,
            param_idx: 6,
            offset: meta.args[6].offset,
        }));
        write_insts.push(unpred(IrOp::Store {
            ty: IrType::F32,
            space: AddressSpace::Global,
            base: IrOperand::Reg(7),
            offset: 0,
            src: IrOperand::Reg(6),
        }));
        let k_write = build_ir_kernel(&meta, 10, write_insts);
        assert!(fingerprint_ggml_fattn_tile(valid_10_sym, &meta, Some(&k_write)).is_none());
    }

    #[test]
    fn mmvq_prefilter_rejects_huge_non_mmvq_kernel_without_dataflow() {
        let meta = build_meta_from_sizes("huge_torch_kernel", &[8, 8, 4, 4, 4], 0);
        let mut insts = Vec::with_capacity(4000 * 2 + 1);
        for b in 0..4000u32 {
            insts.push(unpred(IrOp::Label(format!("BB_{b}"))));
            insts.push(unpred(IrOp::Mov {
                dst: b,
                ty: IrType::U64,
                src: IrOperand::ImmU64(b as u64),
            }));
        }
        insts.push(unpred(IrOp::Return));
        let k = build_ir_kernel(&meta, 50_000, insts);
        assert!(fingerprint_ggml_mmvq("huge_torch_kernel", &meta, Some(&k)).is_none());
        assert!(
            k.signature.0.get().is_none(),
            "non-mmvq meta.args must be rejected before running compute_ir_signature"
        );
    }

    #[test]
    fn compute_live_instructions_and_roles_handles_huge_block_and_reg_counts_without_oom() {
        // 6,000 basic blocks * 25,000 regs would allocate ~1.2 GiB in the old dense `block_in` matrix.
        let meta = build_meta_from_sizes("huge_cfg_roles", &[8, 8, 4, 4], 0);
        let mut insts = Vec::with_capacity(6000 * 2 + 16);
        insts.push(unpred(IrOp::LoadParam {
            dst: 0,
            ty: IrType::U64,
            param_idx: 0,
            offset: meta.args[0].offset,
        }));
        insts.push(unpred(IrOp::LoadParam {
            dst: 1,
            ty: IrType::U64,
            param_idx: 1,
            offset: meta.args[1].offset,
        }));
        insts.push(unpred(IrOp::LoadParam {
            dst: 2,
            ty: IrType::U32,
            param_idx: 2,
            offset: meta.args[2].offset,
        }));
        for b in 0..6000u32 {
            insts.push(unpred(IrOp::Label(format!("B_{b}"))));
            // Block-local temporary register (>2) defined and immediately overwritten/unused.
            insts.push(unpred(IrOp::Mov {
                dst: 10 + (b % 20_000),
                ty: IrType::U64,
                src: IrOperand::ImmU64(b as u64),
            }));
        }
        insts.push(unpred(IrOp::Label("END".to_owned())));
        insts.push(unpred(IrOp::Load {
            dst: 3,
            ty: IrType::F32,
            space: AddressSpace::Global,
            base: IrOperand::Reg(0),
            offset: 0,
        }));
        insts.push(unpred(IrOp::Cvt {
            dst: 4,
            dst_ty: IrType::F32,
            src_ty: IrType::U32,
            src: IrOperand::Reg(2),
        }));
        insts.push(unpred(IrOp::Bin {
            op: BinOp::Add,
            dst: 5,
            ty: IrType::F32,
            lhs: IrOperand::Reg(3),
            rhs: IrOperand::Reg(4),
        }));
        insts.push(unpred(IrOp::Store {
            ty: IrType::F32,
            space: AddressSpace::Global,
            base: IrOperand::Reg(1),
            offset: 0,
            src: IrOperand::Reg(5),
        }));
        insts.push(unpred(IrOp::Return));
        let k = build_ir_kernel(&meta, 25_000, insts);
        let (_, roles, _) = compute_live_instructions_and_roles(&k, &meta);
        assert_eq!(
            roles,
            vec![
                ParamRole::LiveGlobalReadPtr,
                ParamRole::LiveGlobalWritePtr,
                ParamRole::LiveScalar,
                ParamRole::DeadIgnored,
            ]
        );
    }
}
