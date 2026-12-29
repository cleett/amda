//! Per-instruction PTX floating point controls. MODE is RNE on kernel entry.
use super::*;

pub(super) fn attach(inst: &PtxInstruction, start: usize, ctx: &mut LowerCtx<'_>, out: &[IrInst]) {
    let has = |m: &str| inst.modifiers.iter().any(|v| v == m);
    let precise = has("f32")
        && matches!(inst.opcode.as_str(), "div" | "rcp" | "sqrt")
        && (has("rn") || has("full"));
    let propagate_nan = matches!(inst.opcode.as_str(), "min" | "max")
        && (has("NaN") || has("nan"))
        && (has("f16") || has("f32"));
    // A span without any control records that subnormals do not matter.
    let unspecified = inst.opcode == "fma" && has("mma");
    if !precise
        && !propagate_nan
        && !unspecified
        && !inst
            .modifiers
            .iter()
            .any(|m| matches!(m.as_str(), "rp" | "rm" | "rz" | "ftz"))
    {
        return;
    }
    let mode = if has("rp") {
        1
    } else if has("rm") {
        2
    } else if has("rz") {
        3
    } else {
        0
    };
    let ftz = has("ftz");
    if !matches!(
        inst.opcode.as_str(),
        "add"
            | "sub"
            | "mul"
            | "mad"
            | "fma"
            | "div"
            | "rcp"
            | "sqrt"
            | "rsqrt"
            | "abs"
            | "neg"
            | "min"
            | "max"
            | "ex2"
            | "lg2"
            | "sin"
            | "cos"
            | "tanh"
            | "set"
            | "setp"
            | "cvt"
    ) {
        return;
    }
    if !has("f32") && !has("f64") && !has("f16") {
        return;
    }
    if inst.modifiers.iter().any(|m| m.ends_with("x2")) {
        return;
    }
    let spans = &mut ctx.llvm_spans;
    // An existing round/saturate span holds the original source, before
    // any conversion to an intermediate type in the portable expansion.
    if let Some(span) = spans.last_mut().filter(|s| s.start_pc as usize >= start) {
        if let LlvmCustomOp::CvtRound {
            dst,
            src,
            dst_ty,
            src_ty,
            round_int,
            sat,
            ..
        } = &span.op
        {
            let op = IrOp::Cvt {
                dst: *dst,
                src: src.clone(),
                dst_ty: *dst_ty,
                src_ty: *src_ty,
            };
            span.op = LlvmCustomOp::Floating {
                mode,
                ftz,
                precise,
                propagate_nan,
                op: Box::new(op),
                round_int: *round_int,
                sat: *sat,
            };
        }
        return;
    }
    let Some((pc, i)) = out.iter().enumerate().skip(start).find(|(_, i)| {
        if matches!(inst.opcode.as_str(), "set" | "setp") {
            return matches!(
                i.op,
                IrOp::Setp {
                    ty: IrType::F32 | IrType::F16,
                    ..
                }
            );
        }
        matches!(
            i.op,
            IrOp::Bin { .. }
                | IrOp::Mad { .. }
                | IrOp::Cvt { .. }
                | IrOp::Abs { .. }
                | IrOp::Neg { .. }
                | IrOp::UnaryMath { .. }
                | IrOp::Setp { .. }
        )
    }) else {
        return;
    };
    spans.push(LlvmSpan {
        start_pc: pc as u32,
        end_pc: pc as u32,
        op: LlvmCustomOp::Floating {
            mode,
            ftz,
            precise,
            propagate_nan,
            op: Box::new(i.op.clone()),
            round_int: None,
            sat: false,
        },
    });
}

pub(crate) fn native_mode(span: &LlvmSpan) -> Option<(u8, bool)> {
    if let LlvmCustomOp::Floating {
        mode,
        ftz,
        op,
        sat: false,
        ..
    } = &span.op
    {
        if matches!(
            **op,
            IrOp::Bin {
                ty: IrType::F32,
                op: BinOp::Add | BinOp::Sub | BinOp::Mul,
                ..
            } | IrOp::Mad {
                ty: IrType::F32,
                ..
            } | IrOp::Cvt {
                dst_ty: IrType::F32,
                src_ty: IrType::I32 | IrType::U32,
                ..
            }
        ) {
            return Some((*mode, *ftz));
        }
    }
    None
}

/// Memory, move and simple integer operations never read the FP mode. Control
/// flow is excluded: every block begins and ends in the default mode.
pub(crate) fn ignores_mode(op: &IrOp) -> bool {
    match op {
        IrOp::LoadParam { .. }
        | IrOp::Load { .. }
        | IrOp::Store { .. }
        | IrOp::Mov { .. }
        | IrOp::Selp { .. }
        | IrOp::CvtaToGlobal { .. }
        | IrOp::CvtaToShared { .. } => true,
        IrOp::Bin { op, ty, .. } => !ty.is_float_ty() && !matches!(op, BinOp::Div | BinOp::Rem),
        IrOp::Mad { ty, .. } | IrOp::Setp { ty, .. } => !ty.is_float_ty(),
        IrOp::Cvt { dst_ty, src_ty, .. } => !dst_ty.is_float_ty() && !src_ty.is_float_ty(),
        _ => false,
    }
}

// Unsupported modifiers are hints for Auto. Forced Tier 0 and the
// no-LLVM fallback retain the original instruction, including approximate
// div/rcp/sqrt and unflushed inputs for operations without a native mode.
pub(crate) fn prefers_llvm(k: &IrKernel) -> bool {
    k.llvm_spans
        .iter()
        .any(|s| matches!(s.op, LlvmCustomOp::Floating { .. }) && native_mode(s).is_none())
}

fn op_has_type(op: &IrOp, wanted: &[IrType]) -> bool {
    match op {
        IrOp::Cvt { dst_ty, src_ty, .. } => wanted.contains(dst_ty) || wanted.contains(src_ty),
        IrOp::Bin { ty, .. }
        | IrOp::Mad { ty, .. }
        | IrOp::Neg { ty, .. }
        | IrOp::Abs { ty, .. }
        | IrOp::UnaryMath { ty, .. }
        | IrOp::Setp { ty, .. }
        | IrOp::Atomic { ty, .. } => wanted.contains(ty),
        _ => false,
    }
}

/// Conversions whose result is the same whether or not f32 subnormals are
/// flushed: the f32 side is never subnormal, or a subnormal rounds to zero.
fn cvt_ignores_denormals(
    mode: u8,
    dst_ty: IrType,
    src_ty: IrType,
    round_int: Option<FloatRoundIntMode>,
) -> bool {
    use IrType::{F16, F32};
    match (dst_ty, src_ty) {
        (F32, F16) => round_int.is_none(),
        (F16, F32) => mode == 0,
        (F32, F32) => matches!(
            round_int,
            Some(FloatRoundIntMode::Rzi | FloatRoundIntMode::Rni)
        ),
        (F32, s) => !s.is_float_ty(),
        (d, F32) if !d.is_float_ty() => !matches!(
            round_int,
            Some(FloatRoundIntMode::Rmi | FloatRoundIntMode::Rpi)
        ),
        _ => false,
    }
}

/// `clean` marks registers that cannot hold an f32 subnormal.
fn is_clean(v: &IrOperand, clean: &[bool]) -> bool {
    match v {
        IrOperand::Reg(r) => clean.get(*r as usize) == Some(&true),
        IrOperand::ImmF64(v) => !(*v as f32).is_subnormal(),
        _ => false,
    }
}

/// Whether the result of `op` cannot be an f32 subnormal, even without `.ftz`.
fn yields_clean(op: &IrOp, clean: &[bool]) -> bool {
    use IrType::{F16, F32};
    match op {
        IrOp::Cvt {
            dst_ty: F32,
            src_ty,
            ..
        } => *src_ty == F16 || !src_ty.is_float_ty(),
        IrOp::Mov { src, .. } | IrOp::Neg { ty: F32, src, .. } | IrOp::Abs { ty: F32, src, .. } => {
            is_clean(src, clean)
        }
        IrOp::Selp { a: x, b: y, .. }
        | IrOp::Bin {
            op: BinOp::Min | BinOp::Max,
            ty: F32,
            lhs: x,
            rhs: y,
            ..
        } => is_clean(x, clean) && is_clean(y, clean),
        _ => false,
    }
}

/// Whether `.ftz` on an f32 operation can change its result.
fn ftz_matters(mode: u8, op: &IrOp, round_int: Option<FloatRoundIntMode>, clean: &[bool]) -> bool {
    use IrType::F32;
    match op {
        IrOp::Cvt {
            dst_ty,
            src_ty: F32,
            src,
            ..
        } => !is_clean(src, clean) && !cvt_ignores_denormals(mode, *dst_ty, F32, round_int),
        IrOp::Cvt { dst_ty, src_ty, .. } => {
            !cvt_ignores_denormals(mode, *dst_ty, *src_ty, round_int)
        }
        IrOp::Setp { lhs, rhs, .. }
        | IrOp::Bin {
            op: BinOp::Min | BinOp::Max,
            lhs,
            rhs,
            ..
        } => !is_clean(lhs, clean) || !is_clean(rhs, clean),
        IrOp::Neg { src, .. } | IrOp::Abs { src, .. } => !is_clean(src, clean),
        _ => true,
    }
}

/// Whether an operation without `.ftz` could tell a flushing MODE from an
/// IEEE one.
fn needs_denormals(op: &IrOp, clean: &[bool], target: IsaTarget) -> bool {
    use IrType::{Bf16, F32};
    match op {
        IrOp::CvtFp8x2 { .. } => true,
        // exp2 is 1 throughout the subnormal range. So is the exp2 inside
        // __amda_tanh_f32, which makes its result zero there.
        IrOp::UnaryMath {
            op: UnaryMathOp::Ex2 | UnaryMathOp::Tanh,
            ty: F32,
            ..
        } => false,
        // PTX leaves subnormal handling in mma.sync unspecified.
        IrOp::LdMatrix { .. } | IrOp::MmaSync { .. } => false,
        // Sign changes are bit operations for every type but bf16.
        IrOp::Neg { .. } | IrOp::Abs { ty: F32, .. } => false,
        IrOp::Bin {
            op: BinOp::Min | BinOp::Max,
            ty: F32,
            lhs,
            rhs,
            ..
        }
        | IrOp::Setp {
            ty: F32, lhs, rhs, ..
        } => !is_clean(lhs, clean) || !is_clean(rhs, clean),
        // LLVM converts between f32 and bf16 with integer code, which MODE does
        // not affect. gfx950 has an instruction for the narrowing direction.
        IrOp::Cvt {
            dst_ty: F32,
            src_ty: Bf16,
            ..
        } => false,
        IrOp::Cvt {
            dst_ty: Bf16,
            src_ty: F32,
            ..
        } => target == IsaTarget::Gfx950,
        IrOp::Cvt { dst_ty, src_ty, .. } => {
            op_has_type(op, &[F32, Bf16]) && !cvt_ignores_denormals(0, *dst_ty, *src_ty, None)
        }
        _ => op_has_type(op, &[F32, Bf16]),
    }
}

/// A span without any control: arithmetic expanded from mma.sync, see `attach`.
pub(super) fn leaves_subnormals_open(op: &LlvmCustomOp) -> bool {
    matches!(
        op,
        LlvmCustomOp::Floating {
            mode: 0,
            ftz: false,
            precise: false,
            propagate_nan: false,
            ..
        }
    )
}

/// How the `.ftz` f32 operations of a kernel flush subnormals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum F32Flush {
    /// No subnormal can reach any of them.
    Unneeded,
    /// By hardware. Nothing else in the kernel can observe the difference.
    /// nvcc `-ftz=true` (part of `-use_fast_math`) produces such kernels.
    Kernel,
    /// With explicit code, because other operations need IEEE subnormals.
    PerOperation,
}

pub(super) fn f32_flush(k: &IrKernel, target: IsaTarget) -> F32Flush {
    use IrType::{Bf16, F32};
    let mut clean = vec![false; k.reg_types.len()];
    let mut spans = k.llvm_spans.iter().peekable();
    let mut needed = false;
    let mut observed = false;
    let mut pc = 0;
    while pc < k.insts.len() {
        let span = spans.next_if(|s| s.start_pc as usize == pc);
        let end = span.map_or(pc, |s| s.end_pc as usize);
        let mut flushed = false;
        match span.map(|s| &s.op) {
            Some(LlvmCustomOp::Floating {
                ftz: true,
                mode,
                op,
                round_int,
                ..
            }) => {
                flushed = op_has_type(op, &[F32]);
                needed |= flushed && ftz_matters(*mode, op, *round_int, &clean);
            }
            Some(op) if leaves_subnormals_open(op) => {}
            Some(LlvmCustomOp::Floating {
                mode,
                op,
                round_int,
                ..
            }) => match **op {
                IrOp::Cvt { dst_ty, src_ty, .. } => {
                    observed |= op_has_type(op, &[F32, Bf16])
                        && !cvt_ignores_denormals(*mode, dst_ty, src_ty, *round_int);
                }
                _ => observed |= needs_denormals(op, &clean, target),
            },
            Some(LlvmCustomOp::CvtRound {
                dst_ty,
                src_ty,
                round_int,
                ..
            }) => {
                observed |= ([F32, Bf16].contains(dst_ty) || [F32, Bf16].contains(src_ty))
                    && !cvt_ignores_denormals(0, *dst_ty, *src_ty, *round_int);
            }
            // Emitted as <2 x half> operations, which have their own mode bits.
            Some(LlvmCustomOp::F16x2 { .. }) => {}
            _ => {
                observed |= k.insts[pc..=end]
                    .iter()
                    .any(|i| needs_denormals(&i.op, &clean, target));
            }
        }
        for i in &k.insts[pc..=end] {
            if matches!(i.op, IrOp::Label(_)) {
                clean.fill(false);
            } else if let IrOp::LdMatrix { dsts, .. } = &i.op {
                for dst in dsts {
                    clean[*dst as usize] = false;
                }
            } else if let IrOp::MmaSync { dsts, .. } = &i.op {
                for dst in dsts {
                    clean[*dst as usize] = false;
                }
            } else if let Some(dst) = op_dst(&i.op) {
                let dst = dst as usize;
                clean[dst] =
                    (flushed || yields_clean(&i.op, &clean)) && (i.pred.is_none() || clean[dst]);
            }
        }
        pc = end + 1;
    }
    match (needed, observed) {
        (false, _) => F32Flush::Unneeded,
        (true, false) => F32Flush::Kernel,
        (true, true) => F32Flush::PerOperation,
    }
}

/// Copies and clamps that can leave the flush of their inputs to the readers
/// of their result.
pub(super) fn passes_deferred(op: &IrOp, deferred: &[bool]) -> bool {
    let ready = |v: &IrOperand| match v {
        IrOperand::Reg(r) => deferred[*r as usize],
        v => is_clean(v, &[]),
    };
    match op {
        IrOp::Mov {
            dst,
            ty: IrType::F32,
            src,
        } => deferred[*dst as usize] && ready(src),
        IrOp::Selp {
            dst,
            ty: IrType::F32,
            a: x,
            b: y,
            ..
        }
        | IrOp::Bin {
            dst,
            op: BinOp::Min | BinOp::Max,
            ty: IrType::F32,
            lhs: x,
            rhs: y,
        } => deferred[*dst as usize] && ready(x) && ready(y),
        _ => false,
    }
}

/// In flush mode, LLVM may fold an operation away and with it the flush, for
/// example x * 1.0 to x. A canonicalize on every result prevents that, but it
/// also stands between operations LLVM would combine or schedule together.
///
/// Arithmetic treats subnormal inputs as zero in this mode. So the flush can
/// wait until something reads the bits of the register, such as a store.
/// That needs every definition of the register to be a flushed value: a
/// loaded value has to keep its bits.
pub(super) fn deferred_flushes(k: &IrKernel, target: IsaTarget) -> Vec<bool> {
    use IrType::F32;
    if f32_flush(k, target) != F32Flush::Kernel {
        return vec![false; k.reg_types.len()];
    }
    let mut deferred: Vec<bool> = k.reg_types.iter().map(|ty| *ty == F32).collect();
    let spans: HashMap<u32, &LlvmSpan> = k.llvm_spans.iter().map(|s| (s.start_pc, s)).collect();
    loop {
        let mut changed = false;
        let mut pc = 0;
        while pc < k.insts.len() {
            let span = spans.get(&(pc as u32));
            let end = span.map_or(pc, |s| s.end_pc as usize);
            let flushed = span.is_some_and(|s| match &s.op {
                LlvmCustomOp::Floating { ftz: true, op, .. } => op_has_type(op, &[F32]),
                op => leaves_subnormals_open(op),
            });
            for i in &k.insts[pc..=end] {
                if let IrOp::LdMatrix { dsts, .. } = &i.op {
                    for dst in dsts {
                        changed |= std::mem::take(&mut deferred[*dst as usize]);
                    }
                }
                if let IrOp::MmaSync { dsts, .. } = &i.op {
                    for dst in dsts {
                        changed |= std::mem::take(&mut deferred[*dst as usize]);
                    }
                }
                let Some(dst) = op_dst(&i.op) else { continue };
                if deferred[dst as usize]
                    && !flushed
                    && !yields_clean(&i.op, &[])
                    && !passes_deferred(&i.op, &deferred)
                {
                    deferred[dst as usize] = false;
                    changed = true;
                }
            }
            pc = end + 1;
        }
        if !changed {
            return deferred;
        }
    }
}

impl LlvmEmitter<'_> {
    /// Selects the flushes `emit_op` applies to the operation that follows.
    pub(super) fn begin_ftz(
        &mut self,
        mode: u8,
        op: &IrOp,
        round_int: Option<FloatRoundIntMode>,
        propagate_nan: bool,
    ) {
        let ty = match op {
            IrOp::Bin { ty, .. }
            | IrOp::Mad { ty, .. }
            | IrOp::Neg { ty, .. }
            | IrOp::Abs { ty, .. } => *ty,
            IrOp::Cvt { dst_ty, src_ty, .. }
                if cvt_ignores_denormals(mode, *dst_ty, *src_ty, round_int) =>
            {
                return;
            }
            _ => IrType::F32,
        };
        self.ftz = Some(ty);
        // In flush mode the hardware treats subnormal inputs of these as zero.
        // LLVM may still fold x * 1.0 to x. See `deferred_flushes`.
        // exp2 is 1 throughout the subnormal range, so flushing its input is redundant.
        self.ftz_inputs = !(matches!(
            op,
            IrOp::UnaryMath {
                op: UnaryMathOp::Ex2,
                ty: IrType::F32,
                ..
            }
        ) || (self.f32_flush == F32Flush::Kernel
            && ty == IrType::F32
            && !propagate_nan
            && matches!(
                op,
                IrOp::Mad { .. }
                    | IrOp::Setp { .. }
                    | IrOp::Bin {
                        op: BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Min | BinOp::Max,
                        ..
                    }
            )));
    }

    fn instruction(&mut self, rhs: String) -> String {
        let r = self.next_tmp();
        let _ = writeln!(self.out, "  {r} = {rhs}");
        r
    }

    // With flushing enabled for the whole kernel, canonicalize is at most one
    // instruction and disappears for results of arithmetic. Otherwise
    // classify both signs of subnormal directly and avoid arithmetic
    // comparisons that might themselves flush a denormal.
    pub(super) fn flush(&mut self, v: &str, ty: IrType) -> String {
        if ty == IrType::F32 {
            match self.f32_flush {
                F32Flush::Unneeded => return v.into(),
                F32Flush::Kernel => {
                    return self
                        .instruction(format!("call float @llvm.canonicalize.f32(float {v})"));
                }
                F32Flush::PerOperation => {}
            }
        }
        let (it, exp, sign) = match ty {
            IrType::F32 => ("i32", 0x7f800000, -2147483648i64),
            IrType::F16 => ("i16", 0x7c00, -32768),
            IrType::Bf16 => ("i16", 0x7f80, -32768),
            _ => return v.into(),
        };
        let ft = ty.llvm_ty();
        let b = self.instruction(format!("bitcast {ft} {v} to {it}"));
        let tiny = if ty == IrType::F32 {
            self.instruction(format!("call i1 @llvm.is.fpclass.f32(float {v}, i32 144)"))
        } else {
            let e = self.instruction(format!("and {it} {b}, {exp}"));
            self.instruction(format!("icmp eq {it} {e}, 0"))
        };
        let zero = self.instruction(format!("and {it} {b}, {sign}"));
        let bits = self.instruction(format!("select i1 {tiny}, {it} {zero}, {it} {b}"));
        self.instruction(format!("bitcast {it} {bits} to {ft}"))
    }

    // Keep both mode writes and their sole consumer in a single scheduling
    // unit. LLVM cannot fold the operation under its default RNE assumptions.
    fn directed(
        &mut self,
        mode: u8,
        ty: IrType,
        opcode: &str,
        args: &[(IrType, String)],
    ) -> String {
        let set = |m: u8| {
            if self.target.is_rdna() {
                format!("s_round_mode {}", 5 * m)
            } else {
                format!(
                    "s_setreg_imm32_b32 hwreg(HW_REG_MODE, 0, 4), {}\\0As_nop 1",
                    5 * m
                )
            }
        };
        let mut operands = String::new();
        let mut inputs = Vec::new();
        for (i, (t, v)) in args.iter().enumerate() {
            let neg = if opcode == "v_sub_f64" && i == 1 {
                "-"
            } else {
                ""
            };
            let _ = write!(operands, ", {neg}${}", i + 1);
            inputs.push(format!("{} {v}", t.llvm_ty()));
        }
        let opcode = if opcode == "v_sub_f64" {
            "v_add_f64"
        } else {
            opcode
        };
        let asm = format!("{}\\0A{opcode} $0{operands}\\0A{}", set(mode), set(0));
        self.instruction(format!(
            "call {} asm sideeffect \"{asm}\", \"=v{}\"({})",
            ty.llvm_ty(),
            ",v".repeat(args.len()),
            inputs.join(", ")
        ))
    }

    // Split a 64-bit integer into two exactly representable operands:
    // the directed double and subsequent directed float round the same way.
    fn convert_directed(&mut self, m: u8, d: IrType, s: IrType, v: String) -> String {
        use IrType::*;
        if matches!(s, I64 | U64) {
            let h = self.instruction(format!("lshr i64 {v}, 32"));
            let hi = self.instruction(format!("trunc i64 {h} to i32"));
            let lo = self.instruction(format!("trunc i64 {v} to i32"));
            let a = self.emit_cvt(F64, if s == I64 { I32 } else { U32 }, &hi);
            let b = self.emit_cvt(F64, U32, &lo);
            let w = self.directed(
                m,
                F64,
                "v_fma_f64",
                &[(F64, a), (F64, "0x41F0000000000000".into()), (F64, b)],
            );
            return self.convert_directed(m, d, F64, w);
        }
        if d == F16 {
            // Half VGPR syntax varies across targets. Correct an RNE
            // candidate by one representable half using the original value.
            let x = self.emit_cvt(F64, s, &v);
            let r = self.emit_cvt(F16, F64, &x);
            let y = self.emit_cvt(F64, F16, &r);
            let bits = self.instruction(format!("bitcast half {r} to i16"));
            let neg = self.instruction(format!("icmp slt i16 {bits}, 0"));
            let up = self.instruction(format!("fcmp ogt double {x}, {y}"));
            let down = self.instruction(format!("fcmp olt double {x}, {y}"));
            let change = match m {
                1 => up,
                2 => down,
                _ => self.instruction(format!("select i1 {neg}, i1 {up}, i1 {down}")),
            };
            let delta = match m {
                1 => self.instruction(format!("select i1 {neg}, i16 -1, i16 1")),
                2 => self.instruction(format!("select i1 {neg}, i16 1, i16 -1")),
                _ => "-1".into(),
            };
            let adj = self.instruction(format!("add i16 {bits}, {delta}"));
            let fixed = self.instruction(format!("select i1 {change}, i16 {adj}, i16 {bits}"));
            return self.instruction(format!("bitcast i16 {fixed} to half"));
        }
        let op = match (d, s) {
            (F32, I32) => "v_cvt_f32_i32",
            (F32, U32) => "v_cvt_f32_u32",
            (F32, F64) => "v_cvt_f32_f64",
            _ => return self.emit_cvt(d, s, &v),
        };
        self.directed(m, d, op, &[(s, v)])
    }

    // Keep approximate instructions on the existing fast path. Without
    // arcp/afn LLVM emits the AMDGPU divide and sqrt correction sequences.
    pub(super) fn precise_f32(&mut self, op: &IrOp) {
        use IrType::F32;
        let (dst, expr) = match op {
            IrOp::Bin {
                dst,
                op: BinOp::Div,
                lhs,
                rhs,
                ..
            } => {
                let x = self.eval_operand(lhs, F32);
                let y = self.eval_operand(rhs, F32);
                (*dst, format!("fdiv float {x}, {y}"))
            }
            IrOp::UnaryMath {
                dst,
                op: unary,
                src,
                ..
            } => {
                let x = self.eval_operand(src, F32);
                let expr = match unary {
                    UnaryMathOp::Rcp => format!("fdiv float 1.0, {x}"),
                    UnaryMathOp::Sqrt => {
                        // Even sqrt(2^-149) is normal. Only the input needs FTZ.
                        self.ftz = None;
                        format!("call float @llvm.sqrt.f32(float {x})")
                    }
                    _ => return self.emit_op(op),
                };
                (*dst, expr)
            }
            _ => return self.emit_op(op),
        };
        let result = self.instruction(expr);
        self.store_reg(dst, &result, F32);
    }

    pub(super) fn nan_min_max(&mut self, op: &IrOp) {
        let IrOp::Bin {
            dst,
            ty,
            op: bin,
            lhs,
            rhs,
        } = op
        else {
            return self.emit_op(op);
        };
        let (it, nan) = match ty {
            IrType::F16 => ("i16", 0x7fffu32),
            IrType::F32 => ("i32", 0x7fffffff),
            _ => return self.emit_op(op),
        };
        let t = ty.llvm_ty();
        let a = self.eval_operand(lhs, *ty);
        let b = self.eval_operand(rhs, *ty);
        let (pred, tie) = if *bin == BinOp::Min {
            ("olt", "or")
        } else {
            ("ogt", "and")
        };
        let unordered = self.instruction(format!("fcmp uno {t} {a}, {b}"));
        let take_a = self.instruction(format!("fcmp {pred} {t} {a}, {b}"));
        let equal = self.instruction(format!("fcmp oeq {t} {a}, {b}"));
        let x = self.instruction(format!("bitcast {t} {a} to {it}"));
        let y = self.instruction(format!("bitcast {t} {b} to {it}"));
        // Equal numbers can differ in their zero sign. Min prefers -0.
        let tied = self.instruction(format!("{tie} {it} {x}, {y}"));
        let ordered = self.instruction(format!("select i1 {take_a}, {it} {x}, {it} {y}"));
        let number = self.instruction(format!("select i1 {equal}, {it} {tied}, {it} {ordered}"));
        let bits = self.instruction(format!("select i1 {unordered}, {it} {nan}, {it} {number}"));
        let result = self.instruction(format!("bitcast {it} {bits} to {t}"));
        self.store_reg(*dst, &result, *ty);
    }

    pub(super) fn floating(
        &mut self,
        mode: u8,
        op: &IrOp,
        round_int: Option<FloatRoundIntMode>,
        sat: bool,
    ) {
        use IrType::*;
        if let IrOp::Cvt {
            dst,
            src,
            dst_ty,
            src_ty,
        } = op
        {
            if mode == 0 {
                self.emit_custom_op(&LlvmCustomOp::CvtRound {
                    dst: *dst,
                    src: src.clone(),
                    dst_ty: *dst_ty,
                    src_ty: *src_ty,
                    round_int,
                    sat,
                    satfinite: false,
                });
                return;
            }
            let v = self.eval_operand(src, *src_ty);
            let mut r = self.convert_directed(mode, *dst_ty, *src_ty, v);
            if sat {
                let t = dst_ty.llvm_ty();
                let pos = self.instruction(format!("fcmp ogt {t} {r}, 0.0"));
                let low = self.instruction(format!("select i1 {pos}, {t} {r}, {t} 0.0"));
                let big = self.instruction(format!("fcmp ogt {t} {low}, 1.0"));
                r = self.instruction(format!("select i1 {big}, {t} 1.0, {t} {low}"));
            }
            self.store_reg(*dst, &r, *dst_ty);
            return;
        }
        if mode == 0 {
            self.emit_op(op);
            return;
        }
        let (dst, ty, name, inputs) = match op {
            IrOp::Bin {
                dst,
                ty,
                op: bin,
                lhs,
                rhs,
            } => {
                let name = match bin {
                    BinOp::Add => "add",
                    BinOp::Sub => "sub",
                    BinOp::Mul => "mul",
                    BinOp::Div => "div",
                    _ => return self.emit_op(op),
                };
                (*dst, *ty, name, vec![lhs, rhs])
            }
            IrOp::Mad { dst, ty, a, b, c } => (*dst, *ty, "fma", vec![a, b, c]),
            IrOp::UnaryMath { dst, ty, op, src } => (
                *dst,
                *ty,
                if *op == UnaryMathOp::Sqrt {
                    "sqrt"
                } else {
                    "rcp"
                },
                vec![src],
            ),
            _ => return self.emit_op(op),
        };
        let args: Vec<_> = inputs
            .into_iter()
            .map(|a| (ty, self.eval_operand(a, ty)))
            .collect();
        let result = if matches!(name, "div" | "sqrt" | "rcp") {
            // Binary32 operands have at most 24 significant bits. A binary64
            // quotient or root has enough guard bits to preserve the side
            // of every binary32 boundary, including underflow and overflow.
            let a = self.emit_cvt(F64, ty, &args[0].1);
            let (x, y) = match name {
                "div" => (a, self.emit_cvt(F64, ty, &args[1].1)),
                "rcp" => ("1.0".into(), a),
                _ => (a, String::new()),
            };
            let q = if y.is_empty() {
                self.instruction(format!("call double @llvm.sqrt.f64(double {x})"))
            } else {
                self.instruction(format!("fdiv double {x}, {y}"))
            };
            if ty == F64 {
                self.correct_double(mode, &x, &y, &q)
            } else {
                self.convert_directed(mode, ty, F64, q)
            }
        } else {
            let opcode = format!("v_{name}_f{}", ty.byte_size() * 8);
            self.directed(mode, ty, &opcode, &args)
        };
        self.store_reg(dst, &result, ty);
    }
}

impl LlvmEmitter<'_> {
    // Compare |q|*|y| with |x| (y=q for sqrt) using one fused residual.
    // Round the residual upward so even an inexact positive residual below
    // the smallest subnormal is observable. Invalid products (0*inf) give
    // unordered comparisons and leave the IEEE special result untouched.
    fn correct_double(&mut self, mode: u8, x: &str, y: &str, q: &str) -> String {
        let y = if y.is_empty() { q } else { y };
        let bits = self.instruction(format!("bitcast double {q} to i64"));
        let grow = match mode {
            1 => self.instruction(format!("icmp sge i64 {bits}, 0")),
            2 => self.instruction(format!("icmp slt i64 {bits}, 0")),
            _ => "false".into(),
        };
        let a = self.instruction(format!("call double @llvm.fabs.f64(double {q})"));
        let b = self.instruction(format!("call double @llvm.fabs.f64(double {y})"));
        let c = self.instruction(format!("call double @llvm.fabs.f64(double {x})"));
        let na = self.instruction(format!("fneg double {a}"));
        let nc = self.instruction(format!("fneg double {c}"));
        let aa = self.instruction(format!("select i1 {grow}, double {na}, double {a}"));
        let cc = self.instruction(format!("select i1 {grow}, double {c}, double {nc}"));
        let rem = self.directed(
            1,
            IrType::F64,
            "v_fma_f64",
            &[(IrType::F64, aa), (IrType::F64, b), (IrType::F64, cc)],
        );
        let change = self.instruction(format!("fcmp ogt double {rem}, 0.0"));
        let step = self.instruction(format!("select i1 {grow}, i64 1, i64 -1"));
        let next = self.instruction(format!("add i64 {bits}, {step}"));
        let fixed = self.instruction(format!("select i1 {change}, i64 {next}, i64 {bits}"));
        self.instruction(format!("bitcast i64 {fixed} to double"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{compile_tier0_native, parse_ptx, verify_encoded_machine_code};
    const MIXED: &str = r#".version 8.0
.target sm_80
.address_size 64
.entry mixed(.param .u64 p) {
.reg .f32 %f<5>;
.reg .u64 %rd;
ld.param.u64 %rd,[p];
ld.global.f32 %f0,[%rd];
add.rm.ftz.f32 %f1,%f0,%f0;
abs.ftz.f32 %f2,%f1;
neg.ftz.f32 %f3,%f2;
min.ftz.f32 %f3,%f3,%f1;
add.rn.f32 %f4,%f3,%f0;
st.global.f32 [%rd],%f4;
ret;
}"#;

    #[test]
    fn scoped_rounding_and_signed_zero() {
        for target in [
            IsaTarget::Gfx908,
            IsaTarget::Gfx90a,
            IsaTarget::Gfx942,
            IsaTarget::Gfx1030,
            IsaTarget::Gfx1100,
            IsaTarget::Gfx1201,
        ] {
            let ir = lower_ptx_to_ir(&parse_ptx(MIXED).unwrap(), target).unwrap();
            let ir = IrModule::from_bytes(&ir.to_bytes()).unwrap();
            let llvm = emit_llvm_ir(&ir, target);
            validate_llvm_ir(&llvm).unwrap();
            assert!(llvm.contains("call i1 @llvm.is.fpclass.f32"));
            assert!(llvm.contains("-2147483648"));
            assert!(llvm.contains("fadd float"));
            let asm = compile_tier0_native(&ir, target).unwrap();
            let mode = if target.is_rdna() {
                "s_round_mode"
            } else {
                "HW_REG_MODE, 0, 4"
            };
            assert_eq!(asm.full_disasm.matches(mode).count(), 2);
            assert!(llvm.contains(mode));
            verify_encoded_machine_code(&asm.combined_text, target).unwrap();
            let plain = MIXED.replace(".ftz", "").replace(".rm", ".rn");
            let ir = lower_ptx_to_ir(&parse_ptx(&plain).unwrap(), target).unwrap();
            assert!(ir.kernels[0].llvm_spans.is_empty());
            assert!(!emit_llvm_ir(&ir, target).contains(mode));
            assert!(!compile_tier0_native(&ir, target)
                .unwrap()
                .full_disasm
                .contains(mode));
        }
    }
    // Arithmetic as nvcc -use_fast_math writes it, with the unmarked
    // operations it leaves in between.
    const FLUSHED: &str = r#".version 8.0
.target sm_80
.address_size 64
.entry flushed(.param .u64 p) {
.reg .f32 %f<8>;
.reg .b16 %h;
.reg .b32 %r;
.reg .pred %q;
.reg .u64 %rd;
ld.param.u64 %rd,[p];
ld.global.f32 %f0,[%rd];
ld.global.b16 %h,[%rd+4];
cvt.f32.f16 %f1,%h;
mul.ftz.f32 %f2,%f0,%f1;
mov.b32 %r,%f2;
add.ftz.f32 %f3,%f2,%r;
fma.rn.ftz.sat.f32 %f4,%f3,%f0,%f1;
cvt.rzi.f32.f32 %f5,%f4;
tanh.approx.f32 %f5,%f5;
setp.lt.ftz.f32 %q,%f0,%f5;
@%q neg.ftz.f32 %f4,%f0;
min.ftz.f32 %f6,%f4,%f0;
cvt.rn.f16.f32 %h,%f6;
st.global.b16 [%rd+4],%h;
st.global.f32 [%rd],%f6;
ret;
}"#;

    fn llvm_for(ptx: &str, target: IsaTarget) -> String {
        let ir = lower_ptx_to_ir(&parse_ptx(ptx).unwrap(), target).unwrap();
        let llvm = emit_llvm_ir(&ir, target);
        validate_llvm_ir(&llvm).unwrap();
        llvm
    }

    #[test]
    fn uniform_ftz_becomes_a_kernel_mode() {
        let target = IsaTarget::Gfx1030;
        let attr = crate::llvm_toolchain::FLUSH_F32_DENORMALS_ATTR;
        let llvm = llvm_for(FLUSHED, target);
        assert!(llvm.contains(attr));
        assert!(!llvm.contains("= call i1 @llvm.is.fpclass.f32"));
        assert!(llvm.contains("= call float @llvm.canonicalize.f32"));
        // mma.sync leaves subnormals unspecified, also when it is expanded.
        let mma = "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32
{%f0,%f1,%f2,%f3},{%r,%r},{%r},{%f0,%f1,%f2,%f3};";
        let llvm = llvm_for(&FLUSHED.replace("ret;", &format!("{mma}\nret;")), target);
        assert!(llvm.contains("@llvm.fma.f32"));
        assert!(llvm.contains(attr));
        // One operation that can observe a subnormal keeps IEEE mode.
        for observer in [
            "add.f32 %f7,%f0,%f0;",
            "min.f32 %f7,%f0,%f0;",
            "setp.lt.f32 %q,%f0,%f1;",
            "sqrt.rn.f32 %f7,%f0;",
            "cvt.rpi.f32.f32 %f7,%f0;",
            "cvt.rm.f16.f32 %h,%f0;",
            "atom.global.add.f32 %f7,[%rd],%f0;",
        ] {
            let ptx = FLUSHED.replace("ret;", &format!("{observer}\nret;"));
            let llvm = llvm_for(&ptx, target);
            assert!(!llvm.contains(attr), "{observer}");
            assert!(
                llvm.contains("= call i1 @llvm.is.fpclass.f32"),
                "{observer}"
            );
        }
        // Plain conversions to and from bf16 are integer code, except on gfx950.
        for cvt in ["cvt.rn.bf16.f32 %h,%f0;", "cvt.f32.bf16 %f7,%h;"] {
            let ptx = FLUSHED.replace("ret;", &format!("{cvt}\nst.global.b16 [%rd+6],%h;\nret;"));
            assert!(llvm_for(&ptx, target).contains(attr), "{cvt}");
            let native = cvt.starts_with("cvt.rn.bf16");
            assert_eq!(llvm_for(&ptx, IsaTarget::Gfx950).contains(attr), !native, "{cvt}");
        }
        // Halves and integers never become f32 subnormals.
        let clean = "cvt.f32.f16 %f1,%h;\ncvt.rn.f32.s32 %f2,%r;\nneg.ftz.f32 %f2,%f2;
setp.lt.ftz.f32 %q,%f1,%f2;\nmax.ftz.f32 %f0,%f1,%f2;\nst.global.f32 [%rd],%f0;";
        let start = FLUSHED.find("cvt.f32.f16").unwrap();
        let llvm = llvm_for(&format!("{}{clean}\nret;\n}}", &FLUSHED[..start]), target);
        assert!(!llvm.contains(attr) && !llvm.contains("= call i1 @llvm.is.fpclass.f32"));
        // The flush waits for the first reader of the bits, but loads keep theirs.
        let count = |body: &str| {
            let llvm = llvm_for(&format!("{}{body}\nret;\n}}", &FLUSHED[..start]), target);
            assert!(llvm.contains(attr));
            llvm.matches("= call float @llvm.canonicalize.f32").count()
        };
        let chain = "mul.ftz.f32 %f1,%f0,0f3F800000;\nmov.f32 %f2,%f1;\nadd.ftz.f32 %f3,%f2,%f1;";
        assert_eq!(count(chain), 0);
        assert_eq!(count(&format!("{chain}\nst.global.f32 [%rd],%f2;")), 1);
        assert_eq!(
            count(&format!(
                "{chain}\nmov.b32 %r,%f1;\nst.global.b32 [%rd],%r;"
            )),
            1
        );
        assert_eq!(count(&format!("{chain}\nst.global.f32 [%rd],%f0;")), 0);
        // One loaded definition makes every flushed one flush at once.
        let both =
            "ld.global.f32 %f1,[%rd];\n@%q mul.ftz.f32 %f1,%f0,%f0;\nst.global.f32 [%rd],%f1;";
        assert_eq!(count(both), 1);
        // A flushed value stays flushed, but not across a predicated write.
        let clamp = |write: &str| {
            FLUSHED.replace(
                "ret;",
                &format!("{write}\nmax.f32 %f7,%f3,0f00000000;\nret;"),
            )
        };
        assert!(llvm_for(&clamp(""), target).contains(attr));
        assert!(!llvm_for(&clamp("@%q mov.f32 %f3,%f0;"), target).contains(attr));
    }

    #[test]
    fn llvm_accepts_the_kernel_flush_mode() {
        let _llvm = crate::llvm_toolchain::read_external_llvm_env_lock();
        if !crate::tier1_has_external_llvm() {
            return;
        }
        // LLVM ignores unknown string attributes. Check the descriptor.
        let target = IsaTarget::Gfx1030;
        let mixed = FLUSHED.replace("ret;", "add.f32 %f7,%f0,%f0;\nret;");
        for (ptx, denorm_mode_32) in [(FLUSHED, 0), (mixed.as_str(), 3)] {
            let hsaco =
                crate::llvm_toolchain::compile_llvm_ir_to_hsaco(&llvm_for(ptx, target), target)
                    .unwrap();
            let image = amda_elf::parse_hsaco(&hsaco).unwrap();
            let rsrc1 = image.kernel_descriptors[0].compute_pgm_rsrc1;
            assert_eq!((rsrc1 >> 16) & 3, denorm_mode_32);
        }
    }

    #[test]
    fn native_mode_changes_are_shared_by_neighbours() {
        let target = IsaTarget::Gfx1030;
        let ptx = r#".version 8.0
.target sm_80
.address_size 64
.entry shared_mode(.param .u64 p) {
.reg .f32 %f<4>;
.reg .u64 %rd;
ld.param.u64 %rd,[p];
ld.global.f32 %f0,[%rd];
add.ftz.f32 %f1,%f0,%f0;
ld.global.f32 %f2,[%rd+4];
mul.ftz.f32 %f1,%f1,%f2;
fma.rn.ftz.f32 %f1,%f1,%f2,%f0;
add.f32 %f3,%f1,%f0;
st.global.f32 [%rd],%f3;
ret;
}"#;
        let ir = lower_ptx_to_ir(&parse_ptx(ptx).unwrap(), target).unwrap();
        let asm = compile_tier0_native(&ir, target).unwrap().full_disasm;
        assert_eq!(asm.matches("s_denorm_mode").count(), 2);
        let last = asm.rfind("s_denorm_mode").unwrap();
        assert!(last < asm.rfind("v_add_f32").unwrap());
        // A branch target may be reached in the default mode only.
        let split = ptx.replace("mul.ftz", "$L:\nmul.ftz");
        let ir = lower_ptx_to_ir(&parse_ptx(&split).unwrap(), target).unwrap();
        let asm = compile_tier0_native(&ir, target).unwrap().full_disasm;
        assert_eq!(asm.matches("s_denorm_mode").count(), 4);
    }

    #[test]
    fn forced_native_math_keeps_the_legacy_sequence() {
        let target = IsaTarget::Gfx1030;
        let source = MIXED.replace(
            "add.rm.ftz.f32 %f1,%f0,%f0;",
            "div.rn.f32 %f1,%f0,%f0;\nrcp.rn.ftz.f32 %f1,%f1;\nsqrt.rn.f32 %f1,%f1;",
        );
        let control = source.replace(".rn", ".approx").replace(".ftz", "");
        let ir = lower_ptx_to_ir(&parse_ptx(&control).unwrap(), target).unwrap();
        let expected = compile_tier0_native(&ir, target).unwrap();
        let artifact = crate::Compiler::with_cache_dir(None)
            .compile_ptx_with_policy(&source, target, crate::TierPolicy::ForceTier0)
            .unwrap();
        assert_eq!(
            artifact.native_asm.as_deref(),
            Some(expected.full_disasm.as_str())
        );
        assert!(artifact.llvm_ir.is_none());
    }

    #[test]
    fn directed_division_roots_and_conversions() {
        let ptx = MIXED.replace(
            "add.rm.ftz.f32 %f1,%f0,%f0;",
            "
.reg .u32 %r;
.reg .b16 %h;
div.rm.f32 %f1,%f0,%f0;
rcp.rz.f32 %f1,%f1;
sqrt.rp.f32 %f1,%f1;
cvt.rp.f16.f32 %h,%f1;
cvt.rmi.ftz.u32.f32 %r,%f0;
cvt.rp.f32.u32 %f1,%r;",
        );
        let target = IsaTarget::Gfx1030;
        let ir = lower_ptx_to_ir(&parse_ptx(&ptx).unwrap(), target).unwrap();
        let llvm = emit_llvm_ir(&ir, target);
        assert_eq!(llvm.matches("v_cvt_f32_f64").count(), 3);
        assert!(llvm.contains("call float @llvm.floor.f32"));
        assert!(llvm.contains("fcmp ogt double"));
        assert!(llvm.contains("s_round_mode 5"));
        assert!(llvm.contains("s_round_mode 15"));
        compile_tier0_native(&ir, target).unwrap();
    }
    #[test]
    fn exact_f32_and_nan_survive_serialization() {
        let target = IsaTarget::Gfx1030;
        let ptx = MIXED.replace(
            "add.rm.ftz.f32 %f1,%f0,%f0;",
            "
.reg .b16 %h<2>;
div.rn.f32 %f1,%f0,%f0;
div.full.ftz.f32 %f1,%f1,%f0;
div.rn.ftz.f32 %f1,%f1,%f0;
rcp.rn.ftz.f32 %f1,%f1;
sqrt.rn.ftz.f32 %f1,%f1;
min.ftz.NaN.f16 %h0,%h0,%h1;
max.ftz.NaN.f16 %h1,%h1,%h0;",
        );
        let ir = lower_ptx_to_ir(&parse_ptx(&ptx).unwrap(), target).unwrap();
        let ir = IrModule::from_bytes(&ir.to_bytes()).unwrap();
        let llvm = emit_llvm_ir(&ir, target);
        validate_llvm_ir(&llvm).unwrap();
        let llvm = llvm
            .split_once("@mixed(")
            .unwrap()
            .1
            .split_once('}')
            .unwrap()
            .0;
        assert_eq!(llvm.matches(" = fdiv float ").count(), 4);
        assert!(llvm.contains("call float @llvm.sqrt.f32"));
        assert_eq!(llvm.matches("fcmp uno half").count(), 2);
        assert!(llvm.contains("i16 32767"));
        compile_tier0_native(&ir, target).unwrap();
    }
}
