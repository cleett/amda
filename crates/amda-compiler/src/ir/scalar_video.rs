//! PTX scalar video instructions `v{add,sub,absdiff,min,max}`, expanded into 64-bit integer
//! operations shared by both backends (PTX ISA, "Scalar Video Instructions").
use super::*;

struct Builder<'a, 'b> {
    ctx: &'a mut LowerCtx<'b>,
    out: &'a mut Vec<IrInst>,
    pred: Option<IrPredGuard>,
}

impl Builder<'_, '_> {
    fn emit(&mut self, ty: IrType, op: impl FnOnce(u32) -> IrOp) -> IrOperand {
        let dst = alloc_anon_reg(self.ctx, ty);
        self.out.push(IrInst {
            pred: self.pred,
            op: op(dst),
        });
        IrOperand::Reg(dst)
    }

    fn bin(&mut self, ty: IrType, op: BinOp, lhs: IrOperand, rhs: IrOperand) -> IrOperand {
        self.emit(ty, |dst| IrOp::Bin {
            op,
            dst,
            ty,
            lhs,
            rhs,
        })
    }

    fn wide(&mut self, op: BinOp, lhs: IrOperand, rhs: IrOperand) -> IrOperand {
        self.bin(IrType::I64, op, lhs, rhs)
    }

    /// Extracts the selected part of a 32-bit operand and extends it to 64 bits.
    fn extend(&mut self, src: IrOperand, signed: bool, sel: Option<Part>) -> IrOperand {
        let src = match sel {
            None => src,
            Some(Part { pos, bits }) => self.emit(IrType::U32, |dst| IrOp::Bfe {
                dst,
                signed,
                src,
                pos: IrOperand::ImmU64(pos),
                len: IrOperand::ImmU64(bits),
            }),
        };
        self.emit(IrType::I64, |dst| IrOp::Cvt {
            dst,
            dst_ty: IrType::I64,
            src_ty: if signed { IrType::I32 } else { IrType::U32 },
            src,
        })
    }
}

/// Byte or half-word part of a register (`.b0`-`.b3`, `.h0`, `.h1`).
#[derive(Clone, Copy)]
struct Part {
    pos: u64,
    bits: u64,
}

fn split_part(op: &PtxOperand) -> Option<(PtxOperand, Option<Part>)> {
    let PtxOperand::Reg(name) = op else {
        return matches!(op, PtxOperand::ImmInt(_)).then(|| (op.clone(), None));
    };
    let Some((reg, sel)) = name.rsplit_once('.') else {
        return Some((op.clone(), None));
    };
    let (pos, bits) = match sel {
        "b0" => (0, 8),
        "b1" => (8, 8),
        "b2" => (16, 8),
        "b3" => (24, 8),
        "h0" => (0, 16),
        "h1" => (16, 16),
        // `%tid.x` and friends.
        _ => return Some((op.clone(), None)),
    };
    Some((PtxOperand::Reg(reg.to_owned()), Some(Part { pos, bits })))
}

pub(super) fn is_scalar_video(opcode: &str) -> bool {
    matches!(opcode, "vadd" | "vsub" | "vabsdiff" | "vmin" | "vmax")
}

pub(super) fn lower_scalar_video(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    use IrOperand::ImmI64;
    let unsupported = |what: &str| {
        CompileError::LoweringError(format!(
            "unsupported {what} in '{}.{}'",
            inst.opcode,
            inst.modifiers.join(".")
        ))
    };
    let mods: Vec<&str> = inst.modifiers.iter().map(String::as_str).collect();
    let (dtype, atype, btype, tail) = match mods.as_slice() {
        [d, a, b, tail @ ..] => (*d, *a, *b, tail),
        _ => return Err(unsupported("type list")),
    };
    let signed = |ty: &str| match ty {
        "s32" => Ok(true),
        "u32" => Ok(false),
        _ => Err(unsupported("type")),
    };
    let (d_signed, a_signed, b_signed) = (signed(dtype)?, signed(atype)?, signed(btype)?);
    let (saturate, tail) = match tail {
        ["sat", rest @ ..] => (true, rest),
        rest => (false, rest),
    };
    let second = match tail {
        [] => None,
        ["add"] => Some(BinOp::Add),
        ["min"] => Some(BinOp::Min),
        ["max"] => Some(BinOp::Max),
        _ => return Err(unsupported("modifier")),
    };

    let parts = inst
        .operands
        .iter()
        .map(split_part)
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| unsupported("operand"))?;
    let (d, a, b, c) = match parts.as_slice() {
        [d, a, b] => (d, a, b, None),
        [d, a, b, (c, None)] => (d, a, b, Some(c)),
        _ => return Err(unsupported("operand count")),
    };
    // `c` is read by the secondary operation or by the merge, which exclude each other.
    if c.is_some() != (second.is_some() || d.1.is_some()) || (second.is_some() && d.1.is_some()) {
        return Err(unsupported("operand count"));
    }

    let dst_name = expect_reg_operand(core::slice::from_ref(&d.0), 0, "scalar video dst")?;
    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, dst_name, IrType::U32);
    let va = lower_op_ctx(&a.0, pred, ctx, out, IrType::U32)?;
    let vb = lower_op_ctx(&b.0, pred, ctx, out, IrType::U32)?;
    let vc = match c {
        Some(c) => Some(lower_op_ctx(c, pred, ctx, out, IrType::U32)?),
        None => None,
    };

    let mut g = Builder { ctx, out, pred };
    let va = g.extend(va, a_signed, a.1);
    let vb = g.extend(vb, b_signed, b.1);
    let mut t = match inst.opcode.as_str() {
        "vadd" => g.wide(BinOp::Add, va, vb),
        "vsub" => g.wide(BinOp::Sub, va, vb),
        "vmin" => g.wide(BinOp::Min, va, vb),
        "vmax" => g.wide(BinOp::Max, va, vb),
        "vabsdiff" => {
            let hi = g.wide(BinOp::Max, va.clone(), vb.clone());
            let lo = g.wide(BinOp::Min, va, vb);
            g.wide(BinOp::Sub, hi, lo)
        }
        _ => return Err(unsupported("opcode")),
    };
    if saturate {
        let bits = d.1.map_or(32, |p| p.bits);
        let (lo, hi) = if d_signed {
            (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1)
        } else {
            (0, (1i64 << bits) - 1)
        };
        t = g.wide(BinOp::Max, t, ImmI64(lo));
        t = g.wide(BinOp::Min, t, ImmI64(hi));
    }
    if let (Some(op), Some(vc)) = (second, vc.clone()) {
        let vc = g.extend(vc, d_signed, None);
        t = g.wide(op, t, vc);
    }
    let mut res = g.emit(IrType::U32, |dst| IrOp::Cvt {
        dst,
        dst_ty: IrType::U32,
        src_ty: IrType::I64,
        src: t,
    });
    if let (Some(part), Some(vc)) = (d.1, vc) {
        res = g.emit(IrType::U32, |dst| IrOp::Bfi {
            dst,
            insert: res,
            base: vc,
            pos: IrOperand::ImmU64(part.pos),
            len: IrOperand::ImmU64(part.bits),
        });
    }
    out.push(IrInst {
        pred,
        op: IrOp::Mov {
            dst,
            ty: IrType::U32,
            src: res,
        },
    });
    Ok(())
}
