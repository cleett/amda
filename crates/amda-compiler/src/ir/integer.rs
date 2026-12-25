//! Expand PTX saturation into wrapping 32-bit operations shared by both backends.
use super::*;

struct Builder<'a, 'b> {
    ctx: &'a mut LowerCtx<'b>,
    out: &'a mut Vec<IrInst>,
    pred: Option<IrPredGuard>,
}

impl Builder<'_, '_> {
    fn bin(&mut self, op: BinOp, lhs: IrOperand, rhs: IrOperand) -> IrOperand {
        let ty = IrType::I32;
        let dst = alloc_anon_reg(self.ctx, ty);
        self.out.push(IrInst {
            pred: self.pred,
            op: IrOp::Bin {
                op,
                dst,
                ty,
                lhs,
                rhs,
            },
        });
        IrOperand::Reg(dst)
    }
    fn finish(self, dst: u32, src: IrOperand) {
        self.out.push(IrInst {
            pred: self.pred,
            op: IrOp::Mov {
                dst,
                ty: IrType::I32,
                src,
            },
        });
    }
}

pub(super) fn saturate(inst: IrInst, ctx: &mut LowerCtx<'_>, out: &mut Vec<IrInst>) {
    let IrOp::Bin {
        op,
        dst,
        lhs: a,
        rhs: b,
        ..
    } = inst.op
    else {
        unreachable!()
    };
    let mut g = Builder {
        ctx,
        out,
        pred: inst.pred,
    };
    use BinOp::*;
    use IrOperand::ImmI64;
    // Overflow iff the result differs in sign from both addends, or from
    // the minuend when the operands have opposite signs.
    let r = g.bin(op, a.clone(), b.clone());
    let changed = g.bin(Xor, a.clone(), r.clone());
    let other = g.bin(Xor, b, if op == Add { r.clone() } else { a.clone() });
    let overflow = g.bin(And, changed, other);
    let mask = g.bin(Shr, overflow, ImmI64(31));
    let sign = g.bin(Shr, a, ImmI64(31));
    let limit = g.bin(Xor, sign, ImmI64(i32::MAX.into()));
    let delta = g.bin(Xor, r.clone(), limit);
    let correction = g.bin(And, mask, delta);
    let result = g.bin(Xor, r, correction);
    g.finish(dst, result);
}

pub(super) fn pack(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    use BinOp::*;
    use IrOperand::ImmI64;
    let invalid = || CompileError::LoweringError("invalid cvt.pack.sat operands".into());
    let mods: Vec<_> = inst.modifiers.iter().map(String::as_str).collect();
    let kind = match mods.as_slice() {
        ["pack", "sat", k @ ("s16" | "u16"), "s32"] if inst.operands.len() == 3 => *k,
        ["pack", "sat", k @ ("s8" | "u8" | "s4" | "u4" | "s2" | "u2"), "s32", "b32"]
            if inst.operands.len() == 4 =>
        {
            *k
        }
        _ => return Err(invalid()),
    };
    let bits = kind[1..].parse::<i64>().map_err(|_| invalid())?;
    let mask = (1 << bits) - 1;
    let lo = if kind.starts_with('s') {
        -(1 << (bits - 1))
    } else {
        0
    };
    let name = expect_reg_operand(&inst.operands, 0, "cvt.pack dst")?;
    let dst = resolve_reg(ctx.reg_map, ctx.reg_types, name, IrType::U32);
    let mut g = Builder { ctx, out, pred };
    let mut packed = if bits == 16 {
        None
    } else {
        Some(lower_op_ctx(
            &inst.operands[3],
            pred,
            g.ctx,
            g.out,
            IrType::U32,
        )?)
    };
    // Insert a then b, keeping only the low 32-2*bits bits of c.
    for input in &inst.operands[1..3] {
        let v = lower_op_ctx(input, pred, g.ctx, g.out, IrType::I32)?;
        let v = g.bin(Max, v, ImmI64(lo));
        let v = g.bin(Min, v, ImmI64(lo + mask));
        let v = g.bin(And, v, ImmI64(mask));
        packed = Some(if let Some(prev) = packed {
            let upper = g.bin(Shl, prev, ImmI64(bits));
            g.bin(Or, upper, v)
        } else {
            v
        });
    }
    g.finish(dst, packed.unwrap());
    Ok(())
}
