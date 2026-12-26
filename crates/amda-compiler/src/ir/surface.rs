use super::*;
use crate::surface::SurfaceDescriptor;
use core::mem::offset_of;

pub(super) fn lower(
    inst: &PtxInstruction,
    pred: Option<IrPredGuard>,
    ctx: &mut LowerCtx<'_>,
    out: &mut Vec<IrInst>,
) -> Result<(), CompileError> {
    let bad = || CompileError::LoweringError(format!(
        "unsupported surface instruction {}.{} or operands (requires a device object, dense 1D/2D/3D byte addressing and .zero bounds)",
        inst.opcode, inst.modifiers.join(".")
    ));
    let mut mods = inst.modifiers.iter().map(String::as_str);
    if mods.next() != Some("b") {
        return Err(bad());
    }
    let dims = match mods.next() {
        Some("1d") => 1,
        Some("2d") => 2,
        Some("3d") => 3,
        _ => return Err(bad()),
    };
    let is_load = inst.opcode == "suld";
    let mut scalar = mods.next();
    if matches!((is_load, scalar), (true, Some("ca" | "cg" | "cs" | "cv")) | (false, Some("wb" | "cg" | "cs" | "wt"))) {
        scalar = mods.next(); // PTX cache operators are performance hints only.
    }
    let lanes = match scalar {
        Some("v2") => 2,
        Some("v4") => 4,
        _ => 1,
    };
    if lanes != 1 {
        scalar = mods.next();
    }
    let ty = match scalar {
        Some("b8") => IrType::U8,
        Some("b16") => IrType::U16,
        Some("b32") => IrType::U32,
        Some("b64") => IrType::U64,
        _ => return Err(bad()),
    };
    if mods.next() != Some("zero") || mods.next().is_some() {
        return Err(bad());
    }
    let [first, second] = inst.operands.as_slice() else { return Err(bad()); };
    let (binding, values) = if is_load { (second, first) } else { (first, second) };
    let PtxOperand::Tuple(binding) = binding else { return Err(bad()); };
    let [PtxOperand::Reg(surface), coords] = binding.as_slice() else { return Err(bad()); };
    let coords = match (dims, coords) {
        (1, PtxOperand::Tuple(items)) if items.len() == 1 => &items[..],
        (1, PtxOperand::Reg(_) | PtxOperand::ImmInt(_)) => core::slice::from_ref(coords),
        (2, PtxOperand::Tuple(items)) if items.len() == 2 => &items[..],
        (3, PtxOperand::Tuple(items)) if items.len() == 4 => &items[..3], // PTX ignores the fourth coordinate.
        _ => return Err(bad()),
    };
    let values = match (lanes, values) {
        (1, PtxOperand::Reg(_) | PtxOperand::ImmInt(_)) => core::slice::from_ref(values),
        (_, PtxOperand::Tuple(items)) if items.len() == lanes => &items[..],
        _ => return Err(bad()),
    };
    if !coords.iter().all(|op| matches!(op, PtxOperand::Reg(_) | PtxOperand::ImmInt(_)))
        || (is_load && !values.iter().all(|op| matches!(op, PtxOperand::Reg(_))))
        || (!is_load && !values.iter().all(|op| matches!(op, PtxOperand::Reg(_) | PtxOperand::ImmInt(_))))
    {
        return Err(bad());
    }
    let binding = resolve_reg(ctx.reg_map, ctx.reg_types, surface, IrType::U64);
    if ctx.reg_types[binding as usize] != IrType::U64 {
        return Err(bad());
    }
    let mut coord = [IrOperand::ImmU64(0), IrOperand::ImmU64(0), IrOperand::ImmU64(0)];
    for (dst, src) in coord.iter_mut().zip(coords) {
        *dst = lower_op_ctx(src, pred, ctx, out, IrType::U32)?;
    }
    let mut builder = AddressLowering { ctx, out, pred, binding };
    let ptr = builder.descriptor(offset_of!(SurfaceDescriptor, address), IrType::U64);
    let actual_dims = builder.descriptor(offset_of!(SurfaceDescriptor, dimensions), IrType::U32);
    let mut valid = builder.compare(CmpOp::Eq, actual_dims, IrOperand::ImmU64(dims as u64));
    let row_bytes = builder.descriptor(offset_of!(SurfaceDescriptor, row_bytes), IrType::U32);
    let access_bytes = IrOperand::ImmU64(ty.byte_size() as u64 * lanes as u64);
    let fits = builder.compare(CmpOp::Ge, row_bytes.clone(), access_bytes.clone());
    valid = builder.bin(BinOp::And, IrType::Pred, valid, fits);
    let last_x = builder.bin(BinOp::Sub, IrType::U32, row_bytes, access_bytes);
    // Coordinates are signed in PTX. Converting to the same-width unsigned
    // comparison makes negative coordinates greater than any permitted dimension.
    let in_row = builder.compare(CmpOp::Le, coord[0].clone(), last_x);
    valid = builder.bin(BinOp::And, IrType::Pred, valid, in_row);
    let x = builder.widen(coord[0].clone());
    let mut addr = builder.bin(BinOp::Add, IrType::U64, ptr, x);
    for ((limit, pitch), coord) in [
        (offset_of!(SurfaceDescriptor, rows), offset_of!(SurfaceDescriptor, row_pitch)),
        (offset_of!(SurfaceDescriptor, slices), offset_of!(SurfaceDescriptor, slice_pitch)),
    ].into_iter().zip(&coord[1..dims]) {
        let limit = builder.descriptor(limit, IrType::U32);
        let inside = builder.compare(CmpOp::Lt, coord.clone(), limit);
        valid = builder.bin(BinOp::And, IrType::Pred, valid, inside);
        let pitch = builder.descriptor(pitch, IrType::U32);
        let offset = builder.bin(BinOp::MulWide, IrType::U32, coord.clone(), pitch);
        addr = builder.bin(BinOp::Add, IrType::U64, addr, offset);
    }
    if pred.is_some() {
        // Bound checks above execute only when the original PTX predicate is
        // active. Explicit false on the other lanes, then merge the result.
        let combined = alloc_anon_reg(builder.ctx, IrType::Pred);
        builder.out.push(IrInst { pred: None, op: IrOp::Mov {
            dst: combined, ty: IrType::Pred, src: IrOperand::ImmU64(0),
        }});
        builder.out.push(IrInst { pred, op: IrOp::Mov {
            dst: combined, ty: IrType::Pred, src: valid,
        }});
        valid = IrOperand::Reg(combined);
    }
    let IrOperand::Reg(gate) = valid else { unreachable!("predicate is a virtual register"); };
    let inside = Some(IrPredGuard { reg: gate, negated: false });
    let ctx = builder.ctx;
    let out = builder.out;
    for (i, operand) in values.iter().enumerate() {
        let offset = i as i64 * i64::from(ty.byte_size());
        if is_load {
            let PtxOperand::Reg(name) = operand else { unreachable!("load destination was checked"); };
            let dst = resolve_reg(ctx.reg_map, ctx.reg_types, name, ty);
            out.push(IrInst { pred, op: IrOp::Mov {
                dst, ty: ctx.reg_types[dst as usize], src: IrOperand::ImmU64(0),
            }});
            emit_load_maybe_widen(dst, ty, AddressSpace::Global, addr.clone(), offset, false, inside, ctx, out);
        } else {
            let src = lower_op_ctx(operand, inside, ctx, out, ty)?;
            out.push(IrInst { pred: inside, op: IrOp::Store {
                ty, space: AddressSpace::Global, base: addr.clone(), offset, src,
            }});
        }
    }
    Ok(())
}

struct AddressLowering<'a, 'b> {
    ctx: &'a mut LowerCtx<'b>,
    out: &'a mut Vec<IrInst>,
    pred: Option<IrPredGuard>,
    binding: u32,
}

impl AddressLowering<'_, '_> {
    fn descriptor(&mut self, offset: usize, ty: IrType) -> IrOperand {
        let dst = alloc_anon_reg(self.ctx, ty);
        self.out.push(IrInst { pred: self.pred, op: IrOp::Load {
            dst, ty, space: AddressSpace::Global, base: IrOperand::Reg(self.binding), offset: offset as i64,
        }});
        IrOperand::Reg(dst)
    }

    fn compare(&mut self, cmp: CmpOp, lhs: IrOperand, rhs: IrOperand) -> IrOperand {
        let dst = alloc_anon_reg(self.ctx, IrType::Pred);
        self.out.push(IrInst { pred: self.pred, op: IrOp::Setp { cmp, dst, ty: IrType::U32, lhs, rhs } });
        IrOperand::Reg(dst)
    }

    fn widen(&mut self, src: IrOperand) -> IrOperand {
        let dst = alloc_anon_reg(self.ctx, IrType::U64);
        self.out.push(IrInst { pred: self.pred, op: IrOp::Cvt { dst, dst_ty: IrType::U64, src_ty: IrType::U32, src } });
        IrOperand::Reg(dst)
    }

    fn bin(&mut self, op: BinOp, ty: IrType, lhs: IrOperand, rhs: IrOperand) -> IrOperand {
        let dst = alloc_anon_reg(self.ctx, if op == BinOp::MulWide { IrType::U64 } else { ty });
        self.out.push(IrInst { pred: self.pred, op: IrOp::Bin { op, dst, ty, lhs, rhs } });
        IrOperand::Reg(dst)
    }
}
