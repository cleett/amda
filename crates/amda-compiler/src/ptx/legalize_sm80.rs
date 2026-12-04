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

use crate::error::CompileError;
use crate::ptx::ast::{
    PtxFunc, PtxInstruction, PtxKernel, PtxModule, PtxOperand, PtxPredicate, PtxRegDecl,
    PtxStatement, PtxType,
};
use std::collections::HashMap;

/// Returns `true` if `inst` needs `sm_80` legalization.
fn needs_legalization(inst: &PtxInstruction) -> bool {
    match inst.opcode.as_str() {
        "cp" => inst.modifiers.first().is_some_and(|m| m == "async"),
        "ldmatrix" | "mma" => true,
        _ => false,
    }
}

/// Returns `true` if any kernel or function in `module` uses `cp.async`, `ldmatrix`, or `mma`.
pub fn module_needs_sm80_legalization(module: &PtxModule) -> bool {
    let has = |stmts: &[PtxStatement]| {
        stmts
            .iter()
            .any(|s| matches!(s, PtxStatement::Instruction(i) if needs_legalization(i)))
    };
    module.kernels.iter().any(|k| has(&k.statements)) || module.funcs.iter().any(|f| has(&f.statements))
}

/// Expands all `sm_80` warp-matrix / async-copy instructions in `module`.
pub fn legalize_sm80(module: &PtxModule) -> Result<PtxModule, CompileError> {
    let mut out = module.clone();
    for k in &mut out.kernels {
        legalize_kernel(k)?;
    }
    for f in &mut out.funcs {
        legalize_func(f)?;
    }
    Ok(out)
}

fn legalize_kernel(k: &mut PtxKernel) -> Result<(), CompileError> {
    let reg_tys = reg_type_map(&k.regs);
    let mut b = Builder::new(&reg_tys);
    let stmts = std::mem::take(&mut k.statements);
    k.statements = b.expand_all(stmts)?;
    k.regs.extend(b.new_regs);
    Ok(())
}

fn legalize_func(f: &mut PtxFunc) -> Result<(), CompileError> {
    let reg_tys = reg_type_map(&f.regs);
    let mut b = Builder::new(&reg_tys);
    let stmts = std::mem::take(&mut f.statements);
    f.statements = b.expand_all(stmts)?;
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

fn reg(name: &str) -> PtxOperand {
    PtxOperand::Reg(name.to_owned())
}

fn imm(v: i128) -> PtxOperand {
    PtxOperand::ImmInt(v)
}

fn err(msg: impl Into<String>) -> CompileError {
    CompileError::LoweringError(msg.into())
}

struct Builder<'a> {
    reg_tys: &'a HashMap<String, PtxType>,
    new_regs: Vec<PtxRegDecl>,
    counter: usize,
    out: Vec<PtxStatement>,
    pred: Option<PtxPredicate>,
}

impl<'a> Builder<'a> {
    fn new(reg_tys: &'a HashMap<String, PtxType>) -> Self {
        Self {
            reg_tys,
            new_regs: Vec::new(),
            counter: 0,
            out: Vec::new(),
            pred: None,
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

    fn expand_all(&mut self, stmts: Vec<PtxStatement>) -> Result<Vec<PtxStatement>, CompileError> {
        for st in stmts {
            match st {
                PtxStatement::Instruction(inst) if needs_legalization(&inst) => {
                    self.pred = inst.pred.clone();
                    match inst.opcode.as_str() {
                        "cp" => self.expand_cp_async(&inst)?,
                        "ldmatrix" => self.expand_ldmatrix(&inst)?,
                        "mma" => self.expand_mma(&inst)?,
                        _ => unreachable!("needs_legalization covers only cp/ldmatrix/mma"),
                    }
                    self.pred = None;
                }
                other => self.out.push(other),
            }
        }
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

    fn expand_cp_async(&mut self, inst: &PtxInstruction) -> Result<(), CompileError> {
        let sub = inst.modifiers.get(1).map(String::as_str).unwrap_or("");
        if matches!(sub, "commit_group" | "wait_group" | "wait_all")
            || inst.modifiers.iter().any(|m| m.starts_with("mbarrier"))
        {
            // Synchronous copies have already completed in program order.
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
        match src_size {
            None => {
                // Full copy: 32-bit words.
                for w in 0..(cp_size / 4) {
                    let t = self.tmp(PtxType::B32);
                    self.emit(
                        "ld",
                        &["global", "b32"],
                        vec![
                            reg(&t),
                            PtxOperand::Mem {
                                base: src_base.clone(),
                                offset: src_off + 4 * w,
                            },
                        ],
                    );
                    self.emit(
                        "st",
                        &["shared", "b32"],
                        vec![
                            PtxOperand::Mem {
                                base: dst_base.clone(),
                                offset: dst_off + 4 * w,
                            },
                            reg(&t),
                        ],
                    );
                }
            }
            Some(sz) => {
                // Partial copy with zero-fill: byte granular, guarded by `i < src_size`.
                let szr = self.tmp(PtxType::U32);
                match &sz {
                    PtxOperand::ImmInt(_) => self.emit("mov", &["u32"], vec![reg(&szr), sz.clone()]),
                    PtxOperand::Reg(r)
                        if matches!(
                            self.reg_tys.get(r.as_str()),
                            Some(PtxType::U64 | PtxType::B64 | PtxType::S64)
                        ) =>
                    {
                        self.emit("cvt", &["u32", "u64"], vec![reg(&szr), sz.clone()]);
                    }
                    _ => self.emit("mov", &["u32"], vec![reg(&szr), sz.clone()]),
                }
                let p = self.tmp(PtxType::Pred);
                for i in 0..cp_size {
                    let t = self.tmp(PtxType::B16);
                    self.emit("mov", &["b16"], vec![reg(&t), imm(0)]);
                    self.emit("setp", &["lt", "u32"], vec![reg(&p), imm(i128::from(i)), reg(&szr)]);
                    let guard = match &self.pred {
                        Some(outer) => {
                            // Combine with the outer guard: p = p && outer.
                            let outer_reg = outer.reg.clone();
                            self.emit_guarded(
                                Some(PtxPredicate {
                                    reg: outer_reg,
                                    negated: !outer.negated,
                                }),
                                "setp",
                                &["ne", "u32"],
                                vec![reg(&p), imm(0), imm(0)],
                            );
                            Some(PtxPredicate {
                                reg: p.clone(),
                                negated: false,
                            })
                        }
                        None => Some(PtxPredicate {
                            reg: p.clone(),
                            negated: false,
                        }),
                    };
                    self.emit_guarded(
                        guard,
                        "ld",
                        &["global", "u8"],
                        vec![
                            reg(&t),
                            PtxOperand::Mem {
                                base: src_base.clone(),
                                offset: src_off + i,
                            },
                        ],
                    );
                    self.emit(
                        "st",
                        &["shared", "u8"],
                        vec![
                            PtxOperand::Mem {
                                base: dst_base.clone(),
                                offset: dst_off + i,
                            },
                            reg(&t),
                        ],
                    );
                }
            }
        }
        Ok(())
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

    fn expand_mma(&mut self, inst: &PtxInstruction) -> Result<(), CompileError> {
        let mods: Vec<&str> = inst.modifiers.iter().map(String::as_str).collect();
        let k16 = mods.contains(&"m16n8k16");
        let k8 = mods.contains(&"m16n8k8");
        if !(k16 || k8) || !mods.contains(&"row") || !mods.contains(&"col") {
            return Err(err(format!("unsupported mma shape/layout: {}", mods.join("."))));
        }
        let types: Vec<&str> = mods
            .iter()
            .copied()
            .filter(|m| matches!(*m, "f32" | "f16" | "bf16"))
            .collect();
        // Expect `.f32.{f16|bf16}.{f16|bf16}.f32`.
        if types.len() != 4 || types[0] != "f32" || types[3] != "f32" || types[1] != types[2] {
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
        let a_n = if k16 { 4 } else { 2 };
        let b_n = if k16 { 2 } else { 1 };
        let d = regs_of(inst.operands.first(), 4, "D")?;
        let a = regs_of(inst.operands.get(1), a_n, "A")?;
        let b = regs_of(inst.operands.get(2), b_n, "B")?;
        let c = regs_of(inst.operands.get(3), 4, "C")?;

        let (lane, _g, t) = self.lane_parts();
        // Accumulators start from C (copied so D may alias C).
        let acc: Vec<String> = (0..4).map(|_| self.tmp(PtxType::F32)).collect();
        for (dst, src) in acc.iter().zip(&c) {
            self.emit("mov", &["f32"], vec![reg(dst), reg(src)]);
        }
        let row_base = self.tmp(PtxType::U32); // lane & ~3
        self.emit("and", &["b32"], vec![reg(&row_base), reg(&lane), imm(!3i128 & 0xffff_ffff)]);
        let col0 = self.tmp(PtxType::U32); // (2t) << 2
        let col1 = self.tmp(PtxType::U32); // (2t + 1) << 2
        self.emit("shl", &["b32"], vec![reg(&col0), reg(&t), imm(3)]);
        self.emit("add", &["u32"], vec![reg(&col1), reg(&col0), imm(4)]);

        let kpairs = if k16 { 8 } else { 4 };
        for kp in 0..kpairs {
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
                self.emit("fma", &["rn", "f32"], vec![reg(&accr), reg(x0), reg(y0), reg(&accr)]);
                self.emit("fma", &["rn", "f32"], vec![reg(&accr), reg(x1), reg(y1), reg(&accr)]);
            }
        }
        for (dst, src) in d.iter().zip(&acc) {
            self.emit("mov", &["f32"], vec![reg(dst), reg(src)]);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ptx::parse_ptx;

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
            cp.async.cg.shared.global [%r1], [%rd1], 16;
            cp.async.ca.shared.global [%r1+16], [%rd1+16], 8, %r2;
            cp.async.commit_group;
            cp.async.wait_group 0;
            ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%r3, %r4}, [%r1];
            ldmatrix.sync.aligned.m8n8.x1.trans.shared.b16 {%r5}, [%r1];
            mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f0,%f1,%f2,%f3}, {%r3,%r4,%r5,%r6}, {%r7,%r8}, {%f4,%f5,%f6,%f7};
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
        assert!(k.regs.iter().any(|r| r.prefix.starts_with("%__sm80_t")));
    }
}
