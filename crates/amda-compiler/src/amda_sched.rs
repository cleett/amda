//! Conservative intra-basic-block CDNA MFMA assembly peephole scheduler.
//!
//! Operates strictly inside `.text` basic blocks emitted by `llc -filetype=asm` on CDNA targets
//! (`gfx90a`, `gfx942`, `gfx950`) when `llvm-mc` is available (`AMDA_DISABLE_ASM_SCHED=1` opts out):
//! - **Pass A**: Hoists `ds_read_b64` / `ds_read_b128` over up to 4 immediately preceding
//!   VGPR-independent `v_mfma_*` instructions to overlap LDS latency with matrix ops.
//! - **Pass B**: Relaxes exact `s_waitcnt lgkmcnt(0)` to `lgkmcnt(K)` (`1 <= K <= 14`) using FIFO
//!   tracking when only `ds_read_*` instructions are in flight and a subsequent `lgkmcnt` wait
//!   drains remaining reads in the same basic block.
//! - **Pass C**: Wraps maximal wait/barrier-free sub-ranges containing `>= 4` `v_mfma_*`
//!   instructions in `s_setprio 1` / `s_setprio 0` (skipping basic blocks that already use
//!   `s_setprio`).

use std::collections::VecDeque;

/// Counters reported by [`optimize_cdna_mfma_asm`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SchedStats {
    pub hoisted_ds_reads: usize,
    pub relaxed_lgkmcnt: usize,
    pub setprio_regions: usize,
}

/// Applies conservative intra-BB scheduling peepholes to CDNA AMDGPU assembly text.
pub fn optimize_cdna_mfma_asm(asm: &str) -> (String, SchedStats) {
    let mut stats = SchedStats::default();
    let had_trailing_nl = asm.ends_with('\n');
    let mut out_lines: Vec<String> = Vec::with_capacity(asm.lines().count() + 16);
    let mut bb_lines: Vec<String> = Vec::new();
    let mut in_text = false;

    let flush_bb = |bb: &mut Vec<String>, out: &mut Vec<String>, st: &mut SchedStats| {
        if bb.is_empty() {
            return;
        }
        let optimized = optimize_basic_block(std::mem::take(bb), st);
        out.extend(optimized);
    };

    for raw in asm.lines() {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            flush_bb(&mut bb_lines, &mut out_lines, &mut stats);
            out_lines.push(raw.to_owned());
            continue;
        }
        if is_comment_line(trimmed) {
            // Comments do not alter control flow, but keep them outside rewritten sub-ranges if
            // they could carry metadata markers.
            flush_bb(&mut bb_lines, &mut out_lines, &mut stats);
            out_lines.push(raw.to_owned());
            continue;
        }
        if trimmed.starts_with('.') {
            flush_bb(&mut bb_lines, &mut out_lines, &mut stats);
            if let Some(next_in_text) = update_section_state(trimmed) {
                in_text = next_in_text;
            }
            out_lines.push(raw.to_owned());
            continue;
        }
        if trimmed.ends_with(':') {
            flush_bb(&mut bb_lines, &mut out_lines, &mut stats);
            out_lines.push(raw.to_owned());
            continue;
        }
        if !in_text {
            out_lines.push(raw.to_owned());
            continue;
        }

        bb_lines.push(raw.to_owned());
        if is_bb_terminator(trimmed) {
            flush_bb(&mut bb_lines, &mut out_lines, &mut stats);
        }
    }
    flush_bb(&mut bb_lines, &mut out_lines, &mut stats);

    let mut out = out_lines.join("\n");
    if had_trailing_nl {
        out.push('\n');
    }
    (out, stats)
}

fn is_comment_line(trimmed: &str) -> bool {
    trimmed.starts_with(';') || trimmed.starts_with("//") || trimmed.starts_with('#')
}

fn update_section_state(directive: &str) -> Option<bool> {
    let mut parts = directive.split_whitespace();
    let head = parts.next()?;
    match head {
        ".text" => Some(true),
        ".rodata" | ".data" | ".bss" => Some(false),
        ".section" => {
            let sec = parts.next()?.trim_matches('"').trim_end_matches(',');
            let sec_name = sec.trim_matches('"');
            let is_text = sec_name == ".text" || sec_name.starts_with(".text.");
            Some(is_text)
        }
        _ if head.starts_with(".AMDGPU") || head.starts_with(".amdhsa") || head.starts_with(".note") => {
            Some(false)
        }
        _ => None,
    }
}

fn split_mnemonic_and_ops(line: &str) -> (&str, &str) {
    let trimmed = line.trim();
    let trimmed = match trimmed.find("//") {
        Some(idx) => trimmed[..idx].trim(),
        None => trimmed,
    };
    let trimmed = match trimmed.find(';') {
        Some(idx) => trimmed[..idx].trim(),
        None => trimmed,
    };
    if let Some(pos) = trimmed.find(|c: char| c.is_ascii_whitespace()) {
        (&trimmed[..pos], trimmed[pos..].trim())
    } else {
        (trimmed, "")
    }
}

fn is_branch_or_barrier(mnem: &str) -> bool {
    mnem == "s_barrier"
        || mnem == "s_endpgm"
        || mnem == "s_trap"
        || mnem == "s_branch"
        || mnem.starts_with("s_cbranch")
        || mnem.starts_with("s_setpc")
        || mnem.starts_with("s_swappc")
        || mnem.starts_with("s_call")
}

fn is_bb_terminator(trimmed: &str) -> bool {
    let (mnem, _) = split_mnemonic_and_ops(trimmed);
    is_branch_or_barrier(mnem)
}

fn split_operands(ops: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (i, ch) in ops.char_indices() {
        match ch {
            '[' => depth += 1,
            ']' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                let tok = ops[start..i].trim();
                if !tok.is_empty() {
                    out.push(tok);
                }
                start = i + 1;
            }
            _ => {}
        }
    }
    let tail = ops[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

fn parse_vgpr_token(tok: &str) -> Option<Vec<u32>> {
    let t = tok.trim();
    let rest = t.strip_prefix('v')?;
    if let Some(inner) = rest.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        let (lo_s, hi_s) = inner.split_once(':')?;
        let lo = lo_s.parse::<u32>().ok()?;
        let hi = hi_s.parse::<u32>().ok()?;
        if lo > hi || hi - lo > 32 {
            return None;
        }
        Some((lo..=hi).collect())
    } else if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
        Some(vec![rest.parse::<u32>().ok()?])
    } else {
        None
    }
}

fn parse_ds_read_b64_b128(line: &str) -> Option<(Vec<u32>, Vec<u32>)> {
    let (mnem, ops_str) = split_mnemonic_and_ops(line);
    if mnem != "ds_read_b64" && mnem != "ds_read_b128" {
        return None;
    }
    let ops = split_operands(ops_str);
    if ops.len() < 2 {
        return None;
    }
    let dst = parse_vgpr_token(ops[0])?;
    let mut addr_tok = ops[1];
    // Handle inline modifiers separated by whitespace after the address operand, e.g. `v1 offset:16`.
    if let Some(ws) = addr_tok.find(|c: char| c.is_ascii_whitespace()) {
        let tail = addr_tok[ws..].trim();
        addr_tok = &addr_tok[..ws];
        if !tail
            .split_whitespace()
            .all(|m| m.starts_with("offset:") || m == "gds")
        {
            return None;
        }
    }
    let addr = parse_vgpr_token(addr_tok)?;
    for extra in &ops[2..] {
        if !extra
            .split_whitespace()
            .all(|m| m.starts_with("offset:") || m == "gds")
        {
            return None;
        }
    }
    Some((dst, addr))
}

fn parse_any_ds_read_dst(line: &str) -> Option<Vec<u32>> {
    let (mnem, ops_str) = split_mnemonic_and_ops(line);
    if !mnem.starts_with("ds_read_") || mnem.contains("addtid") {
        return None;
    }
    let ops = split_operands(ops_str);
    let dst = ops.first()?;
    parse_vgpr_token(dst)
}

fn collect_vgprs_in_operands(ops_str: &str) -> (Vec<u32>, bool) {
    let mut regs = Vec::new();
    for raw_op in split_operands(ops_str) {
        for piece in raw_op.split_whitespace() {
            let p = piece.trim_matches(|c| c == '-' || c == '|');
            if p.is_empty()
                || p.starts_with("offset:")
                || p.starts_with("op_sel")
                || p.starts_with("cbsz:")
                || p.starts_with("abid:")
                || p.starts_with("blgp:")
                || p.starts_with("neg")
                || p.starts_with("abs")
                || p.starts_with("clamp")
                || p.starts_with("mul:")
                || p.starts_with("div:")
                || matches!(
                    p,
                    "gds" | "glc" | "slc" | "dlc" | "nt" | "off" | "scc" | "vcc" | "exec" | "null"
                        | "m0"
                )
            {
                continue;
            }
            if p.starts_with('a')
                && p[1..].starts_with(|c: char| c.is_ascii_digit() || c == '[')
            {
                continue;
            }
            if p.starts_with('s')
                && p[1..].starts_with(|c: char| c.is_ascii_digit() || c == '[')
            {
                continue;
            }
            if p.starts_with('v')
                && p[1..].starts_with(|c: char| c.is_ascii_digit() || c == '[')
            {
                match parse_vgpr_token(p) {
                    Some(parsed) => regs.extend(parsed),
                    None => return (regs, false),
                }
                continue;
            }
            if p.starts_with(|c: char| c.is_ascii_digit())
                || p.starts_with("0x")
                || p.starts_with("0X")
                || p.starts_with("exec_")
                || p.starts_with("vcc_")
                || p == "flat_scratch"
                || p.starts_with("flat_scratch_")
                || p.starts_with("tma")
            {
                continue;
            }
            // Unknown token: fail closed so we never reorder/relax past an unrecognized operand.
            return (regs, false);
        }
    }
    (regs, true)
}

fn regs_overlap(a: &[u32], b: &[u32]) -> bool {
    a.iter().any(|r| b.contains(r))
}

fn is_lgkm_queue_non_read(mnem: &str) -> bool {
    (mnem.starts_with("ds_") && !mnem.starts_with("ds_read_"))
        || mnem.starts_with("s_load_")
        || mnem.starts_with("s_buffer_load_")
        || mnem.starts_with("s_store_")
        || mnem.starts_with("s_buffer_store_")
        || mnem.starts_with("s_dcache_")
        || mnem.starts_with("flat_")
        || mnem.starts_with("s_sendmsg")
        || mnem == "s_memtime"
        || mnem == "s_memrealtime"
        || mnem.starts_with("s_atc_probe")
}

fn extract_lgkmcnt(ops_str: &str) -> Option<u32> {
    let idx = ops_str.find("lgkmcnt(")?;
    let rest = &ops_str[idx + "lgkmcnt(".len()..];
    let end = rest.find(')')?;
    rest[..end].trim().parse::<u32>().ok()
}

fn replace_lgkmcnt_zero(line: &str, keep: u32) -> Option<String> {
    let needle = "lgkmcnt(0)";
    let pos = line.find(needle)?;
    let after = pos + needle.len();
    let mut out = String::with_capacity(line.len() + 2);
    out.push_str(&line[..pos]);
    out.push_str(&format!("lgkmcnt({keep})"));
    out.push_str(&line[after..]);
    Some(out)
}

fn optimize_basic_block(mut lines: Vec<String>, stats: &mut SchedStats) -> Vec<String> {
    // Pass A: hoist ds_read_b64/b128 over up to 4 immediately preceding independent v_mfma_* ops.
    let mut i = 0usize;
    while i < lines.len() {
        if let Some((dst_regs, addr_regs)) = parse_ds_read_b64_b128(&lines[i]) {
            let mut target = i;
            let mut j = i;
            let mut scanned = 0usize;
            while j > 0 && scanned < 4 {
                let (pmnem, pops) = split_mnemonic_and_ops(&lines[j - 1]);
                if !pmnem.starts_with("v_mfma_") {
                    break;
                }
                let (mfma_vgprs, ok) = collect_vgprs_in_operands(pops);
                if !ok || regs_overlap(&mfma_vgprs, &dst_regs) || regs_overlap(&mfma_vgprs, &addr_regs)
                {
                    break;
                }
                target = j - 1;
                j -= 1;
                scanned += 1;
            }
            if target < i {
                let ds_line = lines.remove(i);
                lines.insert(target, ds_line);
                stats.hoisted_ds_reads += 1;
            }
        }
        i += 1;
    }

    // Pass B: exact FIFO s_waitcnt lgkmcnt(0) -> lgkmcnt(K) relaxation when a later lgkmcnt wait
    // exists in the same basic block.
    let mut in_flight_ds: VecDeque<Vec<u32>> = VecDeque::new();
    let mut tracked = true;
    for idx in 0..lines.len() {
        let (mnem, ops_str) = split_mnemonic_and_ops(&lines[idx]);
        if mnem.starts_with("ds_read_") {
            if tracked {
                if let Some(dst) = parse_any_ds_read_dst(&lines[idx]) {
                    in_flight_ds.push_back(dst);
                } else {
                    tracked = false;
                    in_flight_ds.clear();
                }
            }
            continue;
        }
        if is_lgkm_queue_non_read(mnem) {
            tracked = false;
            in_flight_ds.clear();
            continue;
        }
        if mnem != "s_waitcnt" {
            continue;
        }
        let Some(wait_k) = extract_lgkmcnt(ops_str) else {
            continue;
        };
        if wait_k > 0 {
            if tracked {
                while in_flight_ds.len() > wait_k as usize {
                    in_flight_ds.pop_front();
                }
            }
            continue;
        }
        // wait_k == 0
        if tracked && !in_flight_ds.is_empty() {
            let mut has_next_lgkm_wait = false;
            let mut forward_used: Vec<u32> = Vec::new();
            let mut forward_ok = true;
            for later in &lines[idx + 1..] {
                let (lmnem, lops) = split_mnemonic_and_ops(later);
                if lmnem == "s_waitcnt" && extract_lgkmcnt(lops) == Some(0) {
                    has_next_lgkm_wait = true;
                    break;
                }
                if is_branch_or_barrier(lmnem) || is_lgkm_queue_non_read(lmnem) {
                    break;
                }
                let (regs, ok) = collect_vgprs_in_operands(lops);
                if !ok {
                    forward_ok = false;
                    break;
                }
                forward_used.extend(regs);
            }
            if has_next_lgkm_wait && forward_ok {
                let mut newest_used: Option<usize> = None;
                for (q_idx, dst_regs) in in_flight_ds.iter().enumerate() {
                    if regs_overlap(dst_regs, &forward_used) {
                        newest_used = Some(q_idx);
                    }
                }
                let keep = match newest_used {
                    Some(q_idx) => (in_flight_ds.len() - 1) - q_idx,
                    None => in_flight_ds.len().min(14),
                };
                if (1..=14).contains(&keep) {
                    if let Some(rewritten) = replace_lgkmcnt_zero(&lines[idx], keep as u32) {
                        lines[idx] = rewritten;
                        let drained = in_flight_ds.len().saturating_sub(keep);
                        for _ in 0..drained {
                            in_flight_ds.pop_front();
                        }
                        stats.relaxed_lgkmcnt += 1;
                        continue;
                    }
                }
            }
        }
        in_flight_ds.clear();
        tracked = true;
    }

    // Pass C: wrap wait/barrier-free sub-ranges with >= 4 v_mfma_* ops in s_setprio 1/0.
    let has_setprio = lines
        .iter()
        .any(|l| split_mnemonic_and_ops(l).0 == "s_setprio");
    if has_setprio {
        return lines;
    }

    let mut out = Vec::with_capacity(lines.len() + 4);
    let mut start = 0usize;
    while start < lines.len() {
        let mut end = start;
        while end < lines.len() {
            let (mnem, _) = split_mnemonic_and_ops(&lines[end]);
            if mnem == "s_waitcnt" || is_branch_or_barrier(mnem) {
                break;
            }
            end += 1;
        }
        let seg = &lines[start..end];
        let mut first_mfma: Option<usize> = None;
        let mut last_mfma: Option<usize> = None;
        let mut mfma_count = 0usize;
        for (off, line) in seg.iter().enumerate() {
            if split_mnemonic_and_ops(line).0.starts_with("v_mfma_") {
                if first_mfma.is_none() {
                    first_mfma = Some(off);
                }
                last_mfma = Some(off);
                mfma_count += 1;
            }
        }
        if let (Some(f), Some(l)) = (first_mfma, last_mfma) {
            if mfma_count >= 4 {
                out.extend_from_slice(&seg[..f]);
                out.push("\ts_setprio 1".to_owned());
                out.extend_from_slice(&seg[f..=l]);
                out.push("\ts_setprio 0".to_owned());
                out.extend_from_slice(&seg[l + 1..]);
                stats.setprio_regions += 1;
            } else {
                out.extend_from_slice(seg);
            }
        } else {
            out.extend_from_slice(seg);
        }
        if end < lines.len() {
            out.push(lines[end].clone());
            start = end + 1;
        } else {
            break;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pass_a_hoists_independent_ds_read_and_respects_conflicts() {
        let asm = "\
\t.text
k:
\tv_mfma_f32_16x16x16_f16 a[0:3], v[0:1], v[2:3], a[0:3]
\tv_mfma_f32_16x16x16_f16 a[4:7], v[0:1], v[4:5], a[4:7]
\tds_read_b128 v[8:11], v12 offset:64
\tv_mfma_f32_16x16x16_f16 a[8:11], v[8:9], v[2:3], a[8:11]
\tds_read_b64 v[14:15], v8 offset:16
\ts_endpgm
";
        let (out, stats) = optimize_cdna_mfma_asm(asm);
        assert_eq!(stats.hoisted_ds_reads, 1);
        let ds_pos = out.find("ds_read_b128 v[8:11]").unwrap();
        let m0_pos = out.find("v_mfma_f32_16x16x16_f16 a[0:3]").unwrap();
        let ds64_pos = out.find("ds_read_b64 v[14:15], v8").unwrap();
        let m8_pos = out.find("v_mfma_f32_16x16x16_f16 a[8:11]").unwrap();
        assert!(ds_pos < m0_pos, "independent ds_read_b128 must hoist before MFMA burst");
        assert!(ds64_pos > m8_pos, "ds_read_b64 must stay after conflicting MFMA");
    }

    #[test]
    fn pass_b_relaxes_lgkmcnt_fifo_and_fails_closed() {
        let asm = "\
\t.text
k:
\tds_read_b64 v[0:1], v10
\tds_read_b64 v[2:3], v11
\ts_waitcnt vmcnt(1) lgkmcnt(0)
\tv_add_f32_e32 v4, v0, v1
\ts_waitcnt lgkmcnt(0)
\tv_add_f32_e32 v5, v2, v3
\ts_endpgm
";
        let (out, stats) = optimize_cdna_mfma_asm(asm);
        assert_eq!(stats.relaxed_lgkmcnt, 1);
        assert!(out.contains("s_waitcnt vmcnt(1) lgkmcnt(1)"));
        assert!(out.contains("\ts_waitcnt lgkmcnt(0)\n"));

        // Must NOT relax when ds_write or s_load invalidated FIFO tracking or no later wait exists.
        let unsafe_asm = "\
\t.text
k2:
\tds_write_b64 v10, v[0:1]
\tds_read_b64 v[2:3], v11
\ts_waitcnt lgkmcnt(0)
\tv_add_f32_e32 v4, v2, v3
\ts_waitcnt lgkmcnt(0)
\ts_barrier
\tds_read_b64 v[6:7], v12
\ts_waitcnt lgkmcnt(0)
\tv_add_f32_e32 v8, v6, v7
\ts_endpgm
";
        let (out2, stats2) = optimize_cdna_mfma_asm(unsafe_asm);
        assert_eq!(stats2.relaxed_lgkmcnt, 0);
        assert!(!out2.contains("lgkmcnt(1)"));
    }

    #[test]
    fn pass_c_wraps_four_plus_mfmas_and_skips_short_or_existing_setprio() {
        let asm = "\
\t.text
k:
\tv_mfma_f32_16x16x16_f16 a[0:3], v[0:1], v[2:3], a[0:3]
\tv_mfma_f32_16x16x16_f16 a[4:7], v[0:1], v[2:3], a[4:7]
\tv_mfma_f32_16x16x16_f16 a[8:11], v[0:1], v[2:3], a[8:11]
\tv_mfma_f32_16x16x16_f16 a[12:15], v[0:1], v[2:3], a[12:15]
\ts_waitcnt lgkmcnt(0)
\tv_mfma_f32_16x16x16_f16 a[0:3], v[0:1], v[2:3], a[0:3]
\tv_mfma_f32_16x16x16_f16 a[4:7], v[0:1], v[2:3], a[4:7]
\tv_mfma_f32_16x16x16_f16 a[8:11], v[0:1], v[2:3], a[8:11]
\ts_endpgm
.rodata
\t.p2align 6
";
        let (out, stats) = optimize_cdna_mfma_asm(asm);
        assert_eq!(stats.setprio_regions, 1);
        assert_eq!(out.matches("s_setprio 1").count(), 1);
        assert_eq!(out.matches("s_setprio 0").count(), 1);

        let existing = "\
\t.text
k2:
\ts_setprio 2
\tv_mfma_f32_16x16x16_f16 a[0:3], v[0:1], v[2:3], a[0:3]
\tv_mfma_f32_16x16x16_f16 a[4:7], v[0:1], v[2:3], a[4:7]
\tv_mfma_f32_16x16x16_f16 a[8:11], v[0:1], v[2:3], a[8:11]
\tv_mfma_f32_16x16x16_f16 a[12:15], v[0:1], v[2:3], a[12:15]
\ts_setprio 0
\ts_endpgm
";
        let (_, stats2) = optimize_cdna_mfma_asm(existing);
        assert_eq!(stats2.setprio_regions, 0);
    }
}
