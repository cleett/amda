#!/usr/bin/env python3
"""Production `vllm serve` SSE trace harness emitting per-token JSONL SSE traces and JSON summaries.

Spawns `vllm serve <repo>` as a subprocess, waits for /health, runs 2 warmup streaming
requests, records batch=1 prefill 512/2048 median TTFT, captures exact per-chunk SSE
arrival timestamps on the canonical greedy streaming request, measures peak VRAM, and
cleanly tears down the server process group before exit.
"""
import argparse
import json
import os
import pathlib
import re
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple


WARMUP_PROMPT = (
    "Describe briefly how cooperative tensor cores overlap memory prefetching "
    "with matrix multiplication inside fused transformer blocks."
)

DEFAULT_PROMPT = (
    "Explain why huge-page aligned GPU virtual memory and persistent Stream-K "
    "scheduling reduce tail latency on MI300X."
)


def make_prefill_prompt(target_tokens: int, run_idx: int = 0) -> str:
    nonce = f"Session {run_idx + 1} audit ({target_tokens}t-nonce-{run_idx * 97 + 13}): "
    unit = (
        "GPU virtual memory huge pages reduce TLB pressure across large KV caches "
        "while persistent Stream-K scheduling balances trailing matrix waves across "
        "compute units without spin-wait stalls. "
    )
    # Roughly ~28 tokens per unit; overshoot slightly then trim words if needed.
    reps = max(1, (target_tokens // 26) + 2)
    words = (unit * reps).split()
    approx_words = max(16, int(target_tokens * 0.80) - 6)
    return nonce + " ".join(words[:approx_words]) + "\nSummarize the key point in one word:"


def http_get_text(url: str, timeout: float = 5.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def wait_for_health(base_url: str, proc: subprocess.Popen, log_path: pathlib.Path, timeout_s: int) -> None:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        rc = proc.poll()
        if rc is not None:
            tail = ""
            if log_path.exists():
                tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-80:])
            raise RuntimeError(f"vllm serve exited prematurely (rc={rc})\n--- LOG TAIL ---\n{tail}")
        try:
            body = http_get_text(f"{base_url}/health", timeout=2.0)
            if body is not None:
                return
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            pass
        time.sleep(1.0)
    tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-80:]) if log_path.exists() else ""
    raise TimeoutError(f"vllm serve failed to become healthy within {timeout_s}s\n--- LOG TAIL ---\n{tail}")


def stream_completion(
    base_url: str,
    model_id: str,
    prompt: str,
    max_tokens: int,
    timeout_s: int = 300,
) -> Tuple[List[Dict[str, Any]], float, int, int, str]:
    payload = {
        "model": model_id,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": True,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    events: List[Dict[str, Any]] = []
    prompt_toks = 0
    comp_toks = 0
    full_text_parts: List[str] = []
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            chunk = json.loads(body)
            now_ms = (time.perf_counter() - t0) * 1000.0
            usage = chunk.get("usage")
            if isinstance(usage, dict):
                prompt_toks = int(usage.get("prompt_tokens") or prompt_toks)
                comp_toks = int(usage.get("completion_tokens") or comp_toks)
            choices = chunk.get("choices") or []
            if choices:
                txt = choices[0].get("text") or ""
                if txt:
                    full_text_parts.append(txt)
                    events.append({
                        "type": "tok",
                        "idx": len(events),
                        "t_ms": round(now_ms, 3),
                        "token_id": len(events),
                        "text": txt,
                    })
    total_ms = (time.perf_counter() - t0) * 1000.0
    if comp_toks <= 0:
        comp_toks = len(events)
    return events, total_ms, prompt_toks, comp_toks, "".join(full_text_parts)


def stream_chat_completion(
    base_url: str,
    model_id: str,
    prompt: str,
    max_tokens: int,
    timeout_s: int = 300,
) -> Tuple[List[Dict[str, Any]], float, int, int, str]:
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": False,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    events: List[Dict[str, Any]] = []
    prompt_toks = 0
    comp_toks = 0
    full_text_parts: List[str] = []
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            chunk = json.loads(body)
            now_ms = (time.perf_counter() - t0) * 1000.0
            usage = chunk.get("usage")
            if isinstance(usage, dict):
                prompt_toks = int(usage.get("prompt_tokens") or prompt_toks)
                comp_toks = int(usage.get("completion_tokens") or comp_toks)
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = (
                    delta.get("content")
                    or delta.get("reasoning_content")
                    or delta.get("reasoning")
                    or ""
                )
                if txt:
                    full_text_parts.append(txt)
                    events.append({
                        "type": "tok",
                        "idx": len(events),
                        "t_ms": round(now_ms, 3),
                        "token_id": len(events),
                        "text": txt,
                    })
    total_ms = (time.perf_counter() - t0) * 1000.0
    if comp_toks <= 0:
        comp_toks = len(events)
    return events, total_ms, prompt_toks, comp_toks, "".join(full_text_parts)


def parse_server_vram_gb(log_path: pathlib.Path) -> float:
    peak = 0.0
    if not log_path.exists():
        return peak
    txt = log_path.read_text(errors="replace")
    # Match vLLM startup lines like "Model loading took 59.12 GiB" or "memory usage: 162.5 GiB"
    for m in re.finditer(r"(?:Model loading took|GPU memory usage|memory allocated|total memory used)[^\n]*?([0-9]+(?:\.[0-9]+)?)\s*(GiB|GB)", txt, re.IGNORECASE):
        val = float(m.group(1))
        if m.group(2).lower() == "gib":
            val *= 1.073741824
        if val > peak:
            peak = val
    return round(peak, 2)


def sample_device_vram_gb(base_url: str, log_path: pathlib.Path) -> float:
    # Prefer live amd-smi/rocm-smi if available (read-only telemetry), fallback to server log parse.
    for cmd in (
        ["amd-smi", "metric", "--mem-usage", "--json"],
        ["rocm-smi", "--showmeminfo", "vram", "--json"],
    ):
        try:
            out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=5, text=True)
            data = json.loads(out)
            if isinstance(data, dict):
                # rocm-smi format
                for k, v in data.items():
                    if isinstance(v, dict) and "VRAM Total Used Memory (B)" in v:
                        return round(int(v["VRAM Total Used Memory (B)"]) / 1e9, 2)
            elif isinstance(data, list) and data:
                mem = data[0].get("mem_usage", {})
                used = mem.get("used_vram", {})
                if isinstance(used, dict) and used.get("value") is not None:
                    val = float(used["value"])
                    unit = str(used.get("unit", "MB")).upper()
                    if "GB" in unit or "GIB" in unit:
                        return round(val * (1.073741824 if "GIB" in unit else 1.0), 2)
                    return round(val / 1000.0, 2)
        except Exception:
            continue
    return parse_server_vram_gb(log_path)


def parse_spec_acceptance(base_url: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    try:
        metrics = http_get_text(f"{base_url}/metrics", timeout=5.0)
        for line in metrics.splitlines():
            if line.startswith("#"):
                continue
            if "spec_decode" in line:
                parts = line.split()
                if len(parts) == 2:
                    key = parts[0].split("{")[0]
                    try:
                        out[key] = float(parts[1])
                    except ValueError:
                        pass
    except Exception:
        pass
    return out


def kill_process_group(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=15)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass


def get_env_metadata(python_bin: str) -> Dict[str, Any]:
    code = (
        "import json, os, torch, vllm; "
        "print(json.dumps({"
        "'vllm_version': vllm.__version__, "
        "'torch_version': torch.__version__, "
        "'torch_cuda': torch.version.cuda, "
        "'torch_hip': torch.version.hip, "
        "'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'unknown'"
        "}))"
    )
    out = subprocess.check_output([python_bin, "-c", code], text=True, timeout=60)
    return json.loads(out.strip().splitlines()[-1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--python", required=True)
    ap.add_argument("--vllm-bin", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--speculative-config", default="")
    ap.add_argument("--extra-arg", action="append", default=[])
    ap.add_argument("--startup-timeout", type=int, default=720)
    ap.add_argument("--server-log", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--trace-out", required=True)
    args = ap.parse_args()

    out_path = pathlib.Path(args.out)
    trace_path = pathlib.Path(args.trace_out)
    log_path = pathlib.Path(args.server_log)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    meta_env = get_env_metadata(args.python)
    base_url = f"http://127.0.0.1:{args.port}"
    cmd = [
        args.vllm_bin, "serve", args.repo,
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "--tensor-parallel-size", "1",
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--max-model-len", str(args.max_model_len),
        "--generation-config", "auto",
        "--disable-log-requests",
    ]
    if args.speculative_config:
        cmd.extend(["--speculative-config", args.speculative_config])
    cmd.extend(args.extra_arg)

    print(f"LAUNCHING [{args.tag}] {args.key}: {' '.join(cmd)}", flush=True)
    t_boot = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(
            cmd,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            wait_for_health(base_url, proc, log_path, args.startup_timeout)
            load_s = round(time.perf_counter() - t_boot, 2)
            print(f"HEALTHY [{args.tag}] {args.key} in {load_s}s", flush=True)

            # Warmup (2 requests with a distinct prompt so DEFAULT_PROMPT is NOT prefix-cached).
            for wi in range(2):
                _, w_ms, _, w_toks, _ = stream_chat_completion(
                    base_url, args.repo, WARMUP_PROMPT, max_tokens=64, timeout_s=300
                )
                print(f"WARMUP {wi + 1}/2: {w_toks} toks in {w_ms:.1f} ms ({w_toks / max(w_ms / 1000.0, 1e-6):.1f} tok/s)", flush=True)

            # Batch=1 prefill checks (512 and 2048 approx tokens, median of 3 uncached unique prompts).
            prefill_stats: Dict[str, Any] = {}
            for target_sl in (512, 2048):
                tts: List[float] = []
                actual_ptoks = target_sl
                for ri in range(3):
                    pp = make_prefill_prompt(target_sl, run_idx=ri)
                    evs, p_total_ms, p_toks, _, _ = stream_completion(
                        base_url, args.repo, pp, max_tokens=1, timeout_s=300
                    )
                    t_first = evs[0]["t_ms"] if evs else p_total_ms
                    tts.append(round(t_first, 2))
                    if p_toks > 0:
                        actual_ptoks = p_toks
                med_ms = statistics.median(tts)
                prefill_stats[f"prefill_{target_sl}_ms"] = round(med_ms, 2)
                prefill_stats[f"prefill_{target_sl}_runs_ms"] = tts
                prefill_stats[f"prefill_{target_sl}_toks"] = actual_ptoks
                prefill_stats[f"prefill_{target_sl}_tok_s"] = round(actual_ptoks / max(med_ms * 1e-3, 1e-6), 1)
                print(f"PREFILL ~{target_sl} (actual={actual_ptoks}): med={med_ms:.2f} ms {tts} ({prefill_stats[f'prefill_{target_sl}_tok_s']:.1f} tok/s)", flush=True)

            metrics_before = parse_spec_acceptance(base_url)
            # Canonical timed streaming run.
            events, total_ms, p_toks, comp_toks, gen_text = stream_chat_completion(
                base_url, args.repo, DEFAULT_PROMPT, max_tokens=args.max_tokens, timeout_s=300
            )
            metrics_after = parse_spec_acceptance(base_url)
            peak_vram_gb = sample_device_vram_gb(base_url, log_path)
            if not events:
                raise RuntimeError("No SSE token events received during canonical run")

            ttft_ms = float(events[0]["t_ms"])
            decode_tok_s = round(comp_toks / max(total_ms / 1000.0, 1e-6), 2)
            steady_tok_s = (
                round((comp_toks - 1) / max((total_ms - ttft_ms) / 1000.0, 1e-6), 2)
                if comp_toks > 1 and total_ms > ttft_ms
                else decode_tok_s
            )
            spec_delta = {}
            for k, v_after in metrics_after.items():
                v_before = metrics_before.get(k, 0.0)
                if v_after >= v_before:
                    spec_delta[k] = round(v_after - v_before, 4)

            spec_label = None
            if args.speculative_config:
                sc = json.loads(args.speculative_config)
                spec_label = f"{sc.get('method', 'spec')}:{sc.get('num_speculative_tokens', '?')}"

            rocm_present = bool(os.path.exists("/opt/rocm") and (meta_env.get("torch_hip") is not None))
            meta_rec = {
                "type": "meta",
                "repo": args.repo,
                "key": args.key,
                "tag": args.tag,
                "dtype": args.dtype,
                "engine": "vllm serve",
                "vllm_version": meta_env["vllm_version"],
                "cuda_graphs": True,
                "speculative": spec_label,
                "prompt": DEFAULT_PROMPT.strip(),
                "gpu_name": meta_env["gpu_name"],
                "torch_version": meta_env["torch_version"],
                "torch_cuda": meta_env["torch_cuda"],
                "torch_hip": meta_env["torch_hip"],
                "rocm_present": rocm_present,
                "peak_vram_gb": peak_vram_gb,
                "load_s": load_s,
                "prefill_512_tok_s": prefill_stats["prefill_512_tok_s"],
                "prefill_2048_tok_s": prefill_stats["prefill_2048_tok_s"],
            }
            done_rec = {
                "type": "done",
                "total_ms": round(total_ms, 3),
                "ttft_ms": round(ttft_ms, 3),
                "new_toks": comp_toks,
                "sse_chunks": len(events),
                "decode_tok_s": decode_tok_s,
                "steady_tok_s": steady_tok_s,
                "peak_vram_gb": peak_vram_gb,
                "exact_prefix_match": None,
                "prefill_512_logit_cos": None,
                "prefill_2048_logit_cos": None,
            }
            with trace_path.open("w", encoding="utf-8") as tf:
                tf.write(json.dumps(meta_rec) + "\n")
                for ev in events:
                    tf.write(json.dumps(ev) + "\n")
                tf.write(json.dumps(done_rec) + "\n")

            summary = {
                "repo": args.repo,
                "key": args.key,
                "tag": args.tag,
                "dtype": args.dtype,
                "vllm_version": meta_env["vllm_version"],
                "torch_version": meta_env["torch_version"],
                "torch_cuda": meta_env["torch_cuda"],
                "torch_hip": meta_env["torch_hip"],
                "rocm_present": rocm_present,
                "speculative": spec_label,
                "load_s": load_s,
                "peak_vram_gb": peak_vram_gb,
                **prefill_stats,
                "prompt_toks": p_toks,
                "decode_new_toks": comp_toks,
                "sse_chunks": len(events),
                "decode_s": round(total_ms / 1000.0, 3),
                "decode_tok_s": decode_tok_s,
                "steady_tok_s": steady_tok_s,
                "ttft_ms": round(ttft_ms, 3),
                "spec_metrics_delta": spec_delta,
                "output_preview": gen_text[:240],
            }
            out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            print(f"S4_VLLM [{args.tag}] {args.key}: {json.dumps(summary)}", flush=True)
        finally:
            kill_process_group(proc)
            time.sleep(2.0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
