#!/usr/bin/env python3
"""Exercise PyTorch with cuDNN enabled. Use --bench-only --save FILE on ROCm."""
import argparse
import copy
import gc
import itertools
import json
import os
from pathlib import Path
import statistics
import time

import torch as t
import torch.nn.functional as F

DTYPES = [t.float32, t.float16, t.bfloat16]
ERROR = {t.float32: 3e-5, t.float16: 0.003, t.bfloat16: 0.025}
worst = {}


def compare(label, gpu, ref, dtype):
    actual = gpu.cpu().double()
    eps = ERROR[dtype]
    t.testing.assert_close(actual, ref, atol=eps, rtol=eps, msg=lambda m: f"{label} {dtype} {m}")
    key = str(dtype)
    worst[key] = max(worst.get(key, 0), (actual - ref).abs().max().item())


def conv_case(rank, transposed, dtype, idx):
    # Include grouped, multiplier depthwise, pointwise and im2col paths.
    c, k, groups = [(4, 8, 1), (4, 6, 2), (3, 3, 3), (3, 6, 3),
                    (4, 16, 1), (4, 5, 1)][idx % 6]
    kernel = 1 if idx % 6 == 0 else 2 + (idx // 6 + idx) % 2
    step = 1 + (idx // 3) % 2
    dilation = 1 + (idx // 7) % 2
    pad = kernel // 2 if idx % 4 else 0
    size = [5 + (idx + j) % 4 for j in range(rank)]
    shape = [2 if idx % 5 == 0 else 1, c, *size]
    filt = [c, k // groups] if transposed else [k, c // groups]
    x = t.randn(shape).to(dtype)
    w = (t.randn(*filt, *([kernel] * rank)) * 0.125).to(dtype)
    if rank > 1 and (idx // 6) % 2:
        fmt = t.channels_last if rank == 2 else t.channels_last_3d
        x, w = [a.contiguous(memory_format=fmt) for a in (x, w)]
    fn = getattr(F, f"conv{'_transpose' if transposed else ''}{rank}d")
    opts = dict(stride=step, padding=pad, groups=groups, dilation=dilation)
    if transposed:
        opts["output_padding"] = step - 1
    grad = idx % 4 == 0 or idx % 6 in (0, 4) or idx == 5
    cpu = [v.double().requires_grad_(grad) for v in (x, w)]
    dev = [v.cuda().requires_grad_(grad) for v in (x, w)]
    ref, got = fn(*cpu, **opts), fn(*dev, **opts)
    compare("output", got, ref, dtype)
    if grad:
        dy = (t.randn(ref.shape) * 0.125).to(dtype)
        ref.backward(dy.double())
        got.backward(dy.cuda())
        for a, b in zip(dev, cpu):
            compare("gradient", a.grad, b.grad, dtype)


def convolutions(types):
    total = 0
    for rank, transposed, dtype in itertools.product(range(1, 4), [False, True], types):
        for idx in range(108 // len(types)):
            try:
                conv_case(rank, transposed, dtype, idx)
            except Exception:
                print("failed conv", rank, transposed, dtype, idx, flush=True)
                raise
            total += 1
        print("conv", rank, transposed, dtype, total, flush=True)
    for dtype in types:
        x, w, z, b = [t.randn(s).to(dtype) for s in
                      [(2, 4, 7, 6), (8, 4, 3, 3), (2, 8, 7, 6), (8,)]]
        for alpha in (0., 0.25):
            ref = F.relu(F.conv2d(x.double(), w.double(), b.double(), padding=1)
                         + alpha * z.double())
            got = t.cudnn_convolution_add_relu(x.cuda(), w.cuda(), z.cuda(), alpha,
                                               b.cuda(), [1, 1], [1, 1], [1, 1], 1)
            compare("fused", got, ref, dtype)
    print(total, "convolutions plus fused", worst, flush=True)


def blocks():
    # Too large for one im2col buffer, so the products run over blocks of rows.
    # A weight gradient sums 294912 products. Compare relative to the whole tensor.
    def close(label, gpu, ref):
        error = ((gpu.cpu().double() - ref).norm() / ref.norm()).item()
        print("blocks", label, dtype, last, f"relative L2 {error:.1e}", flush=True)
        assert error < ERROR[dtype]

    for dtype, last in itertools.product(DTYPES[:2], [False, True]):
        x = t.randn(2, 128, 384, 384).to(dtype)
        w = (t.randn(16, 128, 3, 3) * 0.02).to(dtype)
        if last:
            x, w = [a.contiguous(memory_format=t.channels_last) for a in (x, w)]
        cpu = [v.double().requires_grad_() for v in (x, w)]
        dev = [v.cuda().requires_grad_() for v in (x, w)]
        ref, got = [F.conv2d(*v, padding=1) for v in (cpu, dev)]
        close("output", got, ref)
        dy = (t.randn(ref.shape) * 0.01).to(dtype)
        ref.backward(dy.double())
        got.backward(dy.cuda())
        for a, b in zip(dev, cpu):
            close("gradient", a.grad, b.grad)


def normalization():
    # BF16 inputs use the native path, FP16 inputs keep FP32 statistics.
    shapes = [(3, 5, 7), (2, 6, 5, 9), (2, 3, 4, 5, 6), (4, 1, 1, 3), (2, 65, 48, 33)]
    total = 0
    for shape, dtype, last, train, affine, momentum in itertools.product(
            shapes, DTYPES[:2], [False, True], [False, True], [False, True], [0.1, None]):
        if last and len(shape) < 4:
            continue
        rank = len(shape) - 2
        net = getattr(t.nn, f"BatchNorm{rank}d")(shape[1], affine=affine, momentum=momentum)
        ref_net = copy.deepcopy(net).double().train(train)
        net = net.cuda().train(train)
        x = (t.randn(shape) * 2 + 3).to(dtype)
        if last:
            x = x.contiguous(memory_format=[t.channels_last, t.channels_last_3d][rank - 2])
        a, b = x.double().requires_grad_(), x.cuda().requires_grad_()
        dy = (t.randn(shape) * 0.125).to(dtype)
        for _ in range(2):
            ref, got = ref_net(a), net(b)
            ref.backward(dy.double())
            got.backward(dy.cuda())
        label = f"batch norm {shape} {last} {train} {affine} {momentum}"
        compare(label, got, ref, dtype)
        compare(label + " input gradient", b.grad, a.grad, dtype)
        for (name, u), v in zip(net.state_dict().items(), ref_net.state_dict().values()):
            compare(f"{label} {name}", u, v.double(), dtype)
        for u, v in zip(net.parameters(), ref_net.parameters()):
            t.testing.assert_close(u.grad.cpu().double(), v.grad, atol=0.01, rtol=ERROR[dtype])
        total += 1
    print(total, "batch norm cases", worst, flush=True)


@t.no_grad()
def recurrent(types):
    cases = itertools.product(["LSTM", "GRU", "projection"], [1, 2],
                              [False, True], [False, True], [False, True], [False, True])
    for idx, (kind, layers, bi, first, packed, bias) in enumerate(cases):
        dtype = types[(idx + idx // 32) % len(types)]
        proj = 3 if kind == "projection" else 0
        cls = t.nn.GRU if kind == "GRU" else t.nn.LSTM
        kw = {"proj_size": proj} if proj else {}
        net = cls(5, 8, layers, bidirectional=bi, batch_first=first,
                  bias=bias, **kw).eval().to(dtype)
        x = t.randn(3, 6, 5).to(dtype)
        if not first:
            x = x.transpose(0, 1).contiguous()
        if packed:
            x = t.nn.utils.rnn.pack_padded_sequence(x, [6, 4, 1], batch_first=first)
        state_shape = (layers * (2 if bi else 1), 3)
        h = t.randn(*state_shape, proj or 8).to(dtype)
        c = t.randn(*state_shape, 8).to(dtype)

        def run(module, convert):
            state = convert(h) if kind == "GRU" else (convert(h), convert(c))
            y, final = module(convert(x), state)
            return [y.data if packed else y, *([final] if kind == "GRU" else final)]

        try:
            ref = run(net.double(), lambda a: a.double())
            got = run(net.to(dtype).cuda(), lambda a: a.cuda())
            for a, b in zip(got, ref):
                compare("RNN", a, b, dtype)
        except Exception:
            print("failed RNN", idx, kind, layers, bi, first, packed, bias, dtype)
            raise
    print(idx + 1, "RNN cases", worst, flush=True)


def attention():
    for causal in (False, True):
        q, k, v = [t.randn(1, 16, 2, 64).half().transpose(1, 2) for _ in range(3)]
        ref = F.scaled_dot_product_attention(q.double(), k.double(), v.double(), is_causal=causal)
        gpu = [a.cuda() for a in (q, k, v)]
        print("SDPA backend", t._fused_sdp_choice(*gpu, is_causal=causal), flush=True)
        got = F.scaled_dot_product_attention(*gpu, is_causal=causal)
        compare("SDPA", got, ref, t.float16)


def streams():
    # Explicit cuDNN entry points also exercise cases ATen can route internally.
    pending = []
    for groups, stream in [(1, t.cuda.Stream()), (4, t.cuda.Stream())]:
        with t.cuda.stream(stream):
            x = t.randn(2, 4, 9, 10)
            w = t.randn(16, 4 // groups, 3, 2)
            ref = F.conv2d(x.double(), w.double(), padding=(1, 0), stride=(2, 1),
                           dilation=(1, 2), groups=groups)
            got = t.cudnn_convolution(x.cuda(), w.cuda(), [1, 0], [2, 1], [1, 2],
                                      groups, False, True, False)
            pending.append((stream, got, ref))
    for stream, got, ref in pending:
        stream.synchronize()
        compare("stream", got, ref, t.float32)
    print("two streams passed", flush=True)


def leaks():
    def memory():
        gc.collect()
        t.cuda.synchronize()
        rss = int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        return t.cuda.mem_get_info()[0], rss

    x = t.empty(1, 4, 8, device="cuda")
    w = t.empty(4, 4, 3, device="cuda")
    net = t.nn.GRU(8, 4).eval().cuda()
    with t.no_grad():
        for count in (100, 1000):
            for _ in range(count):
                F.conv1d(x, w)
                net(x)
            free, rss = memory()
            if count == 100:
                start = free, rss
    changes = start[0] - free, rss - start[1]
    print("VRAM and RSS growth in bytes", changes, flush=True)
    assert changes[0] <= 1 << 20 and changes[1] <= 8 << 20


def median_us(fn):
    for _ in range(5):
        fn()
    t.cuda.synchronize()
    samples = []
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(20):
            fn()
        t.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 50000)
    return statistics.median(samples)


@t.no_grad()
def benchmark(args):
    times = {}
    base = json.loads(args.baseline.read_text()) if args.baseline else {}
    failed = []
    for key in ["1x1", "3x3", "conv1d", "lstm"]:
        if key == "lstm":
            x = t.randn(32, 4, 128).cuda()
            net = t.nn.LSTM(128, 128).eval().cuda()
            fn = lambda: net(x)
        elif key == "conv1d":
            x, w = t.randn(1, 1, 16000).cuda(), t.randn(512, 1, 10).cuda()
            fn = lambda: F.conv1d(x, w, stride=5)
        else:
            k = int(key[0])
            x, w = t.randn(1, 64, 64, 64).cuda(), t.randn(64, 64, k, k).cuda()
            fn = lambda: F.conv2d(x, w, padding=k // 2)
        times[key] = median_us(fn)
        if t.version.hip:
            print(key, times[key], "us")
            continue
        with t.backends.cudnn.flags(enabled=False):
            off = median_us(fn)
        ratio = times[key] / base[key] if base else None
        print(key, "us", times[key], "disabled", off, "ratio to ROCm", ratio, flush=True)
        if times[key] > 1.1 * off:
            failed.append(key)
    if args.save:
        args.save.write_text(json.dumps(times, indent=2))
    return failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--bench-only", action="store_true")
    parser.add_argument("--mock", action="store_true", help="skip performance measurements")
    parser.add_argument("--no-bf16", action="store_true")
    args = parser.parse_args()
    t.set_num_threads(1)
    t.manual_seed(931)
    t.backends.cudnn.enabled = True
    assert t.cuda.is_available()
    if not t.version.hip:
        assert t.backends.cudnn.version() >= 92600
    if expected := os.getenv("AMDA_COMPAT_EXPECT"):
        assert str(Path(expected).resolve()) in Path("/proc/self/maps").read_text()
    print(t.__version__, t.cuda.get_device_name(), t.backends.cudnn.enabled, flush=True)
    if args.mock and args.baseline:
        parser.error("--baseline requires a hardware run")
    if not args.bench_only:
        types = DTYPES[:2] if args.no_bf16 else DTYPES
        convolutions(types)
        worst.clear()
        normalization()
        worst.clear()
        recurrent(types)
        attention()
        leaks()
    if not args.mock:
        if not args.bench_only:
            blocks()
        slow = benchmark(args)
    if not args.bench_only:
        # The first torch.cuda.Stream creates 32 hardware queues. On cards with
        # fewer of them this slows down every later launch, so it runs last.
        streams()
    if not args.mock and slow:
        raise SystemExit(f"slower than without cuDNN: {slow}")
