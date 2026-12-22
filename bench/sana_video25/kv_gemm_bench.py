"""Linear-attention state V K^T: (B, H, D, N) @ (B, H, N, D) -> (B, H, D, D), D=128, H=32. Variants vs fp64 truth.

N: 16128 (5 s, 1 GPU), 2016 (5 s, Ulysses 8), 46368 (15 s, 1 GPU), 5796 (15 s, Ulysses 8).
"""

import json
import statistics

import torch


def bench(fn, iters=50):
    for _ in range(5):
        fn()
    times = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    return statistics.median(times)


def main():
    res = {}
    g = torch.Generator("cuda").manual_seed(0)
    for n in (16128, 2016, 46368, 5796):
        v = torch.randn(1, 32, 128, n, device="cuda", dtype=torch.bfloat16, generator=g)
        k = torch.randn(1, 32, 128, n, device="cuda", dtype=torch.bfloat16, generator=g) * 0.05
        truth = torch.matmul(v.double(), k.double().transpose(-1, -2))

        def plain():
            return torch.matmul(v, k.transpose(-1, -2))

        def fp32_out():
            return torch.matmul(v.float(), k.float().transpose(-1, -2))

        def split(c):
            def fn():
                vc = v.unflatten(-1, (c, n // c)).transpose(2, 3)  # (B, H, c, D, n/c)
                kc = k.unflatten(-1, (c, n // c)).transpose(2, 3)
                part = torch.matmul(vc, kc.transpose(-1, -2), out_dtype=torch.float32) if hasattr(torch, "_dummy") \
                    else torch.bmm(vc.flatten(0, 2), kc.flatten(0, 2).transpose(-1, -2), out_dtype=torch.float32)
                return part.unflatten(0, (1, 32, c)).sum(2).to(torch.bfloat16)
            return fn

        def tokens_first():
            # (B, H, N, D)^T @ (B, H, N, D): same math with the token dim contiguous in the reduction
            vt, kt = v.transpose(-1, -2).contiguous(), k.transpose(-1, -2).contiguous()
            return torch.matmul(vt.transpose(-1, -2), kt)

        row = {}
        cands = {"plain_bf16": plain, "fp32_inputs": fp32_out, "tokens_first": tokens_first}
        for c in (4, 8, 16, 32):
            if n % c == 0:
                cands[f"splitK{c}_fp32acc"] = split(c)
        for name, fn in cands.items():
            try:
                out = fn()
                err = ((out.double() - truth).norm() / truth.norm()).item()
                row[name] = {"ms": bench(fn), "rel_vs_fp64": err}
            except Exception as error:  # noqa: BLE001
                row[name] = {"error": str(error)[:150]}
        res[n] = row
        print(n, json.dumps({k_: (round(v_["ms"], 3), f"{v_['rel_vs_fp64']:.2e}") if "ms" in v_ else v_["error"][:60]
                             for k_, v_ in row.items()}), flush=True)
    json.dump(res, open("/work/results/kv_gemm_bench.json", "w"), indent=1)


if __name__ == "__main__":
    main()
