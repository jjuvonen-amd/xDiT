"""Bare all_to_all_single at the payload one Ulysses q/k/v exchange of Ideogram 4.6 moves.

torchrun --nproc_per_node N a2a_bench.py [--seq 16459]
Per rank: 3 (q, k, v) x 18 heads x seq/N rows x 256 bf16, as the combined exchange sends.
"""

import argparse
import os

import torch
import torch.distributed as dist

parser = argparse.ArgumentParser()
parser.add_argument("--seq", type=int, default=16459)
parser.add_argument("--iters", type=int, default=20)
args = parser.parse_args()

rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
torch.cuda.set_device(rank)
dist.init_process_group("nccl")
rows = -(-args.seq // world)
numel = 3 * 18 * rows * 256
numel -= numel % world
x = torch.randn(numel, device="cuda", dtype=torch.bfloat16)
y = torch.empty_like(x)
for _ in range(3):
    dist.all_to_all_single(y, x)
torch.cuda.synchronize()
dist.barrier()
start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
start.record()
for _ in range(args.iters):
    dist.all_to_all_single(y, x)
end.record()
end.synchronize()
ms = start.elapsed_time(end) / args.iters
sent = x.numel() * 2 * (world - 1) / world
if rank == 0:
    print(f"world {world}: {x.numel() * 2 / 2**20:.1f} MiB per rank, {ms:.3f} ms, {sent / ms / 1e6:.1f} GB/s sent per rank")
dist.destroy_process_group()
