"""The varlen-mask recompile test's block, compiled with Inductor: graphs per new prompt length."""
import sys
import torch
from torch._dynamo.utils import counters
sys.path.insert(0, "/work/xDiT-maskfix/tests/integration/accelerator/core/attention")
import test_varlen_mask_recompiles as t
from xfuser.core.attention import registry
from xfuser.core.attention.spec import AttentionBackendType

for name in ("AITER_BF16", "SDPA"):  # batch 1
    backend = AttentionBackendType[name]
    registry.get(backend).resolved()
    torch._dynamo.reset(); counters.clear()
    compiled = torch.compile(t._block(backend))
    g = torch.Generator(device="cuda").manual_seed(0)
    q = torch.randn(1, t.HEADS, t.QUERY_LEN, t.HEAD_DIM, device="cuda", dtype=torch.bfloat16, generator=g)
    k, v = (torch.randn(1, t.HEADS, t.KEY_LEN, t.HEAD_DIM, device="cuda", dtype=torch.bfloat16, generator=g) for _ in range(2))
    seen = []
    for i, n in enumerate(t.WARMUP_LENGTHS + t.NEW_LENGTHS):
        with torch.no_grad():
            compiled(q, k, v, t._mask(1, (n,)))
        seen.append(counters["stats"]["unique_graphs"])
    print(name, "graphs after each length", list(zip(t.WARMUP_LENGTHS + t.NEW_LENGTHS, seen)), flush=True)
