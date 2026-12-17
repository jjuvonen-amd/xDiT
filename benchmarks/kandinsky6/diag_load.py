"""Load a Kandinsky 6 model exactly as xdit does, then report transformer dtypes and the time of one denoising call.

  python diag_load.py --model Kandinsky-6.0-Pro --dump /work/ref/pro_odd [extra xdit flags...]
"""

import collections
import sys
import time

import torch

from xfuser.config.args import FlexibleArgumentParser, xFuserArgs
from xfuser.runner import xFuserModelRunner


def main():
    argv = sys.argv[1:]
    dump = argv[argv.index("--dump") + 1]
    del argv[argv.index("--dump") : argv.index("--dump") + 2]
    parser = FlexibleArgumentParser()
    args = vars(xFuserArgs.add_runner_args(parser).parse_args(argv + ["--prompt", "x"]))
    runner = xFuserModelRunner(args)
    input_args = runner.preprocess_args(args)
    runner.initialize(input_args)
    pipe = runner.model.pipe
    tr = pipe.transformer
    dtypes = collections.Counter()
    for name, p in tr.named_parameters():
        dtypes[(str(p.dtype), str(p.device))] += p.numel()
    print("transformer params by (dtype, device):", {k: f"{v / 1e9:.2f}B" for k, v in dtypes.items()}, flush=True)
    for name in ("text_encoder", "text_encoder_2", "vae", "audio_vae", "vocoder"):
        m = getattr(pipe, name, None)
        if m is not None:
            p = next(m.parameters())
            print(f"{name}: {p.dtype} {p.device}", flush=True)
    print(f"cuda allocated {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)
    print("attention backend:", runner.model.engine_config.runtime_config.__dict__.get("attention_backend"), flush=True)

    call = torch.load(f"{dump}/calls.pt")[0]
    device = next(tr.parameters()).device
    kw = {k: (v.to(device) if isinstance(v, torch.Tensor) else tuple(t.to(device) for t in v) if isinstance(v, tuple) else v)
          for k, v in call.items() if k != "out"}
    kw["return_dict"] = False
    for i in range(3):
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.inference_mode():
            out = tr(**kw)
        torch.cuda.synchronize()
        print(f"call {i}: {time.time() - t0:.2f} s, rel vs dump "
              f"{[((o.float() - d.to(device).float()).norm() / d.float().norm()).item() for o, d in zip(out, call['out'])]}",
              flush=True)


if __name__ == "__main__":
    main()
