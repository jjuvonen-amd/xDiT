"""Load as xdit does; time _run_pipe at 2, 20, 2 steps back to back (per-step seconds)."""
import sys, time
import torch
from xfuser.config.args import FlexibleArgumentParser, xFuserArgs
from xfuser.runner import xFuserModelRunner

parser = FlexibleArgumentParser()
args = vars(xFuserArgs.add_runner_args(parser).parse_args(sys.argv[1:]))
runner = xFuserModelRunner(args)
input_args = runner.preprocess_args(args)
runner.initialize(input_args)
with torch.inference_mode():
    for steps in (2, 2, 20, 2):
        ia = dict(input_args, num_inference_steps=steps)
        torch.cuda.synchronize(); t0 = time.time()
        runner.model._run_pipe(ia)
        torch.cuda.synchronize(); dt = time.time() - t0
        print(f"{steps:2d} steps: {dt:7.1f} s total, {dt/steps:6.2f} s/step (incl. encode+decode)", flush=True)
