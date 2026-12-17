"""Load as xdit does, then profile a 2-step pipeline call through the runner's _run_pipe."""
import sys, time
import torch
from xfuser.config.args import FlexibleArgumentParser, xFuserArgs
from xfuser.runner import xFuserModelRunner

argv = sys.argv[1:]
parser = FlexibleArgumentParser()
args = vars(xFuserArgs.add_runner_args(parser).parse_args(argv))
runner = xFuserModelRunner(args)
input_args = runner.preprocess_args(args)
runner.initialize(input_args)
model = runner.model
ia = dict(input_args)
ia["num_inference_steps"] = 2
with torch.inference_mode():
    torch.cuda.synchronize(); t0 = time.time()
    model._run_pipe(ia)
    torch.cuda.synchronize(); print(f"unprofiled 2-step call: {time.time()-t0:.1f}s, peak {torch.cuda.max_memory_allocated()/1e9:.1f} GB", flush=True)
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
        model._run_pipe(ia)
        torch.cuda.synchronize()
print(prof.key_averages(group_by_input_shape=True).table(sort_by="cuda_time_total", row_limit=25, max_name_column_width=60, max_shapes_column_width=80), flush=True)
