"""Probe: with K6_DUMP=<dir>, record Kandinsky 6 transformer calls and decoder inputs inside an xdit run (rank 0)."""
import os

if os.environ.get("K6_DUMP"):
    import torch

    def _patch():
        from diffusers import Kandinsky6TI2VAPipeline

        orig_call = Kandinsky6TI2VAPipeline.__call__

        def call(self, *args, **kwargs):
            rank = int(os.environ.get("RANK", 0))
            calls, dec = [], {}
            tr = self.transformer
            orig_fwd = tr.forward

            def fwd(*a, **kw):
                out = orig_fwd(*a, **kw)
                cpu = lambda x: x.detach().cpu() if isinstance(x, torch.Tensor) else x  # noqa: E731
                rec = {k: (tuple(cpu(t) for t in v) if isinstance(v, tuple) else cpu(v)) for k, v in kw.items()}
                rec["out"] = tuple(cpu(o) for o in out)
                calls.append(rec)
                return out

            orig_vdec, orig_adec, orig_voc = self.vae.decode, self.audio_vae.decode, self.vocoder.forward

            def vdec(z, *a, **kw):
                dec["video_latents"] = z.detach().cpu()
                out = orig_vdec(z, *a, **kw)
                dec["video_decoded"] = out[0].detach().cpu()
                return out

            def adec(z, *a, **kw):
                dec["audio_latents"] = z.detach().cpu()
                out = orig_adec(z, *a, **kw)
                dec["mel"] = out[0].detach().cpu()
                return out

            def voc(*a, **kw):
                out = orig_voc(*a, **kw)
                dec["wave"] = out[0].detach().cpu()
                return out

            tr.forward, self.vae.decode, self.audio_vae.decode, self.vocoder.forward = fwd, vdec, adec, voc
            try:
                result = orig_call(self, *args, **kwargs)
            finally:
                tr.forward, self.vae.decode, self.audio_vae.decode, self.vocoder.forward = (
                    orig_fwd, orig_vdec, orig_adec, orig_voc)
            if rank == 0:
                d = os.environ["K6_DUMP"]
                os.makedirs(d, exist_ok=True)
                torch.save(calls, f"{d}/calls.pt")
                torch.save(dec, f"{d}/decode.pt")
            return result

        Kandinsky6TI2VAPipeline.__call__ = call

    import builtins
    _orig_import = builtins.__import__
    _done = [False]

    def _imp(name, *a, **kw):
        mod = _orig_import(name, *a, **kw)
        fromlist = a[2] if len(a) > 2 else kw.get("fromlist")
        if not _done[0] and name == "diffusers" and fromlist and "Kandinsky6TI2VAPipeline" in fromlist:
            _done[0] = True
            _patch()
        return mod

    builtins.__import__ = _imp
