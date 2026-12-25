"""Observe one isolated, single-rank run of the unmodified BASE entry point."""

import json
import os
from pathlib import Path
import random
import runpy
import signal
import sys


def main():
    import numpy as np
    import torch

    root = Path(os.environ["NANOCHAT_BASE_DIR"])
    seed = int(os.environ["VALIDATION_SEED"])
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if sys.argv[1:2] == ["--pytest"]:
        import pytest
        raise SystemExit(pytest.main(sys.argv[2:]))
    cuda = "--device-type=cuda" in sys.argv
    limit = os.environ.get("NANOCHAT_VALIDATION_VRAM_GIB")
    if cuda and limit and float(limit) > 0:
        capacity = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(float(limit) * 2**30 / capacity, 1.0))

    from nanochat.gpt import GPT
    from nanochat.optim import MuonAdamW
    from nanochat.run_identity import RunRecorder

    forward, update, log = GPT.forward, MuonAdamW.step, RunRecorder.log
    batches, committed = [], []
    progress = dict(pid=os.getpid(), resumed_from=None, updates=[])

    def capture_forward(self, *args, **kwargs):
        if self.training and torch.is_grad_enabled() and len(args) >= 2:
            # The loader reuses storage, so snapshot before calling into the model.
            batches.append(tuple(t.detach().cpu().clone() for t in
                                 (args[0], args[1], kwargs["document_ids"])))
        return forward(self, *args, **kwargs)

    def capture_update(self, *args, **kwargs):
        params = [p for group in self.param_groups for p in group["params"]]
        before = [p.detach().cpu().clone() for p in params]
        grads = [None if p.grad is None else p.grad.detach().cpu().clone() for p in params]
        result = update(self, *args, **kwargs)
        deltas = [p.detach().cpu().double() - old.double() for p, old in zip(params, before, strict=True)]
        committed.append({"grads": grads, "deltas": deltas})
        return result

    def capture_event(self, event, *, step=None, **fields):
        result = log(self, event, step=step, **fields)
        if event == "resumed":
            progress["resumed_from"] = fields["source_checkpoint"]
        if event == "finished":
            progress.update(status=fields["status"], run_id=self.run_id, attempt_id=self.attempt_id,
                            peak_cuda_bytes=torch.cuda.max_memory_allocated() if cuda else None)
            with (root / f"process-{step}.json").open("x", encoding="utf8") as stream:
                json.dump(progress, stream, allow_nan=False)
        if event != "update":
            return result
        if len(committed) != 1 or not batches:
            raise RuntimeError("An update must correspond to exactly one observed optimizer step")
        info = {key: fields[key] for key in (
            "loss_nats_sum", "loss_per_target", "valid_targets", "lr_multiplier",
            "learning_rates", "fp16_overflows", "nominal_tokens",
        )}
        # Draw in every generator so omissions from the resume snapshot are observable.
        draws = [random.random(), float(np.random.random()), torch.rand(()).item()]
        if cuda:
            draws.append(torch.rand((), device="cuda").item())
        with (root / f"observed-{step}.pt").open("xb") as stream:
            torch.save(dict(committed.pop(), step=step, batches=batches, rng_draws=draws,
                            **info), stream)
        batches.clear()
        progress["updates"].append(step)
        print(json.dumps({"step": step, "pid": os.getpid(), **info}, allow_nan=False), flush=True)
        if step == 2 and os.environ.get("VALIDATION_STOP_AFTER_TWO") == "1":
            os.kill(os.getpid(), signal.SIGTERM)
        return result

    GPT.forward, MuonAdamW.step, RunRecorder.log = capture_forward, capture_update, capture_event
    sys.argv[0] = "scripts.base_train"
    runpy.run_module("scripts.base_train", run_name="__main__")


if __name__ == "__main__":
    main()
