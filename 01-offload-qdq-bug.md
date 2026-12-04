# Finding: weight fake-quant silently skipped for CPU-offloaded modules

Reported as [vllm-project/compressed-tensors#985](https://github.com/vllm-project/compressed-tensors/issues/985); fix proposed in
[#1001](https://github.com/vllm-project/compressed-tensors/pull/1001). Plain-language walkthrough: [02, Steps 8–9](02-quantization-from-scratch.md).

## Symptom
Experiment 01: Qwen2.5-0.5B W4A16 RTN, evaluated in memory right after `oneshot` on M1 (MPS):
PPL 16.52 = baseline exactly, identical greedy sample. Saved checkpoint does contain packed int4 weights.

## Root cause
- After `oneshot`, modules are left offloaded: `module._parameters` is a `CPUCache` with onload_device = mps
  (on a GPU box: cuda). Every `module.weight` access onloads a *new* tensor.
- `compressed_tensors/quantization/lifecycle/forward.py` `quantized_forward`:
  `weight = self.weight` (copy A) → fake-quant → `patch_attr(weight, "data", qdq)` on copy A →
  `self.__class__.forward(self, input)` reads `self.weight` again → copy B = original weights. QDQ lost.
- Same model with onload_device=cpu works (send_tensors(copy=False) returns the same tensor).

## Evidence (tiny Qwen3 model, local repro scripts)
| setup | weight QDQ applied? | max logit diff vs original |
|---|---|---|
| after oneshot, CPUCache onload=mps | no (14/14 lost) | 6e-7 |
| same, set_onload_device(cpu) | yes | 0.169 |
| after dispatch_model() (DeviceCache) | yes | 0.169 |
| dispatch_model with too little GPU memory (CPUCache) | no (14/14 lost) | — |
| forward inside `disable_offloading()` | yes (14/14 used) | — |
- W8A8: only activation quant shows up; weight quant lost the same way.
- GPTQ unaffected in memory (writes QDQ weights in place). Saved checkpoints unaffected.
- No weight QDQ observed during calibration in the tested paths, so calibration looks unaffected.

## Impact
In-memory eval/generation after `oneshot` without `dispatch_model`, or with partial CPU offload (large models),
silently measures unquantized weights → optimistic quality numbers. No error or warning.

## Candidate fix
Wrap the body of `quantized_forward` in `disable_offloading()` so repeated access hits the onload cache.
To check before a PR: nesting safety (does an inner context exit release an outer context's onloads?),
perf, DiskCache, embedding path. Existing upstream: not reported (searched both repos).
Upstream main forward.py still has the pattern (checked on compressed-tensors 0ccb6a997).

## Fix verified
Fix on branch `fix-offloaded-weight-qdq` (now #1001): `quantized_forward` body inside `disable_offloading()`.
- Red/green: `tests/test_quantization/lifecycle/test_forward.py` on M1 — main 28 failed / fix 26 failed. The 26 are
  hardware-only and identical in both (CUDA/Triton tests not skipped because `requires_gpu` counts MPS via
  `torch.accelerator.device_count()`; FP8 has no MPS dtype). The 2 extra on main are the new test's cases
  `[accelerator-cpu]` and `[cpu-disk]` → the test fails on the bug and passes with the fix. DiskCache covered.
- Real model, Experiment 01 re-run in memory after `oneshot` (fp32 eval, MPS):

  | scheme | PPL before fix | PPL after fix |
  |---|---|---|
  | baseline | 16.52 | 16.52 (unaffected) |
  | w8a8-rtn | 16.98 (activation quant only) | 16.99 |
  | w4a16-rtn | 16.52 (= baseline) | 21.72 |
  | w4a16-gptq | 18.18 | 18.18 (unaffected, QDQ written in place) |

  w4a16-rtn samples now differ from baseline; re-run gave identical PPL (deterministic).
- Takeaway: impact scales with weight-quant error. At int8 the bug hid +0.02 PPL; at int4 it hid +5.2 (31%), and it
  flipped the RTN-vs-GPTQ conclusion.
- Side finding: `requires_gpu` in `tests/testing_utils.py` treats MPS as a GPU, so CUDA-only tests fail on Macs
  instead of skipping. Possible small separate PR.
