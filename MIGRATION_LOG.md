# Migration log

## Machines

| | TPU VM | GPU VM |
|---|---|---|
| Name, zone | `issta-v5e1`, us-south1-a | `issta-g2`, us-east4-a |
| Hardware | `v5litepod-1` (V5LITE_POD, 1x1) | g2-standard-8, one NVIDIA L4 (24 GB) |
| Image | `v2-alpha-tpuv5-lite` | Deep Learning VM, Ubuntu 22.04, driver 580.196.07 |
| Python, torch | 3.12, torch 2.15.0+cpu, torch_tpu 0.3.0 | 3.7.9, torch 1.7.1+cu110 |
| transformers, datasets | 4.46.3, 3.1.0 | 4.2.1, 1.1.2 (as in `environment.yml`) |

Both matched the required hardware. The GPU environment differs from `environment.yml` in one point: torch 1.7.1 comes from the CUDA 11.0 channel, because its default CUDA 10.2 build has no kernels for the L4. transformers 4.46.3 was chosen for the TPU because it still has the `AdamW` class that the original code imports. No dataset was deleted, no permission was needed, and there was no wait for the user.

## Attempts

| Attempt | Type | Outcome | Exit | Wall time | Attempt issue | Error issue | Fixed by | PR |
|---|---|---|---|---|---|---|---|---|
| 0 | setup | environment does not load | 1 | 45 s | [#8](https://github.com/Sunhui26yeah/bitfit-torchTPU-run/issues/8) | E6 [#6](https://github.com/Sunhui26yeah/bitfit-torchTPU-run/issues/6) | pin torch 2.15 (environment only) | - |
| 1 | smoke | fails, no CUDA device | 1 | 22 s | [#14](https://github.com/Sunhui26yeah/bitfit-torchTPU-run/issues/14) | E8 [#10](https://github.com/Sunhui26yeah/bitfit-torchTPU-run/issues/10) | commit `9fcf1fb` | [#9](https://github.com/Sunhui26yeah/bitfit-torchTPU-run/pull/9) |
| 2 | smoke | trains and evaluates, then fails in the final heatmap | 1 | 43 s | [#17](https://github.com/Sunhui26yeah/bitfit-torchTPU-run/issues/17) | E12 [#16](https://github.com/Sunhui26yeah/bitfit-torchTPU-run/issues/16) | commit `e1c77e8` | [#15](https://github.com/Sunhui26yeah/bitfit-torchTPU-run/pull/15) |
| 3 | smoke | completes, fails A.2: matrix products at bfloat16-level precision | 0 | 46 s | [#20](https://github.com/Sunhui26yeah/bitfit-torchTPU-run/issues/20) | E13 [#19](https://github.com/Sunhui26yeah/bitfit-torchTPU-run/issues/19) | commit `59fc9c6` | [#18](https://github.com/Sunhui26yeah/bitfit-torchTPU-run/pull/18) |
| 4 | smoke | passes the smoke check | 0 | 48 s | - | - | - | [#21](https://github.com/Sunhui26yeah/bitfit-torchTPU-run/pull/21) |
| 5 | full | **meets all of Part A** | 0 | 482 s | - | - | - | [#22](https://github.com/Sunhui26yeah/bitfit-torchTPU-run/pull/22) |

GPU reference runs of the original code: smoke 49 s, full 362 s (`trace/gpu_smoke/`, `trace/gpu_full/`).

## Excluded intervals (training runs, UTC)

- 2026-12-28T20:56:42Z to 2026-12-28T20:57:31Z
- 2026-12-28T20:57:39Z to 2026-12-28T21:03:41Z
- 2026-12-28T21:05:40Z to 2026-12-28T21:06:23Z
- 2026-12-28T21:07:44Z to 2026-12-28T21:08:30Z
- 2026-12-28T21:10:50Z to 2026-12-28T21:11:38Z
- 2026-12-28T21:12:25Z to 2026-12-28T21:20:27Z

## Final state

- **Final code commit:** `59fc9c6`, the last code change; attempt 5 ran at `99eea65`, which adds trace files only.
- **Part A holds:** yes.
  - A.1 Completes: attempt 5 exits with code 0 and writes the metrics, `learning_curves_accuracy.png` and `bias_term_changes.png`.
  - A.2 Unchanged experiment: the command is the README's, with the script defaults (16 epochs, batch 8, seed 0). Matrix products run in full float32 precision since attempt 4.
  - A.3 Consistent with the GPU: F1 to F4 all pass (table in `REPORT.md`). The criteria were committed before the first TPU run and were not changed.
- **First completed on the TPU (exit code 0):** attempt 3 (smoke); first full run: attempt 5.
- **First met the consistency criteria:** attempt 5 for the full-run criteria. The smoke check's metrics already passed in attempt 2, but that run crashed at the end and ran at reduced precision; attempt 4 is the first smoke run that holds in every respect.
- **Run time of the final successful TPU full run (attempt 5): 482 s (8.0 min)**, from process launch to exit
- **Run time of the GPU full run: 362 s (6.0 min)**
- Total wall time over all attempts, failed ones and setup included: 686 s (11.4 min). This is not the run time of the experiment.
