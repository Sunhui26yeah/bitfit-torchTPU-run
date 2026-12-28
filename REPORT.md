# BitFit on a TPU v5e with TorchTPU

**The migration succeeded.** The BitFit experiment on RTE runs on one TPU v5e chip and agrees with a GPU run of the original code on all four criteria. It took 6 attempts (0 to 5) and 3 code changes, all in `glue_evaluator.py`.

- **Run time of the final successful TPU full run (attempt 5): 482 s (8.0 min)**, from process launch to exit
- **Run time of the GPU full run: 362 s (6.0 min)**

## Experiment

BitFit (all bias terms) with BERT-base on GLUE RTE: Table 2 of the paper, 72.3 ± 0.9 validation accuracy. It uses the README command: 16 epochs, batch 8, AdamW at 1e-3, seed 0, float32. The choice is explained in `SELECTION.md`.

## TPU against GPU (full runs)

| Metric | TPU | GPU | Difference | Threshold | Pass |
|---|---|---|---|---|---|
| F1 best validation accuracy (%) | 71.12 | 71.84 | 0.722 | 2.5 | yes |
| F2 mean validation accuracy, last 5 epochs (%) | 69.17 | 69.96 | 0.7942 | 2.5 | yes |
| F3 epoch-mean training loss (values: mean over epochs; difference: mean absolute difference) | 0.5076 | 0.5061 | 0.0112 | 0.05 | yes |
| F4 trainable parameters | 104450 | 104450 | 0 | 0 | yes |

**Why these thresholds.** Validation accuracy is the metric of Table 2, where this cell has a standard deviation of 0.9 points over 5 seeds. The difference of two independent runs has a standard deviation of 0.9 × √2 = 1.27 points, and two of those are about 2.5. The loss threshold is about 7% of the starting loss (ln 2) and is my own choice, because the paper gives no loss values. The parameter count is deterministic. The criteria were committed before the first TPU run.

**Limits of the comparison.** It uses one seed per device and a validation set of 277 examples, so it shows agreement within seed noise, not equality. Validation accuracy also swings from epoch to epoch: the TPU run dips to 60.7% at epoch 10 and is back at 68.6% one epoch later, while its training loss keeps falling smoothly. The largest dip in the GPU run is 3.6 points. Best-epoch accuracy is 0.5 (GPU) and 1.2 (TPU) points below the paper's five-seed mean.

See `curves.pdf` for training loss, training accuracy and validation accuracy per epoch.

## Attempts

| Attempt | Type | Outcome | Exit | Wall time | Attempt issue | Error issue | Fixed by | PR |
|---|---|---|---|---|---|---|---|---|
| 0 | setup | environment does not load | 1 | 45 s | [#8](https://github.com/Sunhui26yeah/bitfit-torchTPU-run/issues/8) | E6 [#6](https://github.com/Sunhui26yeah/bitfit-torchTPU-run/issues/6) | pin torch 2.15 (environment only) | - |
| 1 | smoke | fails, no CUDA device | 1 | 22 s | [#14](https://github.com/Sunhui26yeah/bitfit-torchTPU-run/issues/14) | E8 [#10](https://github.com/Sunhui26yeah/bitfit-torchTPU-run/issues/10) | commit `9fcf1fb` | [#9](https://github.com/Sunhui26yeah/bitfit-torchTPU-run/pull/9) |
| 2 | smoke | trains and evaluates, then fails in the final heatmap | 1 | 43 s | [#17](https://github.com/Sunhui26yeah/bitfit-torchTPU-run/issues/17) | E12 [#16](https://github.com/Sunhui26yeah/bitfit-torchTPU-run/issues/16) | commit `e1c77e8` | [#15](https://github.com/Sunhui26yeah/bitfit-torchTPU-run/pull/15) |
| 3 | smoke | completes, fails A.2: matrix products at bfloat16-level precision | 0 | 46 s | [#20](https://github.com/Sunhui26yeah/bitfit-torchTPU-run/issues/20) | E13 [#19](https://github.com/Sunhui26yeah/bitfit-torchTPU-run/issues/19) | commit `59fc9c6` | [#18](https://github.com/Sunhui26yeah/bitfit-torchTPU-run/pull/18) |
| 4 | smoke | passes the smoke check | 0 | 48 s | - | - | - | [#21](https://github.com/Sunhui26yeah/bitfit-torchTPU-run/pull/21) |
| 5 | full | **meets all of Part A** | 0 | 482 s | - | - | - | [#22](https://github.com/Sunhui26yeah/bitfit-torchTPU-run/pull/22) |

## Code changes

| Commit | Change | Trigger |
|---|---|---|
| `9fcf1fb` | `--gpu-device` selects CUDA if present, otherwise the TPU; `.cuda()` became `.to(device)` | "Invalid device, must be cuda device" (attempt 1) |
| `e1c77e8` | the heatmap reads `Tick.label1` instead of the removed alias `Tick.label` | `AttributeError` in matplotlib 3.11 (attempt 2) |
| `59fc9c6` | `torch.set_float32_matmul_precision('highest')` on the TPU | silent: found by a probe after attempt 3 |

In total 19 lines were added and 9 deleted in one original file, with no new code files (`final_vs_original.diff`).

**The silent one matters most.** torch_tpu 0.3.0 starts with matmul precision `medium`, while stock PyTorch starts with `highest`. Float32 matrix products then have a relative error of 2.3e-3 instead of 8e-8, with no message, and the smoke check still passed. It showed only in the bias heatmap: the key bias, whose true gradient is zero, moved on the TPU but not on the GPU. With `highest` it no longer moves, and the smoke run took about as long (48 s against 46 s).

## Errors

17 distinct errors or warnings (13 errors, 4 warnings) in 25 occurrences. Each has its own issue, and all are closed.

| By | Distinct (occurrences) |
|---|---|
| Category | env 4 (4), tooling 5 (5), portability 3 (10), infra 3 (4), device 1 (1), numerics 1 (1) |
| Host (of the first occurrence) | TPU VM 7, local 7, GPU VM 3. By occurrence: TPU 15, local 7, GPU 3 |
| Phase | selection and setup 5 (6), migration 10 (17), reporting 2 (2) |

- **Fixed in the code:** E8 (CUDA only), E12 (matplotlib), E13 (precision).
- **Fixed in the environment or a command:** E3, E4, E5 (Python 3.7 on the GPU VM), E6 (torch 2.16 is too new for torch_tpu 0.3.0), E11, E15, E17 (local tooling).
- **Succeeded on retry:** E2 (SSH right after boot, on both VMs), E16 (PR merge right after a push).
- **Nothing to fix:** E1, E14 (local commands that named files which do not exist).
- **Ignored, closed as not planned:** E7 (maintenance notice), E9 (invalid escape in plot labels), E10 (AdamW deprecation; kept so that the optimizer is unchanged).
- **Outside any attempt:** E1 to E5, E7, E11, E14 to E17. **Still open:** none.
- **Gap in the record:** the matmul precision probe (after attempt 3) printed a warning that my output filter cut off, so its text was not saved. No such message appears in the logs of attempts 4 and 5.

## Cost

| Machine | Hours | Price per hour | Cost |
|---|---|---|---|
| TPU v5e | 0.409 | $1.20 | $0.49 |
| g2-standard-8 (L4) | 0.249 | $0.8536 | $0.21 |

Hours run from each start command to the end of the stop command. They include setup, failed attempts and idle time, so they are not the run time of the experiment.

| Phase | API calls | Input | Cache write | Cache read | Output | Cost | Elapsed (min) | Runs excluded (min) | Agent operation (min) |
|---|---|---|---|---|---|---|---|---|---|
| selection and setup | 22 | 46 | 159,000 | 1,703,768 | 34,158 | $2.30 | 10.7 | 2.0 | 8.8 |
| migration | 25 | 52 | 72,263 | 3,842,726 | 42,424 | $2.20 | 21.6 | 15.2 | 6.5 |
| reporting | 7 | 16 | 20,834 | 1,369,740 | 11,635 | $0.67 | 2.6 | 0.0 | 2.6 |
| **total** | 54 | 114 | 252,097 | 6,916,234 | 88,217 | $5.16 | 35.0 | 17.2 | 17.8 |

- Token costs use the Claude Opus 5.5 list prices set in the migration prompt. The session itself ran on `claude-opus-5-6`, with 2 calls by a `claude-haiku-5-5` subagent, so the real bill may differ.
- Agent operation time excludes every training run from launch to end, as the prompt defines it. The agent did other work during the two full runs, so its true working time is longer than the figure shown, up to the elapsed time.
- Usage stops at the moment the transcript was copied, just before this report was committed.

## Reproduce

Python 3.12, then:

```
pip install 'torch==2.15.*' torch_tpu==0.3.0 --extra-index-url https://download.pytorch.org/whl/cpu
pip install transformers==4.46.3 datasets==3.1.0 scipy scikit-learn matplotlib seaborn
python run_glue.py --output-path out --task-name rte --model-name bert-base-cased --fine-tune-type bitfit --learning-rate 1e-3 --gpu-device 0
```

Exact versions: `trace/attempt-5/pip_freeze.txt`.
