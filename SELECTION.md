# Selection of the sub-experiment

- **SLUG:** `bitfit`
- **Paper:** BitFit: Simple Parameter-efficient Fine-tuning for Transformer-based Masked Language-models, https://arxiv.org/abs/2106.10199
- **Code:** https://github.com/benzakenelad/BitFit @ `7ead19a8350a01d5701f9e2df896a1c5b42c3723`

## Candidates

Every candidate uses the shipped `run_glue.py` (sequence length 128, fixed-length padding, float32). Run times are rough estimates made before any run, for 16 epochs at batch 8 (the script defaults); the paper gives no training time or hardware.

| # | Model | Task (train / dev examples) | Method | Paper result (dev) | Steps | Est. time | Fits v5e-1 (16 GB) | Exact command shipped |
|---|---|---|---|---|---|---|---|---|
| 1 | BERT-base | RTE (2,490 / 277) | BitFit, all biases | 72.3 ± 0.9 accuracy (Table 2) | 4,992 | < 1 h | yes | **yes** (README, "full BitFit") |
| 2 | BERT-base | MRPC (3,668 / 408) | BitFit | 90.4 ± 0.5 (Table 2) | 7,344 | < 1 h | yes | script only; LR from Table 6 |
| 3 | BERT-base | STS-B (5,749 / 1,500) | BitFit | 89.2 ± 0.2 (Table 2) | 11,504 | 1-2 h | yes | script only; LR from Table 6 |
| 4 | BERT-large | RTE (2,490 / 277) | BitFit | 73.2 ± 3.7 (Tables 1, 2) | 4,992 | 1-2 h | yes | script only; LR from Table 6 |
| 5 | BERT-base | MNLI (393k / 20k) | BitFit | 81.4 / 82.2 (Table 2) | 785,000 | > 1 day | yes | script only |
| 6 | BERT-base | SQuAD subsets | BitFit vs Full-FT | Figure 2 | - | - | yes | no script |

## Chosen: candidate 1, BitFit on RTE with BERT-base

The headline claim is that with small-to-medium training data, training only the bias terms is competitive with, and sometimes better than, fine-tuning the whole model. RTE is the smallest GLUE task in the paper and one where BitFit beats full fine-tuning (72.3 ± 0.9 against 70.5 ± 0.6, Table 2, BERT-base). It is also the only setting for which the repository ships the complete BitFit command, including the learning rate (1e-3, equal to the best LR in Table 6). The data and checkpoint are public, and the run is short. Its weakness is the small dev set (one example is 0.36 points), which the thresholds below take into account.

### Command and hyperparameters

From the README ("Example of executing full BitFit"), plus `--gpu-device 0`, without which the script trains on the CPU:

```
python run_glue.py --output-path <output_path> --task-name rte --model-name bert-base-cased \
    --fine-tune-type bitfit --learning-rate 1e-3 --gpu-device 0
```

| Setting | Value | Source |
|---|---|---|
| Epochs | 16 (312 steps each, 4,992 in total) | script default |
| Batch size | 8, training and evaluation | script default |
| Optimizer | AdamW, bias correction, LR 1e-3, no weight decay, no schedule | command and script |
| Gradient clipping | global norm 1.0 | script |
| Max sequence length | 128, padded to the maximum | script |
| Trainable parameters | all biases, the pooler bias and the classifier | script |
| Seed | 0 | script default |
| Dtype | float32 | script |
| Evaluation | accuracy on the full RTE validation set after every epoch | script |

The paper's appendix states batch size 16; the shipped command uses the script default of 8. The repository's command is what is migrated, so 8 is kept.

**Smoke cap:** `--epochs 1`, on the command line. The script has no step cap. One epoch is 312 steps, one evaluation, the learning-curve plot and the bias-change heatmap, so it runs every code path of the full command. The command saves no checkpoint (`--save-evaluator` is not given).

**Final output of the command:** per-epoch training loss and validation accuracy in the log, `learning_curves_accuracy.png` and `bias_term_changes.png`.

## Consistency criteria (Part A.3), fixed before the first TPU run

The reference is one GPU full run of the original code with seed 0. The two runs cannot match step by step: dropout masks come from a different generator on each device, and the TPU needs a newer library stack than the original Python 3.7 / torch 1.7.1 one, which may also change how the seed is consumed when the classifier is initialised. They are therefore compared as two runs of the same experiment.

### Full run: all must pass

| # | Metric | Threshold (TPU against GPU) |
|---|---|---|
| F1 | Best validation accuracy over the 16 epochs (the value the script prints in its learning-curve legend) | absolute difference ≤ 2.5 points |
| F2 | Mean validation accuracy over the last 5 epochs | absolute difference ≤ 2.5 points |
| F3 | Epoch-mean training loss, averaged absolute difference over the 16 epochs | ≤ 0.05 |
| F4 | Number of trainable parameters | equal |

Justification:

- **F1, F2.** Validation accuracy is the metric of Table 2. The paper reports a standard deviation of 0.9 points over 5 seeds for this cell. The difference of two independent runs then has a standard deviation of 0.9 × √2 = 1.27 points, and two of those are 2.5 points (about 7 of 277 examples). F1 compares the peak and F2 the converged level, so that a lucky epoch cannot decide the result alone. The paper does not say which epoch it reports.
- **F3.** The paper's claim rests on BitFit fitting the training data about as fast on either machine (it discusses the training accuracy and generalization gap in Section 4). The loss starts near ln 2 = 0.69, so 0.05 is about 7% of the starting value. The paper gives no loss numbers; this threshold is my own choice.
- **F4.** The parameter count is the paper's other headline number (0.09% of BERT-base, Table 2). It is deterministic, so it must be equal.

Reported for information, not as a criterion: the distance of both runs from the paper's 72.3 ± 0.9. The paper's value is a mean over 5 seeds with batch size 16, so one seed at batch size 8 may differ on both machines.

### Smoke run: looser check, all must pass

| # | Metric | Threshold (TPU against GPU) |
|---|---|---|
| S1 | Every logged training loss | finite |
| S2 | Mean training loss of epoch 1 | absolute difference ≤ 0.05 |
| S3 | Validation accuracy after epoch 1 | absolute difference ≤ 6 points |
| S4 | Number of trainable parameters | equal |

S3 is wide because after one epoch the model is far from converged. If two such models disagree on about a quarter of the 277 examples, the difference of their accuracies has a standard deviation of about √(0.25/277) = 3 points; 6 points is two of those.
