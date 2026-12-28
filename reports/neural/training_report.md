# Phase 3B: Two-Tower Training Report

## Scope and selection

The Phase 3A two-tower model was trained on **temporal train only**. Each epoch regenerated exposed nonclicked negatives with seed `42 + epoch`; original impression-local histories remained fixed and were limited to 50 recent IDs. The training configuration used 64-D embeddings, four negatives per positive, batch size 128, AdamW at learning rate 0.001, temperature 0.1, gradient clipping at 1.0, and CPU float32. The configured maximum was 10 epochs. Training completed **seven full epochs**, stopping after epochs 6 and 7 failed to improve the epoch-5 checkpoint under patience-two early stopping. Resume was exercised after epochs 2 and 3.

Checkpoint selection used a fixed, seed-42 sample of **1,024 whole validation impressions**. Its 1,591 clicked candidate occurrences include 982 eligible positives after history exclusion. The primary selection metric is validation **micro all-positive Recall@500**, with Recall@100 breaking an exact tie. The sample is for intermediate training monitoring; neither the full validation set nor the original MIND dev final test was evaluated in Phase 3B. Training loss did not select the checkpoint.

## Architecture and optimization

The frozen 47,368 × 406 article feature table (including row zero for padding) contains the train-fitted 128-D SVD text projection and 278-D category/subcategory encoding. A shared item MLP maps 406 → 256 → 64 for both history and candidates. Masked mean pooling of historical article embeddings feeds a separate 64 → 128 → 64 user MLP. Both outputs are L2-normalized. The loss is temperature-scaled cross-entropy over one clicked article and up to four exposed nonclicked candidates, with padded negatives masked. Dot-product scores are similarities, not calibrated click probabilities.

The sampler produced **186,731 examples** from 125,572 temporal-training impressions per epoch. It discarded 1,119 positives already in history and six without a usable exposed negative. It supports multiple positives by creating one example per usable positive; it never draws a positive as a negative. Epoch-specific negative arrays are reproducible and differ between epochs. Empty histories are masked in training and use the selected Phase 2A smoothed-CTR fallback at retrieval inference.

## Initial run results

| Epoch | Training examples | Steps | Mean train loss | Train-loop duration | Positive similarity | Negative similarity | Validation all-positive R@100 | Validation all-positive R@500 | Collapse warning |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 186,731 | 1,459 | 1.3566 | 98.37 s | 0.5793 | 0.5226 | 0.629% | 2.137% | No |
| 2 | 186,731 | 1,459 | 1.3022 | 72.89 s | 0.6004 | 0.5279 | 0.817% | 2.200% | No |
| 3 | 186,731 | 1,459 | 1.2856 | 119.17 s | 0.5884 | 0.5108 | 0.817% | 2.703% | No |
| 4 | 186,731 | 1,459 | 1.2772 | 104.50 s | 0.5739 | 0.4936 | 1.006% | 2.451% | No |
| **5** | **186,731** | **1,459** | **1.2716** | **132.42 s** | **0.5567** | **0.4746** | **1.069%** | **3.143%** | **No** |
| 6 | 186,731 | 1,459 | 1.2640 | 102.21 s | 0.5208 | 0.4366 | 0.817% | 2.640% | No |
| 7 | 186,731 | 1,459 | 1.2556 | 95.63 s | 0.4925 | 0.4056 | 1.131% | 2.828% | No |

Epoch 5 is the **best checkpoint** under the predefined Recall@500 rule. Its eligible-positive micro Recall@100 is **1.731%** and Recall@500 is **5.092%**. Its validation-subset catalogue coverage at K=500 is **18.880%**. The training loops consumed **725.19 seconds** across seven epochs (10,213 optimizer steps); preprocessing and validation add time. Total epoch times were instrumented for epochs 3–7, but not epochs 1 and 2, so no complete wall-clock runtime is claimed. The saved `best.pt` is epoch 5; `latest.pt` is epoch 7.

Training monitored the learning rate, preclip gradient norm, mean positive and negative cosine similarity, NaN/Inf loss and gradients, sampled item-embedding pair similarity, and GPU memory when available. Epoch 5's mean preclip gradient norm was **0.6501**; the item-pair similarity mean/std was **0.8022/0.1229**, below the configured collapse warning thresholds. The positive similarity exceeded the sampled-negative similarity in all seven epochs. No NaN/Inf or collapse warning was recorded. Training loss continued to fall through epoch 7, while the validation selection metric declined after epoch 5; this is why the best checkpoint is selected by validation rather than loss.

## Limited hyperparameter experiments

Only two one-epoch full-training alternatives were run after the initial model succeeded. They used the same 1,024-impression validation subset, model seed, and checkpoint metric. Their one-epoch results are comparable with **base epoch 1**, not with the seven-epoch base checkpoint. Contrastive losses with different numbers of negatives or temperatures are not directly comparable.

| Experiment | Negatives | Temperature | Full train epochs | Sampled negatives | Train-loop duration | Validation all-positive R@100 | Validation all-positive R@500 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base epoch 1 | 4 | 0.1 | 1 | 706,290 | 98.37 s | 0.629% | **2.137%** |
| Eight negatives | 8 | 0.1 | 1 | 1,345,834 | 83.00 s | 0.503% | 1.823% |
| Higher temperature | 4 | 0.2 | 1 | 706,290 | 76.28 s | 0.503% | 1.760% |

The `(8 negatives, 0.2 temperature)` combination was **skipped** to keep the computational budget small. No hyperparameter choice was made from training loss. One-epoch comparisons are exploratory and do not prove that the alternatives would remain weaker after further training.

## Checkpoints, reproducibility, and hardware

`artifacts/two_tower/training/base/` contains `best.pt`, `latest.pt`, `training_config.json`, `best_article_embeddings.npy` (**47,367 × 64**), `article_ids.json`, the fixed validation subset, and resampled per-epoch arrays. The two alternative experiment folders contain their own checkpoints and embeddings. `reports/neural/{base,neg8_temp01,neg4_temp02}/` contain per-epoch CSV logs, curves, latest metrics, and summaries. Best and latest checkpoints save model, optimizer, AMP scaler, epoch, selection state, and preprocessing references. Resume was verified from epoch 2 to 3 and again from epoch 3 through early stopping at epoch 7.

Reloading the best checkpoint reproduced the saved article embeddings. Two repeated inference calls returned identical lists, excluded historical clicks, and left the cached article embeddings unchanged across users. The empty-history result matched the selected popularity fallback. Relative to the seeded initialization, the first item and user layer weights changed by L2 norms **25.13** and **7.07**, respectively, confirming updates to both towers. These checks are recorded in `reports/neural/training_verification.json`.

The run used **CPU** because CUDA is unavailable in this environment. GPU memory usage and RTX 2050 runtime were not measured. Optional CUDA AMP and an out-of-memory retry that halves batch size are implemented but untested here. Training artifacts and metrics are descriptive for this machine and run.

## Reproduction

```bash
python -m pulserank.train_two_tower --experiment base --epochs 2 --validation-size 1024
python -m pulserank.train_two_tower --experiment base --epochs 3 --validation-size 1024 --resume
python -m pulserank.train_two_tower --experiment base --epochs 10 --validation-size 1024 --resume
python -m pulserank.train_two_tower --experiment neg8_temp01 --epochs 1 --negatives 8 --temperature 0.1 --validation-size 1024
python -m pulserank.train_two_tower --experiment neg4_temp02 --epochs 1 --negatives 4 --temperature 0.2 --validation-size 1024
python scripts/verify_trained_two_tower.py
python -m pytest -q
```

Use a new experiment name when starting a fresh run; `--resume` continues an existing run. With no editable install in PowerShell, set `$env:PYTHONPATH=(Resolve-Path src).Path` first. The CLI defaults to 10 maximum epochs, batch size 128, four negatives, temperature 0.1, and device `auto`. `--amp` enables mixed precision only when CUDA is available. `--max-batches` can cap a deliberately partial experiment and is recorded in its config; the three reported runs above used full epochs.

## Limits and next stage

The validation subset is intentionally small and was used for checkpoint selection, so its recall is not a comprehensive retrieval estimate. Phase 3C should compare the selected checkpoint on the full validation set using the established eligible-catalogue and history-exclusion rules. Original MIND dev must stay reserved for final testing. This phase did not implement FAISS, a ranking model, or a frontend.
