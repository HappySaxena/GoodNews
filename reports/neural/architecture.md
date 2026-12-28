# Phase 3A: Two-Tower Architecture and Data Preparation

## Scope and data boundary

This phase prepares a two-tower retrieval architecture and training examples. It performs **no full MIND model training**, validation retrieval evaluation, FAISS indexing, ranking-model work, or final-test evaluation. Phase 2A and 2B baseline results remain unchanged.

The only labeled source is `data/processed/temporal/train/impressions.parquet`, ending **2019-11-13 20:36:19**. The existing Phase 2B TF-IDF and category encoders were fitted on **47,367 training-known article IDs**. TruncatedSVD is fitted on that article set only, with seed 42. The sparse 47,367 × 30,000 TF-IDF matrix is passed directly to SVD; it is never expanded to a full dense matrix. The resulting **128-D** text projection is L2-normalized and concatenated with **278** category/subcategory one-hot dimensions, yielding **406** input features per known article. Row zero in the cached feature table is all zeros for unknown IDs and padding. The 128-D projection explains **10.106%** of the TF-IDF variance; this is an unsupervised compression statistic, not a retrieval-quality measure.

## Architecture diagram

```mermaid
flowchart LR
    H[Original impression click history<br/>last 50 IDs] --> P[ID lookup + zero padding<br/>history mask]
    I[Positive and exposed negative IDs] --> Q[ID lookup]
    A[Train-fitted sparse TF-IDF<br/>47,367 × 30,000] --> S[TruncatedSVD 128-D<br/>fit on train-known articles]
    C[Train-fitted category/subcategory<br/>one-hot 278-D] --> X[Concatenate 406-D<br/>cached article features]
    S --> X
    X --> P
    X --> Q
    P --> E[Shared item MLP<br/>406 → 256 → 64<br/>L2 normalize]
    Q --> E
    E --> M[Masked mean of historical<br/>article embeddings]
    M --> U[User MLP<br/>64 → 128 → 64<br/>L2 normalize]
    E --> V[Positive and negative<br/>article embeddings]
    U --> D[Dot products / temperature]
    V --> D
    D --> L[Masked contrastive<br/>softmax loss]
    P --> F[Empty/unusable history?<br/>Phase 2A popularity fallback<br/>at inference]
```

The item MLP is **shared** by candidate articles and historical articles. It is registered once as a trainable parameter set; the article feature table is frozen. The user MLP is separate. Both tower outputs have configurable embedding size, default **64**, and are L2-normalized. A candidate score is their dot product in `[-1, 1]`. It is a similarity score, **not a calibrated click probability**.

## Training examples and exclusions

For each temporal-training impression, the builder keeps the original pre-impression history, taking at most the **50 most recent IDs** in original order. Unknown IDs map to zero and are masked. It creates **one example per clicked candidate** and samples up to **four** distinct negatives from that *same impression's exposed nonclicked candidates*. Positives are never sampled as negatives. Both positives and negatives already in the impression's history are excluded, matching the prior retrieval policy. A positive without a usable exposed negative is discarded. The seed (42) and original impression order make the sample reproducible. Multiple-positive impressions yield multiple examples with separate negative draws. Padded negative slots use zero index and a false mask.

| Measured quantity | Count |
| --- | ---: |
| Temporal-training impressions | 125,572 |
| Impressions with multiple positives | 33,822 |
| Maximum positives in one impression | 31 |
| Positive occurrences | 187,856 |
| Exposed nonclick occurrences | 4,391,335 |
| Prepared examples | **186,731** |
| Sampled negatives | 706,290 |
| Examples with fewer than four usable negatives | 18,925 |
| Discarded positives already in history | 1,119 |
| Discarded positives without a usable negative | 6 |
| Discarded unknown positive articles | 0 |
| Total discarded positive occurrences | **1,125** |
| Original/effective empty-history impressions | 2,437 / 2,437 |
| Prepared examples from empty histories | 3,574 |
| Missing references among retained history IDs | 0 |
| Exposed nonclicks excluded because already in history | 12,210 |

The on-disk arrays store one concatenated history vector plus offsets, example-to-history indices, positives, negatives, and masks. The PyTorch `Dataset` memory-maps them; the collator pads histories to the longest sequence in the batch (at most 50) and constructs boolean masks. The DataLoader defaults to batch size 128, deterministic shuffle seed 42, and zero workers for Windows compatibility. The caller can move batches and model to CPU or CUDA.

## Objective and masking

Let `u` be the normalized user embedding for one impression, `v+` its clicked article embedding, and `v-j` its sampled exposed nonclick embeddings. With temperature `τ = 0.1` by default:

```text
z+  = dot(u, v+) / τ
z-j = dot(u, v-j) / τ
L   = -log( exp(z+) / [exp(z+) + Σ valid j exp(z-j)] )
```

The implementation uses cross-entropy with the positive in column zero. Padded negative logits are masked to a very negative value before softmax. Historical padding is masked **after** the shared item encoder, preventing its MLP biases from entering the user mean. Empty histories remain valid prepared examples; at future inference they route to the selected Phase 2A popularity fallback. No future clicks are merged into a history.

## Validation and resource observations

On a real prepared batch of 32 examples, logits had shape **[32, 5]** and independently generated item and user embeddings both had shape **[32, 64]**. Backpropagation produced nonzero gradients in the shared item MLP and user MLP. A separate two-example synthetic-only overfit test reduced loss from **0.8262** to **0.000236** in 80 optimizer steps. This checks implementation mechanics only; it is not a MIND training or quality result.

The default model has **137,216 trainable parameters** (about **0.523 MiB** in FP32). The frozen 47,368 × 406 article feature table occupies **73.36 MiB**. At batch size 128 and maximum history 50, the raw item-feature lookup and first item-hidden activation have calculated lower-bound sizes of **10.90 MiB** and **6.88 MiB**, respectively. Gradients, saved activations, optimizer state, and framework overhead add memory beyond these figures. Validation ran on CPU; CUDA was unavailable in this environment. CUDA support is implemented through standard PyTorch device moves, but RTX 2050 runtime and VRAM use were **not measured**.

## Reproduction and files

```bash
python -m pulserank.neural_data
python scripts/validate_two_tower.py
python -m pytest -q
```

If the package is not installed, set `PYTHONPATH=src` first (`$env:PYTHONPATH=(Resolve-Path src).Path` in PowerShell). `artifacts/two_tower/` contains `text_svd.joblib`, `article_features.npy`, the article ID index, example arrays, and JSON summaries. `reports/neural/architecture_validation.json` records shape, gradient, parameter, and resource checks. `src/pulserank/neural_data.py` implements preprocessing and Dataset/DataLoader; `src/pulserank/two_tower.py` implements the shared encoder, towers, contrastive loss, and an inference interface with empty-history popularity fallback.

## Limits for the next phase

The compact table covers only training-known articles; a new article maps to the unknown row until features are transformed and indexed with the saved train-fitted preprocessors. SVD retains about 10.1% of text variance, so its eventual retrieval value must be tested rather than assumed. The negative samples are exposed nonclicks, not proof of user dislike. Temperature-scaled dot products are not calibrated click probabilities. A later full training stage must keep the temporal boundary and reserve original MIND dev for final test.
