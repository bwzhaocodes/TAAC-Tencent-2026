# TAAC Tencent 2026 Academic Track — Preliminary Baseline

> If this repository helps you, please consider giving it a star ⭐. Thank you! ฅ^•ﻌ•^ฅ

This repository contains my optimized baseline for the **Tencent Advertising Algorithm Competition (TAAC) 2026** preliminary round.

- Track: **Academic Track**
- Task: post-click conversion rate (**PCVR**) prediction
- Result: **30th place** in the preliminary round
- Participation: **solo participant**
- Final single-model online AUC: **0.833050**

The code is based on the official PCVRHyFormer-style baseline and keeps the competition submission format intact: train with `train.py`, infer with `infer.py`, and output `predictions.json`.

> Data files, checkpoints, logs, and platform outputs are not included in this repository.

## Repository structure

```text
.
├── dataset.py        # Parquet IterableDataset, feature parsing, time buckets, item-frequency feature
├── model.py          # PCVRHyFormer, RankMixer tokenizer, DIN sequence extractor, hash embeddings
├── train.py          # Training entrypoint and hyperparameter defaults
├── trainer.py        # Loss, EMA, validation, checkpoint publishing
├── infer.py          # Platform-compatible inference script
├── utils.py          # Seed, logging, early stopping, focal loss
├── run.sh            # Active training configuration
└── ns_groups.json    # Optional semantic grouping config
```

## Final score

| Version | Online AUC | Notes |
| --- | ---: | --- |
| Official baseline | 0.811779 | Original code submission |
| Final optimized baseline | **0.833050** | Single model, no ensemble |

The final solution improved the official baseline by about **+0.02127 AUC**.

## Main ideas

The final code is not a completely new model. It is a series of small, baseline-compatible improvements that were validated one by one on the online leaderboard.

### 1. Better current-time context

The original baseline already used historical behavior sequences, but the current request timestamp itself was underused.

I added lightweight current exposure context tokens:

- UTC+8 hour-of-week token
- UTC+8 day-of-week token

These tokens are appended to every sequence domain, so the model can condition historical interests on the current serving time.

### 2. Old-history summary tokens

The baseline truncates long behavior sequences. For users with long histories, a large amount of old behavior is dropped.

I kept the normal recent window unchanged, and additionally sampled up to `128` events from the truncated old tail. These old events are grouped by coarse recency buckets and mean-pooled into old-history summary tokens.

This preserves a small amount of long-range user-interest signal without increasing the main sequence length.

### 3. Item exposure frequency bucket

I computed a train-set item exposure frequency bucket and appended it as a synthetic item-side sparse feature.

The intuition is simple: item popularity is a strong prior in advertising logs. The bucket is saved with the checkpoint so inference can use the same mapping, with an unknown bucket for unseen items.

### 4. User dense feature normalization

Some aligned user dense fields have large or long-tailed numeric ranges. The final code applies two lightweight transforms:

- `user_dense_feats_62-66`: smooth clipping with learnable affine parameters
- `user_dense_feats_89-91`: sign-preserving log transform, `sign(x) * log1p(abs(x))`

These transforms improved stability while keeping the original dense-token structure.

### 5. Hash fallback for skipped high-cardinality IDs

The active training config skips very high-cardinality embedding tables with:

```bash
--emb_skip_threshold 1000000
```

Instead of replacing skipped IDs with zero vectors, the final code uses a small multi-hash embedding fallback:

```text
hash_bucket_size = 100000
num_hashes = 2
```

This recovers useful signal from high-cardinality sparse and sequence IDs with controlled memory cost.

### 6. Item-target DIN sequence extractor

The largest modeling change is replacing the original sequence extraction path with an item-target DIN-style extractor.

For each sequence domain:

1. Encode historical behavior tokens.
2. Build an item target representation from item-side tokens.
3. Use DIN attention to aggregate history according to the current candidate item.
4. Produce Q-like sequence tokens and fuse them with non-sequence tokens through RankMixer.

The final version builds the item target using both mean and max pooling over item tokens:

```text
item_target = MLP([mean(item_tokens), max(item_tokens)])
```

This was the final improvement that brought the preliminary solution to **0.833050** online AUC.

### 7. Dense-only EMA and robust checkpointing

The training loop evaluates both raw weights and dense-parameter EMA weights, then publishes the better validation checkpoint.

Sparse embeddings are not EMA-smoothed; this avoided over-smoothing large sparse tables while still stabilizing dense modules.

The checkpoint artifact is self-contained and includes the training configuration and item-frequency side information needed by inference.

### 8. Focal loss

The final training objective is focal loss:

```text
alpha = 0.25
gamma = 1.0
```

This replaced weighted BCE in the later stage of the ablation path.

## Ablation timeline

The table below lists the main positive online steps. Some failed or reverted trials are omitted for readability.

| Step | Main change | Online AUC |
| --- | --- | ---: |
| Official baseline | No code changes | 0.811779 |
| Weighted BCE | `pos_weight=3.0` | 0.812291 |
| Current hour-of-week token | UTC+8 current-time context | 0.822256 |
| Current day-of-week token | Additional current-day context | 0.822896 |
| Old-history summary | Coarse recency summary tokens | 0.824621 |
| Qwen-style gated FFN | Gated MLP in encoder FFN | 0.825364 |
| Item frequency bucket | Synthetic item popularity sparse feature | 0.825494 |
| Dense norm for 62-66 | Smooth clipping for aligned dense fields | 0.827486 |
| Dense-only EMA | EMA validation/checkpoint publishing | 0.828768 |
| Item-target DIN | DIN sequence extractor | 0.829549 |
| Focal loss | `alpha=0.25`, `gamma=1.0` | 0.830150 |
| Hash fallback | Multi-hash fallback for skipped high-cardinality IDs | 0.831435 |
| Sign-log 89-91 | `sign(x) * log1p(abs(x))` transform | 0.831754 |
| Mean+max item target | Final DIN target pooling | **0.833050** |

## Active training configuration

The active `run.sh` uses RankMixer-style non-sequence tokenization:

```bash
python3 -u train.py \
  --ns_tokenizer_type rankmixer \
  --user_ns_tokens 5 \
  --item_ns_tokens 2 \
  --num_queries 2 \
  --ns_groups_json "" \
  --emb_skip_threshold 1000000 \
  --num_workers 8
```

Important defaults in `train.py` include:

```text
loss_type = focal
focal_alpha = 0.25
focal_gamma = 1.0
use_ema = True
ema_decay = 0.999
num_epochs = 999
patience = 3
old_summary_max_events = 128
hash_bucket_size = 100000
use_item_freq_bucket = True
use_simple_dense_norm = True
use_dense_sign_log = True
use_din_sequence_extractor = True
```

## How to run

### 1. Prepare data

Put the official TAAC 2026 preliminary data somewhere outside the repository. The expected directory contains Parquet files and `schema.json`.

Example:

```text
/path/to/train_data/
├── part-00000.parquet
├── ...
└── schema.json
```

### 2. Train

The training script reads competition-style environment variables first:

```bash
export TRAIN_DATA_PATH=/path/to/train_data
export TRAIN_CKPT_PATH=./checkpoints
export TRAIN_LOG_PATH=./logs
export TRAIN_TF_EVENTS_PATH=./runs

bash run.sh
```

The best checkpoint will be saved under `TRAIN_CKPT_PATH`, usually in a directory ending with:

```text
.best_model
```

### 3. Inference

Set the checkpoint directory and test data path:

```bash
export MODEL_OUTPUT_PATH=/path/to/checkpoints/global_step...best_model
export EVAL_DATA_PATH=/path/to/test_data
export EVAL_RESULT_PATH=./outputs

python infer.py
```

The script writes:

```text
outputs/predictions.json
```

with the expected format:

```json
{
  "predictions": {
    "user_id_as_string": 0.1234
  }
}
```

## Notes

- This repository is intended for research and educational reference.
- The competition data is not redistributed.
- The code is a single-model solution; no ensemble was used.
- The solution was developed under online-score-driven ablation, so some local validation numbers are not directly comparable across experiments.
- This project is based on the official TAAC 2026 baseline.

## Citation / reference

If you find this repository useful, please cite or link back to this repo.

```text
TAAC Tencent 2026 Academic Track Preliminary Baseline
30th-place solo solution, online AUC 0.833050
```
