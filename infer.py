"""PCVRHyFormer inference script (uploaded by the contestant into the
evaluation container).

Model construction mirrors ``train.py``: we rebuild the model from
``schema.json`` + ``ns_groups.json`` + ``train_config.json``. All model
hyperparameters are resolved first from the ckpt directory's
``train_config.json`` (written by ``trainer.py`` when saving a checkpoint),
falling back to ``_FALLBACK_MODEL_CFG`` below (which must stay consistent
with the CLI defaults in ``train.py``).

Only the Parquet data format is supported.

Environment variables:
    MODEL_OUTPUT_PATH  Checkpoint directory (points at the ``global_step``
                       sub-directory containing ``model.pt`` / ``train_config.json``).
    EVAL_DATA_PATH     Test data directory (*.parquet + schema.json).
    EVAL_RESULT_PATH   Directory for the generated ``predictions.json``.
"""

import os
import json
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import (
    FeatureSchema,
    ITEM_FREQ_FEATURE_ID,
    NUM_CURRENT_DAY_BUCKETS,
    NUM_CURRENT_TIME_BUCKETS,
    NUM_OLD_SUMMARY_BUCKETS,
    NUM_TIME_BUCKETS,
    PCVRParquetDataset,
    load_item_freq_buckets,
)
from model import PCVRHyFormer, ModelInput


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
)


# Fallback values used only when checkpoint config sidecars are missing from
# the ckpt directory.
#
# These MUST match the current online-best training configuration. The
# evaluation platform normally provides ``train_config.json``/``model_config``
# sidecars from the selected checkpoint; this fallback is only a last-resort
# guard for legacy or sidecar-stripped checkpoints.
#
# Special note on ``num_time_buckets``: this value is strictly determined by
# ``dataset.BUCKET_BOUNDARIES`` and is NOT an independent hyperparameter.
# When the feature is enabled we therefore use the constant exposed by the
# dataset module; ``0`` means disabled.
_FALLBACK_MODEL_CFG = {
    'd_model': 64,
    'emb_dim': 64,
    'num_queries': 2,
    'num_hyformer_blocks': 2,
    'num_heads': 4,
    'seq_encoder_type': 'transformer',
    'hidden_mult': 4,
    'dropout_rate': 0.01,
    'seq_top_k': 50,
    'seq_causal': False,
    'action_num': 1,
    'num_time_buckets': NUM_TIME_BUCKETS,
    'num_current_time_buckets': NUM_CURRENT_TIME_BUCKETS,
    'num_current_day_buckets': NUM_CURRENT_DAY_BUCKETS,
    'old_summary_num_buckets': NUM_OLD_SUMMARY_BUCKETS,
    'rank_mixer_mode': 'full',
    'use_rope': False,
    'rope_base': 10000.0,
    'emb_skip_threshold': 1000000,
    'hash_bucket_size': 100000,
    'seq_id_threshold': 10000,
    'ns_tokenizer_type': 'rankmixer',
    'user_ns_tokens': 5,
    'item_ns_tokens': 2,
    'use_simple_dense_norm': True,
    'use_dense_sign_log': False,
    'use_din_sequence_extractor': False,
}

_FALLBACK_TRAIN_CFG = {
    'seq_max_lens': 'seq_a:256,seq_b:256,seq_c:512,seq_d:512',
    'batch_size': 256,
    'num_workers': 8,
    'old_summary_max_events': 128,
    'use_item_freq_bucket': True,
    'item_freq_bucket_path': 'item_freq_buckets.npz',
    'ns_groups_json': '',
}

_FALLBACK_SEQ_MAX_LENS = 'seq_a:256,seq_b:256,seq_c:512,seq_d:512'
_FALLBACK_BATCH_SIZE = 256
_FALLBACK_NUM_WORKERS = 16


# Hyperparameter keys used to build the model. Everything else in
# ``train_config.json`` is ignored when constructing ``PCVRHyFormer``.
_MODEL_CFG_KEYS = list(_FALLBACK_MODEL_CFG.keys())

SIMPLE_DENSE_NORM_FIDS = [62, 63, 64, 65, 66]
DENSE_SIGN_LOG_FIDS = [89, 90, 91]


def build_feature_specs(
    schema: FeatureSchema,
    per_position_vocab_sizes: List[int],
) -> List[Tuple[int, int, int]]:
    """Build ``feature_specs = [(vocab_size, offset, length), ...]`` in the
    order of ``schema.entries``.
    """
    specs: List[Tuple[int, int, int]] = []
    for fid, offset, length in schema.entries:
        vs = max(per_position_vocab_sizes[offset:offset + length])
        specs.append((vs, offset, length))
    return specs


def build_simple_dense_norm_slices(
    schema: FeatureSchema,
) -> Tuple[List[int], List[int]]:
    """Return flattened user_dense offsets for the high-range 62-66 fields."""
    offsets: List[int] = []
    lengths: List[int] = []
    for fid in SIMPLE_DENSE_NORM_FIDS:
        if fid in schema.feature_ids:
            offset, length = schema.get_offset_length(fid)
            offsets.append(int(offset))
            lengths.append(int(length))
    return offsets, lengths


def build_dense_sign_log_slices(
    schema: FeatureSchema,
) -> Tuple[List[int], List[int]]:
    """Return flattened user_dense offsets for sign-log 89-91 fields."""
    offsets: List[int] = []
    lengths: List[int] = []
    for fid in DENSE_SIGN_LOG_FIDS:
        if fid in schema.feature_ids:
            offset, length = schema.get_offset_length(fid)
            offsets.append(int(offset))
            lengths.append(int(length))
    return offsets, lengths


def _parse_seq_max_lens(sml_str: str) -> Dict[str, int]:
    """Parse a string like ``'seq_a:256,seq_b:256,...'`` into a dict."""
    seq_max_lens: Dict[str, int] = {}
    for pair in sml_str.split(','):
        k, v = pair.split(':')
        seq_max_lens[k.strip()] = int(v.strip())
    return seq_max_lens


def load_train_config(model_dir: str) -> Dict[str, Any]:
    """Load ``train_config.json`` from the ckpt directory.

    Returns an empty dict (which triggers fallback resolution) if the file is
    not present.
    """
    train_config_path = os.path.join(model_dir, 'train_config.json')
    if os.path.exists(train_config_path):
        with open(train_config_path, 'r') as f:
            cfg = json.load(f)
        logging.info(f"Loaded train_config from {train_config_path}")
        return cfg
    logging.warning(
        f"train_config.json not found in {model_dir}, "
        f"falling back to hardcoded defaults. "
        f"Shape mismatch may occur if training used non-default hyperparameters.")
    return {}


def load_model_config(model_dir: str) -> Dict[str, Any]:
    """Load exact model construction config written next to ``model.pt``."""
    model_config_path = os.path.join(model_dir, 'model_config.json')
    if os.path.exists(model_config_path):
        with open(model_config_path, 'r') as f:
            cfg = json.load(f)
        logging.info(f"Loaded model_config from {model_config_path}")
        return cfg
    logging.warning(
        f"model_config.json not found in {model_dir}, "
        "falling back to train_config/default model config.")
    return {}


def resolve_model_cfg(
    train_config: Dict[str, Any],
    model_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Extract model hyperparameters from exact model_config first, then
    train_config, then ``_FALLBACK_MODEL_CFG``.

    Special handling for ``num_time_buckets``: it is not exposed on the CLI
    as an independent hyperparameter; the bucket count is uniquely determined
    by the length of ``dataset.BUCKET_BOUNDARIES``. Resolution order:

      1) ``train_config`` contains ``num_time_buckets`` directly (legacy ckpt)
         -> use that value;
      2) ``train_config`` contains ``use_time_buckets`` (new-style training)
         -> derive as ``NUM_TIME_BUCKETS`` or ``0``;
      3) neither is present -> fall back to ``_FALLBACK_MODEL_CFG[...]``.
    """
    cfg: Dict[str, Any] = {}
    model_config = model_config or {}
    for key in _MODEL_CFG_KEYS:
        if key in model_config:
            cfg[key] = model_config[key]
            continue
        if key == 'num_time_buckets':
            if 'num_time_buckets' in train_config:
                cfg[key] = train_config['num_time_buckets']
            elif 'use_time_buckets' in train_config:
                cfg[key] = NUM_TIME_BUCKETS if train_config['use_time_buckets'] else 0
            else:
                cfg[key] = _FALLBACK_MODEL_CFG[key]
                logging.warning(
                    f"train_config missing both 'num_time_buckets' and 'use_time_buckets', "
                    f"using fallback = {cfg[key]}")
            continue
        if key == 'num_current_time_buckets':
            if 'num_current_time_buckets' in train_config:
                cfg[key] = train_config['num_current_time_buckets']
            elif 'use_current_time_token' in train_config:
                cfg[key] = (
                    NUM_CURRENT_TIME_BUCKETS
                    if train_config['use_current_time_token'] else 0
                )
            else:
                cfg[key] = _FALLBACK_MODEL_CFG[key]
                logging.warning(
                    f"train_config missing both 'num_current_time_buckets' "
                    f"and 'use_current_time_token', using fallback = {cfg[key]}")
            continue
        if key == 'num_current_day_buckets':
            if 'num_current_day_buckets' in train_config:
                cfg[key] = train_config['num_current_day_buckets']
            elif 'use_current_day_token' in train_config:
                cfg[key] = (
                    NUM_CURRENT_DAY_BUCKETS
                    if train_config['use_current_day_token'] else 0
                )
            else:
                cfg[key] = _FALLBACK_MODEL_CFG[key]
                logging.warning(
                    f"train_config missing both 'num_current_day_buckets' "
                    f"and 'use_current_day_token', using fallback = {cfg[key]}")
            continue
        if key == 'old_summary_num_buckets':
            if 'old_summary_num_buckets' in train_config:
                cfg[key] = train_config['old_summary_num_buckets']
            elif int(train_config.get('old_summary_max_events', 0)) > 0:
                cfg[key] = NUM_OLD_SUMMARY_BUCKETS
            else:
                cfg[key] = _FALLBACK_MODEL_CFG[key]
            continue

        if key in train_config:
            cfg[key] = train_config[key]
        else:
            cfg[key] = _FALLBACK_MODEL_CFG[key]
            logging.warning(
                f"train_config missing '{key}', using fallback = {cfg[key]}")
    return cfg


def build_model(
    dataset: PCVRParquetDataset,
    model_cfg: Dict[str, Any],
    ns_groups_json: Optional[str] = None,
    device: str = 'cpu',
) -> PCVRHyFormer:
    """Construct a ``PCVRHyFormer`` from the dataset schema, an NS-groups JSON,
    and a resolved ``model_cfg`` dict.

    Args:
        dataset: a ``PCVRParquetDataset`` providing the feature schema.
        model_cfg: resolved model hyperparameters, typically the output of
            ``resolve_model_cfg``.
        ns_groups_json: path to the NS-groups JSON file, or ``None`` / empty
            string to disable it (each feature becomes its own singleton group).
        device: torch device.
    """
    # NS grouping. The JSON schema uses *fid* (feature id) values; convert
    # them to positional indices into ``user_int_schema.entries`` /
    # ``item_int_schema.entries`` so ``GroupNSTokenizer`` /
    # ``RankMixerNSTokenizer`` can index ``feature_specs`` directly. This is
    # the same conversion ``train.py`` performs when loading the JSON; doing
    # it here keeps infer.py symmetric with training.
    user_ns_groups: List[List[int]]
    item_ns_groups: List[List[int]]
    if ns_groups_json and os.path.exists(ns_groups_json):
        logging.info(f"Loading NS groups from {ns_groups_json}")
        with open(ns_groups_json, 'r') as f:
            ns_groups_cfg = json.load(f)
        user_fid_to_idx = {
            fid: i for i, (fid, _, _) in enumerate(dataset.user_int_schema.entries)
        }
        item_fid_to_idx = {
            fid: i for i, (fid, _, _) in enumerate(dataset.item_int_schema.entries)
        }
        try:
            user_ns_groups = [
                [user_fid_to_idx[f] for f in fids]
                for fids in ns_groups_cfg['user_ns_groups'].values()
            ]
            item_ns_groups = [
                [item_fid_to_idx[f] for f in fids]
                for fids in ns_groups_cfg['item_ns_groups'].values()
            ]
        except KeyError as exc:
            raise KeyError(
                f"NS-groups JSON references fid {exc.args[0]} which is not "
                f"present in the checkpoint's schema.json. The ns_groups.json "
                f"and schema.json must come from the same training run."
            ) from exc
    else:
        logging.info("No NS groups JSON found, using default: each feature as one group")
        user_ns_groups = [[i] for i in range(len(dataset.user_int_schema.entries))]
        item_ns_groups = [[i] for i in range(len(dataset.item_int_schema.entries))]

    if ITEM_FREQ_FEATURE_ID in dataset.item_int_schema.feature_ids:
        item_fid_to_idx = {
            fid: i for i, (fid, _, _) in enumerate(dataset.item_int_schema.entries)
        }
        item_freq_idx = item_fid_to_idx[ITEM_FREQ_FEATURE_ID]
        if not any(item_freq_idx in group for group in item_ns_groups):
            item_ns_groups.append([item_freq_idx])
            logging.info("Added synthetic item_freq_bucket as singleton item NS group")

    # Feature specs.
    user_int_feature_specs = build_feature_specs(
        dataset.user_int_schema, dataset.user_int_vocab_sizes)
    item_int_feature_specs = build_feature_specs(
        dataset.item_int_schema, dataset.item_int_vocab_sizes)
    simple_dense_norm_offsets, simple_dense_norm_lengths = (
        build_simple_dense_norm_slices(dataset.user_dense_schema)
        if model_cfg.get('use_simple_dense_norm', False) else ([], [])
    )
    dense_sign_log_offsets, dense_sign_log_lengths = (
        build_dense_sign_log_slices(dataset.user_dense_schema)
        if model_cfg.get('use_dense_sign_log', False) else ([], [])
    )
    if model_cfg.get('use_simple_dense_norm', False):
        logging.info(
            "SimpleDenseNorm target fids=%s offsets=%s lengths=%s",
            SIMPLE_DENSE_NORM_FIDS,
            simple_dense_norm_offsets,
            simple_dense_norm_lengths,
        )
    if model_cfg.get('use_dense_sign_log', False):
        logging.info(
            "DenseSignLog target fids=%s offsets=%s lengths=%s",
            DENSE_SIGN_LOG_FIDS,
            dense_sign_log_offsets,
            dense_sign_log_lengths,
        )

    logging.info(f"Building PCVRHyFormer with cfg: {model_cfg}")
    model = PCVRHyFormer(
        user_int_feature_specs=user_int_feature_specs,
        item_int_feature_specs=item_int_feature_specs,
        user_dense_dim=dataset.user_dense_schema.total_dim,
        item_dense_dim=dataset.item_dense_schema.total_dim,
        seq_vocab_sizes=dataset.seq_domain_vocab_sizes,
        user_ns_groups=user_ns_groups,
        item_ns_groups=item_ns_groups,
        **model_cfg,
        simple_dense_norm_offsets=simple_dense_norm_offsets,
        simple_dense_norm_lengths=simple_dense_norm_lengths,
        dense_sign_log_offsets=dense_sign_log_offsets,
        dense_sign_log_lengths=dense_sign_log_lengths,
    ).to(device)

    return model


def load_model_state_strict(
    model: nn.Module,
    ckpt_path: str,
    device: str,
    state_dict: Optional[Dict[str, torch.Tensor]] = None,
) -> None:
    """Strictly load ``state_dict``; any missing/unexpected key fails fast
    with a diagnostic message.
    """
    if state_dict is None:
        state_dict, _, _, _, _ = load_checkpoint_artifact(ckpt_path, device)
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as e:
        logging.error(
            "Failed to load state_dict in strict mode. This usually means the "
            "model constructed by build_model does NOT match the checkpoint. "
            "Check that train_config.json in the ckpt dir is present and matches "
            "the training hyperparameters.")
        raise e


def get_ckpt_path() -> Optional[str]:
    """Locate the first ``*.pt`` file inside the directory pointed at by
    ``$MODEL_OUTPUT_PATH``. Returns ``None`` if no checkpoint is found.
    """
    ckpt_path = os.environ.get("MODEL_OUTPUT_PATH")
    if not ckpt_path:
        return None
    for item in os.listdir(ckpt_path):
        if item.endswith(".pt"):
            return os.path.join(ckpt_path, item)
    return None


def load_checkpoint_artifact(
    ckpt_path: str,
    device: str,
) -> Tuple[
    Dict[str, torch.Tensor],
    Dict[str, Any],
    Dict[str, Any],
    Optional["np.ndarray"],
    Optional["np.ndarray"],
]:
    """Load both legacy state_dict checkpoints and v1 self-contained bundles."""
    obj = torch.load(ckpt_path, map_location=device)
    if isinstance(obj, dict) and obj.get('__format__') == 'pcvr_hyformer_checkpoint_v1':
        state_dict = obj['state_dict']
        train_config = obj.get('train_config') or {}
        model_config = obj.get('model_config') or {}
        item_freq_item_ids = obj.get('item_freq_item_ids')
        item_freq_buckets = obj.get('item_freq_buckets')
        if isinstance(item_freq_item_ids, torch.Tensor):
            item_freq_item_ids = item_freq_item_ids.cpu().numpy().astype(np.int64)
        if isinstance(item_freq_buckets, torch.Tensor):
            item_freq_buckets = item_freq_buckets.cpu().numpy().astype(np.int64)
        logging.info("Loaded self-contained checkpoint artifact from model.pt")
        return (
            state_dict,
            train_config,
            model_config,
            item_freq_item_ids,
            item_freq_buckets,
        )
    return obj, {}, {}, None, None


def _batch_to_model_input(
    batch: Dict[str, Any],
    device: str,
) -> ModelInput:
    """Convert a batch dict to ``ModelInput``, handling dynamic seq domains."""
    device_batch: Dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            device_batch[k] = v.to(device, non_blocking=True)
        else:
            device_batch[k] = v

    seq_domains = device_batch['_seq_domains']
    seq_data: Dict[str, torch.Tensor] = {}
    seq_lens: Dict[str, torch.Tensor] = {}
    seq_time_buckets: Dict[str, torch.Tensor] = {}
    seq_old_data: Dict[str, torch.Tensor] = {}
    seq_old_time_buckets: Dict[str, torch.Tensor] = {}
    seq_old_summary_buckets: Dict[str, torch.Tensor] = {}
    for domain in seq_domains:
        seq_data[domain] = device_batch[domain]
        seq_lens[domain] = device_batch[f'{domain}_len']
        B, _, L = device_batch[domain].shape
        seq_time_buckets[domain] = device_batch.get(
            f'{domain}_time_bucket',
            torch.zeros(B, L, dtype=torch.long, device=device))
        old_key = f'{domain}_old_data'
        if old_key in device_batch:
            seq_old_data[domain] = device_batch[old_key]
            R = device_batch[old_key].shape[2]
            seq_old_time_buckets[domain] = device_batch.get(
                f'{domain}_old_time_bucket',
                torch.zeros(B, R, dtype=torch.long, device=device))
            seq_old_summary_buckets[domain] = device_batch.get(
                f'{domain}_old_summary_bucket',
                torch.zeros(B, R, dtype=torch.long, device=device))

    return ModelInput(
        user_int_feats=device_batch['user_int_feats'],
        item_int_feats=device_batch['item_int_feats'],
        user_dense_feats=device_batch['user_dense_feats'],
        item_dense_feats=device_batch['item_dense_feats'],
        seq_data=seq_data,
        seq_lens=seq_lens,
        seq_time_buckets=seq_time_buckets,
        seq_old_data=seq_old_data,
        seq_old_time_buckets=seq_old_time_buckets,
        seq_old_summary_buckets=seq_old_summary_buckets,
        current_time_bucket=device_batch.get(
            'current_time_bucket',
            torch.zeros(
                device_batch['user_int_feats'].shape[0],
                dtype=torch.long,
                device=device,
            ),
        ),
        current_day_bucket=device_batch.get(
            'current_day_bucket',
            torch.zeros(
                device_batch['user_int_feats'].shape[0],
                dtype=torch.long,
                device=device,
            ),
        ),
    )


def main() -> None:
    # ---- Read environment variables ----
    model_dir = os.environ.get('MODEL_OUTPUT_PATH')
    data_dir = os.environ.get('EVAL_DATA_PATH')
    result_dir = os.environ.get('EVAL_RESULT_PATH')

    os.makedirs(result_dir, exist_ok=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # ---- Schema: prefer the one from model_dir (to exactly match training);
    #      fall back to the one in data_dir if missing. ----
    schema_path = os.path.join(model_dir, 'schema.json')
    if not os.path.exists(schema_path):
        schema_path = os.path.join(data_dir, 'schema.json')
    logging.info(f"Using schema: {schema_path}")

    ckpt_path = get_ckpt_path()
    if ckpt_path is None:
        raise FileNotFoundError(
            f"No *.pt file found under MODEL_OUTPUT_PATH={model_dir!r}. "
            f"The directory contains: {os.listdir(model_dir) if model_dir and os.path.isdir(model_dir) else 'N/A'}."
        )
    logging.info(f"Loading checkpoint metadata from {ckpt_path}")
    (
        state_dict,
        bundled_train_config,
        bundled_model_config,
        bundled_item_freq_item_ids,
        bundled_item_freq_buckets,
    ) = load_checkpoint_artifact(ckpt_path, device)

    # ---- Load checkpoint configs. model_config is the exact model-building
    #      sidecar; train_config carries data/runtime settings. When either is
    #      missing, fall back to the current online-best defaults. ----
    train_config = load_train_config(model_dir)
    model_config = load_model_config(model_dir)
    runtime_config = dict(_FALLBACK_TRAIN_CFG)
    runtime_config.update(bundled_train_config)
    runtime_config.update(train_config)
    merged_model_config = dict(bundled_model_config)
    merged_model_config.update(model_config)

    # ---- Parse seq_max_lens ----
    sml_str = runtime_config.get('seq_max_lens', _FALLBACK_SEQ_MAX_LENS)
    seq_max_lens = _parse_seq_max_lens(sml_str)
    logging.info(f"seq_max_lens: {seq_max_lens}")

    # ---- Data loading: reuse batch_size / num_workers from training config ----
    batch_size = int(runtime_config.get('batch_size', _FALLBACK_BATCH_SIZE))
    num_workers = int(runtime_config.get('num_workers', _FALLBACK_NUM_WORKERS))

    item_freq_item_ids = None
    item_freq_buckets = None
    if runtime_config.get('use_item_freq_bucket', False):
        item_freq_path = runtime_config.get(
            'item_freq_bucket_path') or 'item_freq_buckets.npz'
        item_freq_name = os.path.basename(item_freq_path)
        candidate_paths = [
            os.path.join(model_dir, item_freq_name),
            os.path.join(os.path.dirname(model_dir), item_freq_name),
        ]
        if os.path.isabs(item_freq_path):
            candidate_paths.append(item_freq_path)
        else:
            candidate_paths.append(item_freq_path)

        resolved_item_freq_path = None
        for candidate in candidate_paths:
            if candidate and os.path.exists(candidate):
                resolved_item_freq_path = candidate
                break

        if resolved_item_freq_path is None and bundled_item_freq_item_ids is not None:
            item_freq_item_ids = bundled_item_freq_item_ids
            item_freq_buckets = bundled_item_freq_buckets
            logging.info(
                f"Loaded item frequency buckets from model.pt artifact: "
                f"{len(item_freq_item_ids)} items")
        elif resolved_item_freq_path is None:
            raise FileNotFoundError(
                "use_item_freq_bucket=True but item frequency sidecar not found: "
                + " or ".join(candidate_paths))
        else:
            item_freq_path = resolved_item_freq_path
            item_freq_item_ids, item_freq_buckets = load_item_freq_buckets(item_freq_path)
            logging.info(
                f"Loaded item frequency buckets: {len(item_freq_item_ids)} items "
                f"from {item_freq_path}")

    test_dataset = PCVRParquetDataset(
        parquet_path=data_dir,
        schema_path=schema_path,
        batch_size=batch_size,
        seq_max_lens=seq_max_lens,
        shuffle=False,
        buffer_batches=0,
        is_training=False,
        old_summary_max_events=int(runtime_config.get('old_summary_max_events', 0)),
        item_freq_item_ids=item_freq_item_ids,
        item_freq_buckets=item_freq_buckets,
    )
    total_test_samples = test_dataset.num_rows
    logging.info(f"Total test samples: {total_test_samples}")

    # ---- Build model: every structural hyperparameter is resolved from train_config ----
    model_cfg = resolve_model_cfg(runtime_config, merged_model_config)

    # ns_groups_json also comes from training config (e.g. run.sh may have
    # passed an empty string to disable it). When trainer.py has copied the
    # JSON into the ckpt dir, train_config records just the basename, so try
    # resolving against ``model_dir`` first before honoring the raw (possibly
    # absolute) path as a fallback.
    ns_groups_json = runtime_config.get('ns_groups_json', None)
    if ns_groups_json:
        local_candidate = os.path.join(model_dir, os.path.basename(ns_groups_json))
        if os.path.exists(local_candidate):
            ns_groups_json = local_candidate

    model = build_model(
        test_dataset,
        model_cfg=model_cfg,
        ns_groups_json=ns_groups_json,
        device=device,
    )

    # ---- Strictly load weights ----
    logging.info(f"Loading checkpoint from {ckpt_path}")
    load_model_state_strict(model, ckpt_path, device, state_dict=state_dict)
    model.eval()
    logging.info("Model loaded successfully")

    test_loader = DataLoader(
        test_dataset,
        batch_size=None,
        num_workers=num_workers,
        prefetch_factor=2,
        pin_memory=torch.cuda.is_available(),
    )

    all_probs = []
    all_user_ids = []
    logging.info("Starting inference...")

    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            model_input = _batch_to_model_input(batch, device)
            user_ids = batch.get('user_id', [])

            logits, _ = model.predict(model_input)
            logits = logits.squeeze(-1)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs.tolist())
            all_user_ids.extend(user_ids)

            if (batch_idx + 1) % 100 == 0:
                logging.info(f"  Processed {(batch_idx + 1) * batch_size} samples")

    logging.info(f"Inference complete: {len(all_probs)} predictions")

    predictions = {
        "predictions": dict(zip(all_user_ids, all_probs)),
    }

    # ---- Save predictions.json ----
    output_path = os.path.join(result_dir, 'predictions.json')
    with open(output_path, 'w') as f:
        json.dump(predictions, f)
    logging.info(f"Saved {len(all_probs)} predictions to {output_path}")


if __name__ == "__main__":
    main()
