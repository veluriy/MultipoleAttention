"""Loading a checkpoint into the Multipole decoder (the fork's Qwen3 code), for Qwen3 and Llama checkpoints.

The Multipole attention lives in ``transformers/models/qwen3/modeling_qwen3.py``. A Llama checkpoint (e.g.
Llama-3.1-8B-Instruct) has the same decoder as Qwen3 except that Qwen3 normalises q and k per head (``q_norm``,
``k_norm``); its parameter names are the same. So a Llama checkpoint runs in that code with a ``Qwen3Config`` that
carries the Llama sizes and RoPE (``rope_type: llama3`` is supported by the fork's RoPE code) and ``qk_norm=False``,
which makes q_norm / k_norm identities. ``tests/test_llama_path.py`` checks the logits against the fork's own
``LlamaForCausalLM``.

The Multipole options are the ones LongBench/pred.py sets on the config (use_centroids, use_replacement,
percentiles_lst, percent_clusters_lst, cluster_interval, inference_tp) plus the ones this fork adds
(``centroid_variance``, ``mlp_chunk_size``; see YUI_KV_CHANGES.md).
"""

from __future__ import annotations

from typing import Any

import torch
from transformers import AutoConfig, PretrainedConfig, Qwen3Config, Qwen3ForCausalLM

# Llama config fields that carry over to Qwen3Config unchanged
LLAMA_FIELDS = (
    'vocab_size', 'hidden_size', 'intermediate_size', 'num_hidden_layers', 'num_attention_heads',
    'num_key_value_heads', 'hidden_act', 'max_position_embeddings', 'initializer_range', 'rms_norm_eps',
    'rope_theta', 'rope_scaling', 'attention_bias', 'attention_dropout', 'tie_word_embeddings', 'bos_token_id',
    'eos_token_id', 'pad_token_id',
)  # fmt: skip

# what LongBench/pred.py sets (its argparse defaults) when an option is not given
DEFAULT_OPTIONS: dict[str, Any] = {
    'use_centroids': False,
    'use_replacement': False,
    'percentiles_lst': [],
    'percent_clusters_lst': [],
    'cluster_interval': 1024,
    'inference_tp': 1,
}


def llama_as_qwen3(llama: PretrainedConfig) -> Qwen3Config:
    """The Qwen3Config of the Multipole decoder that computes what a Llama config describes."""
    if getattr(llama, 'mlp_bias', False):
        raise ValueError('mlp_bias=True has no counterpart in the Qwen3 decoder')
    if getattr(llama, 'pretraining_tp', 1) != 1:
        raise ValueError('pretraining_tp != 1 is not supported')
    fields = {k: getattr(llama, k) for k in LLAMA_FIELDS if hasattr(llama, k)}
    head_dim = getattr(llama, 'head_dim', None) or llama.hidden_size // llama.num_attention_heads
    return Qwen3Config(
        **fields,
        head_dim=head_dim,
        qk_norm=False,
        use_sliding_window=False,
        sliding_window=None,
        max_window_layers=llama.num_hidden_layers,
        torch_dtype=getattr(llama, 'torch_dtype', None),
    )


def multipole_config(path: str, attn_implementation: str = 'flash_attention_2', **options: Any) -> Qwen3Config:
    """The config of ``path`` as a Qwen3Config with the Multipole options set (pred.py's defaults otherwise)."""
    config = AutoConfig.from_pretrained(path)
    if config.model_type == 'llama':
        config = llama_as_qwen3(config)
    elif config.model_type != 'qwen3':
        raise ValueError(f'{path}: model_type {config.model_type!r}; the Multipole decoder is Qwen3 / Llama only')
    for key, value in (DEFAULT_OPTIONS | options).items():
        setattr(config, key, value)
    # as LongBench/pred.py
    config._attn_implementation = attn_implementation
    if attn_implementation == 'flash_attention_2':
        config._flash_attn_2_enabled = True
    return config


def load_model(
    path: str,
    device: str | torch.device = 'cuda',
    dtype: torch.dtype = torch.bfloat16,
    attn_implementation: str = 'flash_attention_2',
    **options: Any,
) -> Qwen3ForCausalLM:
    """A Qwen3 or Llama checkpoint in the Multipole decoder, in eval mode on ``device``."""
    config = multipole_config(path, attn_implementation, **options)
    model = Qwen3ForCausalLM.from_pretrained(
        path, config=config, torch_dtype=dtype, attn_implementation=attn_implementation
    )
    return model.to(device).eval()
