"""Batch support of the Multipole decode path (the batch is folded into the head axis, modeling_qwen3.fold_batch).

1. Batch 1 is the upstream code: the same tiny model under the upstream modeling_qwen3.py (from git) and under this
   fork gives bit-identical logits over the prefill and 150 decode steps (one decode-time cluster update included).
2. Batch 2 is two batch-1 runs: the centroid-lookup masks of every layer and step and the logits are identical.
   The linear layers compute in float64 here (then round to bf16 as before): in bf16, cuBLAS may take other kernels
   for 2 sequences than for 1, and that rounding flips the occasional cluster at the budget threshold.

The k-means is replaced by a deterministic stand-in (conftest.deterministic_clustering): the upstream k-means draws
random initial centroids for every head in turn, so a batch of 2 draws other numbers than two runs of 1.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3 import modeling_qwen3

from conftest import requires_kernel_gpu

PROMPT, STEPS = 1300, 150  # 1152 clustered keys after the 10 sinks; the first cluster update comes at step 118


def tiny_config(**options: Any) -> Qwen3Config:
    config = Qwen3Config(
        vocab_size=256, hidden_size=1024, intermediate_size=512, num_hidden_layers=2, num_attention_heads=8,
        num_key_value_heads=2, head_dim=128, max_position_embeddings=8192, initializer_range=0.1,
        use_centroids=True, use_replacement=True, percent_clusters_lst=[6.25], percentiles_lst=[64.0],
        cluster_interval=128, inference_tp=1, torch_dtype='bfloat16',
    )  # fmt: skip
    for key, value in options.items():
        setattr(config, key, value)
    config._attn_implementation = 'flash_attention_2'
    return config


def tiny_model(config: Qwen3Config, cls: type = Qwen3ForCausalLM, state: dict | None = None) -> Any:
    torch.manual_seed(0)
    model = cls(config)
    if state is not None:
        model.load_state_dict(state)
    return model.to('cuda', torch.bfloat16).eval()


@torch.inference_mode()
def run(model: Any, ids: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
    """Logits (B, 1 + STEPS, V): the last prompt position, then one per teacher-forced decode step."""
    cache = DynamicCache()
    logits = [model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1].float()]
    for t in range(steps.shape[1]):
        logits.append(model(input_ids=steps[:, t : t + 1], past_key_values=cache, use_cache=True).logits[:, -1].float())
    return torch.stack(logits, 1)


def tokens(batch: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, 256, (batch, PROMPT + STEPS), generator=g).cuda()
    return ids[:, :PROMPT], ids[:, PROMPT:]


@requires_kernel_gpu
@pytest.mark.parametrize('replacement', [True, False])
def test_batch1_matches_upstream(replacement: bool, upstream_modeling: Any, deterministic_clustering: None) -> None:
    config = tiny_config(use_replacement=replacement)
    ours = tiny_model(config)
    upstream = tiny_model(config, upstream_modeling.Qwen3ForCausalLM, ours.state_dict())
    ids, steps = tokens(1, 1)
    a, b = run(ours, ids, steps), run(upstream, ids, steps)
    assert ours.model.layers[0].self_attn.clustered_length == 1280  # the decode-time update ran
    assert torch.equal(a, b)


def float64_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    out = torch.matmul(x.double(), weight.double().t())
    return (out if bias is None else out + bias.double()).to(x.dtype)


@requires_kernel_gpu
@pytest.mark.parametrize('replacement', [True, False])
def test_batch2_is_two_batch1(replacement: bool, deterministic_clustering: None, monkeypatch: pytest.MonkeyPatch) -> None:
    masks: list[torch.Tensor] = []
    lookup = modeling_qwen3.centroid_lookup

    def recording_lookup(*args: Any, **kwargs: Any) -> Any:
        out = lookup(*args, **kwargs)
        masks.append(out[0].squeeze(0).cpu())  # (B * KV heads, clustered keys)
        return out

    monkeypatch.setattr(modeling_qwen3, 'centroid_lookup', recording_lookup)
    monkeypatch.setattr(torch.nn.functional, 'linear', float64_linear)
    model = tiny_model(tiny_config(use_replacement=replacement))
    ids, steps = tokens(2, 2)
    both = run(model, ids, steps)
    batch_masks = masks[:]
    singles, single_masks = [], []
    for i in range(2):
        masks.clear()
        singles.append(run(model, ids[i : i + 1], steps[i : i + 1]))
        single_masks.append(masks[:])
    assert len(batch_masks) == len(single_masks[0]) == len(single_masks[1]) == 2 * STEPS
    heads = batch_masks[0].shape[0] // 2
    for k, mask in enumerate(batch_masks):
        assert torch.equal(mask[:heads], single_masks[0][k]) and torch.equal(mask[heads:], single_masks[1][k]), k
    assert torch.equal(both, torch.cat(singles, 0))
