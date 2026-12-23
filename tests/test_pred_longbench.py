"""LongBench/pred_longbench.py: settings that share one prefill give what each gives in its own run.

With the deterministic clustering stand-in (conftest), every setting's tokens after a shared prefill equal those of a
fresh model configured for that setting alone (prefill, then greedy decoding through the cache, 150 tokens with one
decode-time cluster update), whatever ran before it.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import torch
from transformers import DynamicCache

from conftest import requires_kernel_gpu
from test_batch import PROMPT, tiny_config, tiny_model, tokens

HARNESS = Path(__file__).resolve().parents[1] / 'LongBench' / 'pred_longbench.py'
SETTINGS = ['mpattn@64', 'full', 'sqattn@128', 'mpattn+var@64', 'sqattn+var@64', 'mpattn+varmass@64', 'mpattn@64']
STEPS = 150


def harness() -> Any:
    spec = importlib.util.spec_from_file_location('pred_longbench', HARNESS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Tok:
    @staticmethod
    def decode(tokens: list[int], skip_special_tokens: bool = True) -> str:
        return ' '.join(map(str, tokens))


@torch.inference_mode()
def alone(setting: Any, ids: torch.Tensor) -> str:
    config = tiny_config(use_centroids=setting.use_centroids, use_replacement=setting.use_replacement,
                         centroid_variance=setting.centroid_variance, percentiles_lst=[setting.budget])  # fmt: skip
    model = tiny_model(config)
    cache = DynamicCache()
    token = int(model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[0, -1].argmax())
    out = [token]
    while len(out) < STEPS:
        step = torch.tensor([[out[-1]]], device='cuda')
        out.append(int(model(input_ids=step, past_key_values=cache, use_cache=True).logits[0, -1].argmax()))
    return Tok.decode(out)


@requires_kernel_gpu
def test_shared_prefill_equals_separate_runs(deterministic_clustering: None) -> None:
    pred = harness()
    settings = [pred.Setting.parse(s) for s in SETTINGS]
    model = tiny_model(tiny_config())
    stats = pred.LookupStats()
    try:
        ids, _ = tokens(1, 4)
        record = pred.run_sample(model, Tok(), ids, settings, STEPS, {-1}, 0, stats)
    finally:
        pred.modeling_qwen3.centroid_lookup = stats.lookup
    assert record['clustered_length'] == PROMPT - 10 - 138 and record['num_clusters'] == 72
    assert all(n == STEPS for n in record['ntok'].values())
    assert record['keys_read']['full'] is None and 0 < record['keys_read']['mpattn@64'] <= 64
    for setting in settings:
        assert record['pred'][setting.name] == alone(setting, ids), setting.name
    assert len({record['pred'][s] for s in SETTINGS}) > 2  # the settings do differ
