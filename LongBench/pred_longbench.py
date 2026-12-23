"""Greedy generation on LongBench (Bai et al. 2024, THUDM/LongBench; not LongBench v2, which pred.py evaluates) with
several Multipole settings that share one prefill per sample.

Input: one directory per task, ``<data>/lb_<task>/validation.jsonl``, each row with ``input`` (the full prompt, chat
template applied, LongBench's middle truncation already done), ``outputs`` (references) and ``index``. The prompt is
tokenized as is (no special tokens added). Output: one JSON line per sample with the prediction of every setting;
scoring is left to the caller (the LongBench metrics: token F1, ROUGE-L for gov_report, first line for triviaqa).

Settings (``--configs``, comma separated): see multipoleattention/settings.py (full, mpattn@<budget>, sqattn@<budget>,
mpattn+var@<budget>, sqattn+var@<budget>, mpattn+varmass@<budget>).

``<budget>`` is pred.py's ``--percentiles_lst``. ``--percent_clusters`` (6.25) and ``--cluster_interval`` (128) are
those of LongBench/run_centroid.sh. The prompt is prefilled once (dense attention; the clustering of the prompt runs
inside it, with the value means and the key variances that the settings need), and the first token is taken from its
logits. Every setting then decodes greedily from that state: the KV cache is cropped back to the prompt and the
attention modules' clustering state is restored, so all settings see the same clusters. The RNG is seeded with
``--seed`` before the prefill (k-means initialisation) and before every setting's decode (the decode-time cluster
updates). Generation stops at an EOS id of the tokenizer or the model's generation config, or after the task's
maximum length (``--max-new``).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer, DynamicCache, GenerationConfig
from transformers.models.qwen3 import modeling_qwen3

from multipoleattention.models import load_model
from multipoleattention.settings import Setting

# maximum new tokens per task (LongBench config/dataset2maxlen.json)
MAX_NEW = {'narrativeqa': 128, 'qasper': 128, 'multifieldqa_en': 64, 'hotpotqa': 32, '2wikimqa': 32, 'musique': 32,
           'gov_report': 512, 'triviaqa': 32}  # fmt: skip
STATE = ('num_clusters_lst', 'clustered_length', 'clustered_offset', 'cluster_centers_lst', 'centroid_labels_lst',
         'num_keys_list', 'cluster_labels_list_orig', 'value_centers_lst', 'key_variances_lst', '_cos_cache',
         '_sin_cache')  # fmt: skip
class LookupStats:
    """Keys the centroid lookup selects (summed on the GPU over layers, KV heads and steps; read once per setting)."""

    def __init__(self) -> None:
        self.keys = torch.zeros((), dtype=torch.float64, device='cuda')
        self.heads = 0
        self.lookup = modeling_qwen3.centroid_lookup
        modeling_qwen3.centroid_lookup = self

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        out = self.lookup(*args, **kwargs)
        self.keys += out[0].sum()
        self.heads += out[0].shape[0] * out[0].shape[1]
        return out

    def take(self) -> float | None:
        mean = float(self.keys) / self.heads if self.heads else None
        self.keys.zero_()
        self.heads = 0
        return mean


def attention_modules(model: Any) -> list[Any]:
    return [layer.self_attn for layer in model.model.layers]


def configure(model: Any, use_centroids: bool, use_replacement: bool, variance: str, budget: float) -> None:
    for attn in attention_modules(model):
        attn.use_centroids = use_centroids
        attn.use_replacement = use_replacement
        attn.centroid_variance = variance
        attn.percentiles_lst = [budget]


def snapshot(model: Any) -> list[dict[str, Any]]:
    out = []
    for attn in attention_modules(model):
        state = {k: getattr(attn, k, None) for k in STATE}
        state['num_clusters_lst'] = list(state['num_clusters_lst'] or [])
        out.append(state)
    return out


def restore(model: Any, states: list[dict[str, Any]]) -> None:
    for attn, state in zip(attention_modules(model), states):
        for key, value in state.items():
            setattr(attn, key, list(value) if key == 'num_clusters_lst' else value)


def clear(model: Any) -> None:
    """Drop the clustering state (it would stay allocated until the next prompt's prefill replaces it)."""
    for attn in attention_modules(model):
        for key in STATE:
            setattr(attn, key, None)
        attn.clustered_length = attn.clustered_offset = 0


@torch.inference_mode()
def generate(model: Any, cache: DynamicCache, first: int, max_new: int, eos: set[int]) -> list[int]:
    tokens = [first]
    while tokens[-1] not in eos and len(tokens) < max_new:
        step = torch.tensor([[tokens[-1]]], device='cuda')
        logits = model(input_ids=step, past_key_values=cache, use_cache=True, logits_to_keep=1).logits
        tokens.append(int(logits[0, -1].argmax()))
    return tokens


@torch.inference_mode()
def run_sample(model: Any, tok: Any, ids: torch.Tensor, settings: list[Setting], max_new: int, eos: set[int],
               seed: int, stats: LookupStats) -> dict[str, Any]:  # fmt: skip
    clustered = [s for s in settings if s.use_centroids]
    variance = 'lookup' if any(s.centroid_variance != 'none' for s in clustered) else 'none'
    configure(model, bool(clustered), any(s.use_replacement for s in clustered), variance, 0.0)
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    start = time.perf_counter()
    cache = DynamicCache()
    logits = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1).logits
    first = int(logits[0, -1].argmax())
    torch.cuda.synchronize()
    record: dict[str, Any] = {'prefill_sec': time.perf_counter() - start, 'pred': {}, 'ntok': {}, 'sec': {},
                              'keys_read': {}}  # fmt: skip
    attn = attention_modules(model)[0]
    if clustered:
        record['clustered_length'] = attn.clustered_length
        record['num_clusters'] = attn.num_clusters_lst[0]
    states = snapshot(model)
    n = ids.shape[1]
    for setting in settings:
        restore(model, states)
        cache.crop(n)
        configure(model, setting.use_centroids, setting.use_replacement, setting.centroid_variance, setting.budget)
        torch.manual_seed(seed)
        stats.take()
        start = time.perf_counter()
        tokens = generate(model, cache, first, max_new, eos)
        record['sec'][setting.name] = time.perf_counter() - start
        record['pred'][setting.name] = tok.decode(tokens, skip_special_tokens=True)
        record['ntok'][setting.name] = len(tokens)
        record['keys_read'][setting.name] = stats.take()
    clear(model)
    del cache
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--model', required=True, help='checkpoint directory (Llama or Qwen3)')
    parser.add_argument('--data', required=True, help='directory of lb_<task>/validation.jsonl')
    parser.add_argument('--tasks', required=True, help='comma separated, e.g. narrativeqa,qasper')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--count', type=int, default=50)
    parser.add_argument('--configs', required=True, help='comma separated settings, e.g. full,mpattn@256')
    parser.add_argument('--out', required=True, help='output .jsonl (appended; rows already there are skipped)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--percent_clusters', type=float, default=6.25)
    parser.add_argument('--cluster_interval', type=int, default=128)
    parser.add_argument('--max-new', type=int, default=None, help='override the per-task maximum new tokens')
    args = parser.parse_args()

    settings = [Setting.parse(s) for s in args.configs.split(',')]
    model = load_model(args.model, use_centroids=True, percent_clusters_lst=[args.percent_clusters],
                       percentiles_lst=[0.0], cluster_interval=args.cluster_interval)  # fmt: skip
    tok = AutoTokenizer.from_pretrained(args.model)
    configured = GenerationConfig.from_pretrained(args.model).eos_token_id
    eos = {tok.eos_token_id, *(configured if isinstance(configured, list) else [configured])} - {None}
    stats = LookupStats()
    git = subprocess.run(['git', '-C', str(Path(__file__).parent), 'rev-parse', 'HEAD'], capture_output=True,
                         text=True).stdout.strip()  # fmt: skip
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {(r['task'], r['row']) for r in map(json.loads, out.read_text().splitlines())}
    for task in args.tasks.split(','):
        rows = Path(args.data, f'lb_{task}', 'validation.jsonl').read_text().splitlines()
        for row in range(args.start, min(args.start + args.count, len(rows))):
            if (f'lb_{task}', row) in done:
                continue
            example = json.loads(rows[row])
            ids = tok(example['input'] + example.get('answer_prefix', ''), add_special_tokens=False,
                      return_tensors='pt').input_ids.cuda()  # fmt: skip
            max_new = args.max_new or MAX_NEW[task]
            record = {'task': f'lb_{task}', 'row': row, 'index': example['index'], 'n': int(ids.shape[1]),
                      'max_new': max_new, 'outputs': example['outputs'], 'seed': args.seed, 'git': git,
                      'gpu': torch.cuda.get_device_name(), 'percent_clusters': args.percent_clusters,
                      'cluster_interval': args.cluster_interval}  # fmt: skip
            record |= run_sample(model, tok, ids, settings, max_new, eos, args.seed, stats)
            with out.open('a') as f:
                f.write(json.dumps(record, ensure_ascii=False) + '\n')
            print(task, row, record['n'], f"{record['prefill_sec']:.1f}s",
                  {k: f"{v:.1f}s/{record['ntok'][k]}" for k, v in record['sec'].items()}, flush=True)


if __name__ == '__main__':
    main()
