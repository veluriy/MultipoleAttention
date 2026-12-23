"""End-to-end decode speed and GPU memory of the Multipole settings on one GPU, at batch B (B copies of one prompt).

The measurement follows the YUI-KV comparison runs (mp_perf.py of its reproduction, 2026-12-21), now on this fork's
code: Llama checkpoints through multipoleattention/models.py, batch B > 1 through the folded decode path, and the
settings of multipoleattention/settings.py. For every setting, context length N and batch B:

1. warm-up pass (not recorded): prefill + 130 decode steps, so that torch.compile has compiled the k-means of the
   prefill and of the decode-time cluster update (the first update comes within 128 steps);
2. timed pass on a fresh DynamicCache: prefill (logits of the last position only; wall time, GPU peak; GPU time of the
   index build from CUDA events: run_clustering_online, the value means, the key variances), memory after the prefill
   (the KV of the cache, the state the attention modules keep: centroids, labels, cluster sizes, value means, key
   variances, RoPE caches), then the decode: 4 warm-up steps, then 4 x 64 steps with a sync before and after (the next
   token stays on the GPU); ms per step (one token of every sequence), its GPU peak (reset after the prefill), and the
   GPU time of the decode-time cluster updates;
3. 16 decode steps under the profiler: GPU time per step inside ranges around the Multipole calls (mp.lookup,
   mp.k_idx, mp.replacement, mp.sparse_attn, mp.cluster_update, mp.flash_attn) and around the attention module;
4. kernel alone: the arguments of those calls in layer KERNEL_LAYER at the last profiled step, each call timed alone
   with triton.testing.do_bench (as benchmark/benchmark_kernels.py).

The prefill runs the MLP in chunks of ``--mlp-chunk`` tokens (config mlp_chunk_size) so that 128K tokens fit on a 48 GB
GPU; decode steps are unchanged. An out-of-memory error is recorded and the next run goes on.

usage: python benchmark/benchmark_e2e.py --model DIR --tokens FILE --out FILE.json --settings full,mpattn@1024
           --lengths 131072 --batches 1
       FILE: JSON with 'input_ids' (and 'sha256'); its first N ids are the prompt.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from pathlib import Path
from typing import Any, Callable

import torch
import triton
from torch.autograd import DeviceType
from transformers import DynamicCache
from transformers.models.qwen3 import modeling_qwen3

from multipoleattention.models import load_model
from multipoleattention.settings import Setting

WARMUP, STEPS, REPEATS, PROFILED, WARM_PASS_STEPS = 4, 64, 4, 16, 130
KERNEL_LAYER = 16
STATE_ATTRS = ('cluster_centers_lst', 'centroid_labels_lst', 'num_keys_list', 'cluster_labels_list_orig',
               'value_centers_lst', 'key_variances_lst', '_cos_cache', '_sin_cache')  # fmt: skip

CURRENT_LAYER = [-1]
STASH: dict[str, list[tuple[Callable[..., Any], tuple[Any, ...], dict[str, Any]]]] = {}
STASH_ON = [False]
EVENTS: dict[str, list[tuple[torch.cuda.Event, torch.cuda.Event]]] = {
    'cluster_build': [], 'value_means': [], 'key_variances': [], 'cluster_update': []}  # fmt: skip


def wrap(name: str, fn: Callable[..., Any], events: str | None = None) -> Callable[..., Any]:
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        if STASH_ON[0] and CURRENT_LAYER[0] == KERNEL_LAYER:
            STASH.setdefault(name, []).append((fn, args, kwargs))
        timer = None
        if events is not None:
            timer = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            timer[0].record()
        with torch.profiler.record_function(f'mp.{name}'):
            out = fn(*args, **kwargs)
        if timer is not None:
            timer[1].record()
            EVENTS[events].append(timer)
        return out

    return wrapped


for _name, _attr, _events in (('lookup', 'centroid_lookup', None), ('k_idx', 'compute_k_idx_optimized', None),
                              ('replacement', 'centroid_replacement_kernel', None),
                              ('sparse_attn', 'dynamic_sparse_attention', None),
                              ('cluster_build', 'run_clustering_online', 'cluster_build'),
                              ('value_means', 'cluster_value_means', 'value_means'),
                              ('key_variances', 'cluster_key_variances', 'key_variances'),
                              ('cluster_update', 'run_clustering_online_update', 'cluster_update')):  # fmt: skip
    setattr(modeling_qwen3, _attr, wrap(_name, getattr(modeling_qwen3, _attr), _events))


class AttentionFunctions:
    """The fork's ALL_ATTENTION_FUNCTIONS with every function wrapped as mp.flash_attn."""

    def __init__(self, functions: Any) -> None:
        self.functions = functions

    def __getitem__(self, key: str) -> Callable[..., Any]:
        return wrap('flash_attn', self.functions[key])


modeling_qwen3.ALL_ATTENTION_FUNCTIONS = AttentionFunctions(modeling_qwen3.ALL_ATTENTION_FUNCTIONS)
_attention_forward = modeling_qwen3.Qwen3Attention.forward


def attention_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
    CURRENT_LAYER[0] = self.layer_idx
    with torch.profiler.record_function('mp.attn_module'):
        return _attention_forward(self, *args, **kwargs)


modeling_qwen3.Qwen3Attention.forward = attention_forward


def status_mib(field: str) -> float | None:
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith(field + ':'):
            return int(line.split()[1]) / 1024
    return None


def reset_peak_rss() -> None:
    try:
        Path('/proc/self/clear_refs').write_text('5')
    except OSError:
        pass


def tensor_bytes(obj: Any, seen: set[int]) -> int:
    if isinstance(obj, torch.Tensor):
        storage = obj.untyped_storage()
        if storage.data_ptr() in seen:
            return 0
        seen.add(storage.data_ptr())
        return storage.nbytes()
    if isinstance(obj, (list, tuple)):
        return sum(tensor_bytes(item, seen) for item in obj)
    return 0


def module_state(model: Any) -> dict[str, int]:
    seen: set[int] = set()
    out: dict[str, int] = {}
    for layer in model.model.layers:
        for attr in STATE_ATTRS:
            size = tensor_bytes(getattr(layer.self_attn, attr, None), seen)
            if size:
                out[attr] = out.get(attr, 0) + size
    return out


def reset_state(model: Any) -> None:
    for layer in model.model.layers:
        attn = layer.self_attn
        for attr in STATE_ATTRS:
            if hasattr(attn, attr):
                setattr(attn, attr, None)
        attn.num_clusters_lst, attn.past_seen_tokens, attn.clustered_length, attn.clustered_offset = None, 0, 0, 0


def step(model: Any, cache: DynamicCache, token: torch.Tensor) -> torch.Tensor:
    logits = model(input_ids=token, past_key_values=cache, use_cache=True, logits_to_keep=1).logits
    return logits[:, -1:].argmax(-1)


def prefill(model: Any, ids: torch.Tensor) -> tuple[DynamicCache, torch.Tensor]:
    cache = DynamicCache()
    logits = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1).logits
    return cache, logits[:, -1:].argmax(-1)


def subtree_kernel_ms(event: Any) -> float:
    """GPU ms of the kernels an event launched itself or through its children."""
    own = sum(kernel.duration for kernel in event.kernels) / 1000
    return own + sum(subtree_kernel_ms(child) for child in event.cpu_children)


def range_times(prof: Any) -> dict[str, float]:
    out: dict[str, float] = {}
    for event in prof.events():
        if event.name.startswith('mp.') and event.device_type == DeviceType.CPU:
            out[event.name] = out.get(event.name, 0.0) + subtree_kernel_ms(event)
    return out


def kernel_alone() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, calls in STASH.items():
        for index, (fn, args, kwargs) in enumerate(calls):
            q20, q50, q80 = triton.testing.do_bench(lambda: fn(*args, **kwargs), warmup=25, rep=200,
                                                    quantiles=[0.2, 0.5, 0.8])  # fmt: skip
            out[f'{name}#{index}'] = {'median_ms': q50, 'p20_ms': q20, 'p80_ms': q80}
    return out


def gpu_ms(name: str) -> float:
    return sum(s.elapsed_time(e) for s, e in EVENTS[name])


def measure(model: Any, ids: torch.Tensor) -> dict[str, Any]:
    rec: dict[str, Any] = {}
    # 1. warm-up pass
    reset_state(model)
    cache, token = prefill(model, ids)
    for _ in range(WARM_PASS_STEPS):
        token = step(model, cache, token)
    del cache, token
    reset_state(model)
    gc.collect()
    torch.cuda.empty_cache()
    for timers in EVENTS.values():
        timers.clear()
    # 2. timed pass
    reset_peak_rss()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    cache, token = prefill(model, ids)
    torch.cuda.synchronize()
    rec['prefill_s'] = time.perf_counter() - t0
    rec['prefill_peak_bytes'] = torch.cuda.max_memory_allocated()
    rec['prefill_cluster_build_gpu_ms'] = gpu_ms('cluster_build')
    rec['prefill_value_means_gpu_ms'] = gpu_ms('value_means')
    rec['prefill_key_variances_gpu_ms'] = gpu_ms('key_variances')
    rec['prefill_index_gpu_ms'] = sum(rec[f'prefill_{k}_gpu_ms'] for k in ('cluster_build', 'value_means', 'key_variances'))
    rec['prefill_rss_mib'], rec['prefill_rss_peak_mib'] = status_mib('VmRSS'), status_mib('VmHWM')
    rec['kv_bytes'] = sum(tensor_bytes(t, set()) for t in list(cache.key_cache) + list(cache.value_cache))
    rec['module_state_bytes'] = module_state(model)
    rec['after_prefill_bytes'] = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    reset_peak_rss()
    EVENTS['cluster_update'].clear()
    for _ in range(WARMUP):
        token = step(model, cache, token)
    runs = []
    for _ in range(REPEATS):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(STEPS):
            token = step(model, cache, token)
        torch.cuda.synchronize()
        runs.append(1000 * (time.perf_counter() - t0) / STEPS)
    rec['e6_ms_runs'], rec['e6_ms'] = runs, statistics.median(runs)
    rec['tok_s'] = ids.shape[0] * 1000 / rec['e6_ms']
    rec['decode_steps_total'] = WARMUP + REPEATS * STEPS
    rec['decode_peak_bytes'] = torch.cuda.max_memory_allocated()
    rec['after_decode_bytes'] = torch.cuda.memory_allocated()
    rec['rss_mib'], rec['rss_peak_mib'] = status_mib('VmRSS'), status_mib('VmHWM')
    updates = [s.elapsed_time(e) for s, e in EVENTS['cluster_update']]
    rec['cluster_update_calls'] = len(updates)
    rec['cluster_update_gpu_ms_total'] = sum(updates)
    # 3. profile (the arguments of the last profiled step are kept for 4.)
    STASH.clear()
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as prof:
        for index in range(PROFILED):
            STASH_ON[0] = index == PROFILED - 1
            if STASH_ON[0]:
                STASH.clear()
            token = step(model, cache, token)
        torch.cuda.synchronize()
    STASH_ON[0] = False
    rec['profile_range_ms_per_step'] = {k: v / PROFILED for k, v in range_times(prof).items()}
    # 4. kernel alone
    try:
        rec['kernel_alone'] = kernel_alone()
        rec['kernel_layer'] = KERNEL_LAYER
    except Exception as e:  # noqa: BLE001
        rec['kernel_alone_error'] = f'{type(e).__name__}: {str(e)[:300]}'
    STASH.clear()
    del cache, token
    reset_state(model)
    gc.collect()
    torch.cuda.empty_cache()
    return rec


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--model', required=True)
    parser.add_argument('--tokens', required=True, help="JSON with 'input_ids'; the first N ids are the prompt")
    parser.add_argument('--out', required=True, help='JSON list of records (appended)')
    parser.add_argument('--settings', required=True, help='comma separated (multipoleattention/settings.py)')
    parser.add_argument('--lengths', default='131072', help='comma separated context lengths')
    parser.add_argument('--batches', default='1', help='comma separated batch sizes')
    parser.add_argument('--percent_clusters', type=float, default=6.25)
    parser.add_argument('--cluster_interval', type=int, default=128)
    parser.add_argument('--mlp-chunk', type=int, default=16384)
    args = parser.parse_args()

    data = json.loads(Path(args.tokens).read_text())
    out_file = Path(args.out)
    results: list[dict[str, Any]] = json.loads(out_file.read_text()) if out_file.exists() else []
    for name in args.settings.split(','):
        setting = Setting.parse(name)
        model = load_model(args.model, percent_clusters_lst=[args.percent_clusters] if setting.use_centroids else [],
                           cluster_interval=args.cluster_interval, mlp_chunk_size=args.mlp_chunk,
                           **setting.options())  # fmt: skip
        weights = torch.cuda.memory_allocated()
        for n in map(int, args.lengths.split(',')):
            for batch in map(int, args.batches.split(',')):
                ids = torch.tensor(data['input_ids'][:n], device='cuda')[None].expand(batch, -1).contiguous()
                rec: dict[str, Any] = dict(
                    name=f'{name}_N{n}_B{batch}', setting=name, context=n, batch=batch,
                    prompt=f"tokens:{Path(args.tokens).name}:{data.get('sha256', '')[:12]}",
                    gpu=torch.cuda.get_device_name(), model=args.model, weights_bytes=weights,
                    percent_clusters=args.percent_clusters, cluster_interval=args.cluster_interval,
                    mlp_chunk=args.mlp_chunk, warmup=WARMUP, steps=STEPS, repeats=REPEATS, profiled_steps=PROFILED,
                    torch=torch.__version__,
                )  # fmt: skip
                try:
                    rec.update(measure(model, ids))
                except Exception as e:  # noqa: BLE001  (OOM included: recorded, the next run still goes)
                    rec['error'] = f'{type(e).__name__}: {str(e)[:300]}'
                    rec['peak_at_error_bytes'] = torch.cuda.max_memory_allocated()
                    reset_state(model)
                    gc.collect()
                    torch.cuda.empty_cache()
                results.append(rec)
                print(json.dumps({k: v for k, v in rec.items() if k not in ('kernel_alone',)}), flush=True)
                out_file.write_text(json.dumps(results, indent=1))
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
