"""Shared helpers of the tests. GPU tests need compute capability 8.0 or higher (the kernels' requirement); the
Llama-3.1 test needs LLAMA31 = the checkpoint dir."""

import importlib.util
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Iterator

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')  # before CUDA starts: deterministic cuBLAS when asked

import pytest
import torch

def kernel_gpu() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


requires_kernel_gpu = pytest.mark.skipif(not kernel_gpu(), reason='needs a GPU of compute capability >= 8.0')
requires_llama31 = pytest.mark.skipif(
    not (torch.cuda.is_available() and os.environ.get('LLAMA31')), reason='needs a GPU and LLAMA31'
)


UPSTREAM = 'db65e51d582b9bcb89807b9d9397c3532d1099ef'  # SqueezeAILab/MultipoleAttention, the commit this fork starts from
REPO = Path(__file__).resolve().parents[1]


def upstream_source(path: str) -> str:
    return subprocess.run(['git', '-C', str(REPO), 'show', f'{UPSTREAM}:{path}'], check=True, capture_output=True,
                          text=True).stdout  # fmt: skip


@pytest.fixture(scope='session')
def upstream_kernels(tmp_path_factory: pytest.TempPathFactory) -> types.ModuleType:
    """multipoleattention/kernel_wrappers.py of the upstream commit with its own kernels.py (real files: Triton reads
    the source of a jitted function)."""
    directory = tmp_path_factory.mktemp('upstream')
    (directory / 'mp_upstream_kernels.py').write_text(upstream_source('multipoleattention/kernels.py'))
    wrappers = upstream_source('multipoleattention/kernel_wrappers.py')
    wrappers = wrappers.replace('from multipoleattention.kernels import', 'from mp_upstream_kernels import')
    (directory / 'mp_upstream_kernel_wrappers.py').write_text(wrappers)
    sys.path.insert(0, str(directory))
    return importlib.import_module('mp_upstream_kernel_wrappers')


@pytest.fixture(scope='session')
def upstream_modeling(tmp_path_factory: pytest.TempPathFactory) -> types.ModuleType:
    """transformers/models/qwen3/modeling_qwen3.py of the upstream commit, loaded inside the fork's package (its
    relative imports resolve there; it calls the fork's multipoleattention)."""
    path = tmp_path_factory.mktemp('upstream_modeling') / 'modeling_qwen3.py'
    path.write_text(upstream_source('transformers/src/transformers/models/qwen3/modeling_qwen3.py'))
    name = 'transformers.models.qwen3.upstream_modeling_qwen3'
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def deterministic_block_kmeans(data, num_clusters, lloyd_iters=10, chunk_size=16384):  # type: ignore[no-untyped-def]
    """Stand-in for block_kmeans with no randomness and no atomics: cluster j = the j-th run of N/K keys."""
    H, N, D = data.shape
    K = min(num_clusters, N)
    assert N % K == 0
    centroids = data.float().reshape(H, K, N // K, D).mean(2)
    labels = (torch.arange(N, device=data.device) // (N // K)).expand(H, N).contiguous()
    counts = torch.full((H, K), N // K, device=data.device)
    return centroids.to(data.dtype), counts.to(data.dtype), labels


def deterministic_append(data_new, centroids_old, counts_old, refine_data, k_extra, lloyd_iters=3, chunk_size=16384):  # type: ignore[no-untyped-def]
    """Stand-in for sequential_kmeans_append: new centroids = runs of the new keys; one exact nearest assignment."""
    H, M, D = data_new.shape
    new = data_new.float().reshape(H, k_extra, M // k_extra, D).mean(2)
    centroids = torch.cat([centroids_old.float(), new], dim=1)
    labels = torch.empty(refine_data.shape[:2], dtype=torch.long, device=data_new.device)
    for s in range(0, refine_data.shape[1], 256):
        x = refine_data[:, s : s + 256].float()
        labels[:, s : s + 256] = ((x[:, :, None, :] - centroids[:, None, :, :]) ** 2).sum(-1).argmin(-1)
    counts = torch.zeros(centroids.shape[:2], device=data_new.device).scatter_add_(
        1, labels, torch.ones(labels.shape, device=data_new.device)
    )
    return centroids.to(data_new.dtype), counts, labels


@pytest.fixture
def deterministic_clustering(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Deterministic k-means stand-ins, and PyTorch's deterministic algorithms: the value means (bf16 index_add_)
    and the key variances (scatter_add_) otherwise add in a run-dependent order."""
    import multipoleattention.clustering as clustering

    monkeypatch.setattr(clustering, 'block_kmeans', deterministic_block_kmeans)
    monkeypatch.setattr(clustering, 'sequential_kmeans_append', deterministic_append)
    torch.use_deterministic_algorithms(True, warn_only=True)
    yield
    torch.use_deterministic_algorithms(False)


@pytest.fixture
def listed_gpu_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """On a GPU upstream does not list, report it as an RTX A6000 (whose block sizes the fork uses there), so that
    the upstream kernels run for comparison."""
    from multipoleattention.kernel_wrappers import block_sizes

    name = torch.cuda.get_device_name()
    listed = any(n in name for n in ('A6000', 'A5000', 'A100', 'H100', 'L40S'))
    if not listed:
        assert block_sizes(name) == block_sizes('NVIDIA RTX A6000')
        monkeypatch.setattr(torch.cuda, 'get_device_name', lambda *args: 'NVIDIA RTX A6000')
