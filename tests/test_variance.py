"""The variance term of the centroid lookup (centroid_variance = 'lookup' / 'lookup+replacement').

Ranking score of cluster c for the KV head of query heads g = 1..G (kernel _fwd_centroid_simple_kernel_qk):

    S_c = sum_g exp(l_gc + b_gc) / sum_c' |c'| exp(l_gc' + b_gc'),   l_gc = q_g . mu_c / sqrt(d),
    b_gc = (1 / 2d) sum_j q_gj^2 var_cj   (0 upstream)

The clusters are taken in decreasing S_c while the cumulative key count stays within the budget (upstream rule).
With 'lookup+replacement' the replaced clusters weigh |c| exp(l_gc + b_gc) instead of |c| exp(l_gc).
"""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from transformers.models.qwen3 import modeling_qwen3
from transformers.models.qwen3.modeling_qwen3 import cluster_key_variances

from conftest import requires_kernel_gpu
from test_batch import run, tiny_config, tiny_model, tokens

LOG2E = 1.0 / math.log(2.0)


def test_cluster_key_variances() -> None:
    g = torch.Generator().manual_seed(0)
    keys = torch.randn(1, 3, 500, 16, generator=g, dtype=torch.float64).float()
    labels = torch.randint(0, 40, (1, 3, 500), generator=g)
    labels[..., 0] = 39  # cluster 38 may be empty; 39 is not
    labels[labels == 38] = 0
    (out,) = cluster_key_variances(keys, [labels], [40])
    assert out.shape == (1, 3, 40, 16) and out.dtype == keys.dtype
    for h in range(3):
        for c in range(40):
            members = keys[0, h][labels[0, h] == c].double()
            want = members.var(0, unbiased=False) if len(members) else torch.zeros(16, dtype=torch.float64)
            torch.testing.assert_close(out[0, h, c].double(), want, rtol=1e-4, atol=1e-5)


def lookup_inputs(heads: int = 8, groups: int = 4, clusters: int = 700, seed: int = 0) -> dict[str, Any]:
    g = torch.Generator().manual_seed(seed)
    d = 128
    q = (torch.randn(1, heads, groups, d, generator=g) * 1.5).bfloat16().cuda()
    centroids = torch.randn(1, heads, clusters, d, generator=g).bfloat16().cuda()
    num_keys = torch.randint(1, 30, (1, heads, clusters), generator=g)
    num_keys[..., :5] = 0  # empty clusters, as k-means leaves them
    labels = torch.cat([torch.full((int(n),), c) for c, n in enumerate(num_keys[0, 0])])
    labels = labels.expand(1, heads, -1).contiguous()  # head 0's counts; the others' counts are only weights
    variances = (torch.rand(1, heads, clusters, d, generator=g) * 2).bfloat16().cuda()
    return dict(q=q, centroids=centroids, clabels=labels.cuda(), num_keys=num_keys.cuda(), sm_scale=d**-0.5,
                variances=variances)  # fmt: skip


def call(lookup: Any, x: dict[str, Any], budget: float, **kwargs: Any) -> tuple[torch.Tensor, ...]:
    return lookup(x['q'], x['centroids'], x['clabels'], x['num_keys'], x['sm_scale'], budget, x['q'].shape[2], **kwargs)


@requires_kernel_gpu
@pytest.mark.parametrize('budget', [64.0, 1024.0])
def test_default_is_upstream(budget: float, upstream_kernels: Any, listed_gpu_name: None) -> None:
    from multipoleattention.kernel_wrappers import centroid_lookup

    x = lookup_inputs()
    for a, b in zip(call(centroid_lookup, x, budget), call(upstream_kernels.centroid_lookup, x, budget)):
        assert torch.equal(a, b)


@requires_kernel_gpu
@pytest.mark.parametrize('in_qk', [False, True])
def test_zero_variance_is_upstream(in_qk: bool) -> None:
    from multipoleattention.kernel_wrappers import centroid_lookup

    x = lookup_inputs()
    zero = torch.zeros_like(x['variances'])
    for a, b in zip(call(centroid_lookup, x, 256.0), call(centroid_lookup, x, 256.0, variances=zero, variance_in_qk=in_qk)):
        assert torch.equal(a, b)


def reference(x: dict[str, Any], budget: float, with_variance: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """S_c (H, C), the selected clusters (H, C) and l + b (H, G, C) in float64."""
    q, mu, var = x['q'].double()[0], x['centroids'].double()[0], x['variances'].double()[0]
    n = x['num_keys'].double()[0]
    d = q.shape[-1]
    logit = torch.einsum('hgd,hcd->hgc', q, mu) / math.sqrt(d)
    if with_variance:
        logit = logit + torch.einsum('hgd,hcd->hgc', q * q, var) / (2 * d)
    logit = logit.masked_fill((n == 0)[:, None, :], -math.inf)
    weight = torch.exp(logit - logit.amax(-1, keepdim=True))
    score = (weight / (weight * n[:, None, :]).sum(-1, keepdim=True)).sum(1)  # (H, C)
    order = score.argsort(-1, descending=True)
    keep_sorted = n.gather(1, order).cumsum(-1) <= budget
    selected = torch.zeros_like(keep_sorted).scatter(1, order, keep_sorted)
    return score, selected, logit


@requires_kernel_gpu
@pytest.mark.parametrize('budget', [256.0, 1024.0])
@pytest.mark.parametrize('in_qk', [False, True])
def test_variance_against_reference(budget: float, in_qk: bool) -> None:
    from multipoleattention.kernel_wrappers import centroid_lookup

    x = lookup_inputs()
    mask, centroid_mask, qk = call(centroid_lookup, x, budget, variances=x['variances'], variance_in_qk=in_qk)
    score, selected, logit = (t.cpu() for t in reference(x, budget, True))
    plain_logit = reference(x, budget, False)[2].cpu()
    # stored qk (log2 units): l + b with variance_in_qk, l otherwise (bf16)
    want = (logit if in_qk else plain_logit)[None] * LOG2E
    finite = torch.isfinite(want)
    qk = qk.double().cpu()
    assert torch.equal(finite, torch.isfinite(qk))
    torch.testing.assert_close(qk[finite], want[finite], rtol=2e-2, atol=5e-2)
    # the selection: the same clusters except where the score is within rounding of the threshold
    got = centroid_mask[0].cpu()
    n = x['num_keys'][0].cpu()
    assert ((got.double() * n).sum(-1) <= budget).all()
    differ = (got != selected) & (n > 0)  # empty clusters hold no keys (the kernel scores them unmasked)
    threshold = torch.stack([score[h][~selected[h] & (n[h] > 0)].max() for h in range(score.shape[0])])
    close = (score - threshold[:, None]).abs() <= 2e-2 * threshold[:, None]
    assert (differ <= close).all(), int((differ & ~close).sum())
    assert differ.float().mean() < 0.01
    # the variance term changes the ranking (otherwise the test would not test it)
    assert not torch.equal(selected, reference(x, budget, False)[1].cpu())
    # token mask = the selected clusters of every token's label
    assert torch.equal(mask[0], centroid_mask[0].gather(1, x['clabels'][0]))


@requires_kernel_gpu
@pytest.mark.parametrize('mode', ['lookup', 'lookup+replacement'])
def test_model_zero_variance(mode: str, deterministic_clustering: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """In the model (prefill + 150 decode steps, one cluster update), zero variances give the upstream logits and
    the real variances change them."""
    ids, steps = tokens(1, 3)
    base = run(tiny_model(tiny_config()), ids, steps)
    with_variance = run(tiny_model(tiny_config(centroid_variance=mode)), ids, steps)
    real = modeling_qwen3.cluster_key_variances
    calls = []

    def zero(*args: Any) -> Any:
        calls.append(1)
        return [torch.zeros_like(v) for v in real(*args)]

    monkeypatch.setattr(modeling_qwen3, 'cluster_key_variances', zero)
    zeroed = run(tiny_model(tiny_config(centroid_variance=mode)), ids, steps)
    assert len(calls) == 2 * 2  # 2 layers x (prefill + one update)
    assert torch.equal(zeroed, base)
    assert not torch.equal(with_variance, base)
