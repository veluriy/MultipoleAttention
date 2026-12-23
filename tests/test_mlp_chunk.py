"""mlp_chunk_size splits a long forward of the MLP into pieces; the output is the unchunked one."""

import torch
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3MLP


@torch.inference_mode()
def test_chunked_mlp_matches() -> None:
    torch.manual_seed(0)
    config = Qwen3Config(hidden_size=64, intermediate_size=128)
    mlp = Qwen3MLP(config).double()
    x = torch.randn(3, 1000, 64, dtype=torch.float64)
    full = mlp(x)
    for chunk in (7, 300, 2999):
        config.mlp_chunk_size = chunk
        torch.testing.assert_close(mlp(x), full, rtol=0, atol=1e-12)
    # a decode step (one token per sequence) is never split
    config.mlp_chunk_size = 2
    calls = []
    hook = mlp.gate_proj.register_forward_hook(lambda m, i, o: calls.append(i[0].shape))
    mlp(x[:, :1])
    hook.remove()
    assert calls == [torch.Size([3, 1, 64])]
