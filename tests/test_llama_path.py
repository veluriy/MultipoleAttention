"""The Llama path of the Multipole decoder (multipoleattention/models.py) computes what the fork's LlamaForCausalLM
computes: a tiny random Llama on the CPU (prefill and one decode step), and Llama-3.1-8B-Instruct on a GPU."""

import json
import os
from pathlib import Path

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from conftest import requires_llama31
from multipoleattention.models import llama_as_qwen3, load_model, multipole_config


def tiny_llama(tmp_path: Path) -> Path:
    config = LlamaConfig(
        vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=4096, rms_norm_eps=1e-5, rope_theta=500000.0,
        rope_scaling={'rope_type': 'llama3', 'factor': 8.0, 'low_freq_factor': 1.0, 'high_freq_factor': 4.0,
                      'original_max_position_embeddings': 1024},
    )  # fmt: skip
    torch.manual_seed(0)
    model = LlamaForCausalLM(config).eval()
    model.save_pretrained(tmp_path)
    return tmp_path


def test_config_fields(tmp_path: Path) -> None:
    path = tiny_llama(tmp_path)
    config = multipole_config(str(path), 'eager', use_centroids=True, percentiles_lst=[256.0])
    assert config.model_type == 'qwen3' and config.qk_norm is False
    assert config.head_dim == 64 and config.num_key_value_heads == 2
    assert config.rope_scaling['rope_type'] == 'llama3'
    assert config.use_centroids is True and config.percentiles_lst == [256.0] and config.use_replacement is False


def test_mlp_bias_rejected() -> None:
    with pytest.raises(ValueError):
        llama_as_qwen3(LlamaConfig(mlp_bias=True))


@torch.inference_mode()
def test_tiny_llama_logits(tmp_path: Path) -> None:
    path = tiny_llama(tmp_path)
    ref = LlamaForCausalLM.from_pretrained(path, torch_dtype=torch.float32, attn_implementation='eager').eval()
    model = load_model(str(path), 'cpu', torch.float32, 'eager')
    assert isinstance(model.model.layers[0].self_attn.q_norm, torch.nn.Identity)
    ids = torch.randint(0, 512, (2, 300), generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(model(ids).logits, ref(ids).logits, rtol=0, atol=1e-5)
    # prefill all but the last token, then one decode step through the cache
    a = model(ids[:, :-1], use_cache=True)
    b = ref(ids[:, :-1], use_cache=True)
    step_a = model(ids[:, -1:], past_key_values=a.past_key_values, use_cache=True).logits
    step_b = ref(ids[:, -1:], past_key_values=b.past_key_values, use_cache=True).logits
    torch.testing.assert_close(step_a, step_b, rtol=0, atol=1e-5)


@requires_llama31
@torch.inference_mode()
def test_llama31_logits() -> None:
    """Llama-3.1-8B-Instruct, 2K tokens of a LongBench prompt, bf16 + FlashAttention-2 (as the harness runs it)."""
    from transformers import AutoTokenizer

    path = os.environ['LLAMA31']
    data = os.environ.get('LONGBENCH_DATA', '')
    tok = AutoTokenizer.from_pretrained(path)
    if data:
        text = json.loads(Path(data, 'lb_qasper', 'validation.jsonl').open().readline())['input']
    else:
        text = 'The quick brown fox jumps over the lazy dog. ' * 400
    ids = tok(text, add_special_tokens=False, return_tensors='pt').input_ids[:, :2048].cuda()
    ref = LlamaForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, attn_implementation='flash_attention_2')
    a = ref.cuda().eval()(ids).logits.float()
    del ref
    torch.cuda.empty_cache()
    b = load_model(path).cuda()(ids).logits.float()
    diff = float((a - b).abs().max())
    top1 = float((a.argmax(-1) == b.argmax(-1)).float().mean())
    print(json.dumps({'tokens': ids.shape[1], 'max_abs_logit_diff': diff, 'top1_agreement': top1}))
    assert diff == 0.0 and top1 == 1.0
