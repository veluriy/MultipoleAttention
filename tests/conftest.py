"""Shared helpers of the tests. GPU tests run only on the GPUs the upstream kernels accept by name
(kernel_wrappers.py: A6000 / A5000 / A100 / H100 / L40S); the Llama-3.1 test needs LLAMA31 = the checkpoint dir."""

import os

import pytest
import torch

KERNEL_GPUS = ('A6000', 'A5000', 'A100', 'H100', 'L40S')


def kernel_gpu() -> bool:
    return torch.cuda.is_available() and any(n in torch.cuda.get_device_name() for n in KERNEL_GPUS)


requires_kernel_gpu = pytest.mark.skipif(not kernel_gpu(), reason='needs a GPU the upstream kernels accept')
requires_llama31 = pytest.mark.skipif(
    not (torch.cuda.is_available() and os.environ.get('LLAMA31')), reason='needs a GPU and LLAMA31'
)
