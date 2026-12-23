"""Block sizes of the decode kernels: upstream's choice by GPU name, and the A6000 setting for unlisted GPUs."""

from multipoleattention.kernel_wrappers import block_sizes


def test_upstream_names() -> None:
    assert block_sizes('NVIDIA RTX A6000') == (64, 64)
    assert block_sizes('NVIDIA RTX A5000') == (64, 64)
    assert block_sizes('NVIDIA A100-SXM4-40GB') == (128, 128)
    assert block_sizes('NVIDIA A100 80GB PCIe') == (128, 128)
    assert block_sizes('NVIDIA H100 80GB HBM3') == (128, 128)
    assert block_sizes('NVIDIA L40S') == (128, 128)


def test_unlisted_gpus() -> None:
    assert block_sizes('NVIDIA RTX 6000 Ada Generation') == (64, 64)
    assert block_sizes('NVIDIA GeForce RTX 3090') == (64, 64)
