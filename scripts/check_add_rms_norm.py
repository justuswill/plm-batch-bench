"""Checks nano_batch's fused add + RMSNorm against vLLM's native order for power-of-two and other hidden sizes."""

import sys

import torch

sys.path.insert(0, ".")
from plm_batch_bench.nano_batch import add_rms_norm


class Norm(torch.nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(hidden, dtype=torch.float16, device="cuda"))
        self.variance_epsilon = 1e-5


def check(hidden: int, rows: int = 37) -> None:
    torch.manual_seed(0)
    norm = Norm(hidden)
    x, residual = (torch.randn(rows, hidden, dtype=torch.float16, device="cuda") for _ in range(2))
    out, residual_out = add_rms_norm(x, residual, norm)
    summed = x.float() + residual.float()
    normed = (summed * torch.rsqrt(summed.pow(2).mean(-1, keepdim=True) + norm.variance_epsilon)).half().float()
    reference = (normed * norm.weight.float()).half()
    errors = ((out.float() - reference.float()).abs().max().item(), (residual_out.float() - summed.half().float()).abs().max().item())
    print(f"hidden {hidden}: max abs error out {errors[0]:.3e}, residual {errors[1]:.3e}")
    assert max(errors) <= 2e-2, errors


if __name__ == "__main__":
    check(2048)
    check(3072)
    print("add_rms_norm check passed")
