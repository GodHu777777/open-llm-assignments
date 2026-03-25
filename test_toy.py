import sys
sys.path.insert(0, ".")

import pytest

import torch
from torch.testing import assert_close

from src import matmul_with_importance, matmul_with_multi_head

ATOL = 1e-4
RTOL = 1e-4
SEED = 42
DEVICE = "cpu"
DTYPE = torch.float32


def _reference_multi_head(input: torch.Tensor, weight: torch.Tensor, num_heads: int) -> torch.Tensor:
    b, s, h = input.shape
    e = weight.shape[1]
    hd = h // num_heads
    a2 = input.reshape(b, s, num_heads, hd)
    w2 = weight.reshape(num_heads, hd, e)
    return torch.einsum("bsnd,nde->bsne", a2, w2)


def _importance_mask(probs: torch.Tensor, top_p: float, top_k: int | None) -> torch.Tensor:
    b, s = probs.shape
    top_p_mask = probs >= top_p
    if top_k is None or top_k == s:
        top_k_mask = torch.ones((b, s), dtype=torch.bool, device=probs.device)
    else:
        idx = torch.topk(probs, k=top_k, dim=-1, largest=True, sorted=False).indices
        top_k_mask = torch.zeros((b, s), dtype=torch.bool, device=probs.device)
        top_k_mask.scatter_(-1, idx, True)
    return top_p_mask & top_k_mask


def _reference_importance_output(
    input: torch.Tensor, weight: torch.Tensor, probs: torch.Tensor, num_heads: int, top_p: float, top_k: int | None
) -> tuple[torch.Tensor, torch.Tensor]:
    mask = _importance_mask(probs, top_p, top_k)
    selected = input[mask]
    t, h = selected.shape
    e = weight.shape[1]
    hd = h // num_heads
    a3 = selected.reshape(t, num_heads, hd)
    w2 = weight.reshape(num_heads, hd, e)
    out = torch.einsum("tnd,nde->tne", a3, w2)
    return out, mask


@pytest.mark.parametrize(
    "b,s,h,nh,e",
    [
        (2, 5, 4, 2, 3),
        (3, 4, 8, 4, 2),
        (1, 7, 6, 3, 5),
    ],
)
def test_task1_multi_head_matmul(b, s, h, nh, e):
    torch.manual_seed(SEED)
    input = torch.randn(b, s, h, device=DEVICE, dtype=DTYPE)
    weight = torch.randn(h, e, device=DEVICE, dtype=DTYPE)

    output = matmul_with_multi_head(input=input, weight=weight, num_heads=nh)
    output_ref = _reference_multi_head(input=input, weight=weight, num_heads=nh)
    assert_close(output, output_ref, atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize(
    "b,s,h,nh,e,top_p,top_k",
    [
        (2, 5, 4, 2, 3, 0.7, 2),
        (2, 6, 6, 3, 4, 0.0, None),
        (3, 4, 8, 2, 2, 1.0, 1),
    ],
)
def test_task2_importance_output_and_mask_behavior(b, s, h, nh, e, top_p, top_k):
    torch.manual_seed(SEED)
    input = torch.randn(b, s, h, device=DEVICE, dtype=DTYPE)
    weight = torch.randn(h, e, device=DEVICE, dtype=DTYPE)
    probs = torch.rand(b, s, device=DEVICE, dtype=DTYPE)

    output, grad_input, grad_weight = matmul_with_importance(
        input=input,
        weight=weight,
        probs=probs,
        num_heads=nh,
        top_p=top_p,
        top_k=top_k,
    )
    output_ref, _ = _reference_importance_output(
        input=input, weight=weight, probs=probs, num_heads=nh, top_p=top_p, top_k=top_k
    )

    assert_close(output, output_ref, atol=ATOL, rtol=RTOL)
    assert grad_input is None
    assert grad_weight is None


def test_task3_gradients_and_no_side_effects():
    b, s, h, nh, e = 2, 5, 4, 2, 3
    top_p, top_k = 0.65, 3
    torch.manual_seed(SEED)

    input = torch.randn(b, s, h, device=DEVICE, dtype=DTYPE)
    weight = torch.randn(h, e, device=DEVICE, dtype=DTYPE)
    probs = torch.rand(b, s, device=DEVICE, dtype=DTYPE)

    input_before = input.clone()
    weight_before = weight.clone()
    input_req_before = input.requires_grad
    weight_req_before = weight.requires_grad

    output_ref, mask = _reference_importance_output(
        input=input, weight=weight, probs=probs, num_heads=nh, top_p=top_p, top_k=top_k
    )
    grad_output = torch.randn_like(output_ref)

    input_ref = input.detach().clone().requires_grad_(True)
    weight_ref = weight.detach().clone().requires_grad_(True)
    output_ref_for_grad, _ = _reference_importance_output(
        input=input_ref,
        weight=weight_ref,
        probs=probs,
        num_heads=nh,
        top_p=top_p,
        top_k=top_k,
    )
    grad_input_ref, grad_weight_ref = torch.autograd.grad(
        outputs=output_ref_for_grad,
        inputs=(input_ref, weight_ref),
        grad_outputs=grad_output,
    )

    output, grad_input, grad_weight = matmul_with_importance(
        input=input,
        weight=weight,
        probs=probs,
        grad_output=grad_output,
        num_heads=nh,
        top_p=top_p,
        top_k=top_k,
    )

    assert_close(output, output_ref, atol=ATOL, rtol=RTOL)
    assert_close(grad_input, grad_input_ref, atol=ATOL, rtol=RTOL)
    assert_close(grad_weight, grad_weight_ref, atol=ATOL, rtol=RTOL)

    # ensure no in-place mutation or requires_grad side effects.
    assert_close(input, input_before, atol=0.0, rtol=0.0)
    assert_close(weight, weight_before, atol=0.0, rtol=0.0)
    assert input.requires_grad == input_req_before
    assert weight.requires_grad == weight_req_before
    assert mask.dtype == torch.bool


if __name__ == "__main__":
    pytest.main()
