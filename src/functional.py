from typing import Optional, Tuple

import torch


def _split_weight(weight: torch.Tensor, num_heads: int) -> torch.Tensor:
    hidden_size, embed_size = weight.shape
    if hidden_size % num_heads != 0:
        raise ValueError("hidden_size must be divisible by num_heads")
    head_dim = hidden_size // num_heads
    return weight.reshape(num_heads, head_dim, embed_size)


def _build_importance_mask(
    probs: torch.Tensor, top_p: float = 1.0, top_k: Optional[int] = None
) -> torch.Tensor:
    seq_len = probs.shape[-1]
    top_p_mask = probs >= top_p

    if top_k is None or top_k == seq_len:
        top_k_mask = torch.ones_like(top_p_mask, dtype=torch.bool)
    else:
        topk_indices = torch.topk(probs, k=top_k, dim=-1, largest=True, sorted=False).indices
        top_k_mask = torch.zeros_like(top_p_mask, dtype=torch.bool)
        top_k_mask.scatter_(dim=-1, index=topk_indices, value=True)

    return top_p_mask & top_k_mask


def matmul_with_multi_head(
    input: torch.Tensor,
    weight: torch.Tensor,
    num_heads: int = 1,
) -> torch.Tensor:
    """Task1: multi-head matrix multiplication.

    Args:
        input: input tensor with shape [b, s, h].
        weight: weight tensor with shape [h, e].
        num_heads: number of heads to split hidden_size.

    Returns:
        output tensor with shape [b, s, nh, e].
    """
    batch_size, seq_len, hidden_size = input.shape
    head_dim = hidden_size // num_heads

    a2 = input.reshape(batch_size, seq_len, num_heads, head_dim)
    w2 = _split_weight(weight, num_heads)
    return torch.einsum("bsnd,nde->bsne", a2, w2)


def matmul_with_importance(
    input: torch.Tensor,
    weight: torch.Tensor,
    probs: torch.Tensor,
    grad_output: Optional[torch.Tensor] = None,
    num_heads: int = 1,
    top_p: float = 1.0,
    top_k: Optional[int] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Task2+Task3: importance-aware multi-head matmul with optional gradients.

    Args:
        input: input tensor with shape [b, s, h].
        weight: weight tensor with shape [h, e].
        probs: importance probability tensor with shape [b, s].
        grad_output: optional output gradient with shape [t, nh, e].
        num_heads: number of heads to split hidden_size.
        top_p: probability threshold for important elements.
        top_k: top-k filter per sequence. None means all positions.

    Returns:
        output: tensor with shape [t, nh, e].
        grad_input: tensor with shape [b, s, h] if grad_output is given, else None.
        grad_weight: tensor with shape [h, e] if grad_output is given, else None.
    """
    importance_mask = _build_importance_mask(probs=probs, top_p=top_p, top_k=top_k)
    selected_input = input[importance_mask]  # [t, h]

    num_selected, hidden_size = selected_input.shape
    head_dim = hidden_size // num_heads
    selected_heads = selected_input.reshape(num_selected, num_heads, head_dim)
    weight_heads = _split_weight(weight, num_heads)
    output = torch.einsum("tnd,nde->tne", selected_heads, weight_heads)

    if grad_output is None:
        return output, None, None

    input_for_grad = input.detach().clone().requires_grad_(True)
    weight_for_grad = weight.detach().clone().requires_grad_(True)

    selected_for_grad = input_for_grad[importance_mask]
    selected_for_grad = selected_for_grad.reshape(num_selected, num_heads, head_dim)
    weight_heads_for_grad = _split_weight(weight_for_grad, num_heads)
    output_for_grad = torch.einsum("tnd,nde->tne", selected_for_grad, weight_heads_for_grad)

    grad_input, grad_weight = torch.autograd.grad(
        outputs=output_for_grad,
        inputs=(input_for_grad, weight_for_grad),
        grad_outputs=grad_output,
        retain_graph=False,
        create_graph=False,
    )

    return output, grad_input, grad_weight
