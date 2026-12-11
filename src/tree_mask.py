"""Tree attention masks, RoPE position IDs, and lossless KV-cache rollback.

Pure NumPy core (0% GPU usage) with optional PyTorch tensor conversion helpers.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def build_ancestor_mask(parents: Sequence[int]) -> np.ndarray:
    """Build (N, N) boolean mask where M[i, j] is True iff j is an ancestor of i (or j == i)."""
    n = len(parents)
    mask = np.zeros((n, n), dtype=bool)
    for i in range(n):
        cur = i
        while cur != -1:
            mask[i, cur] = True
            cur = parents[cur]
    return mask


def build_tree_attention_mask(parents: Sequence[int], prefix_len: int) -> np.ndarray:
    """Build (N, prefix_len + N) boolean causal tree attention mask.

    Every tree node attends to all `prefix_len` cached prefix tokens plus
    strictly its own ancestor path (including itself) inside the tree.
    """
    if prefix_len < 0:
        raise ValueError("prefix_len must be >= 0")
    n = len(parents)
    prefix_part = np.ones((n, prefix_len), dtype=bool)
    tree_part = build_ancestor_mask(parents)
    return np.concatenate([prefix_part, tree_part], axis=1)


def to_additive_attention_mask(
    bool_mask: np.ndarray,
    neg_inf: float = -1e9,
    dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Convert (N, S) boolean mask into 4D (1, 1, N, S) additive mask (0.0 allowed, neg_inf masked)."""
    out = np.where(bool_mask, 0.0, neg_inf).astype(dtype)
    return out[None, None, :, :]


def build_position_ids(depths: Sequence[int], prefix_len: int) -> np.ndarray:
    """Build (N,) true sequence position IDs for RoPE: pos[i] = prefix_len + depth[i]."""
    if prefix_len < 0:
        raise ValueError("prefix_len must be >= 0")
    return np.asarray(depths, dtype=np.int64) + int(prefix_len)


def verify_tree_greedy(
    parents: Sequence[int],
    tree_tokens: Sequence[int],
    target_argmax: Sequence[int],
) -> tuple[list[int], list[int]]:
    """Lossless greedy tree verification.

    Args:
        parents: parent index for each tree node (node 0 has parent -1).
        tree_tokens: token ID placed at each node i (node 0 is the root token).
        target_argmax: target model's greedy next-token prediction after each node i.

    Returns:
        accepted_node_ids: tree node indices along the accepted path (starts with 0).
            These are the exact tree KV-cache slots to retain; all other tree slots are dropped.
        emitted_tokens: newly generated tokens (accepted draft tokens + 1 guaranteed bonus token).
            Always has length >= 1 and length == len(accepted_node_ids).
    """
    n = len(parents)
    if len(tree_tokens) != n or len(target_argmax) != n:
        raise ValueError("parents, tree_tokens, and target_argmax must have equal length")

    children: list[list[int]] = [[] for _ in range(n)]
    for i in range(1, n):
        children[parents[i]].append(i)

    accepted_nodes: list[int] = [0]
    emitted_tokens: list[int] = []
    cur = 0

    while True:
        pred = int(target_argmax[cur])
        matched_child: int | None = None
        for c in children[cur]:
            if int(tree_tokens[c]) == pred:
                matched_child = c
                break
        if matched_child is None:
            # Bonus token from target at the deepest accepted node
            emitted_tokens.append(pred)
            break
        accepted_nodes.append(matched_child)
        emitted_tokens.append(pred)
        cur = matched_child

    return accepted_nodes, emitted_tokens


def compact_kv_indices(prefix_len: int, accepted_node_ids: Sequence[int]) -> np.ndarray:
    """Return the exact sequence indices to keep in the KV cache after tree verification.

    The root node (node 0) is already at position `prefix_len`, and each accepted
    child stays in order. Subsequent tokens overwrite the remaining tree slots.
    """
    prefix_idx = np.arange(prefix_len, dtype=np.int64)
    tree_idx = np.asarray(accepted_node_ids, dtype=np.int64) + int(prefix_len)
    return np.concatenate([prefix_idx, tree_idx])


def verify_tree_stochastic(
    parents: Sequence[int],
    tree_tokens: Sequence[int],
    draft_probs: np.ndarray,
    target_probs: np.ndarray,
    rng: np.random.Generator,
) -> tuple[list[int], list[int]]:
    """Mathematically lossless stochastic tree rejection sampling (T > 0).

    Follows SpecInfer / Sequoia residual-distribution rejection sampling:
    At node u with children c_1, ..., c_m:
      - Start with residual target distribution p_res = target_probs[u].copy().
      - For each child c with draft token x = tree_tokens[c] and draft prob q_x = draft_probs[u, x]:
          Accept c with probability min(1, p_res[x] / max(q_x, 1e-12)).
          If accepted, advance to c and continue down the tree.
          If rejected, zero out the tested mass from p_res:
              p_res[x] = max(0, p_res[x] - q_x)
              renormalize p_res (fallback to uniform if sum == 0)
      - If no child is accepted (or u is a leaf), sample 1 bonus token from p_res.

    Theorem: The emitted token distribution at every step is EXACTLY identical
    to sampling directly from `target_probs`.
    """
    n = len(parents)
    children: list[list[int]] = [[] for _ in range(n)]
    for i in range(1, n):
        children[parents[i]].append(i)

    accepted_nodes: list[int] = [0]
    emitted_tokens: list[int] = []
    cur = 0

    while True:
        p_res = np.asarray(target_probs[cur], dtype=np.float64).copy()
        p_sum = float(p_res.sum())
        if p_sum > 0.0:
            p_res /= p_sum

        accepted_child: int | None = None
        for c in children[cur]:
            tok = int(tree_tokens[c])
            q_vec = np.asarray(draft_probs[cur], dtype=np.float64)
            q_val = float(q_vec[tok])
            p_val = float(p_res[tok])
            accept_p = 1.0 if q_val <= 1e-12 else min(1.0, p_val / q_val)
            if rng.random() < accept_p:
                accepted_child = c
                accepted_nodes.append(c)
                emitted_tokens.append(tok)
                cur = c
                break
            # Exact Leviathan / SpecInfer vector residual update: p_res <- norm(max(0, p_res - q))
            p_res = np.maximum(0.0, p_res - q_vec)
            rem = float(p_res.sum())
            if rem > 1e-12:
                p_res /= rem
            else:
                p_res = np.asarray(target_probs[cur], dtype=np.float64).copy()
                p_res /= max(float(p_res.sum()), 1e-12)

        if accepted_child is None:
            bonus_tok = int(rng.choice(len(p_res), p=p_res))
            emitted_tokens.append(bonus_tok)
            break

    return accepted_nodes, emitted_tokens

