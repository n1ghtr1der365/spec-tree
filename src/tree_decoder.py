"""Live PyTorch Tree Speculative Decoding Engine for HuggingFace CausalLMs.

Supports:
- Standard autoregressive greedy decoding baseline (with KV cache).
- Level-by-level parallel tree drafting (only D draft forward passes for depth D).
- Single-pass parallel target tree verification using 4D causal tree attention masks,
  true RoPE position_ids, and exact KV-cache compaction.
- Empirical top-r draft acceptance rate profiling across prompt domains.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from src.tree_mask import (
    build_ancestor_mask,
    build_position_ids,
    build_tree_attention_mask,
    verify_tree_greedy,
)
from src.tree_optimizer import SpecTree


@dataclass
class DecodeStats:
    tokens: list[int]
    new_tokens: int
    elapsed_s: float
    target_steps: int
    draft_steps: int
    mean_accepted_per_step: float
    tokens_per_sec: float


def _compact_cache(cache: Any, keep_indices: torch.Tensor) -> None:
    """In-place KV-cache compaction keeping only `keep_indices` along seq dim (dim=2)."""
    for layer in cache.layers:
        layer.keys = layer.keys.index_select(2, keep_indices).contiguous()
        layer.values = layer.values.index_select(2, keep_indices).contiguous()


def _crop_cache_to(cache: Any, target_len: int) -> None:
    """Crop DynamicCache down to `target_len` tokens."""
    excess = cache.get_seq_length() - target_len
    if excess > 0:
        cache.crop(-excess)


def _bool_to_4d_additive(bool_mask: np.ndarray, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Convert (Q, KV) bool mask into (1, 1, Q, KV) additive float mask on device."""
    neg_inf = torch.finfo(dtype).min
    t_bool = torch.from_numpy(bool_mask).to(device=device)
    out = torch.zeros((1, 1, bool_mask.shape[0], bool_mask.shape[1]), device=device, dtype=dtype)
    return out.masked_fill(~t_bool.unsqueeze(0).unsqueeze(0), neg_inf)


@torch.no_grad()
def generate_autoregressive(
    target: Any,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: int | None = None,
) -> DecodeStats:
    """Exact greedy autoregressive decoding baseline with KV cache."""
    device = input_ids.device
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    out = target(input_ids=input_ids, use_cache=True)
    cache = out.past_key_values
    next_tok = int(out.logits[0, -1].argmax(dim=-1).item())
    generated: list[int] = [next_tok]
    steps = 1

    while len(generated) < max_new_tokens:
        if eos_token_id is not None and next_tok == eos_token_id:
            break
        kv_len = cache.get_seq_length()
        inp = torch.tensor([[next_tok]], device=device, dtype=torch.long)
        pos = torch.tensor([[kv_len]], device=device, dtype=torch.long)
        out = target(
            input_ids=inp,
            position_ids=pos,
            cache_position=pos.squeeze(0),
            past_key_values=cache,
            use_cache=True,
        )
        cache = out.past_key_values
        next_tok = int(out.logits[0, -1].argmax(dim=-1).item())
        generated.append(next_tok)
        steps += 1

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    full_tokens = input_ids[0].tolist() + generated
    return DecodeStats(
        tokens=full_tokens,
        new_tokens=len(generated),
        elapsed_s=elapsed,
        target_steps=steps,
        draft_steps=0,
        mean_accepted_per_step=1.0,
        tokens_per_sec=len(generated) / max(elapsed, 1e-9),
    )


@torch.no_grad()
def generate_spec_tree(
    target: Any,
    draft: Any,
    tree: SpecTree,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: int | None = None,
) -> DecodeStats:
    """100% lossless greedy tree speculative decoding.

    Precomputes static tree structure (children, depth levels, ancestor mask) once,
    then alternates:
      1. Level-by-level parallel tree drafting (<= D draft passes).
      2. Single-pass parallel target verification with 4D tree attention mask.
      3. Exact greedy acceptance & in-place KV-cache compaction.
    """
    if tree.size == 1:
        return generate_autoregressive(target, input_ids, max_new_tokens, eos_token_id=eos_token_id)

    device = input_ids.device
    dtype = next(target.parameters()).dtype
    n_nodes = tree.size
    max_depth = tree.max_depth
    children = tree.children_map()

    # Group internal nodes (nodes with >=1 child) by depth for level-by-level drafting
    levels_internal: list[list[int]] = [[] for _ in range(max_depth)]
    for u in range(n_nodes):
        if children[u]:
            levels_internal[tree.depths[u]].append(u)

    # Precompute tree ancestor mask (N, N) and node depth array
    anc_mask = build_ancestor_mask(tree.parents)
    depths_np = np.asarray(tree.depths, dtype=np.int64)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    # Prefill prefix = input_ids[:, :-1], leaving input_ids[0, -1] as the initial root token
    prompt_len = int(input_ids.shape[1])
    if prompt_len < 2:
        raise ValueError("input_ids must have length >= 2")

    prefix_ids = input_ids[:, :-1]
    root_token = int(input_ids[0, -1].item())

    target_cache = target(input_ids=prefix_ids, use_cache=True).past_key_values
    draft_cache = draft(input_ids=prefix_ids, use_cache=True).past_key_values

    generated: list[int] = []
    target_steps = 0
    draft_steps = 0
    draft_pending: list[int] = []  # extra accepted tokens not yet in draft_cache (0 or 1 token)

    while len(generated) < max_new_tokens:
        prefix_len = target_cache.get_seq_length()

        # Sync draft_cache if the previous accepted path ended on a tree leaf whose KV
        # wasn't computed during drafting (at most 1 token).
        if draft_pending:
            d_kv = draft_cache.get_seq_length()
            pend_t = torch.tensor([draft_pending], device=device, dtype=torch.long)
            pend_pos = torch.arange(d_kv, d_kv + len(draft_pending), device=device, dtype=torch.long)
            draft_cache = draft(
                input_ids=pend_t,
                position_ids=pend_pos.unsqueeze(0),
                cache_position=pend_pos,
                past_key_values=draft_cache,
                use_cache=True,
            ).past_key_values
            draft_pending.clear()

        assert draft_cache.get_seq_length() == prefix_len

        # ------------------------------------------------------------------
        # 1. Level-by-level parallel tree drafting (D forward passes of draft)
        # ------------------------------------------------------------------
        tree_tokens = [0] * n_nodes
        tree_tokens[0] = root_token

        # Track which tree nodes have been fed into draft_cache and their slot offset
        draft_fed_nodes: list[int] = []
        draft_node_to_slot: dict[int, int] = {}

        for d in range(max_depth):
            level_nodes = levels_internal[d]
            if not level_nodes:
                continue

            q_len = len(level_nodes)
            cur_kv = draft_cache.get_seq_length()
            q_ids = torch.tensor([[tree_tokens[u] for u in level_nodes]], device=device, dtype=torch.long)
            q_pos = torch.full((1, q_len), prefix_len + d, device=device, dtype=torch.long)
            q_cache_pos = torch.arange(cur_kv, cur_kv + q_len, device=device, dtype=torch.long)

            # Build (q_len, cur_kv + q_len) bool mask:
            # attend to all prefix_len tokens + ancestor nodes already in draft_cache + self
            mask_np = np.zeros((q_len, cur_kv + q_len), dtype=bool)
            mask_np[:, :prefix_len] = True
            for qi, u in enumerate(level_nodes):
                for prev_u, prev_slot in draft_node_to_slot.items():
                    if anc_mask[u, prev_u]:
                        mask_np[qi, prefix_len + prev_slot] = True
                mask_np[qi, cur_kv + qi] = True

            attn_mask = _bool_to_4d_additive(mask_np, device=device, dtype=dtype)
            d_out = draft(
                input_ids=q_ids,
                attention_mask=attn_mask,
                position_ids=q_pos,
                cache_position=q_cache_pos,
                past_key_values=draft_cache,
                use_cache=True,
            )
            draft_cache = d_out.past_key_values
            draft_steps += 1

            for qi, u in enumerate(level_nodes):
                draft_node_to_slot[u] = len(draft_fed_nodes)
                draft_fed_nodes.append(u)
                kids = children[u]
                k_branch = len(kids)
                # Top-k_branch tokens from draft logits for node u
                top_ids = torch.topk(d_out.logits[0, qi], k=k_branch, dim=-1).indices.tolist()
                for child_id in kids:
                    tree_tokens[child_id] = top_ids[tree.ranks[child_id]]

        # ------------------------------------------------------------------
        # 2. Single-pass parallel target verification
        # ------------------------------------------------------------------
        full_bool_mask = build_tree_attention_mask(tree.parents, prefix_len=prefix_len)
        target_attn_mask = _bool_to_4d_additive(full_bool_mask, device=device, dtype=dtype)
        target_pos = torch.from_numpy(build_position_ids(depths_np, prefix_len)).to(device=device).unsqueeze(0)
        target_cache_pos = torch.arange(prefix_len, prefix_len + n_nodes, device=device, dtype=torch.long)
        tree_ids_t = torch.tensor([tree_tokens], device=device, dtype=torch.long)

        t_out = target(
            input_ids=tree_ids_t,
            attention_mask=target_attn_mask,
            position_ids=target_pos,
            cache_position=target_cache_pos,
            past_key_values=target_cache,
            use_cache=True,
        )
        target_cache = t_out.past_key_values
        target_steps += 1

        target_preds = t_out.logits[0].argmax(dim=-1).tolist()
        accepted_nodes, emitted = verify_tree_greedy(tree.parents, tree_tokens, target_preds)

        # ------------------------------------------------------------------
        # 3. Exact KV-cache compaction for target & draft
        # ------------------------------------------------------------------
        keep_target = torch.cat(
            [
                torch.arange(prefix_len, device=device, dtype=torch.long),
                torch.tensor([prefix_len + u for u in accepted_nodes], device=device, dtype=torch.long),
            ]
        )
        _compact_cache(target_cache, keep_target)

        # Compact draft_cache to accepted nodes that were fed during drafting
        draft_keep_slots: list[int] = []
        for u in accepted_nodes:
            if u in draft_node_to_slot:
                draft_keep_slots.append(prefix_len + draft_node_to_slot[u])
            else:
                draft_pending.append(tree_tokens[u])

        if draft_keep_slots:
            keep_draft = torch.cat(
                [
                    torch.arange(prefix_len, device=device, dtype=torch.long),
                    torch.tensor(draft_keep_slots, device=device, dtype=torch.long),
                ]
            )
            _compact_cache(draft_cache, keep_draft)
        else:
            _crop_cache_to(draft_cache, prefix_len)

        # Append emitted tokens (respecting max_new_tokens and EOS)
        stop = False
        for tok in emitted:
            generated.append(tok)
            if len(generated) >= max_new_tokens or (eos_token_id is not None and tok == eos_token_id):
                stop = True
                break

        if stop:
            break

        root_token = emitted[-1]

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    full_tokens = input_ids[0].tolist() + generated
    return DecodeStats(
        tokens=full_tokens,
        new_tokens=len(generated),
        elapsed_s=elapsed,
        target_steps=target_steps,
        draft_steps=draft_steps,
        mean_accepted_per_step=len(generated) / max(target_steps, 1),
        tokens_per_sec=len(generated) / max(elapsed, 1e-9),
    )


@torch.no_grad()
def profile_acceptance_rates(
    target: Any,
    draft: Any,
    tokenizer: Any,
    prompts: list[str],
    max_new_tokens: int = 64,
    top_k: int = 6,
) -> np.ndarray:
    """Measure empirical top-r greedy acceptance probabilities p(r) on real prompts.

    For each target-generated token along the greedy trajectory, checks whether it
    matches the draft model's rank-r prediction (r = 0..top_k-1) on the same prefix.
    """
    device = next(target.parameters()).device
    rank_hits = np.zeros(top_k, dtype=np.int64)
    total = 0

    for prompt in prompts:
        ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        # Generate reference greedy sequence with target
        ar_stats = generate_autoregressive(target, ids, max_new_tokens=max_new_tokens)
        full_ids = torch.tensor([ar_stats.tokens], device=device, dtype=torch.long)

        # Single parallel forward pass of draft on full_ids[:-1] to score all positions at once!
        d_logits = draft(input_ids=full_ids[:, :-1]).logits[0]  # (S-1, V)
        prompt_len = int(ids.shape[1])
        # Positions [prompt_len - 1 .. S - 2] predict tokens [prompt_len .. S - 1]
        gen_logits = d_logits[prompt_len - 1 :]
        gen_targets = full_ids[0, prompt_len:]
        top_preds = torch.topk(gen_logits, k=top_k, dim=-1).indices  # (G, top_k)

        matches = top_preds == gen_targets.unsqueeze(1)  # (G, top_k)
        rank_hits += matches.sum(dim=0).cpu().numpy()
        total += int(gen_targets.shape[0])

    return rank_hits / max(total, 1)
