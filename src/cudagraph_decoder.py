"""Native PyTorch CUDA-Graph + StaticCache Tree Speculative Decoding Engine.

v1.0 upgrades:
- Zero-overhead GPU-resident precompiled tree masks (eliminates ~4 ms/step CPU mask build).
- Online Adaptive SpecTree controller: estimates acceptance rate online via EWMA and
  hot-swaps between pre-captured CUDA-Graph trees (Deep / Balanced / Wide) in <0.01 ms.
- Records per-step telemetry trace for live animated visualization and analysis.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from transformers import StaticCache

from src.tree_decoder import DecodeStats
from src.tree_mask import build_ancestor_mask, verify_tree_greedy, verify_tree_stochastic
from src.tree_optimizer import SpecTree


@dataclass
class CompiledTreePlan:
    """Precomputed GPU-resident masks and metadata for a static SpecTree topology."""

    name: str
    tree: SpecTree
    children: list[list[int]]
    levels_internal: list[list[int]]
    depths_gpu: torch.Tensor
    # (N, N) additive float tensor on GPU: 0.0 for ancestor/self, neg_inf otherwise
    target_tree_add_mask: torch.Tensor
    # Per-level (q_len, n_prev + q_len) additive float tensor on GPU + node->slot map
    draft_level_masks: list[torch.Tensor | None]
    draft_node_to_slot: dict[int, int]
    # Fast lookup: for each node u, list of (child_id, rank)
    child_ranks: list[list[tuple[int, int]]]


@dataclass
class AdaptiveTraceStep:
    step: int
    elapsed_ms: float
    total_tokens: int
    active_tree: str
    tree_size: int
    tree_depth: int
    accepted: int
    ewma_p0: float
    new_token_ids: list[int] = field(default_factory=list)


@dataclass
class AdaptiveDecodeResult:
    stats: DecodeStats
    trace: list[AdaptiveTraceStep]
    tree_switches: int


def compile_tree_plan(
    name: str, tree: SpecTree, device: torch.device, dtype: torch.dtype
) -> CompiledTreePlan:
    """Precompute all tree masks & index structures once on GPU (0 ms per decode step)."""
    neg_inf = torch.finfo(dtype).min
    n_nodes = tree.size
    max_depth = tree.max_depth
    children = tree.children_map()
    anc_mask = build_ancestor_mask(tree.parents)

    target_tree_add = torch.full((n_nodes, n_nodes), neg_inf, device=device, dtype=dtype)
    target_tree_add.masked_fill_(torch.from_numpy(anc_mask).to(device=device), 0.0)
    depths_gpu = torch.tensor(tree.depths, device=device, dtype=torch.long)

    levels_internal: list[list[int]] = [[] for _ in range(max_depth)]
    for u in range(n_nodes):
        if children[u]:
            levels_internal[tree.depths[u]].append(u)

    draft_level_masks: list[torch.Tensor | None] = []
    draft_node_to_slot: dict[int, int] = {}
    fed_count = 0
    for d in range(max_depth):
        lvl = levels_internal[d]
        if not lvl:
            draft_level_masks.append(None)
            continue
        q_len = len(lvl)
        sub_mask = np.zeros((q_len, fed_count + q_len), dtype=bool)
        for qi, u in enumerate(lvl):
            for prev_u, prev_slot in draft_node_to_slot.items():
                if anc_mask[u, prev_u]:
                    sub_mask[qi, prev_slot] = True
            sub_mask[qi, fed_count + qi] = True
        add_t = torch.full((q_len, fed_count + q_len), neg_inf, device=device, dtype=dtype)
        add_t.masked_fill_(torch.from_numpy(sub_mask).to(device=device), 0.0)
        draft_level_masks.append(add_t)
        for u in lvl:
            draft_node_to_slot[u] = fed_count
            fed_count += 1

    child_ranks = [[(c, tree.ranks[c]) for c in children[u]] for u in range(n_nodes)]

    return CompiledTreePlan(
        name=name,
        tree=tree,
        children=children,
        levels_internal=levels_internal,
        depths_gpu=depths_gpu,
        target_tree_add_mask=target_tree_add,
        draft_level_masks=draft_level_masks,
        draft_node_to_slot=draft_node_to_slot,
        child_ranks=child_ranks,
    )


class CUDAGraphRunner:
    """Manages a StaticCache and per-query-length captured CUDA Graphs for a CausalLM."""

    def __init__(self, model: Any, max_cache_len: int = 512) -> None:
        self.model = model
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.max_cache_len = max_cache_len
        self.neg_inf = torch.finfo(self.dtype).min
        self.cache = StaticCache(config=model.config, max_cache_len=max_cache_len)
        self.pool = torch.cuda.graphs.graph_pool_handle()
        self._graphs: dict[int, tuple[Any, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._initialized = False

    def _set_cache_len(self, length: int) -> None:
        for layer in self.cache.layers:
            layer.cumulative_length.fill_(length)

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Reset StaticCache and run eager prefill on `input_ids`."""
        if self._initialized:
            self._set_cache_len(0)
        pref_len = int(input_ids.shape[1])
        pos = torch.arange(pref_len, device=self.device, dtype=torch.long)
        out = self.model(
            input_ids=input_ids,
            position_ids=pos.unsqueeze(0),
            cache_position=pos,
            past_key_values=self.cache,
            use_cache=True,
        )
        self._initialized = True
        return out.logits

    @torch.no_grad()
    def ensure_graph(self, q_len: int) -> tuple[Any, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if q_len in self._graphs:
            return self._graphs[q_len]

        if not self._initialized:
            dummy = torch.ones((1, 1), device=self.device, dtype=torch.long)
            self.prefill(dummy)

        saved_len = int(self.cache.layers[0].cumulative_length.item())
        safe_pos = min(saved_len, self.max_cache_len - q_len - 1)

        q_ids = torch.zeros((1, q_len), device=self.device, dtype=torch.long)
        pos_ids = torch.arange(safe_pos, safe_pos + q_len, device=self.device, dtype=torch.long).unsqueeze(0)
        attn_mask = torch.full((1, 1, q_len, self.max_cache_len), self.neg_inf, device=self.device, dtype=self.dtype)
        attn_mask[:, :, :, : safe_pos + q_len] = 0.0

        torch.cuda.synchronize()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self._set_cache_len(safe_pos)
                _ = self.model(
                    input_ids=q_ids,
                    attention_mask=attn_mask,
                    position_ids=pos_ids,
                    past_key_values=self.cache,
                    use_cache=True,
                )
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        self._set_cache_len(safe_pos)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool):
            static_logits = self.model(
                input_ids=q_ids,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                past_key_values=self.cache,
                use_cache=True,
            ).logits

        torch.cuda.synchronize()
        self._set_cache_len(saved_len)

        entry = (g, q_ids, attn_mask, pos_ids, static_logits)
        self._graphs[q_len] = entry
        return entry

    @torch.no_grad()
    def step_gpu_mask(
        self,
        q_ids_src: torch.Tensor,
        prefix_len: int,
        tree_add_mask: torch.Tensor | None,
        pos_ids_src: torch.Tensor,
        write_offset: int,
    ) -> torch.Tensor:
        """Zero-CPU-overhead GPU-resident CUDA Graph replay.

        Sets:
          attn_mask[:, :prefix_len] = 0.0
          attn_mask[:, prefix_len : prefix_len + M] = tree_add_mask (if provided)
          attn_mask[:, prefix_len + M :] = neg_inf
        """
        q_len = int(q_ids_src.shape[1])
        g, q_ids, attn_mask, pos_ids, static_logits = self.ensure_graph(q_len)

        q_ids.copy_(q_ids_src)
        pos_ids.copy_(pos_ids_src)

        attn_mask.fill_(self.neg_inf)
        if prefix_len > 0:
            attn_mask[0, 0, :, :prefix_len] = 0.0
        if tree_add_mask is not None:
            m_cols = int(tree_add_mask.shape[1])
            attn_mask[0, 0, :, prefix_len : prefix_len + m_cols].copy_(tree_add_mask)
        else:
            attn_mask[0, 0, :, prefix_len : write_offset + q_len] = 0.0

        self._set_cache_len(write_offset)
        g.replay()
        return static_logits

    @torch.no_grad()
    def compact(self, prefix_len: int, accepted_offsets: list[int]) -> None:
        """Compact accepted KV entries in-place into [prefix_len .. prefix_len + m - 1]."""
        m = len(accepted_offsets)
        if m > 0 and accepted_offsets != list(range(m)):
            src_idx = torch.tensor(
                [prefix_len + o for o in accepted_offsets], device=self.device, dtype=torch.long
            )
            for layer in self.cache.layers:
                gathered_k = layer.keys.index_select(2, src_idx).clone()
                gathered_v = layer.values.index_select(2, src_idx).clone()
                layer.keys[:, :, prefix_len : prefix_len + m, :] = gathered_k
                layer.values[:, :, prefix_len : prefix_len + m, :] = gathered_v
        self._set_cache_len(prefix_len + m)


class AdaptiveTreeController:
    """Online EWMA acceptance-rate estimator that hot-swaps verification trees mid-generation.

    Tracks empirical top-1 match rate p0 across recent verification steps with
    hysteresis to prevent thrashing between regimes:
      - Ultra confidence (p0 >= ultra_thresh) -> 'ultra' (Linear d=6, zero branching overhead)
      - High confidence  (p0 >= high_thresh)  -> 'deep' (Code / predictable)
      - Medium confidence                     -> 'balanced' (Math / structured)
      - Low confidence   (p0 <= low_thresh)   -> 'wide' (Prose / uncertain)
    """

    def __init__(
        self,
        alpha: float = 0.30,
        init_p0: float = 0.75,
        ultra_thresh: float = 0.90,
        high_thresh: float = 0.82,
        low_thresh: float = 0.70,
        hysteresis: float = 0.025,
        enable_ultra: bool = True,
    ) -> None:
        self.alpha = alpha
        self.ewma_p0 = init_p0
        self.ultra_thresh = ultra_thresh
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.hysteresis = hysteresis
        self.enable_ultra = enable_ultra
        self.active = "balanced"
        self.switches = 0

    def observe_and_select(self, accepted_nodes: list[int], tree: SpecTree) -> str:
        """Update EWMA from accepted path and return next active tree regime name."""
        n_acc_edges = len(accepted_nodes) - 1
        top1_hits = sum(1 for u in accepted_nodes[1:] if tree.ranks[u] == 0)
        deepest = accepted_nodes[-1]
        stopped_by_miss = tree.depths[deepest] < tree.max_depth
        attempts = n_acc_edges + (1 if stopped_by_miss else 0)
        if attempts > 0:
            obs_p0 = top1_hits / attempts
            self.ewma_p0 = (1.0 - self.alpha) * self.ewma_p0 + self.alpha * obs_p0

        prev = self.active
        h = self.hysteresis
        p = self.ewma_p0

        if self.enable_ultra and p >= self.ultra_thresh:
            cand = "ultra"
        elif prev == "ultra" and self.enable_ultra and p >= self.ultra_thresh - h:
            cand = "ultra"
        elif p >= self.high_thresh:
            cand = "deep"
        elif prev == "deep" and p >= self.high_thresh - h:
            cand = "deep"
        elif p <= self.low_thresh:
            cand = "wide"
        elif prev == "wide" and p <= self.low_thresh + h:
            cand = "wide"
        else:
            cand = "balanced"

        self.active = cand
        if self.active != prev:
            self.switches += 1
        return self.active


@torch.no_grad()
def generate_autoregressive_cg(
    target_runner: CUDAGraphRunner,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: int | None = None,
    record_timestamps: bool = False,
) -> tuple[DecodeStats, list[tuple[float, int]]] | DecodeStats:
    """CUDA-Graph-accelerated greedy autoregressive baseline."""
    device = target_runner.device
    target_runner.ensure_graph(1)

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    logits = target_runner.prefill(input_ids)
    cur_len = int(input_ids.shape[1])
    next_tok = int(logits[0, -1].argmax(dim=-1).item())
    generated: list[int] = [next_tok]
    timestamps: list[tuple[float, int]] = [((time.perf_counter() - t0) * 1000.0, next_tok)]
    steps = 1

    q_buf = torch.empty((1, 1), device=device, dtype=torch.long)
    p_buf = torch.empty((1, 1), device=device, dtype=torch.long)

    while len(generated) < max_new_tokens:
        if eos_token_id is not None and next_tok == eos_token_id:
            break
        q_buf[0, 0] = next_tok
        p_buf[0, 0] = cur_len
        logits = target_runner.step_gpu_mask(q_buf, cur_len, None, p_buf, write_offset=cur_len)
        cur_len += 1
        next_tok = int(logits[0, -1].argmax(dim=-1).item())
        generated.append(next_tok)
        if record_timestamps:
            torch.cuda.synchronize()
            timestamps.append(((time.perf_counter() - t0) * 1000.0, next_tok))
        steps += 1

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    stats = DecodeStats(
        tokens=input_ids[0].tolist() + generated,
        new_tokens=len(generated),
        elapsed_s=elapsed,
        target_steps=steps,
        draft_steps=0,
        mean_accepted_per_step=1.0,
        tokens_per_sec=len(generated) / max(elapsed, 1e-9),
    )
    return (stats, timestamps) if record_timestamps else stats


@torch.no_grad()
def _run_tree_verify_step(
    target_runner: CUDAGraphRunner,
    draft_runner: CUDAGraphRunner,
    plan: CompiledTreePlan,
    root_token: int,
    prefix_len: int,
    temperature: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[list[int], list[int], int, list[int]]:
    """Execute one full draft + verify + KV-compact step using GPU-resident masks.

    Supports both greedy (temperature=0.0) and lossless stochastic tree rejection
    sampling (temperature > 0.0).
    """
    device = target_runner.device
    tree = plan.tree
    n_nodes = tree.size
    max_depth = tree.max_depth
    stochastic = temperature > 0.0

    tree_tokens = [0] * n_nodes
    tree_tokens[0] = root_token
    draft_probs_np: np.ndarray | None = None
    d_write = prefix_len
    draft_calls = 0

    for d in range(max_depth):
        lvl = plan.levels_internal[d]
        if not lvl:
            continue
        q_len = len(lvl)
        q_ids = torch.tensor([[tree_tokens[u] for u in lvl]], device=device, dtype=torch.long)
        q_pos = torch.full((1, q_len), prefix_len + d, device=device, dtype=torch.long)

        d_logits = draft_runner.step_gpu_mask(
            q_ids, prefix_len, plan.draft_level_masks[d], q_pos, write_offset=d_write
        )
        d_write += q_len
        draft_calls += 1

        if not stochastic:
            for qi, u in enumerate(lvl):
                cr = plan.child_ranks[u]
                top_ids = torch.topk(d_logits[0, qi], k=len(cr), dim=-1).indices.tolist()
                for child_id, r in cr:
                    tree_tokens[child_id] = top_ids[r]
        else:
            probs_t = torch.softmax(d_logits[0].float() / temperature, dim=-1)
            if draft_probs_np is None:
                draft_probs_np = np.zeros((n_nodes, int(probs_t.shape[-1])), dtype=np.float64)
            for qi, u in enumerate(lvl):
                p_u = probs_t[qi]
                draft_probs_np[u] = p_u.cpu().numpy()
                cr = plan.child_ranks[u]
                sampled = torch.multinomial(p_u, num_samples=len(cr), replacement=True).tolist()
                for idx_c, (child_id, _) in enumerate(cr):
                    tree_tokens[child_id] = sampled[idx_c]

    # Single-pass parallel target verification with GPU-resident mask
    t_pos = (plan.depths_gpu + prefix_len).unsqueeze(0)
    t_ids = torch.tensor([tree_tokens], device=device, dtype=torch.long)
    t_logits = target_runner.step_gpu_mask(
        t_ids, prefix_len, plan.target_tree_add_mask, t_pos, write_offset=prefix_len
    )

    if not stochastic:
        target_preds = t_logits[0].argmax(dim=-1).tolist()
        accepted_nodes, emitted = verify_tree_greedy(tree.parents, tree_tokens, target_preds)
    else:
        assert draft_probs_np is not None
        target_probs_np = torch.softmax(t_logits[0].float() / temperature, dim=-1).cpu().numpy()
        local_rng = rng if rng is not None else np.random.default_rng()
        accepted_nodes, emitted = verify_tree_stochastic(
            tree.parents, tree_tokens, draft_probs_np, target_probs_np, local_rng
        )

    # Compact target & draft StaticCaches in-place
    target_runner.compact(prefix_len, accepted_nodes)

    draft_keep_offsets: list[int] = []
    draft_pending: list[int] = []
    for u in accepted_nodes:
        slot = plan.draft_node_to_slot.get(u)
        if slot is not None:
            draft_keep_offsets.append(slot)
        else:
            draft_pending.append(tree_tokens[u])
    draft_runner.compact(prefix_len, draft_keep_offsets)

    return accepted_nodes, emitted, draft_calls, draft_pending


def prepare_plan_graphs(
    target_runner: CUDAGraphRunner, draft_runner: CUDAGraphRunner, plan: CompiledTreePlan
) -> None:
    """Pre-capture all CUDA Graphs needed by `plan` before timing."""
    target_runner.ensure_graph(plan.tree.size)
    draft_runner.ensure_graph(1)
    for lvl in plan.levels_internal:
        if lvl:
            draft_runner.ensure_graph(len(lvl))


@torch.no_grad()
def generate_spec_tree_cg(
    target_runner: CUDAGraphRunner,
    draft_runner: CUDAGraphRunner,
    tree: SpecTree,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: int | None = None,
    plan: CompiledTreePlan | None = None,
    temperature: float = 0.0,
    seed: int = 42,
) -> DecodeStats:
    """Zero-CPU-overhead CUDA-Graph tree speculative decoding for a fixed tree."""
    if tree.size == 1:
        res = generate_autoregressive_cg(target_runner, input_ids, max_new_tokens, eos_token_id=eos_token_id)
        assert isinstance(res, DecodeStats)
        return res

    if plan is None:
        plan = compile_tree_plan("static", tree, target_runner.device, target_runner.dtype)
    prepare_plan_graphs(target_runner, draft_runner, plan)

    device = target_runner.device
    rng = np.random.default_rng(seed) if temperature > 0.0 else None
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    prefix_ids = input_ids[:, :-1]
    root_token = int(input_ids[0, -1].item())
    prefix_len = int(prefix_ids.shape[1])

    target_runner.prefill(prefix_ids)
    draft_runner.prefill(prefix_ids)

    generated: list[int] = []
    target_steps = 0
    draft_steps = 0
    draft_pending: list[int] = []
    draft_cur_len = prefix_len
    q1 = torch.empty((1, 1), device=device, dtype=torch.long)
    p1 = torch.empty((1, 1), device=device, dtype=torch.long)

    while len(generated) < max_new_tokens:
        if draft_pending:
            for tok in draft_pending:
                q1[0, 0] = tok
                p1[0, 0] = draft_cur_len
                draft_runner.step_gpu_mask(q1, draft_cur_len, None, p1, write_offset=draft_cur_len)
                draft_cur_len += 1
            draft_pending.clear()

        accepted_nodes, emitted, d_calls, draft_pending = _run_tree_verify_step(
            target_runner, draft_runner, plan, root_token, prefix_len, temperature=temperature, rng=rng
        )
        target_steps += 1
        draft_steps += d_calls
        draft_cur_len = prefix_len + (len(accepted_nodes) - len(draft_pending))
        prefix_len += len(accepted_nodes)

        stop = False
        for tok in emitted:
            generated.append(tok)
            if len(generated) >= max_new_tokens or (eos_token_id is not None and tok == eos_token_id):
                stop = True
                break
        if stop:
            break
        root_token = emitted[-1]

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return DecodeStats(
        tokens=input_ids[0].tolist() + generated,
        new_tokens=len(generated),
        elapsed_s=elapsed,
        target_steps=target_steps,
        draft_steps=draft_steps,
        mean_accepted_per_step=len(generated) / max(target_steps, 1),
        tokens_per_sec=len(generated) / max(elapsed, 1e-9),
    )


@torch.no_grad()
def generate_adaptive_spec_tree_cg(
    target_runner: CUDAGraphRunner,
    draft_runner: CUDAGraphRunner,
    portfolio: dict[str, CompiledTreePlan],
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: int | None = None,
    controller: AdaptiveTreeController | None = None,
    record_trace: bool = False,
    temperature: float = 0.0,
    seed: int = 42,
) -> AdaptiveDecodeResult:
    """Online Adaptive SpecTree: hot-swaps pre-captured CUDA-Graph trees mid-generation."""
    for plan in portfolio.values():
        prepare_plan_graphs(target_runner, draft_runner, plan)

    ctrl = controller if controller is not None else AdaptiveTreeController(enable_ultra=("ultra" in portfolio))
    device = target_runner.device
    rng = np.random.default_rng(seed) if temperature > 0.0 else None

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    prefix_ids = input_ids[:, :-1]
    root_token = int(input_ids[0, -1].item())
    prefix_len = int(prefix_ids.shape[1])

    target_runner.prefill(prefix_ids)
    draft_runner.prefill(prefix_ids)

    generated: list[int] = []
    trace: list[AdaptiveTraceStep] = []
    target_steps = 0
    draft_steps = 0
    draft_pending: list[int] = []
    draft_cur_len = prefix_len
    q1 = torch.empty((1, 1), device=device, dtype=torch.long)
    p1 = torch.empty((1, 1), device=device, dtype=torch.long)

    while len(generated) < max_new_tokens:
        if draft_pending:
            for tok in draft_pending:
                q1[0, 0] = tok
                p1[0, 0] = draft_cur_len
                draft_runner.step_gpu_mask(q1, draft_cur_len, None, p1, write_offset=draft_cur_len)
                draft_cur_len += 1
            draft_pending.clear()

        active_name = ctrl.active
        plan = portfolio[active_name]
        accepted_nodes, emitted, d_calls, draft_pending = _run_tree_verify_step(
            target_runner, draft_runner, plan, root_token, prefix_len, temperature=temperature, rng=rng
        )
        target_steps += 1
        draft_steps += d_calls
        draft_cur_len = prefix_len + (len(accepted_nodes) - len(draft_pending))
        prefix_len += len(accepted_nodes)

        step_emitted: list[int] = []
        stop = False
        for tok in emitted:
            generated.append(tok)
            step_emitted.append(tok)
            if len(generated) >= max_new_tokens or (eos_token_id is not None and tok == eos_token_id):
                stop = True
                break

        ctrl.observe_and_select(accepted_nodes, plan.tree)

        if record_trace:
            torch.cuda.synchronize()
            trace.append(
                AdaptiveTraceStep(
                    step=target_steps,
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    total_tokens=len(generated),
                    active_tree=active_name,
                    tree_size=plan.tree.size,
                    tree_depth=plan.tree.max_depth,
                    accepted=len(step_emitted),
                    ewma_p0=round(ctrl.ewma_p0, 4),
                    new_token_ids=step_emitted,
                )
            )

        if stop:
            break
        root_token = emitted[-1]

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    stats = DecodeStats(
        tokens=input_ids[0].tolist() + generated,
        new_tokens=len(generated),
        elapsed_s=elapsed,
        target_steps=target_steps,
        draft_steps=draft_steps,
        mean_accepted_per_step=len(generated) / max(target_steps, 1),
        tokens_per_sec=len(generated) / max(elapsed, 1e-9),
    )
    return AdaptiveDecodeResult(stats=stats, trace=trace, tree_switches=ctrl.switches)
