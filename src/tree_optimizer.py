"""Hardware-optimal verification tree topology solvers for SpecTree.

Implements:
1. Exact Tree Dynamic Programming (Sequoia-style) over (budget, max_depth).
2. Exact Max-Heap Frontier solver (provably identical to Tree DP for monotone
   top-r acceptance probabilities, running in O(N log N)).
3. Simulated Annealing (SA) topology optimizer over prune/graft tree moves.
4. Standard baselines: autoregressive (N=1), linear chain, fixed balanced tree.
"""

from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np


@dataclass(frozen=True)
class SpecTree:
    """Rooted verification tree in topological (BFS-ordered) layout.

    Node 0 is always the root (last confirmed token, depth 0, parent -1, rank -1).
    Every other node i in 1..N-1 has parent[i] < i, depth[i] == depth[parent[i]] + 1,
    and sibling rank[i] in 0..max_branch-1 (0 = top-1 draft token, 1 = top-2, ...).
    """

    parents: tuple[int, ...]
    depths: tuple[int, ...]
    ranks: tuple[int, ...]

    def __post_init__(self) -> None:
        n = len(self.parents)
        if n == 0 or len(self.depths) != n or len(self.ranks) != n:
            raise ValueError("parents, depths, and ranks must have equal non-zero length")
        if self.parents[0] != -1 or self.depths[0] != 0:
            raise ValueError("Node 0 must be root with parent=-1 and depth=0")
        for i in range(1, n):
            p = self.parents[i]
            if not (0 <= p < i):
                raise ValueError(f"Tree must be topologically ordered: parent[{i}]={p}")
            if self.depths[i] != self.depths[p] + 1:
                raise ValueError(f"Invalid depth at node {i}")

    @property
    def size(self) -> int:
        return len(self.parents)

    @property
    def max_depth(self) -> int:
        return max(self.depths)

    def children_map(self) -> list[list[int]]:
        ch: list[list[int]] = [[] for _ in range(self.size)]
        for i in range(1, self.size):
            ch[self.parents[i]].append(i)
        return ch

    def expected_tokens(self, accept_probs: np.ndarray) -> float:
        """Compute exact E[accepted tokens] = sum_{u in T} P(u).

        accept_probs: shape (K,) for stationary top-r probabilities, or
                      shape (D_max, K) for depth-dependent p(depth-1, rank).
        """
        probs = _normalize_prob_table(accept_probs)
        node_p = np.zeros(self.size, dtype=np.float64)
        node_p[0] = 1.0
        for i in range(1, self.size):
            d_idx = min(self.depths[i] - 1, probs.shape[0] - 1)
            r_idx = self.ranks[i]
            edge_p = float(probs[d_idx, r_idx]) if r_idx < probs.shape[1] else 0.0
            node_p[i] = node_p[self.parents[i]] * edge_p
        return float(node_p.sum())

    def throughput(
        self,
        accept_probs: np.ndarray,
        target_latency_ms: Callable[[int], float],
        draft_step_ms: float,
    ) -> float:
        """Expected tokens per second = 1000 * E[tokens] / (T_target(N) + D * T_draft)."""
        exp_tok = self.expected_tokens(accept_probs)
        step_ms = target_latency_ms(self.size) + self.max_depth * draft_step_ms
        return 1000.0 * exp_tok / max(step_ms, 1e-9)

    def to_ascii(self) -> str:
        """Render a compact ASCII diagram of the verification tree."""
        ch = self.children_map()
        lines: list[str] = [f"root(0) [N={self.size}, D={self.max_depth}]"]

        def _walk(u: int, prefix: str) -> None:
            kids = ch[u]
            for idx, v in enumerate(kids):
                last = idx == len(kids) - 1
                branch = "└─ " if last else "├─ "
                lines.append(f"{prefix}{branch}r{self.ranks[v]} (id={v}, d={self.depths[v]})")
                _walk(v, prefix + ("   " if last else "│  "))

        _walk(0, "")
        return "\n".join(lines)


def _normalize_prob_table(accept_probs: np.ndarray) -> np.ndarray:
    arr = np.asarray(accept_probs, dtype=np.float64)
    if arr.ndim == 1:
        return arr[None, :]
    if arr.ndim == 2:
        return arr
    raise ValueError("accept_probs must be 1D (K,) or 2D (D, K)")


def _canonicalize_bfs(edges: Sequence[tuple[int, int]]) -> SpecTree:
    """Convert a list of (parent_old_id, rank) pairs (root=0) into BFS SpecTree."""
    # edges[i] corresponds to node i (node 0 is (-1, -1))
    n = len(edges)
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for node_id in range(1, n):
        p, r = edges[node_id]
        adj[p].append((r, node_id))
    for u in range(n):
        adj[u].sort(key=lambda x: x[0])

    parents: list[int] = [-1]
    depths: list[int] = [0]
    ranks: list[int] = [-1]
    queue: list[tuple[int, int, int]] = [(0, 0, 0)]  # (old_id, new_id, depth)
    head = 0
    while head < len(queue):
        old_u, new_u, d = queue[head]
        head += 1
        for r, old_v in adj[old_u]:
            new_v = len(parents)
            parents.append(new_u)
            depths.append(d + 1)
            ranks.append(r)
            queue.append((old_v, new_v, d + 1))

    return SpecTree(tuple(parents), tuple(depths), tuple(ranks))


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------

def build_autoregressive_tree() -> SpecTree:
    return SpecTree(parents=(-1,), depths=(0,), ranks=(-1,))


def build_linear_chain(depth: int) -> SpecTree:
    """Standard linear speculative decoding chain of `depth` top-1 draft tokens."""
    if depth < 0:
        raise ValueError("depth must be >= 0")
    parents = tuple([-1] + list(range(depth)))
    depths = tuple(range(depth + 1))
    ranks = tuple([-1] + [0] * depth)
    return SpecTree(parents=parents, depths=depths, ranks=ranks)


def build_balanced_tree(branch_factor: int, depth: int, max_nodes: int | None = None) -> SpecTree:
    """Fixed k-ary tree of given depth (optionally truncated in BFS order to max_nodes)."""
    edges: list[tuple[int, int]] = [(-1, -1)]
    frontier = [0]
    for _ in range(depth):
        next_frontier: list[int] = []
        for p in frontier:
            for r in range(branch_factor):
                if max_nodes is not None and len(edges) >= max_nodes:
                    return _canonicalize_bfs(edges)
                node_id = len(edges)
                edges.append((p, r))
                next_frontier.append(node_id)
        frontier = next_frontier
    return _canonicalize_bfs(edges)


# ---------------------------------------------------------------------------
# 1. Exact Sequoia-Style Dynamic Programming (Fixed N, D_max)
# ---------------------------------------------------------------------------

def solve_tree_dp_fixed(
    accept_probs: np.ndarray,
    budget: int,
    max_depth: int,
    max_branch: int | None = None,
) -> tuple[float, SpecTree]:
    """Exact bottom-up Tree DP maximizing E[accepted tokens] for fixed (budget, max_depth).

    State:
      F(d, n)    = max expected tokens from a subtree of size `n` rooted at depth `d`
                   (normalized so root contributes 1.0).
      G(d, n, r) = max expected tokens contributed by children of ranks >= r of a node
                   at depth `d`, using `n` total nodes across those children's subtrees.
    """
    if budget < 1:
        raise ValueError("budget must be >= 1")
    probs = _normalize_prob_table(accept_probs)
    K = probs.shape[1] if max_branch is None else min(max_branch, probs.shape[1])

    if max_depth == 0 or budget == 1 or K == 0:
        return 1.0, build_autoregressive_tree()

    neg_inf = -1e18
    # F[d][n]: max normalized expectation for subtree of size n rooted at depth d
    F = np.full((max_depth + 1, budget + 1), neg_inf, dtype=np.float64)
    # G[d][r][n]: max expectation from child ranks r..K-1 of a node at depth d using n nodes
    G = np.full((max_depth + 1, K + 1, budget + 1), neg_inf, dtype=np.float64)
    choice_m = np.zeros((max_depth + 1, K, budget + 1), dtype=np.int32)

    # Base case: leaf depth = max_depth can only hold size 1 (no children)
    F[max_depth, 1] = 1.0

    for d in range(max_depth - 1, -1, -1):
        d_idx = min(d, probs.shape[0] - 1)
        # Base case for rank suffix r = K: 0 nodes -> 0.0 value
        G[d, K, 0] = 0.0
        for r in range(K - 1, -1, -1):
            p_edge = float(probs[d_idx, r])
            for n in range(budget):  # children share at most budget - 1 nodes
                # Option m = 0: do not include rank-r child (prefix property allows skipping
                # only if ranks > r are also skipped, since top-r tokens are ordered)
                best_val = 0.0 if n == 0 else neg_inf
                best_m = 0
                # Option m >= 1: allocate m nodes to rank-r child, n - m to ranks > r
                for m in range(1, n + 1):
                    f_child = F[d + 1, m]
                    g_rest = G[d, r + 1, n - m]
                    if f_child > neg_inf * 0.5 and g_rest > neg_inf * 0.5:
                        val = p_edge * f_child + g_rest
                        if val > best_val:
                            best_val = val
                            best_m = m
                G[d, r, n] = best_val
                choice_m[d, r, n] = best_m

        # F[d, n] = 1.0 (root) + G[d, 0, n - 1]
        for n in range(1, budget + 1):
            if G[d, 0, n - 1] > neg_inf * 0.5:
                F[d, n] = 1.0 + G[d, 0, n - 1]

    # Pick best achievable size <= budget (monotonic, so largest valid size wins)
    best_n = 1
    best_score = F[0, 1]
    for n in range(2, budget + 1):
        if F[0, n] > best_score + 1e-12:
            best_score = F[0, n]
            best_n = n

    # Reconstruct optimal tree from choice_m
    edges: list[tuple[int, int]] = [(-1, -1)]

    def _reconstruct(parent_id: int, d: int, r: int, n_rem: int) -> None:
        if n_rem <= 0 or r >= K or d >= max_depth:
            return
        m = int(choice_m[d, r, n_rem])
        if m == 0:
            return
        child_id = len(edges)
        edges.append((parent_id, r))
        _reconstruct(child_id, d + 1, 0, m - 1)
        _reconstruct(parent_id, d, r + 1, n_rem - m)

    _reconstruct(0, 0, 0, best_n - 1)
    tree = _canonicalize_bfs(edges)
    return float(best_score), tree


# ---------------------------------------------------------------------------
# 2. Exact Max-Heap Frontier Solver (O(N log N))
# ---------------------------------------------------------------------------

def solve_tree_heap_fixed(
    accept_probs: np.ndarray,
    budget: int,
    max_depth: int,
    max_branch: int | None = None,
) -> tuple[float, SpecTree]:
    """Exact O(N log N) solver for fixed (budget, max_depth) when p(d, r) is monotone in r.

    Because P(child) <= P(parent) and P(parent, r+1) <= P(parent, r), expanding
    the highest-probability frontier candidate at each step is globally optimal.
    """
    if budget < 1:
        raise ValueError("budget must be >= 1")
    probs = _normalize_prob_table(accept_probs)
    K = probs.shape[1] if max_branch is None else min(max_branch, probs.shape[1])

    if max_depth == 0 or budget == 1 or K == 0:
        return 1.0, build_autoregressive_tree()

    edges: list[tuple[int, int]] = [(-1, -1)]
    node_probs: list[float] = [1.0]
    node_depths: list[int] = [0]

    # Max-heap storing (-prob, depth, parent_id, rank)
    heap: list[tuple[float, int, int, int]] = []
    p0 = float(probs[0, 0])
    if p0 > 0.0:
        heapq.heappush(heap, (-p0, 1, 0, 0))

    while len(edges) < budget and heap:
        neg_p, d, parent_id, r = heapq.heappop(heap)
        p_val = -neg_p
        node_id = len(edges)
        edges.append((parent_id, r))
        node_probs.append(p_val)
        node_depths.append(d)

        # Unlock next sibling (r + 1) of parent_id
        if r + 1 < K:
            d_idx = min(d - 1, probs.shape[0] - 1)
            p_sib = node_probs[parent_id] * float(probs[d_idx, r + 1])
            if p_sib > 0.0:
                heapq.heappush(heap, (-p_sib, d, parent_id, r + 1))

        # Unlock first child (r = 0) of newly added node_id
        if d < max_depth:
            d_idx_child = min(d, probs.shape[0] - 1)
            p_child = p_val * float(probs[d_idx_child, 0])
            if p_child > 0.0:
                heapq.heappush(heap, (-p_child, d + 1, node_id, 0))

    tree = _canonicalize_bfs(edges)
    return float(sum(node_probs)), tree


# ---------------------------------------------------------------------------
# 3. Hardware-Optimal Outer Search (Exact DP over all (N, D))
# ---------------------------------------------------------------------------

def optimize_tree_hardware_dp(
    accept_probs: np.ndarray,
    target_latency_ms: Callable[[int], float],
    draft_step_ms: float,
    max_budget: int = 64,
    max_depth: int = 12,
    max_branch: int | None = None,
) -> tuple[float, SpecTree]:
    """Find the globally optimal tree maximizing tokens/sec for the profiled GPU."""
    best_tps = -1.0
    best_tree = build_autoregressive_tree()

    for d in range(0, max_depth + 1):
        for n in range(1, max_budget + 1):
            if d == 0 and n > 1:
                break
            _, tree = solve_tree_heap_fixed(
                accept_probs, budget=n, max_depth=d, max_branch=max_branch
            )
            tps = tree.throughput(accept_probs, target_latency_ms, draft_step_ms)
            if tps > best_tps:
                best_tps = tps
                best_tree = tree

    return best_tps, best_tree


# ---------------------------------------------------------------------------
# 4. Simulated Annealing Topology Optimizer (Prune / Graft Moves)
# ---------------------------------------------------------------------------

def optimize_tree_sa(
    accept_probs: np.ndarray,
    target_latency_ms: Callable[[int], float],
    draft_step_ms: float,
    max_budget: int = 64,
    max_depth: int = 12,
    max_branch: int | None = None,
    steps: int = 3000,
    seed: int = 42,
    t_start: float = 15.0,
    t_end: float = 0.05,
) -> tuple[float, SpecTree, list[float]]:
    """Simulated Annealing directly over valid prefix-closed verification trees.

    Move neighborhood:
      - ADD:   attach a valid frontier node (next sibling or first child of an existing node)
      - PRUNE: remove a leaf node that is the highest-rank child of its parent
      - SWAP:  simultaneously prune one valid leaf and add one valid frontier node
    Returns (best_tps, best_tree, history_best_tps).
    """
    rng = random.Random(seed)
    probs = _normalize_prob_table(accept_probs)
    K = probs.shape[1] if max_branch is None else min(max_branch, probs.shape[1])

    # Represent state as dict: path_tuple -> None (path_tuple = tuple of ranks from root; () = root)
    state: set[tuple[int, ...]] = {()}

    def _valid_adds(s: set[tuple[int, ...]]) -> list[tuple[int, ...]]:
        if len(s) >= max_budget:
            return []
        adds: list[tuple[int, ...]] = []
        for path in s:
            if len(path) < max_depth:
                # Find smallest rank r not yet present under `path`
                for r in range(K):
                    cand = path + (r,)
                    if cand not in s:
                        adds.append(cand)
                        break  # prefix-closed in sibling rank
        return adds

    def _valid_prunes(s: set[tuple[int, ...]]) -> list[tuple[int, ...]]:
        if len(s) <= 1:
            return []
        prunes: list[tuple[int, ...]] = []
        for path in s:
            if not path:
                continue
            # Must be a leaf (no child path + (0,)) and highest rank sibling (no path[:-1] + (r+1,))
            has_child = (path + (0,)) in s
            has_next_sib = (path[:-1] + (path[-1] + 1,)) in s
            if not has_child and not has_next_sib:
                prunes.append(path)
        return prunes

    def _eval_state(s: set[tuple[int, ...]]) -> float:
        exp_tok = 0.0
        max_d = 0
        for path in s:
            d = len(path)
            if d > max_d:
                max_d = d
            p = 1.0
            for idx, r in enumerate(path):
                d_idx = min(idx, probs.shape[0] - 1)
                p *= float(probs[d_idx, r])
            exp_tok += p
        step_ms = target_latency_ms(len(s)) + max_d * draft_step_ms
        return 1000.0 * exp_tok / max(step_ms, 1e-9)

    def _state_to_tree(s: set[tuple[int, ...]]) -> SpecTree:
        ordered = sorted(s, key=lambda p: (len(p), p))
        id_map = {p: idx for idx, p in enumerate(ordered)}
        edges: list[tuple[int, int]] = [(-1, -1)]
        for p in ordered[1:]:
            edges.append((id_map[p[:-1]], p[-1]))
        return _canonicalize_bfs(edges)

    cur_tps = _eval_state(state)
    best_tps = cur_tps
    best_state = set(state)
    history: list[float] = [best_tps]

    for step in range(steps):
        frac = step / max(steps - 1, 1)
        temp = t_start * ((t_end / t_start) ** frac)

        adds = _valid_adds(state)
        prunes = _valid_prunes(state)
        move_choices: list[str] = []
        if adds:
            move_choices.append("add")
        if prunes:
            move_choices.append("prune")
        if adds and prunes:
            move_choices.append("swap")

        if not move_choices:
            break

        move = rng.choice(move_choices)
        added_path: tuple[int, ...] | None = None
        removed_path: tuple[int, ...] | None = None

        if move == "add":
            added_path = rng.choice(adds)
            state.add(added_path)
        elif move == "prune":
            removed_path = rng.choice(prunes)
            state.remove(removed_path)
        else:  # swap
            removed_path = rng.choice(prunes)
            state.remove(removed_path)
            adds_after = _valid_adds(state)
            added_path = rng.choice(adds_after)
            state.add(added_path)

        cand_tps = _eval_state(state)
        delta = cand_tps - cur_tps
        if delta >= 0.0 or rng.random() < math.exp(delta / max(temp, 1e-9)):
            cur_tps = cand_tps
            if cur_tps > best_tps:
                best_tps = cur_tps
                best_state = set(state)
        else:
            # Revert
            if added_path is not None:
                state.remove(added_path)
            if removed_path is not None:
                state.add(removed_path)

        history.append(best_tps)

    return best_tps, _state_to_tree(best_state), history
