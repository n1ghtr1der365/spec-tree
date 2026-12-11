"""Exhaustive pure-CPU unit tests for SpecTree (0% GPU usage).

Verifies:
1. Exact Tree DP == Exact Max-Heap == Brute-Force global optimum on small trees.
2. Linear chain expectation matches closed-form geometric series.
3. Simulated Annealing recovers near-optimal trees and beats baselines.
4. Domain adaptation: high-confidence (code) -> deeper tree; uncertain (prose) -> wider tree.
5. Tree attention mask invariants (strictly causal, zero sibling leakage).
6. Lossless greedy verification: 100% token-for-token equivalence with sequential decoding.
"""

from __future__ import annotations

import random

import numpy as np

from src.tree_mask import (
    build_ancestor_mask,
    build_position_ids,
    build_tree_attention_mask,
    compact_kv_indices,
    to_additive_attention_mask,
    verify_tree_greedy,
    verify_tree_stochastic,
)
from src.tree_optimizer import (
    build_autoregressive_tree,
    build_balanced_tree,
    build_linear_chain,
    optimize_tree_hardware_dp,
    optimize_tree_sa,
    solve_tree_dp_fixed,
    solve_tree_heap_fixed,
)


def _enumerate_prefix_trees(budget: int, max_depth: int, max_branch: int) -> list[set[tuple[int, ...]]]:
    """Brute-force enumerate all valid prefix-closed trees with size <= budget."""
    results: list[set[tuple[int, ...]]] = []
    seen: set[frozenset[tuple[int, ...]]] = set()

    def _dfs(state: frozenset[tuple[int, ...]]) -> None:
        if state in seen:
            return
        seen.add(state)
        results.append(set(state))
        if len(state) >= budget:
            return
        for path in state:
            if len(path) < max_depth:
                for r in range(max_branch):
                    cand = path + (r,)
                    if cand not in state:
                        _dfs(state | {cand})
                        break

    _dfs(frozenset({()}))
    return results


def _score_path_set(state: set[tuple[int, ...]], probs: np.ndarray) -> float:
    total = 0.0
    for path in state:
        p = 1.0
        for d_idx, r in enumerate(path):
            row = min(d_idx, probs.shape[0] - 1)
            p *= float(probs[row, r])
        total += p
    return total


def test_dp_and_heap_match_brute_force_global_optimum() -> None:
    probs = np.array([0.62, 0.21, 0.08], dtype=np.float64)
    probs_2d = probs[None, :]
    for budget in (3, 5, 7):
        for max_depth in (2, 3):
            all_trees = _enumerate_prefix_trees(budget, max_depth, max_branch=3)
            bf_best = max(_score_path_set(t, probs_2d) for t in all_trees)

            dp_score, dp_tree = solve_tree_dp_fixed(probs, budget=budget, max_depth=max_depth)
            heap_score, heap_tree = solve_tree_heap_fixed(probs, budget=budget, max_depth=max_depth)

            assert abs(dp_score - bf_best) < 1e-12
            assert abs(heap_score - bf_best) < 1e-12
            assert abs(dp_tree.expected_tokens(probs) - bf_best) < 1e-12
            assert abs(heap_tree.expected_tokens(probs) - bf_best) < 1e-12


def test_dp_and_heap_match_on_larger_depth_dependent_table() -> None:
    probs_2d = np.array(
        [
            [0.72, 0.16, 0.06, 0.02],
            [0.65, 0.18, 0.07, 0.03],
            [0.58, 0.20, 0.08, 0.03],
            [0.50, 0.20, 0.09, 0.04],
        ],
        dtype=np.float64,
    )
    dp_score, dp_tree = solve_tree_dp_fixed(probs_2d, budget=24, max_depth=6)
    heap_score, heap_tree = solve_tree_heap_fixed(probs_2d, budget=24, max_depth=6)
    assert abs(dp_score - heap_score) < 1e-12
    assert abs(dp_tree.expected_tokens(probs_2d) - dp_score) < 1e-12
    assert abs(heap_tree.expected_tokens(probs_2d) - heap_score) < 1e-12


def test_linear_chain_closed_form_expectation() -> None:
    p0 = 0.75
    probs = np.array([p0, 0.15, 0.05])
    for d in (0, 1, 4, 8):
        chain = build_linear_chain(d)
        expected = (1.0 - p0 ** (d + 1)) / (1.0 - p0)
        assert abs(chain.expected_tokens(probs) - expected) < 1e-12


def test_hardware_dp_and_sa_beat_baselines_and_adapt_to_domain() -> None:
    # Realistic RTX 4060 memory-bandwidth plateau latency model for SmolLM2-1.7B:
    # ~14 ms flat up to k=16, gently rising afterward; draft SmolLM2-135M ~1.4 ms/step
    def rtx4060_target_ms(k: int) -> float:
        return 14.0 + 0.08 * max(0, k - 16) + 0.002 * (k**1.5)

    draft_ms = 1.4

    code_probs = np.array([0.82, 0.10, 0.04, 0.02])   # high confidence
    prose_probs = np.array([0.48, 0.24, 0.12, 0.06])  # uncertain / branching

    dp_tps_code, dp_tree_code = optimize_tree_hardware_dp(
        code_probs, rtx4060_target_ms, draft_ms, max_budget=48, max_depth=12
    )
    dp_tps_prose, dp_tree_prose = optimize_tree_hardware_dp(
        prose_probs, rtx4060_target_ms, draft_ms, max_budget=48, max_depth=12
    )

    # Domain adaptation: code should choose a strictly deeper tree than uncertain prose
    assert dp_tree_code.max_depth > dp_tree_prose.max_depth

    # SA should closely match Exact DP and beat Autoregressive + Linear + Balanced baselines
    sa_tps_prose, sa_tree_prose, history = optimize_tree_sa(
        prose_probs, rtx4060_target_ms, draft_ms, max_budget=48, max_depth=10, steps=4000, seed=42
    )
    ar_tps = build_autoregressive_tree().throughput(prose_probs, rtx4060_target_ms, draft_ms)
    lin_tps = build_linear_chain(5).throughput(prose_probs, rtx4060_target_ms, draft_ms)
    bal_tps = build_balanced_tree(2, 4, max_nodes=31).throughput(prose_probs, rtx4060_target_ms, draft_ms)

    assert sa_tps_prose >= 0.98 * dp_tps_prose
    assert dp_tps_prose > lin_tps > ar_tps
    assert dp_tps_prose >= bal_tps
    assert history[-1] >= history[0]
    assert sa_tree_prose.size <= 48


def test_tree_mask_causal_and_no_sibling_leakage() -> None:
    tree = build_balanced_tree(branch_factor=2, depth=3)  # 15 nodes
    anc = build_ancestor_mask(tree.parents)

    # Strictly lower-triangular + diagonal = True
    assert np.all(np.diag(anc))
    assert not np.any(np.triu(anc, k=1))

    # Siblings must NEVER attend to each other
    ch = tree.children_map()
    for kids in ch:
        for i in range(len(kids)):
            for j in range(len(kids)):
                if i != j:
                    assert not anc[kids[i], kids[j]]

    full_mask = build_tree_attention_mask(tree.parents, prefix_len=10)
    assert full_mask.shape == (tree.size, 10 + tree.size)
    assert np.all(full_mask[:, :10])  # every node sees full prefix

    add_mask = to_additive_attention_mask(full_mask)
    assert add_mask.shape == (1, 1, tree.size, 10 + tree.size)
    assert np.all(add_mask[0, 0][full_mask] == 0.0)
    assert np.all(add_mask[0, 0][~full_mask] < -1e8)

    pos_ids = build_position_ids(tree.depths, prefix_len=10)
    assert pos_ids[0] == 10
    for i in range(1, tree.size):
        assert pos_ids[i] == pos_ids[tree.parents[i]] + 1


def test_lossless_greedy_tree_verification_matches_autoregressive_oracle() -> None:
    """Verify 100% token-for-token equivalence against sequential decoding on a synthetic oracle."""
    rng = random.Random(12345)

    # Deterministic target oracle: next_token = hash(context) % vocab
    vocab = 16

    def target_oracle(context: list[int]) -> int:
        h = 2166136261
        for tok in context[-8:]:
            h = ((h ^ tok) * 16777619) & 0xFFFFFFFF
        return h % vocab

    # Build a 20-node DP tree
    probs = np.array([0.55, 0.25, 0.12])
    _, tree = solve_tree_dp_fixed(probs, budget=20, max_depth=5)

    # Generate 40 tokens sequentially with target_oracle
    prompt = [3, 7, 1, 12, 5]
    ref_seq = list(prompt)
    for _ in range(40):
        ref_seq.append(target_oracle(ref_seq))

    # Generate using tree verification (noisy draft tokens that sometimes match, sometimes miss)
    spec_seq = list(prompt)
    while len(spec_seq) < len(ref_seq):
        # Populate tree tokens: node 0 is last confirmed token; other nodes get random/oracle guesses
        tree_tokens = [spec_seq[-1]] + [0] * (tree.size - 1)
        node_contexts: list[list[int]] = [list(spec_seq)]
        for i in range(1, tree.size):
            p = tree.parents[i]
            parent_ctx = node_contexts[p]
            # 60% chance rank-0 matches oracle, lower for higher ranks
            if rng.random() < (0.6 if tree.ranks[i] == 0 else 0.25):
                tok = target_oracle(parent_ctx)
            else:
                tok = rng.randrange(vocab)
            tree_tokens[i] = tok
            node_contexts.append(parent_ctx + [tok])

        # Parallel target predictions at every node (depends strictly on ancestor path!)
        target_preds = [target_oracle(ctx) for ctx in node_contexts]

        accepted_nodes, emitted = verify_tree_greedy(tree.parents, tree_tokens, target_preds)
        assert accepted_nodes[0] == 0
        assert len(emitted) == len(accepted_nodes) >= 1

        kv_idx = compact_kv_indices(prefix_len=len(spec_seq) - 1, accepted_node_ids=accepted_nodes)
        assert len(kv_idx) == len(spec_seq) - 1 + len(accepted_nodes)

        spec_seq.extend(emitted)

    # Truncate to exact target length and assert 100% token-for-token equality!
    assert spec_seq[: len(ref_seq)] == ref_seq


def test_lossless_stochastic_rejection_sampling_distribution() -> None:
    """Monte Carlo proof that verify_tree_stochastic preserves exact target distribution."""
    rng = np.random.default_rng(2026)
    # 1 root + 2 i.i.d. draft-sampled children out of vocab=4
    parents = (-1, 0, 0)
    target_p = np.array([0.45, 0.25, 0.20, 0.10], dtype=np.float64)
    draft_q = np.array([0.60, 0.20, 0.12, 0.08], dtype=np.float64)

    draft_probs = np.tile(draft_q, (3, 1))
    target_probs = np.tile(target_p, (3, 1))

    counts = np.zeros(4, dtype=np.int64)
    n_trials = 50_000
    sampled_children = rng.choice(4, size=(n_trials, 2), p=draft_q)
    for i in range(n_trials):
        tree_tokens = (2, int(sampled_children[i, 0]), int(sampled_children[i, 1]))
        _, emitted = verify_tree_stochastic(parents, tree_tokens, draft_probs, target_probs, rng)
        counts[emitted[0]] += 1

    emp_p = counts / n_trials
    tv_dist = 0.5 * float(np.abs(emp_p - target_p).sum())
    assert tv_dist < 0.01, f"Stochastic rejection sampling TV distance too high: {tv_dist:.4f}"


def test_adaptive_controller_switches_regimes() -> None:
    """Verify 4-tier AdaptiveTreeController transitions balanced -> deep -> ultra -> wide."""
    from src.cudagraph_decoder import AdaptiveTreeController

    ctrl = AdaptiveTreeController(alpha=0.35, init_p0=0.75, ultra_thresh=0.90, high_thresh=0.82, low_thresh=0.70)
    chain = build_linear_chain(5)

    # Simulate 8 high-confidence steps (all 5 top-1 draft tokens accepted -> climbs to ultra)
    for _ in range(8):
        regime = ctrl.observe_and_select([0, 1, 2, 3, 4, 5], chain)
    assert regime == "ultra"

    # Simulate 10 uncertain steps (immediate rejection at root -> drops to wide)
    for _ in range(10):
        regime = ctrl.observe_and_select([0], chain)
    assert regime == "wide"
    assert ctrl.switches >= 2

