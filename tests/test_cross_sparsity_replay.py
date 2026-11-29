import numpy as np
import pytest

from scripts.cross_sparsity_replay import bootstrap_document_means


def test_paired_bootstrap_preserves_signed_differences_and_token_weights():
    counts = np.array([1, 9, 20])
    first = np.array([5, -9, 40])
    second = first - 2 * counts
    delta = second - first
    mean, lower, upper = bootstrap_document_means(counts, [first, second, delta], 300, 42)
    assert mean[0] == pytest.approx(36/30)
    assert mean[1] == pytest.approx(-.8)
    assert mean[2] == pytest.approx(-2)
    assert lower[1] == pytest.approx(lower[0] - 2)
    assert upper[1] == pytest.approx(upper[0] - 2)
    assert lower[2] == pytest.approx(-2)
    assert upper[2] == pytest.approx(-2)


def test_dense_structural_zero_and_invalid_counts():
    mean, lower, upper = bootstrap_document_means([2, 5], [[0, 0]], 20, 1)
    assert np.array_equal([mean[0], lower[0], upper[0]], [0, 0, 0])
    with pytest.raises(ValueError, match="bootstrap arrays"):
        bootstrap_document_means([1, 0], [[3, 3]], 20, 1)
    with pytest.raises(ValueError, match="bootstrap arrays"):
        bootstrap_document_means([1, 2], [[3, 3, 3]], 20, 1)


def test_analyze_excludes_unscored_docs_and_preserves_pairing(tmp_path):
    from itertools import product
    from scripts.cross_sparsity_replay import DATASETS, EXPERTS, OPTIMIZERS, analyze, digest

    rows = [dict(dataset=d, n_experts=e, pretrain_optimizer=p, ft_optimizer=f, ft_seed=s,
                 base_seed=42, estimand="endpoint")
            for d, e, p, f, s in product(DATASETS, EXPERTS, OPTIMIZERS, OPTIMIZERS, (1, 2, 3))]
    counts = np.array([0, 2, 10])
    # MoE matched arm has +1 per token, switched arm -1 per token;
    # all dense arms have exactly zero replay correction.
    numerators = np.array([counts * (0 if r["n_experts"] == 1 else
                                     1 if r["pretrain_optimizer"] == r["ft_optimizer"] else -1)
                           for r in rows], dtype=np.float64)
    archive = tmp_path / "docs.npz"
    np.savez_compressed(archive, normal=numerators, replay=np.zeros_like(numerators), counts=counts,
                        route_reference=numerators.sum(axis=1)/counts.sum(), selection_digest=digest(rows),
                        d0_content_sha256="test", n_base_eval_sets=16, n_distinct_checkpoints=181)
    arms, deltas = analyze(rows, archive, 50, 1)
    assert len(arms) == 32 and len(deltas) == 16
    assert all(r["d0_documents"] == 3 and r["d0_scored_documents"] == 2 for r in arms)
    for row in deltas:
        expected = 0 if row["n_experts"] == 1 else -2
        assert row["mean"] == row["percentile_2_5"] == row["percentile_97_5"] == expected
    rows[0]["irrelevant"] = "changed archive identity"
    with pytest.raises(ValueError, match="archive does not match"):
        analyze(rows, archive, 50, 1)
