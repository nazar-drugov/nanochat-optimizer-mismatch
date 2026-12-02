"""Endpoint plot input validation and output smoke test (synthetic records only)."""
from copy import deepcopy
from statistics import mean, stdev

import matplotlib.pyplot as plt
import pytest

from scripts import plot_endpoint_evidence as p


@pytest.fixture
def inputs():
    raw, summary, matched = [], [], []
    for d in p.DATASETS:
        for e in p.EXPERTS:
            for pre, ft in p.PAIRS:
                horizons = p.LONG_LENGTHS[d] if e == 8 or (e in (1, 4) and d == 'starcoderdata') else p.MAIN_LENGTHS[d]
                for h in horizons:
                    cell = dict(dataset=d, n_experts=e, pretrain_optimizer=pre, ft_optimizer=ft, steps=h, lr=.001)
                    replicated = e == 8 and (d == 'starcoderdata' or h in p.MAIN_LENGTHS[d])
                    rows = []
                    for base in ((42, 43, 44) if replicated else (42,)):
                        for seed in (1, 2, 3):
                            v = e*.01 + h*.0001 + (base-42)*.05 + seed*.003
                            row = dict(**cell, base_seed=base, ft_seed=seed, learning=v, forgetting=v/2,
                                       loss_d0=v+2, loss_d1=3-v)
                            rows.append(row); raw.append(row)
                    for cohort, n in [('seed42', 1)] + ([('e8_three_bases', 3)] if replicated else []):
                        s = dict(**cell, cohort=cohort, n_base_seeds=n, n_ft_seeds=3, n_runs=3*n)
                        for m in p.METRICS:
                            vals = [r[m] for r in rows[:3]] if n == 1 else [mean(r[m] for r in rows if r['base_seed']==b) for b in (42,43,44)]
                            s.update({f'mean_{m}': mean(vals), f'sd_{m}': stdev(vals)})
                        summary.append(s)
                matched.append(dict(cohort='common_seed42', dataset=d, n_experts=e, pretrain_optimizer=pre,
                                    ft_optimizer=ft, target_learning=p.TARGETS[d], mean_forgetting=e*.01,
                                    sd_forgetting=.01, n_base_seeds=1, n_ft_seeds=3, n_runs=3))
    return raw, summary, matched


def test_cohort_separation_and_coverage(inputs):
    index, common = p.validate_inputs(*inputs)
    assert len(common) == 32
    pair = p.PAIRS[0]
    assert len(p.series(index, 'seed42', 'starcoderdata', 1, pair)) == 5
    assert len(p.series(index, 'seed42', 'wikitext103', 1, pair)) == 3
    assert len(p.series(index, 'seed42', 'wikitext103', 8, pair)) == 5
    assert len(p.series(index, 'e8_three_bases', 'wikitext103', 8, pair)) == 3
    a = p.series(index, 'seed42', 'starcoderdata', 8, pair)[0]
    b = p.series(index, 'e8_three_bases', 'starcoderdata', 8, pair)[0]
    assert a['sd_learning'] == pytest.approx(.003)
    assert b['sd_learning'] == pytest.approx(.05)


def test_legend_only_advertises_horizon_counts_shown(inputs):
    index, _ = p.validate_inputs(*inputs)
    assert p.coverage_counts(index) == [3, 5]
    # Simulate a finalized five-horizon seed-42 cohort.
    complete = {('seed42', (d, e, pre, ft, h)): {'steps': h}
                for d in p.DATASETS for e in p.EXPERTS for pre, ft in p.PAIRS
                for h in p.LONG_LENGTHS[d]}
    fig = plt.figure()
    p.legend_experts(fig, coverage=p.coverage_counts(complete))
    labels = [t.get_text() for t in fig.legends[0].get_texts()]
    assert labels[-1] == '5 horizons' and '3 horizons' not in labels
    plt.close(fig)


def test_identical_three_five_minima_checked_per_seed():
    rows = [dict(cohort=c, dataset=d, n_experts=e, pretrain_optimizer=pre,
                 ft_optimizer=ft, base_seed=42, ft_seed=s, forgetting=e*.1+s*.01)
            for c in ('common_seed42', 'all_available_seed42') for d in p.DATASETS
            for e in p.EXPERTS for pre, ft in p.PAIRS for s in (1, 2, 3)]
    assert p.same_three_and_five_minima(rows)
    changed = deepcopy(rows)
    changed[-1]['forgetting'] += .01
    changed[-2]['forgetting'] -= .01  # same mean does not imply same minima
    assert not p.same_three_and_five_minima(changed)
    with pytest.raises(ValueError, match='missing paired'):
        p.same_three_and_five_minima(rows[:-1])


def test_detect_duplicate_missing_seed_and_bad_summary(inputs):
    raw, summary, matched = inputs
    with pytest.raises(ValueError, match='duplicate endpoint'):
        p.validate_inputs(raw + raw[:1], summary, matched)
    with pytest.raises(ValueError, match='unexpected/missing FT'):
        p.validate_inputs(raw[1:], summary, matched)
    bad = deepcopy(summary)
    bad[0]['sd_learning'] += 1
    with pytest.raises(ValueError, match='mean/SD mismatch'):
        p.validate_inputs(raw, bad, matched)
    with pytest.raises(ValueError, match='matched-learning cohort incomplete'):
        p.validate_inputs(raw, summary, matched[1:])


def test_all_four_renderers(inputs, tmp_path):
    index, common = p.validate_inputs(*inputs)
    p.plot_cross_e(index, tmp_path)
    p.plot_horizons(index, tmp_path)
    p.plot_matched(common, tmp_path)
    p.plot_replicated_e8(index, tmp_path)
    assert {x.name for x in tmp_path.iterdir()} == {
        f'{stem}.{suffix}' for stem in ('cross_e_learning_forgetting', 'cross_e_endpoint_length_trends',
             'common_horizons_matched_learning_scaling', 'e8_replicated_learning_forgetting',
             *(f'cross_e_learning_forgetting_{d}' for d in p.DATASETS),
             *(f'cross_e_endpoint_length_trends_{d}' for d in p.DATASETS)) for suffix in ('png','pdf')}
    assert all(x.stat().st_size > 1000 for x in tmp_path.iterdir())
    assert not plt.get_fignums()


def test_displaced_label_leaders_preserve_axis_limits():
    fig, ax = plt.subplots()
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.annotate('near', (.2, .2), xytext=(2, 2), textcoords='offset points')
    ax.annotate('far', (.7, .7), xytext=(-40, 25), textcoords='offset points', color='red')
    fig.canvas.draw()
    p.add_displaced_label_leaders(ax, fig.canvas.get_renderer())
    assert len(ax.lines) == 1 and ax.lines[0].get_color() == 'red'
    assert ax.get_xlim() == (0, 1) and ax.get_ylim() == (0, 1)
    plt.close(fig)
