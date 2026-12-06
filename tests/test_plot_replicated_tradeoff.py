from scripts.plot_replicated_tradeoff import pair_style


def test_optimizer_pair_styles():
    assert pair_style(('adamw', 'adamw')) == {'color': '#0072B2', 'ls': '-'}
    assert pair_style(('adamw', 'muon')) == {'color': '#0072B2', 'ls': '--'}
    assert pair_style(('muon', 'adamw')) == {'color': '#D55E00', 'ls': '--'}
    assert pair_style(('muon', 'muon')) == {'color': '#D55E00', 'ls': '-'}


def test_all_report_panels_use_pair_styles(monkeypatch):
    from pathlib import Path
    import matplotlib.pyplot as plt
    from scripts import plot_replicated_tradeoff as p

    root = Path(__file__).resolve().parents[1]
    endpoint = root / 'results/replicated_endpoint_evidence/derived'
    within = root / 'results/router_mechanism/replicated/within-run'
    names = []

    def inspect(fig, out, name, **kwargs):
        names.append(name)
        for ax in fig.axes:
            assert len(ax.containers) == 4
            for pair, container in zip(p.PAIRS, ax.containers):
                line = container.lines[0]
                assert line.get_color() == pair_style(pair)['color']
                assert line.get_linestyle() == pair_style(pair)['ls']
                expected = 4 if name == 'matched_forgetting_by_sparsity' else 5
                if name == 'within_run_F_wikitext103' and ax.get_title() == 'E=1':
                    expected = 4
                    assert 60 not in line.get_xdata()
                assert len(line.get_xdata()) == expected
        legend = fig.legends[0]
        for pair, line in zip(p.PAIRS, legend.get_lines()):
            assert line.get_color() == pair_style(pair)['color']
            assert line.get_linestyle() == pair_style(pair)['ls']
        plt.close(fig)

    monkeypatch.setattr(p, 'save', inspect)
    p.endpoint_figures(p.read_csv(endpoint / 'endpoint_summary.csv'),
                       p.read_csv(endpoint / 'matched_cells.csv'), endpoint)
    p.within_run_figures(p.read_csv(within / 'within_run_summary.csv'), within)
    assert len(names) == 5


def test_token_expert_panels_use_pair_styles(monkeypatch):
    from pathlib import Path
    import matplotlib.pyplot as plt
    from scripts import plot_replicated_token_expert as p

    root = Path(__file__).resolve().parents[1] / 'results/router_mechanism/replicated/token-expert'
    names = []

    def inspect(fig, out, name):
        names.append(name)
        assert len(fig.axes) == 15
        for ax in fig.axes:
            assert len(ax.containers) == 4
            for pair, container in zip(p.PAIRS, ax.containers):
                line = container.lines[0]
                assert line.get_color() == pair_style(pair)['color']
                assert line.get_linestyle() == pair_style(pair)['ls']
                assert len(line.get_xdata()) == 5
        plt.close(fig)

    monkeypatch.setattr(p, 'save', inspect)
    p.plot(p.read_csv(root / 'terminal_token_expert_summary.csv'), root)
    assert len(names) == 2


def test_matched_step_figures_match_raw_seed_statistics(monkeypatch):
    from collections import defaultdict
    from pathlib import Path
    from statistics import mean, stdev
    import matplotlib.pyplot as plt
    import numpy as np
    from scripts import plot_replicated_tradeoff as p

    root = Path(__file__).resolve().parents[1] / 'results/replicated_endpoint_evidence/derived'
    raw = defaultdict(list)
    for r in p.read_csv(root / 'selected_endpoints.csv'):
        raw[r['dataset'], int(r['n_experts']), r['pretrain_optimizer'],
            r['ft_optimizer'], int(r['steps']), int(r['base_seed'])].append(r)
    names = []

    def inspect(fig, out, name):
        names.append(name)
        metric = 'learning' if '_learning_' in name else 'forgetting'
        d = next(d for d in p.DATASETS if name.endswith(d))
        assert len(fig.axes) == 4
        for e, ax in zip(p.EXPERTS, fig.axes):
            assert len(ax.containers) == 4
            for pair, c in zip(p.PAIRS, ax.containers):
                line = c.lines[0]
                assert line.get_color() == pair_style(pair)['color']
                assert line.get_linestyle() == pair_style(pair)['ls']
                np.testing.assert_array_equal(line.get_xdata(), p.LONG_LENGTHS[d])
                values, bars = [], []
                for h in p.LONG_LENGTHS[d]:
                    base_means = []
                    for b in (42, 43, 44):
                        rows = raw[(d, e, *pair, h, b)]
                        assert sorted(int(r['ft_seed']) for r in rows) == [1, 2, 3]
                        base_means.append(mean(float(r[metric]) for r in rows))
                    m, sd = mean(base_means), stdev(base_means)
                    values.append(m)
                    bars.append([[h, m - sd], [h, m + sd]])
                np.testing.assert_allclose(np.asarray(line.get_ydata(), dtype=float),
                                           values, rtol=0, atol=1e-12)
                np.testing.assert_allclose(c.lines[2][0].get_segments(), bars, rtol=0, atol=1e-12)
        plt.close(fig)

    monkeypatch.setattr(p, 'save', inspect)
    p.matched_step_figures(p.read_csv(root / 'endpoint_summary.csv'), root)
    assert set(names) == {f'endpoint_{metric}_vs_steps_{d}'
                          for d in p.DATASETS for metric in ('learning', 'forgetting')}


def test_matched_step_rejects_missing_duplicate_or_wrong_sd_unit():
    from pathlib import Path
    import pytest
    from scripts import plot_replicated_tradeoff as p

    root = Path(__file__).resolve().parents[1] / 'results/replicated_endpoint_evidence/derived'
    summary = p.read_csv(root / 'endpoint_summary.csv')
    for rows in (summary[1:], summary + [summary[0]],
                 [dict(summary[0], sd_unit='FT seeds')] + summary[1:]):
        with pytest.raises(ValueError):
            p.matched_step_figures(rows, root)
