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
