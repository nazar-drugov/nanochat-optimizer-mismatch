import pytest

pytest.importorskip('markdown_it')
from scripts.render_scientific_report import render


def test_report_has_table_image_toc_and_linked_source():
    out = render('# Study & scope\n\n## Repeat\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n![Plot](fig.png)\n\n## Repeat\n\n[x](data.csv)\n', 'a.md')
    assert '<title>Study &amp; scope</title>' in out
    assert '<a href="#repeat-2">' in out and 'id="repeat-2"' in out
    assert '<div class="table-wrap"><table>' in out
    assert '<img src="fig.png" alt="Plot"' in out
    assert '<a href="data.csv">' in out and '<a href="a.md">Markdown source</a>' in out
    assert '<figcaption>' not in out
    assert '<caption>' not in out


def test_main_report_figures_numbered_sequentially_even_on_consecutive_lines():
    out = render(
        '# Study\n\n![First & second](one.png)\n![Next <plot>](two.png)\n\n'
        '## Later\n\n![Last](three.png)\n',
        'replicated_router_mechanism_evidence.md')
    assert out.count('<figure class="report-figure"') == 3
    for n, caption in enumerate(('First &amp; second', 'Next &lt;plot&gt;', 'Last'), 1):
        assert f'id="figure-{n}"' in out
        assert f'<figcaption><strong>Figure {n}.</strong> {caption}</figcaption>' in out
    for src in ('one.png', 'two.png', 'three.png'):
        assert f'<img src="{src}"' in out
    assert '<p><figure' not in out


def test_main_report_table_numbers_independent_of_figures():
    out = render(
        '# Study\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n'
        '![Plot](plot.png)\n\n## Later\n\n| c | d |\n|---|---|\n| 3 | 4 |\n',
        'replicated_router_mechanism_evidence.md')
    assert out.count('<caption>') == 2
    for n in (1, 2):
        assert (f'<div class="table-wrap"><table id="table-{n}">'
                f'<caption><strong>Table {n}.</strong></caption>') in out
    assert '<figcaption><strong>Figure 1.</strong> Plot</figcaption>' in out
    assert '<td>3</td>' in out
