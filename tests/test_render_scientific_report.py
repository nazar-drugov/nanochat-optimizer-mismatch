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
