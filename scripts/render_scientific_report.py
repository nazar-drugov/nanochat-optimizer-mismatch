"""Render a repository Markdown report as HTML, preserving local evidence links.

Install markdown-it-py==4.0.0 in your environment and run as a module.
"""
import argparse
import html
from pathlib import Path
import re

from markdown_it import MarkdownIt
from markdown_it.token import Token


CSS = """
:root{color-scheme:light;--ink:#142934;--muted:#48606f;--rule:#cfdae0;--link:#145b7f}
*{box-sizing:border-box} body{background:#edf3f6;color:var(--ink);font:16px/1.62 system-ui,sans-serif;margin:0}
main{background:#fff;max-width:1150px;margin:clamp(0px,3vw,40px) auto;padding:clamp(18px,5vw,66px);
border:1px solid #e2e9ed;border-radius:10px}
h1,h2,h3{line-height:1.18;letter-spacing:-.025em}h1{font-size:clamp(2.15rem,5vw,3.3rem);max-width:850px;margin:0 0 1.2rem}
h2{font-size:1.8rem;border-top:1px solid var(--rule);padding-top:1.2em;margin-top:2em}
h3{font-size:1.25rem;margin-top:1.7em} p,ul,ol{max-width:85ch} a{color:var(--link);text-underline-offset:.17em}
a:hover{text-decoration-thickness:.15em}a:focus-visible{outline:2px solid var(--link);outline-offset:2px}
small,.muted{color:var(--muted)}.eyebrow{letter-spacing:.13em;text-transform:uppercase;color:var(--muted);font-size:.75rem;font-weight:700;margin-bottom:.8rem}
nav{background:#f3f8fa;border-left:4px solid #2e7997;border-radius:3px;padding:.65rem 1rem;margin:1.4rem 0}
nav ol{margin:.25rem 0;padding-left:1.3rem}nav a{font-size:.95rem}.table-wrap{overflow-x:auto;margin:1.25rem 0}
table{border-collapse:collapse;min-width:64%;width:auto;font-variant-numeric:tabular-nums}
table caption{text-align:left;caption-side:top;color:var(--ink);font-size:.92rem;padding:0 0 .55em}
td,th{padding:.55rem .78rem;border-bottom:1px solid #dce5ea;text-align:left;vertical-align:top}
th{background:#e7f0f4;color:#243f51;font-size:.92rem}tbody tr:nth-child(even){background:#f6f9fb}
img{display:block;max-width:100%;height:auto;border:1px solid #dce5ea;border-radius:5px;background:#fff}
p:has(img){max-width:none;margin:1.45em 0 .65em}code{background:#f0f4f6;padding:.1em .25em;border-radius:3px}
figure.report-figure{margin:1.45em 0 1.8em}
figure.report-figure figcaption{color:var(--muted);font-size:.92rem;line-height:1.45;margin-top:.6em}
figure.report-figure figcaption strong{color:var(--ink)}
footer{border-top:1px solid var(--rule);margin-top:2.5rem;padding-top:.8rem;color:var(--muted)}
@media print{body,main{background:#fff;margin:0;padding:0;border:0}nav{display:none}tr, img{break-inside:avoid}}
"""


def caption_figures(tokens, md):
    """Turn standalone Markdown images into numbered figures.

    Adjacent image lines may share an inline paragraph token; number each
    separately. Preserve the renderer's escaped image URLs and alt attributes.
    """
    result = []
    i = number = 0
    while i < len(tokens):
        if (i + 2 < len(tokens) and tokens[i].type == 'paragraph_open'
                and tokens[i+1].type == 'inline' and tokens[i+2].type == 'paragraph_close'):
            children = tokens[i+1].children or []
            images = [child for child in children if child.type == 'image']
            if images and all(c.type in ('image', 'softbreak', 'hardbreak') for c in children):
                for image in images:
                    number += 1
                    caption = html.escape(image.content)
                    markup = md.renderer.renderInline([image], md.options, {})
                    block = Token('html_block', '', 0)
                    block.content = (
                        f'<figure class="report-figure" id="figure-{number}">\n{markup}\n'
                        f'<figcaption><strong>Figure {number}.</strong> {caption}</figcaption>\n'
                        '</figure>\n')
                    result.append(block)
                i += 3
                continue
        result.append(tokens[i])
        i += 1
    return result


def extract_table_captions(tokens):
    """Read standalone 'Table: …' paragraphs immediately before tables.

    Their text becomes the HTML caption rather than a duplicate paragraph.
    Uncaptioned tables retain their number; other Markdown prose is unchanged.
    """
    result, captions = [], []
    for token in tokens:
        if token.type == 'table_open':
            caption = ''
            if (len(result) >= 3 and result[-3].type == 'paragraph_open'
                    and result[-2].type == 'inline' and result[-1].type == 'paragraph_close'
                    and result[-2].content.startswith('Table: ')):
                caption = result[-2].content[len('Table: '):].strip()
                del result[-3:]
            captions.append(caption)
        result.append(token)
    return result, captions


def render(text, markdown_name, *, number_figures=None, number_tables=None):
    md = MarkdownIt('commonmark', options_update={'html': False}).enable('table')
    tokens = md.parse(text)
    title = 'Scientific report'
    contents = []
    used = set()
    for i, token in enumerate(tokens):
        if token.type != 'heading_open':
            continue
        label = tokens[i+1].content
        slug = re.sub(r'[^a-z0-9]+', '-', label.lower()).strip('-')
        stem = slug or 'section'
        slug, n = stem, 1
        while slug in used:
            n += 1
            slug = f'{stem}-{n}'
        used.add(slug)
        token.attrSet('id', slug)
        if token.tag == 'h1':
            title = label
        if token.tag == 'h2':
            contents.append(f'<li><a href="#{slug}">{html.escape(label)}</a></li>')
    # The consolidated report uses numbered figures on every regeneration.
    # Leave the other existing report formats unchanged unless opted in.
    if number_figures is None:
        number_figures = markdown_name == 'replicated_router_mechanism_evidence.md'
    if number_figures:
        tokens = caption_figures(tokens, md)
    if number_tables is None:
        number_tables = markdown_name == 'replicated_router_mechanism_evidence.md'
    captions = []
    if number_tables:
        tokens, captions = extract_table_captions(tokens)
    body = md.renderer.render(tokens, md.options, {})
    table_number = 0

    def open_table(_match):
        nonlocal table_number
        table_number += 1
        if number_tables:
            caption = captions[table_number-1]
            detail = f' {html.escape(caption)}' if caption else ''
            return (f'<div class="table-wrap"><table id="table-{table_number}">'
                    f'<caption><strong>Table {table_number}.</strong>{detail}</caption>')
        return '<div class="table-wrap"><table>'

    body = re.sub(r'<table>', open_table, body).replace('</table>', '</table></div>')
    toc = '<nav aria-label="Report contents"><strong>In this report</strong><ol>' + ''.join(contents) + '</ol></nav>'
    body = body.replace('</h1>', '</h1>' + toc, 1)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>{CSS}</style>
</head>
<body><main>
<div class="eyebrow">Optimizer mismatch study · evidence report</div>
{body}
<footer><a href="{html.escape(markdown_name, quote=True)}">Markdown source</a></footer>
</main></body>
</html>
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('markdown', type=Path)
    a = p.parse_args()
    a.markdown.with_suffix('.html').write_text(render(a.markdown.read_text(), a.markdown.name))


if __name__ == '__main__':
    main()
