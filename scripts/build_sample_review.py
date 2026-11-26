"""Build a reproducible offline review of 50 FinQA development examples."""
import html
import json
import random
from collections import Counter
from pathlib import Path

from finqa_workbench.paths import ROOT
(ROOT / "artifacts").mkdir(exist_ok=True)
SOURCE = ROOT / "data/raw/finqa/dataset/dev.json"
SEED = 42
escape = html.escape

records = json.loads(SOURCE.read_text(encoding="utf-8"))
selected = sorted(random.Random(SEED).sample(records, 50), key=lambda row: row["id"])
counts = Counter()
cards = []
navigation = []
for number, sample in enumerate(selected, 1):
    qa = sample["qa"]
    evidence = qa["gold_inds"]
    texts = sample["pre_text"] + sample["post_text"]
    table = sample["table"]
    counts["table_width_variants"] += len({len(row) for row in table}) > 1
    mapped = {}
    for key, reference in evidence.items():
        kind, index = key.split("_")
        index = int(index)
        if kind == "text" and 0 <= index < len(texts):
            mapped[key] = texts[index]
            counts["text_exact"] += texts[index] == reference
        elif kind == "table" and 0 <= index < len(table):
            mapped[key] = table[index]
        else:
            counts["unmapped"] += 1
        counts[kind] += 1
    counts["fully_mapped_samples"] += len(mapped) == len(evidence)
    counts["mixed_samples"] += {"text", "table"} == {k.split("_")[0] for k in evidence}

    def text_block(start, end):
        items = []
        for i in range(start, end):
            key = f"text_{i}"
            highlight = ' class="gold"' if key in mapped else ""
            items.append(f'<p id="s{number}-{key}"{highlight}><small>{key}</small> {escape(texts[i])}</p>')
        return "".join(items) or "<p>此部分为空。</p>"

    rows = []
    for i, row in enumerate(table):
        key = f"table_{i}"
        highlight = ' class="gold"' if key in mapped else ""
        tag = "th" if i == 0 else "td"
        cells = "".join(f"<{tag}>{escape(str(cell))}</{tag}>" for cell in row)
        rows.append(f'<tr id="s{number}-{key}"{highlight}><th scope="row">{key}</th>{cells}</tr>')
    links = " ".join(f'<a href="#s{number}-{key}">{key}</a>' for key in mapped)
    navigation.append(f'<li><a href="#s{number}">{escape(sample["id"])}</a></li>')
    cards.append(
        f'<article id="s{number}"><h2>{number}. {escape(sample["id"])}</h2>'
        f'<p><strong>问题</strong> {escape(qa["question"])}</p>'
        f'<p><strong>参考结果</strong> {escape(str(qa["exe_ans"]))}</p>'
        f'<p><strong>证据跳转</strong> {links}</p>'
        f'<h3>表前正文</h3>{text_block(0, len(sample["pre_text"]))}'
        f'<h3>表格</h3><div class="table"><table>{"".join(rows)}</table></div>'
        f'<h3>表后正文</h3>{text_block(len(sample["pre_text"]), len(texts))}</article>'
    )

assert len(selected) == len({sample["id"] for sample in selected}) == 50
css = """
body{font:16px/1.55 system-ui,sans-serif;max-width:1050px;margin:32px auto;padding:0 18px;color:#202b36;background:#f5f7fa}
article,nav{background:white;border:1px solid #dbe2ea;border-radius:8px;padding:18px;margin:16px 0}
h2{overflow-wrap:anywhere} .table{overflow:auto} table{border-collapse:collapse;width:100%}
td,th{border:1px solid #dbe2ea;padding:5px 9px;text-align:left} small{color:#42546a}
.gold{background:#fff1b6} :target{outline:2px solid #805500} a{color:#164d85}
nav ol{columns:3} @media(max-width:700px){nav ol{columns:1}}
"""
page = (
    '<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
    '<meta name="viewport" content="width=device-width,initial-scale=1">'
    '<title>FinQA 开发集样本核验</title>'
    f'<style>{css}</style><h1>FinQA 开发集样本核验</h1>'
    '<p>从 dev.json 固定抽取 50 条，随机种子为 42。黄色表示 FinQA 标注的证据句或表格行。</p>'
    f'<nav aria-label="样本目录"><ol>{"".join(navigation)}</ol></nav>{"".join(cards)}</html>'
)
(ROOT / "artifacts/sample-review.html").write_text(page, encoding="utf-8")
from html.parser import HTMLParser

class VerifyLinks(HTMLParser):
    ids = set()
    targets = set()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            assert attrs["id"] not in self.ids
            self.ids.add(attrs["id"])
        if tag == "a" and attrs.get("href", "").startswith("#"):
            self.targets.add(attrs["href"][1:])

review = VerifyLinks()
review.feed(page)
assert review.targets <= review.ids
print(dict(counts))
print(f"Verified {len(review.targets)} internal links.")
