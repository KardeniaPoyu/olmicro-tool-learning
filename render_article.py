"""Build the Chinese article and its offline trace viewer from measured predictions."""
import argparse
import base64
from collections import Counter
import gzip
from html import escape
from itertools import product
import json
import mimetypes
import os
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit, urlunsplit

from markdown_it import MarkdownIt

from analyze import ACTIONS, ARMS, COLORS, FORMATS, STAGES, UPDATES, answer
from task import ROOT

BOX = 515
SEED = 17
MARKER = "<!-- trace-viewer -->"


def load_traces(results):
    traces = {}
    for stage, arm in product(STAGES, ARMS):
        path = results / f"s{stage}" / f"{arm}-{SEED}.jsonl.gz"
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["id"] != BOX:
                    continue
                if (row["stage"], row["arm"], row["seed"]) != (stage, arm, SEED):
                    raise ValueError(f"Unexpected trajectory in {path}")
                key = f"{stage}|{arm}|{row['update']}|{row['format']}"
                if key in traces:
                    raise ValueError(f"Duplicate trace {key}")
                action = answer(row["action_logits"], ACTIONS)
                probes = []
                for p in row["probes"]:
                    actual = action if p["actual_return"] is None else answer(p["actual_logits"], COLORS)
                    probes.append({
                        "kind": p["kind"], "target": p["target"], "actual": actual,
                        "returned": p["actual_return"], "oracle_return": p["oracle_return"],
                        "oracle": answer(p["oracle_logits"], COLORS),
                    })
                if Counter(p["kind"] for p in probes) != {"value": 2, "binding": 4}:
                    raise ValueError(f"Incomplete interventions in {key}")
                traces[key] = dict(question=row["question"], tool=row["tool"],
                                   action=action, probes=probes)
    expected = {f"{s}|{a}|{n}|{f}" for s, a, n, f in product(STAGES, ARMS, UPDATES, FORMATS)}
    if traces.keys() != expected:
        raise ValueError("Missing or unexpected box 515 observations")
    return traces


CSS = """
:root{color-scheme:light;--ink:#222827;--teal:#175e57;--line:#cbd7d2}
*{box-sizing:border-box}
body{padding:0 1.2rem;margin:0;background:#faf9f5;color:var(--ink);font-family:"Noto Sans CJK SC","PingFang SC","Microsoft YaHei",sans-serif;line-height:1.85}
main{max-width:54rem;margin:3rem auto 5rem}
h1,h2,h3{font-family:"Noto Serif CJK SC","Songti SC",Georgia,serif;line-height:1.38;text-wrap:balance}
h1{max-width:47rem;font-size:clamp(2rem,5vw,3.4rem);letter-spacing:-.035em;margin:0 0 1.5rem}
h2{margin:2.5rem 0 .6rem;font-size:1.55rem}
p,ul,ol,blockquote{max-width:47rem}
a{color:var(--teal);text-underline-offset:.18em;overflow-wrap:anywhere}
pre,code,.returned{font-family:"IBM Plex Mono",ui-monospace,monospace}
pre{overflow:auto;padding:1rem;background:#eef1ed;border-radius:.3rem}
code{font-size:.92em;overflow-wrap:anywhere}
img{display:block;max-width:100%;height:auto;margin:1.25rem 0;background:white}
blockquote{border-left:3px solid var(--line);margin-left:0;padding-left:1.1rem}
table{width:100%;border-collapse:collapse;margin:.8rem 0 1rem;font-size:.92rem;font-variant-numeric:tabular-nums}
th,td{padding:.42rem .56rem;text-align:left;border-bottom:1px solid var(--line);vertical-align:top}
thead th{font-weight:650;background:#edf2ee}
.table-wrap{overflow-x:auto}
#trace-viewer{border-top:3px solid var(--teal);border-bottom:1px solid var(--line);padding:.9rem 0 1rem;margin:1.7rem 0}
#trace-viewer h2{font-family:inherit;font-size:1.15rem;margin:.2rem 0 .8rem}
.filters{display:flex;gap:.7rem 1rem;flex-wrap:wrap}
.filters label{font-size:.85rem;font-weight:650}
select{font:inherit;color:var(--ink);background:white;min-height:2.45rem;padding:.25rem .5rem;margin-left:.25rem;border:1px solid #90a69d;border-radius:.25rem}
:focus-visible{outline:3px solid #236e8c;outline-offset:2px}
#trace-question{font-weight:650;line-height:1.6;margin:1rem 0 .1rem}
#trace-state{margin:0 0 .8rem}
.trace-table caption{text-align:left;font-weight:700;padding:.5rem .2rem;color:var(--teal)}
.trace-table .miss{font-weight:700;color:#9b321c}
.trace-table .returned{font-size:.83rem}
@media(max-width:640px){
 main{margin-top:1.8rem}body{padding:0 1rem}.filters{display:grid;grid-template-columns:repeat(2,minmax(0,1fr))}
 .filters label{display:grid}.filters select{margin-left:0;min-width:0;width:100%}
 .trace-table thead{height:1px;width:1px;position:absolute;overflow:hidden;clip-path:inset(50%)}
 .trace-table tbody tr{display:grid;grid-template-columns:1fr 1fr;border-bottom:1px solid var(--line);gap:.2rem .75rem;padding:.6rem 0}
 .trace-table td{display:block;padding:0;border:0;overflow-wrap:anywhere}
 .trace-table td:first-child{grid-column:1/-1}
 .trace-table td:before{content:attr(data-label);display:block;font-family:system-ui,sans-serif;font-size:.7rem;color:#455752;font-weight:500}
}
@media print{body{background:white;padding:0}main{margin:0}.filters{display:none}h2,caption{break-after:avoid}pre,figure,tr{break-inside:avoid}}
"""

VIEWER_SCRIPT = """
(() => {
  const traces = JSON.parse(document.getElementById("trace-data").textContent);
  const controls = ["stage", "arm", "update", "format"].map(id => document.getElementById("trace-" + id));
  const groups = [["value", "只换当前值"], ["binding", "颜色冲突时交换字段角色"]];
  const headers = ["目标答案", "实际工具返回", "实际回答", "正确工具返回", "给对工具后的回答"];
  function cell(tag, text, cls) {
    const node = document.createElement(tag);
    node.textContent = text;
    if (cls) node.className = cls;
    return node;
  }
  function render() {
    const trace = traces[controls.map(c => c.value).join("|")];
    document.getElementById("trace-question").textContent = trace.question;
    document.getElementById("trace-state").textContent =
      "模型动作　" + trace.action + "　·　此题所需工具　" + trace.tool;
    const content = document.getElementById("trace-tables");
    content.replaceChildren();
    for (const [kind, title] of groups) {
      const table = document.createElement("table");
      table.className = "trace-table";
      table.createCaption().textContent = title;
      const heading = table.createTHead().insertRow();
      for (const text of headers) {
        const h = cell("th", text); h.scope = "col"; heading.append(h);
      }
      const body = table.createTBody();
      for (const probe of trace.probes.filter(p => p.kind === kind)) {
        const row = body.insertRow();
        const vals = [probe.target, probe.returned ?? "直接作答", probe.actual, probe.oracle_return, probe.oracle];
        vals.forEach((text, idx) => {
          const incorrect = (idx === 2 || idx === 4) && text !== probe.target;
          const c = cell("td", incorrect ? text + "（错）" : text, incorrect ? "miss" : "");
          if (idx === 1 || idx === 3) c.classList.add("returned");
          c.dataset.label = headers[idx];
          row.append(c);
        });
      }
      content.append(table);
    }
  }
  for (const c of controls) c.addEventListener("change", render);
  render();
})();
"""


def viewer(traces):
    groups = (
        ("stage", "预训练步", [(str(s), f"{s:,}") for s in STAGES]),
        ("arm", "训练目标", [("joint", "联合训练"), ("read", "仅训练回答")]),
        ("update", "更新次数", [(str(n), str(n)) for n in UPDATES]),
        ("format", "格式", [("familiar", "原模板"), ("question", "改问法"), ("schema", "换字段名")]),
    )
    controls = []
    for key, label, options in groups:
        choices = "".join(f'<option value="{value}">{text}</option>' for value, text in options)
        controls.append(f'<label>{label}<select id="trace-{key}">{choices}</select></label>')
    data = json.dumps(traces, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return f'''<section id="trace-viewer" aria-labelledby="trace-title">
<h2 id="trace-title">复查箱号 {BOX} 的回答</h2>
<p>训练顺序固定为 {SEED}。切换条件，可逐行核对同一个箱号的实际调用与强制查询正确工具的结果。</p>
<div class="filters">{"".join(controls)}</div>
<p id="trace-question"></p><p id="trace-state" aria-live="polite"></p>
<div id="trace-tables"></div>
<noscript>启用本地 JavaScript 可以切换这组实测记录。</noscript>
<script type="application/json" id="trace-data">{data}</script>
<script>{VIEWER_SCRIPT}</script></section>'''


def render(source, results, destination):
    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    marker = "OLMICRO-TRACE-VIEWER-INSERTION"
    source_text = source.read_text(encoding="utf-8")
    if source_text.count(MARKER) != 1:
        raise ValueError(f"{source} must contain exactly one standalone {MARKER}")
    tokens = md.parse(source_text.replace(MARKER, marker))
    title = "Olmicro 工具学习实验"
    for i, tok in enumerate(tokens):
        if tok.type == "heading_open" and tok.tag == "h1":
            title = tokens[i+1].content
            break

    def rewrite(token):
        if token.type in ("image", "link_open"):
            key = "src" if token.type == "image" else "href"
            url = urlsplit(token.attrGet(key))
            if url.scheme or url.netloc:
                if token.type == "image":
                    raise ValueError("Use a local figure for the offline article")
            elif url.path:
                asset = (source.parent / unquote(url.path)).resolve()
                if token.type == "image":
                    mime = mimetypes.guess_type(asset.name)[0]
                    if not mime or not mime.startswith("image/"):
                        raise ValueError(f"Unknown figure type for {asset}")
                    encoded = base64.b64encode(asset.read_bytes()).decode("ascii")
                    token.attrSet(key, f"data:{mime};base64,{encoded}")
                else:
                    rel = quote(os.path.relpath(asset, destination.parent))
                    token.attrSet(key, urlunsplit(("", "", rel, url.query, url.fragment)))
        for child in token.children or ():
            rewrite(child)

    for token in tokens:
        rewrite(token)
    body = md.renderer.render(tokens, md.options, {})
    place = f"<p>{marker}</p>"
    if body.count(place) != 1:
        raise ValueError("Put the trace-viewer marker in its own Markdown paragraph")
    body = body.replace("<table>", '<div class="table-wrap"><table>').replace("</table>", "</table></div>")
    body = body.replace(place, viewer(load_traces(results)))
    document = f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)}</title><style>{CSS}</style>
</head><body><main><article>{body}</article></main></body></html>
'''
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(document, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "docs/blog.md")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "article.html")
    args = parser.parse_args()
    render(args.source.resolve(), args.results.resolve(), args.output.resolve())
