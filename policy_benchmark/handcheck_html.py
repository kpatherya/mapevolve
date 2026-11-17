"""Local review page for results/handcheck/changed_answers.csv, with the images.

    python -m policy_benchmark.handcheck_html

Writes results/handcheck/changed_answers.html (git-ignored: it embeds the
GPS-free image copies). Progress is saved in the browser; "Download CSV"
exports changed_answers.csv with the human columns filled. Save it over the
file in results/handcheck/ and rerun `python -m policy_benchmark report`.
"""

from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

from PIL import Image

from policy_benchmark.common import load_cases, load_config, read_csv
from policy_benchmark.prepare import prepared_paths

THUMB = 1200


def _img(path: Path) -> str:
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((THUMB, THUMB))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def write_html(cfg: dict) -> Path:
    out_dir = cfg["results_dir"] / "handcheck"
    rows = read_csv(out_dir / "changed_answers.csv")
    cases = {c.case_id: c for c in load_cases(cfg)}
    paths = prepared_paths(cfg)
    ids = sorted({r["case_id"] for r in rows})
    data = {
        "rows": rows,
        "cols": list(rows[0]) if rows else [],
        "cases": {cid: {"images": [_img(paths[p]) for p in cases[cid].images], "files": cases[cid].images,
                        "true_change": cases[cid].labels.get("true_change", ""),
                        "confounders": cases[cid].meta.get("confounders", "")} for cid in ids},
    }
    path = out_dir / "changed_answers.html"
    path.write_text(PAGE.replace("__DATA__", json.dumps(data).replace("</", "<\\/")), encoding="utf-8")
    return path


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Changed pairs check</title>
<style>
:root{--bg:#f7f7f5;--card:#fff;--fg:#1b1b1a;--muted:#62615c;--line:#e2e1dc;--acc:#2a62c9;--ok:#1d7a46;--warn:#a35d00}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--card:#1f1f1e;--fg:#ecebe6;--muted:#a9a8a1;--line:#33332f;--acc:#6f9dff;--ok:#4cc483;--warn:#f0a43a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 16px;display:flex;gap:12px;flex-wrap:wrap;align-items:center}
header h1{font-size:17px;margin:0}.spacer{flex:1}.prog{color:var(--muted);font-size:14px}
header label{font-size:14px;color:var(--muted)}
button.dl{background:var(--acc);color:#fff;border:0;padding:7px 12px;border-radius:8px;cursor:pointer;font-weight:600}
main{max-width:1200px;margin:0 auto;padding:16px}
.help{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 16px;font-size:14px}
.help dt{font-weight:600;margin-top:6px}.help dd{margin:0 0 0 12px;color:var(--muted)}
.case{margin-top:28px}.case>h2{font-size:17px;margin:0 0 8px}.tag{font-size:12px;border:1px solid var(--line);border-radius:999px;padding:1px 8px;color:var(--muted);margin-left:6px;font-weight:400}
.tag.in{border-color:var(--acc);color:var(--acc)}
.imgs{display:grid;grid-template-columns:1fr 1fr;gap:10px}.imgs figure{margin:0}
.imgs img{width:100%;max-height:440px;object-fit:contain;background:#0001;border-radius:8px;cursor:zoom-in}
.imgs figcaption{font-size:12px;color:var(--muted)}
.truth{margin:8px 0;padding:8px 12px;border-left:4px solid var(--warn);background:var(--card);border-radius:6px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px 16px;margin:12px 0}
.card.done{border-left:4px solid var(--ok)}.card h3{font-size:15px;margin:0 0 6px}.card h3 small{color:var(--muted);font-weight:400}
.answer{background:var(--bg);border-radius:8px;padding:10px 12px;white-space:pre-wrap;margin:6px 0}
.q{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:6px 0}.q b{min-width:180px}
.q label{border:1px solid var(--line);border-radius:999px;padding:3px 12px;cursor:pointer;user-select:none}
.q input{display:none}.q label:has(input:checked){border-color:var(--acc);color:var(--acc);font-weight:700}
textarea{width:100%;min-height:34px;background:var(--bg);color:var(--fg);border:1px solid var(--line);border-radius:8px;padding:6px 8px;font:inherit}
#zoom{position:fixed;inset:0;background:#000e;display:none;align-items:center;justify-content:center;z-index:9;cursor:zoom-out}#zoom img{max-width:97vw;max-height:95vh}
@media (max-width:700px){.imgs{grid-template-columns:1fr}.q b{min-width:100%}}
</style></head><body>
<header><h1>Changed pairs: did the answer name the real change?</h1><span class="spacer"></span>
<label><input type="checkbox" id="only"> in-metrics cases only</label>
<span class="prog" id="prog"></span><button class="dl" id="dl">Download changed_answers.csv</button></header>
<main>
<div class="help">Look at both images and the real change, then read each answer. Click an image to enlarge it.
<dl><dt>named real change</dt><dd>yes: names the real change · partly: names part of it, or only vaguely · no: names a different change, or none</dd>
<dt>invented change</dt><dd>yes: claims at least one lasting change that did not happen (lighting, people, season and framing don't count) · no: nothing invented</dd></dl>
Progress is saved in this browser. When done, download the CSV and save it over <code>policy_benchmark/results/handcheck/changed_answers.csv</code>.</div>
<div id="list"></div></main>
<div id="zoom"><img alt=""></div>
<script>
const D = __DATA__;
const KEY = "pb-changed-answers-v1";
let state = {}; try { state = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) {} };
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const rid = r => `${r.case_id}|${r.model}`;
const val = (r, f) => (state[rid(r)] || {})[f] ?? r[f] ?? "";
const done = r => !!(val(r, "human_named_real_change") && val(r, "human_invented_change"));

function radios(r, field, opts) {
  const cur = val(r, field), id = rid(r);
  return `<div class="q"><b>${field.replace("human_","").replaceAll("_"," ")}</b>` + opts.map(o =>
    `<label><input type="radio" name="${esc(id + field)}" data-id="${esc(id)}" data-f="${field}" value="${o}" ${cur === o ? "checked" : ""}>${o}</label>`).join("") + `</div>`;
}
function render() {
  const only = document.getElementById("only").checked;
  const groups = {};
  D.rows.forEach(r => { if (!only || r.in_metrics === "True") (groups[r.case_id] = groups[r.case_id] || []).push(r); });
  const order = Object.keys(groups).sort((a, b) => (groups[b][0].in_metrics === "True") - (groups[a][0].in_metrics === "True") || a.localeCompare(b));
  let h = "";
  order.forEach(cid => {
    const c = D.cases[cid], inm = groups[cid][0].in_metrics === "True";
    h += `<section class="case"><h2>${esc(cid)}<span class="tag ${inm ? "in" : ""}">${inm ? "in metrics" : "example only"}</span></h2>
      <div class="imgs">${c.images.map((src, i) => `<figure><img src="${src}" alt="Image ${"AB"[i]}"><figcaption>Image ${"AB"[i]} (${i ? "later" : "earlier"}): ${esc(c.files[i])}</figcaption></figure>`).join("")}</div>
      <div class="truth"><b>Real change:</b> ${esc(c.true_change)}${c.confounders ? `<br><span style="color:var(--muted)">Not changes: ${esc(c.confounders)}</span>` : ""}</div>`;
    groups[cid].forEach(r => {
      h += `<div class="card ${done(r) ? "done" : ""}" data-card="${esc(rid(r))}"><h3>${esc(r.model)} <small>· picked by ${esc(r.policies.replaceAll("|", ", "))} · reader said changed = ${esc(r.reader_changed)}</small></h3>
        <div class="answer">${esc(r.answer)}</div>
        ${radios(r, "human_named_real_change", ["yes", "partly", "no"])}
        ${radios(r, "human_invented_change", ["yes", "no"])}
        <textarea data-id="${esc(rid(r))}" data-f="notes" placeholder="notes (optional)">${esc(val(r, "notes"))}</textarea></div>`;
    });
    h += `</section>`;
  });
  document.getElementById("list").innerHTML = h;
  progress();
}
function progress() {
  const n = D.rows.filter(done).length, m = D.rows.filter(r => r.in_metrics === "True");
  document.getElementById("prog").textContent = `${n} / ${D.rows.length} done (in metrics: ${m.filter(done).length} / ${m.length})`;
}
document.addEventListener("change", e => {
  const el = e.target; if (!el.dataset || !el.dataset.id) return;
  (state[el.dataset.id] = state[el.dataset.id] || {})[el.dataset.f] = el.value; save();
  const r = D.rows.find(x => rid(x) === el.dataset.id);
  const card = el.closest(".card"); if (card && r) card.classList.toggle("done", done(r));
  progress();
});
document.addEventListener("input", e => { const el = e.target; if (el.tagName === "TEXTAREA") { (state[el.dataset.id] = state[el.dataset.id] || {}).notes = el.value; save(); } });
document.getElementById("only").addEventListener("change", render);
document.addEventListener("click", e => {
  const z = document.getElementById("zoom");
  if (e.target.matches(".imgs img")) { z.querySelector("img").src = e.target.src; z.style.display = "flex"; }
  else if (e.target.closest("#zoom")) z.style.display = "none";
});
const cell = v => { v = String(v ?? ""); return /[",\n\r]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v; };
document.getElementById("dl").onclick = () => {
  const lines = [D.cols.join(",")].concat(D.rows.map(r => D.cols.map(c => cell(val(r, c))).join(",")));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\n") + "\n"], {type: "text/csv"}));
  a.download = "changed_answers.csv"; a.click();
};
render();
</script></body></html>"""


def main(argv: list[str] | None = None) -> int:
    path = write_html(load_config())
    print(f"open {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
