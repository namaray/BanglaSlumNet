"""
Build the local, blind labelling page for a round of the local slum reference
(docs/LABELLING_GUIDE.md): one satellite image per cell with the 100 m cell marked, two
questions (slum / informal housing), notes, autosave in the browser and "Download CSV".

Imagery: Esri World Imagery Wayback release 16453, whose zoom-18 layer over Dhaka is a single
capture of 2023-11-10, the same year as the 2023 Open Buildings and Sentinel-2 features.
People only look at the imagery; no model is trained on it. Research use only: the page and
tiles stay local (git-ignored); never publish or redistribute them.

CLI:
    python scripts/make_label_page.py --round 1
Open results/figures/labelling/round1/index.html in a browser (git-ignored, ~20 MB).
"""

import argparse
import base64
import html
import io
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from make_spotcheck_page import WAYBACK_CONFIG, ZOOM, capture_date, make_image  # noqa: E402

RELEASE = 16453
# Draft examples (cells of the earlier spot-check, never in a labelling round): (id, slum, informal, caption)
EXAMPLES = [
    (46, "yes", "yes", "Rows of tiny tin-shed rooms, footpaths only. The towers on the right are less than half the square."),
    (82, "yes", "yes", "Small tin roofs under trees, irregular footpaths, no road grid."),
    (61, "yes", "yes", "Densely packed small tin and tarp roofs (blue specks), narrow lanes."),
    (84, "no", "yes", "Dense, unplanned, irregular lanes, but mostly concrete houses of 1-4 storeys: informal, not slum."),
    (56, "unsure", "yes", "Mixed: some tin roofs, some concrete. If you cannot tell which covers more than half, say unsure."),
    (21, "no", "no", "Planned grid of apartment blocks with regular roads."),
    (3, "no", "no", "Very dense but multi-storey concrete (like Old Dhaka): formal, not slum."),
    (23, "no", "no", "Trap: large tin roofs are a market and warehouses, not housing."),
]

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Slum labelling round {k}</title>
<style>
:root {{ --bg:#fcfcfb; --card:#ffffff; --ink:#0b0b0b; --muted:#52514e; --line:#e3e2de; --accent:#2a78d6; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#1a1a19; --card:#242423; --ink:#f0efec; --muted:#c3c2b7; --line:#3a3a38; --accent:#3987e5; }} }}
body {{ margin:0; background:var(--bg); color:var(--ink); font:15px/1.45 system-ui, sans-serif; }}
header {{ position:sticky; top:0; background:var(--bg); border-bottom:1px solid var(--line); padding:10px 16px; z-index:1; }}
main {{ max-width:640px; margin:0 auto; padding:16px; }}
h1 {{ font-size:18px; margin:0; }} h2 {{ font-size:16px; margin:18px 0 6px; }}
.help {{ color:var(--muted); font-size:14px; }} .help li {{ margin:3px 0; }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:8px; padding:12px; margin:0 0 18px; }}
.card img {{ width:100%; height:auto; display:block; border-radius:4px; }}
.meta {{ display:flex; justify-content:space-between; gap:8px; font-size:13px; color:var(--muted); margin:8px 0; flex-wrap:wrap; }}
.q {{ font-size:14px; margin:8px 0 4px; }}
.choices {{ display:flex; gap:8px; }}
.choices label {{ flex:1; text-align:center; border:1px solid var(--line); border-radius:6px; padding:7px; cursor:pointer; }}
.choices input {{ display:none; }}
.choices input:checked + span {{ font-weight:600; color:var(--accent); }}
.choices label:has(input:checked) {{ border-color:var(--accent); }}
textarea, input[type=text] {{ width:100%; box-sizing:border-box; margin-top:8px; background:var(--bg); color:var(--ink); border:1px solid var(--line); border-radius:6px; padding:6px; font:inherit; }}
button {{ background:var(--accent); color:#fff; border:0; border-radius:6px; padding:8px 14px; font:inherit; cursor:pointer; }}
.ex {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(260px, 1fr)); gap:12px; }}
.ex figure {{ margin:0; background:var(--card); border:1px solid var(--line); border-radius:8px; padding:8px; }}
.ex img {{ width:100%; border-radius:4px; }} .ex figcaption {{ font-size:13px; color:var(--muted); margin-top:6px; }}
.ex b {{ color:var(--ink); }}
a {{ color:var(--accent); }}
</style></head><body>
<header><h1>Round {k} &middot; <span id="done">0</span> / {n} done</h1>
<div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-top:6px">
<input type="text" id="rater" placeholder="Your name" style="max-width:220px;margin:0">
<button onclick="download()">Download CSV</button>
<a href="#guide">Guide &amp; examples</a></div>
<div id="status" style="font-size:13px;margin-top:4px;color:var(--muted)"></div></header>
<main>
<section id="guide" class="help">
<h2>How to judge</h2>
<p>Look only at the <b>yellow square (100 m &times; 100 m)</b>. Imagery: Esri World Imagery, capture {date}. Answer two questions about what covers <b>more than half</b> of the square.</p>
<ol>
<li><b>Slum (bosti)?</b> Very small, tightly packed dwellings, mostly <b>tin / kutcha</b> roofs (corrugated iron, tarps, bamboo), usually one storey, reached by narrow footpaths rather than roads. Tin-shed rows built for rent count. <b>Bihari camps do not count as slum.</b></li>
<li><b>Informal (unplanned) housing?</b> Dense housing with no planned layout: irregular lanes, tiny plots, buildings packed without gaps, <b>tin or concrete</b>, up to about 4 storeys. Every slum is informal housing, so a slum "yes" sets this to yes.</li>
</ol>
<p><b>Not housing, answer no to both:</b> factories, warehouses, markets (large uniform roofs), schools, open land, water, roads. Planned blocks and apartment towers are no to both.
<b>Unsure</b> if it is about half and half, or the image does not let you tell. Answers save in this browser only: same browser, no private window, and <b>Download CSV</b> when done (and once midway).</p>
<p><b>Draft guide:</b> the authors will finalise this wording and these examples.</p>
<h2>Examples</h2><div class="ex">{examples}</div>
<h2>Cells</h2></section>
{cards}</main>
<script>
const KEY = "banglaslumnet_label_round{k}_{release}";
const ids = {ids};
let state = {{}};
try {{ state = JSON.parse(localStorage.getItem(KEY) || "{{}}"); }} catch (e) {{}}
// Opened through scripts/serve_label_page.py (http://127.0.0.1:...), every change is written to a
// CSV on disk at once; opened as a plain file, answers stay in this browser until Download CSV.
const SERVER = location.protocol.startsWith("http");
const statusEl = document.getElementById("status");
let seq = 0, noteTimer = null;
function status(msg, bad) {{ statusEl.textContent = msg; statusEl.style.color = bad ? "#c0392b" : "var(--muted)"; }}
function push() {{
  if (!SERVER) {{ status("Saved in this browser only. Use Download CSV when done."); return; }}
  const name = (rater.value || "").trim();
  if (!name) {{ status("Type your name at the top: answers are not saved to file until you do.", true); return; }}
  const mine = ++seq;
  fetch("save", {{method: "POST", headers: {{"Content-Type": "application/json"}},
                 body: JSON.stringify({{rater: name, seq: mine, state}})}})
    .then(r => {{ if (!r.ok) throw new Error(r.status); if (mine === seq) status("Saved to file ✓ " + new Date().toLocaleTimeString()); }})
    .catch(() => status("NOT saved to file: is the save server still running? (kept in this browser)", true));
}}
function save(now = true) {{
  try {{ localStorage.setItem(KEY, JSON.stringify(state)); }} catch (e) {{}}
  count();
  if (now) push(); else {{ clearTimeout(noteTimer); noteTimer = setTimeout(push, 600); }}
}}
function count() {{ document.getElementById("done").textContent = ids.filter(i => state[i] && state[i].s && state[i].f).length; }}
function setRadio(i, q, v) {{ const r = document.querySelector(`input[name="${{q}}${{i}}"][value="${{v}}"]`); if (r) r.checked = true; }}
function apply() {{
  for (const i of ids) {{
    const s = state[i] || {{}};
    if (s.s) setRadio(i, "s", s.s);
    if (s.f) setRadio(i, "f", s.f);
    document.getElementById(`n${{i}}`).value = s.n || "";
  }}
  count();
}}
for (const i of ids) {{
  const t = document.getElementById(`n${{i}}`);
  for (const q of ["s", "f"]) document.querySelectorAll(`input[name="${{q}}${{i}}"]`).forEach(r => r.addEventListener("change", () => {{
    state[i] = {{...(state[i]||{{}}), [q]: r.value}};
    if (q === "s" && r.value === "yes") {{ state[i].f = "yes"; setRadio(i, "f", "yes"); }}
    save(); }}));
  t.addEventListener("input", () => {{ state[i] = {{...(state[i]||{{}}), n: t.value}}; save(false); }});
}}
apply();
const rater = document.getElementById("rater");
rater.value = state.rater || "";
rater.addEventListener("input", () => {{ state.rater = rater.value; save(false); }});
// Restore answers already saved to file for this name (e.g. another browser), without overwriting newer local ones
function load() {{
  const name = (rater.value || "").trim();
  if (!SERVER || !name) return push();
  fetch("load?rater=" + encodeURIComponent(name)).then(r => r.json()).then(saved => {{
    for (const [k, v] of Object.entries(saved || {{}})) if (k !== "rater" && !(state[k] && (state[k].s || state[k].f))) state[k] = v;
    apply(); save();
  }}).catch(() => push());
}}
rater.addEventListener("change", load);
load();
const rows = {rows};
function download() {{
  const name = (rater.value || "").trim();
  if (!name) {{ alert("Please type your name first."); rater.focus(); return; }}
  const esc = s => '"' + String(s || "").replace(/"/g, '""') + '"';
  const lines = ["id,lat,lon,slum,informal,notes,rater"].concat(rows.map(r => {{ const s = state[r.id] || {{}};
    return [r.id, r.lat, r.lon, s.s || "", s.f || "", esc(s.n), esc(name)].join(","); }}));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\\n")], {{type: "text/csv"}}));
  a.download = "round{k}_" + name.toLowerCase().replace(/[^a-z0-9]+/g, "_") + ".csv"; a.click();
}}
</script></body></html>"""

CARD = """<section class="card"><img src="data:image/jpeg;base64,{img}" alt="Satellite image for cell {id}" loading="lazy">
<div class="meta"><span><b>#{id}</b></span><a href="https://www.google.com/maps/search/?api=1&query={lat},{lon}" target="_blank" rel="noopener">open in Google Maps</a></div>
<div class="q">1. Slum (bosti)?</div>
<div class="choices"><label><input type="radio" name="s{id}" value="yes"><span>Yes</span></label><label><input type="radio" name="s{id}" value="no"><span>No</span></label><label><input type="radio" name="s{id}" value="unsure"><span>Unsure</span></label></div>
<div class="q">2. Informal (unplanned) housing?</div>
<div class="choices"><label><input type="radio" name="f{id}" value="yes"><span>Yes</span></label><label><input type="radio" name="f{id}" value="no"><span>No</span></label><label><input type="radio" name="f{id}" value="unsure"><span>Unsure</span></label></div>
<textarea id="n{id}" rows="1" placeholder="notes (optional)"></textarea></section>"""

EXAMPLE = """<figure><img src="data:image/jpeg;base64,{img}" alt="Example"><figcaption><b>Slum: {s} &middot; Informal: {f}.</b> {cap}</figcaption></figure>"""


def b64(path, quality=80, size=None):
    im = Image.open(path).convert("RGB")
    if size:
        im = im.resize((size, size))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


def run(k, out_dir):
    cfg = requests.get(WAYBACK_CONFIG, timeout=60).json()[str(RELEASE)]
    pts = pd.read_csv(f"results/labelling/round{k}_sheet.csv")
    ex_pts = pd.read_csv("results/tables/spotcheck_2017_2023.csv").set_index("id")
    tile_dir = os.path.join("data", "raw", f"esri_wayback_z{ZOOM}", str(RELEASE))
    img_dir = os.path.join(out_dir, "images")
    os.makedirs(tile_dir, exist_ok=True)
    os.makedirs(img_dir, exist_ok=True)
    rows = list(pts.itertuples())
    ex_rows = [ex_pts.loc[e[0]] for e in EXAMPLES]
    cache_path = os.path.join(tile_dir, "capture_dates.json")
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda r: make_image(r, RELEASE, tile_dir, os.path.join(img_dir, f"id_{r.id:03d}.jpg")), rows))
        list(pool.map(lambda e: make_image(e[1], RELEASE, tile_dir, os.path.join(img_dir, f"example_{e[0]:03d}.jpg")),
                      [(ex[0], r) for ex, r in zip(EXAMPLES, ex_rows)]))
        dates = list(pool.map(lambda r: cache.get(f"{r.lat},{r.lon}") or capture_date(cfg["metadataLayerUrl"], r.lon, r.lat), rows))
    cache.update({f"{r.lat},{r.lon}": d for r, d in zip(rows, dates) if d != "unknown"})
    with open(cache_path, "w") as f:
        json.dump(cache, f)
    counts = pd.Series(dates).value_counts()
    examples = "\n".join(EXAMPLE.format(img=b64(os.path.join(img_dir, f"example_{i:03d}.jpg"), 78, 400), s=s, f=f, cap=html.escape(c))
                         for i, s, f, c in EXAMPLES)
    cards = "\n".join(CARD.format(id=r.id, lat=r.lat, lon=r.lon, img=b64(os.path.join(img_dir, f"id_{r.id:03d}.jpg")))
                      for r in rows)
    page = PAGE.format(k=k, n=len(rows), release=RELEASE, date=html.escape(counts.index[0]), examples=examples, cards=cards,
                       ids=json.dumps([int(r.id) for r in rows]),
                       rows=json.dumps([{"id": int(r.id), "lat": r.lat, "lon": r.lon} for r in rows]))
    path = os.path.join(out_dir, "index.html")
    with open(path, "w") as f:
        f.write(page)
    print(f"  {len(rows)} cells; imagery capture dates: {counts.to_dict()}")
    print(f"  [done] {os.path.abspath(path)} ({os.path.getsize(path) / 1e6:.1f} MB)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--out", default="")
    a = p.parse_args()
    run(a.round, a.out or os.path.join("results", "figures", "labelling", f"round{a.round}"))
