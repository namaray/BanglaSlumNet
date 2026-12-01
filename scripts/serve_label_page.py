"""
Local save server for a labelling round (docs/LABELLING_GUIDE.md): serves the page built by
scripts/make_label_page.py and writes every answer to disk the moment it is picked.

Each rater's answers go to results/labelling/answers/round<k>_<name>.csv (id, lat, lon, slum,
informal, notes, rater: the same columns as the page's Download CSV) plus a .json copy of the
page state. Files are rewritten atomically on every change, so a crash or closed tab loses
nothing. Listens on 127.0.0.1 only.

CLI:
    python scripts/serve_label_page.py --round 1
then open http://127.0.0.1:8765/ in a browser. Stop with Ctrl+C.
"""

import argparse
import csv
import json
import os
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pandas as pd

LOCK = threading.Lock()
LAST_SEQ = {}


def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")[:40]


def make_handler(k, page, sheet, out_dir):
    ids = [int(i) for i in sheet.id]
    rows = {int(r.id): r for r in sheet.itertuples()}

    def paths(name):
        base = os.path.join(out_dir, f"round{k}_{slug(name)}")
        return base + ".csv", base + ".json"

    def write_atomic(path, write):
        tmp = path + ".tmp"
        with open(tmp, "w", newline="") as f:
            write(f)
        os.replace(tmp, path)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep the terminal quiet
            pass

        def send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path in ("/", "/index.html"):
                with open(page, "rb") as f:
                    return self.send(200, f.read(), "text/html; charset=utf-8")
            if u.path == "/load":
                name = parse_qs(u.query).get("rater", [""])[0]
                state = {}
                if slug(name):
                    _, jpath = paths(name)
                    if os.path.exists(jpath):
                        with open(jpath) as f:
                            state = json.load(f)
                return self.send(200, json.dumps(state).encode(), "application/json")
            self.send(404, b"not found", "text/plain")

        def do_POST(self):
            if urlparse(self.path).path != "/save":
                return self.send(404, b"not found", "text/plain")
            try:
                n = int(self.headers.get("Content-Length", 0))
                if n > 2_000_000:
                    raise ValueError("too large")
                msg = json.loads(self.rfile.read(n))
                name, seq, state = str(msg["rater"]), int(msg["seq"]), dict(msg["state"])
                if not slug(name):
                    raise ValueError("empty name")
            except Exception as e:
                return self.send(400, str(e).encode(), "text/plain")
            cpath, jpath = paths(name)
            with LOCK:
                # out-of-order requests from one page: keep the newest (seq restarts on reload)
                key = (slug(name), self.headers.get("User-Agent", ""))
                if seq <= LAST_SEQ.get(key, 0) and seq != 1:
                    return self.send(200, b"stale", "text/plain")
                LAST_SEQ[key] = seq

                def wcsv(f):
                    w = csv.writer(f)
                    w.writerow(["id", "lat", "lon", "slum", "informal", "notes", "rater"])
                    for i in ids:
                        s = state.get(str(i)) or {}
                        w.writerow([i, rows[i].lat, rows[i].lon, s.get("s", ""), s.get("f", ""), s.get("n", ""), name.strip()])

                write_atomic(cpath, wcsv)
                write_atomic(jpath, lambda f: json.dump(state, f))
            done = sum(1 for i in ids if (state.get(str(i)) or {}).get("s") and (state.get(str(i)) or {}).get("f"))
            print(f"  saved {done}/{len(ids)} for {name.strip()} -> {cpath}", flush=True)
            self.send(200, b"ok", "text/plain")

    return Handler


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--port", type=int, default=8765)
    a = p.parse_args()
    page = os.path.join("results", "figures", "labelling", f"round{a.round}", "index.html")
    sheet = pd.read_csv(os.path.join("results", "labelling", f"round{a.round}_sheet.csv"))
    out_dir = os.path.join("results", "labelling", "answers")
    os.makedirs(out_dir, exist_ok=True)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(a.round, page, sheet, out_dir))
    print(f"  Round {a.round}: open http://127.0.0.1:{a.port}/  (answers -> {out_dir}/)  Ctrl+C to stop", flush=True)
    srv.serve_forever()
