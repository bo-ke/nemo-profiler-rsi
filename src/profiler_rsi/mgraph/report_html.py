"""Standalone offline single-file HTML report generator for MGraph (pure stdlib).

Inlines ``viewer/static/base.css``, ``viewer/static/profiler.css``, and
``viewer/static/mgraph_charts.js`` together with the compact ``mgraph.v1`` JSON payload so
the resulting ``.html`` file opens instantaneously offline in any browser with zero CDN
or backend server dependencies.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

_STATIC_DIR = Path(__file__).resolve().parent.parent / "viewer" / "static"

_EXTRA_CSS = """
/* MGraph report layout extensions on top of base.css + profiler.css */
.mg-grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
@media (max-width: 960px) { .mg-grid-2 { grid-template-columns: 1fr; } }
.mg-subpanel { background: var(--plane); border: 1px solid var(--hair); border-radius: 7px; padding: 10px 12px; }
.mg-subhead { display: flex; align-items: baseline; justify-content: space-between; gap: 10px; margin-bottom: 8px; flex-wrap: wrap; }
.mg-subhead b { font-size: 12.5px; color: var(--ink); }
.mg-legend { display: flex; flex-wrap: wrap; gap: 6px 14px; margin-top: 9px; font: 11px/1.4 var(--mono); color: var(--ink-2); }
.mg-leg-item { display: inline-flex; align-items: center; }
.mg-bars { display: flex; flex-direction: column; gap: 6px; }
.mg-brow { display: grid; grid-template-columns: 170px 1fr 78px; align-items: center; gap: 8px; font-size: 11.5px; }
.mg-blab { font-family: var(--mono); color: var(--ink-2); }
.mg-btrack { height: 9px; border-radius: 4px; background: var(--grid); overflow: hidden; }
.mg-btrack > i { display: block; height: 100%; border-radius: 4px; }
.mg-bval { font-family: var(--mono); font-variant-numeric: tabular-nums; text-align: right; color: var(--ink); }
.mg-stackbar { display: flex; height: 14px; border-radius: 3px; overflow: hidden; background: var(--plane); border: 1px solid var(--hair); min-width: 140px; }
.mg-stackbar > span { display: block; height: 100%; }
.mg-svg-host { width: 100%; overflow-x: auto; }
.mg-svg { width: 100%; height: auto; display: block; }
.mg-kdetail { margin-top: 10px; padding: 9px 12px; background: var(--accent-wash); border: 1px solid var(--accent); border-radius: 7px; }
.mg-kd-top { display: flex; align-items: center; gap: 8px; margin-bottom: 5px; }
.mg-kd-bot { display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap; }
.mg-zoombar { margin-top: 8px; padding: 7px 10px; background: var(--plane); border: 1px solid var(--hair); border-radius: 6px; font-size: 11.5px; overflow-x: auto; white-space: nowrap; }
.mg-zoombar code { font-family: var(--mono); color: var(--accent); user-select: all; }
.mg-footer { margin-top: 10px; text-align: center; font: 11px var(--mono); color: var(--ink-3); }
"""


def _read_static(name: str) -> str:
    p = _STATIC_DIR / name
    if not p.is_file():
        raise FileNotFoundError(f"Missing static asset: {p}")
    return p.read_text(encoding="utf-8")


def _safe_json_for_script(obj: Any) -> str:
    """Serialize JSON safe for embedding inside an HTML ``<script>`` tag."""
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    # Escape closing script tags and HTML comment openers
    return raw.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def render_html(payload: dict[str, Any], *, title: str | None = None) -> str:
    """Build a complete self-contained offline HTML report string from a cache payload."""
    base_css = _read_static("base.css")
    prof_css = _read_static("profiler.css")
    charts_js = _read_static("mgraph_charts.js")

    src = payload.get("source") or {}
    obs_sum = (payload.get("observe") or {}).get("summary") or {}
    rep_title = title or payload.get("title") or obs_sum.get("trace_path") or "MGraph Report"
    ranks = src.get("ranks") or obs_sum.get("ranks") or []
    src_kind = src.get("kind") or obs_sum.get("source_kind") or "trace"
    gen_at = payload.get("generated_at") or ""
    win = src.get("window_s") or obs_sum.get("window_s")
    win_txt = f"window=[{win[0]}s, {win[1]}s]" if isinstance(win, list) and len(win) == 2 else "full trace"
    is_cmp = bool(payload.get("compare"))
    badge = "COMPARE" if is_cmp else "ANALYZE"

    data_json = _safe_json_for_script(payload)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>MGraph — {html.escape(str(rep_title))}</title>
  <style>
{base_css}
{prof_css}
{_EXTRA_CSS}
  </style>
</head>
<body>
  <header>
    <svg class="mark" viewBox="0 0 20 20" fill="none" aria-hidden="true">
      <rect x="2" y="2" width="6" height="6" rx="1.5" fill="var(--accent)"/>
      <rect x="12" y="2" width="6" height="6" rx="1.5" fill="var(--s3)"/>
      <rect x="7" y="12" width="6" height="6" rx="1.5" fill="var(--s2)"/>
      <path d="M5 8v2.5L10 12M15 8v2.5L10 12" stroke="var(--ink-3)" stroke-width="1.4"/>
    </svg>
    <h1>MGraph Profiler Report</h1>
    <span class="srctag decl">{badge}</span>
    <span class="meta trunc" style="max-width:46vw" title="{html.escape(str(src.get('path', '')))}">{html.escape(str(rep_title))}</span>
    <span class="sep"></span>
    <span class="meta">{html.escape(str(src_kind))} · {len(ranks)} rank{"s" if len(ranks) != 1 else ""} · {html.escape(win_txt)}</span>
    <button id="theme-btn" class="ghost" title="Toggle light/dark theme">◐</button>
  </header>
  <div class="telemetry">
    <span><b>source</b> {html.escape(str(src.get("path") or obs_sum.get("trace_path") or "in-memory"))}</span>
    <span><b>ops</b> {int(obs_sum.get("op_nodes") or 0):,}</span>
    <span><b>kernels</b> {int(obs_sum.get("kernel_events") or 0):,}</span>
    <span><b>generated</b> {html.escape(str(gen_at))}</span>
  </div>
  <main id="app"></main>
  <div class="mg-footer">Generated offline by profiler_rsi mgraph (schema {html.escape(str(payload.get("schema_version") or "mgraph.v1"))}) · zero external dependencies</div>
  <div id="tip" class="tip" hidden></div>
  <script id="mgraph-data" type="application/json">{data_json}</script>
  <script>
{charts_js}
  </script>
  <script>
  (function () {{
    var root = document.documentElement;
    var btn = document.getElementById("theme-btn");
    btn.addEventListener("click", function () {{
      var cur = root.getAttribute("data-theme");
      var dark = cur ? cur === "dark" : window.matchMedia("(prefers-color-scheme: dark)").matches;
      root.setAttribute("data-theme", dark ? "light" : "dark");
    }});
    var payload = JSON.parse(document.getElementById("mgraph-data").textContent);
    window.MGraphCharts.renderReport(document.getElementById("app"), payload);
  }})();
  </script>
</body>
</html>
"""


def write_html_report(payload: dict[str, Any], output_path: str | Path, *, title: str | None = None) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(payload, title=title), encoding="utf-8")
    return out
