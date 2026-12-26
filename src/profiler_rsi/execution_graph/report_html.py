"""Standalone offline single-file HTML report generator for Execution Graph (pure stdlib).

Inlines ``viewer/static/base.css``, ``viewer/static/profiler.css``, and
``viewer/static/execution_graph_charts.js`` together with the compact ``execution_graph.v1`` JSON payload so
the resulting ``.html`` file opens instantaneously offline in any browser with zero CDN
or backend server dependencies.
"""

from __future__ import annotations

import html
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any

from profiler_rsi.execution_graph.cache import SCHEMA_VERSION

_STATIC_DIR = Path(__file__).resolve().parent.parent / "viewer" / "static"

_EXTRA_CSS = """
.mg-footer { margin-top: 10px; text-align: center; font: 11px var(--mono); color: var(--ink-3); }
"""

_CLOSE_SCRIPT_RE = re.compile(r"</(script)", re.IGNORECASE)
_CLOSE_STYLE_RE = re.compile(r"</(style)", re.IGNORECASE)


def _read_static(name: str) -> str:
    p = _STATIC_DIR / name
    if not p.is_file():
        raise FileNotFoundError(f"Missing static asset: {p}")
    return p.read_text(encoding="utf-8")


def _sanitize_json_value(val: Any) -> Any:
    """Replace non-finite floats (NaN/Inf) with None so JSON.parse() never throws."""
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, dict):
        return {k: _sanitize_json_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_json_value(v) for v in val]
    return val


def _safe_json_for_script(obj: Any) -> str:
    """Serialize strict RFC 8259 JSON safe for embedding inside an HTML ``<script>`` tag."""
    clean = _sanitize_json_value(obj)
    raw = json.dumps(clean, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    # Escape closing script tags, HTML comment openers, and JS line separators
    return (
        raw.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def render_html(payload: dict[str, Any], *, title: str | None = None) -> str:
    """Build a complete self-contained offline HTML report string from a cache payload."""
    base_css = _CLOSE_STYLE_RE.sub(r"<\\/\1", _read_static("base.css"))
    prof_css = _CLOSE_STYLE_RE.sub(r"<\\/\1", _read_static("profiler.css"))
    charts_js = _CLOSE_SCRIPT_RE.sub(r"<\\/\1", _read_static("execution_graph_charts.js"))

    src = payload.get("source") if isinstance(payload.get("source"), dict) else {}
    obs = payload.get("observe") if isinstance(payload.get("observe"), dict) else {}
    obs_sum = obs.get("summary") if isinstance(obs.get("summary"), dict) else {}
    rep_title = title or payload.get("title") or obs_sum.get("trace_path") or "Execution Graph Report"
    raw_ranks = src.get("ranks") or obs_sum.get("ranks") or []
    ranks = raw_ranks if isinstance(raw_ranks, list) else []
    src_kind = src.get("kind") or obs_sum.get("source_kind") or "trace"
    gen_at = payload.get("generated_at") or ""
    win = src.get("window_s") or obs_sum.get("window_s")
    win_txt = (
        f"window=[{win[0]}s, {win[1]}s]"
        if isinstance(win, (list, tuple)) and len(win) == 2
        else "full trace"
    )
    is_cmp = bool(payload.get("compare"))
    badge = "COMPARE" if is_cmp else "ANALYZE"
    src_path_str = str(src.get("path") or obs_sum.get("trace_path") or "")
    schema_ver = str(payload.get("schema_version") or SCHEMA_VERSION)

    data_json = _safe_json_for_script(payload)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="theme-color" content="#0d7a5f">
  <link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 20 20'%3E%3Crect x='2' y='2' width='6' height='6' rx='1.5' fill='%230d7a5f'/%3E%3Crect x='12' y='2' width='6' height='6' rx='1.5' fill='%230d7a5f'/%3E%3Crect x='7' y='12' width='6' height='6' rx='1.5' fill='%23d97706'/%3E%3C/svg%3E">
  <title>Execution Graph — {html.escape(str(rep_title))}</title>
  <script>
  (function () {{
    try {{
      var t = localStorage.getItem("profiler_rsi_theme");
      if (t === "dark" || t === "light") document.documentElement.setAttribute("data-theme", t);
    }} catch (_) {{}}
  }})();
  </script>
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
    <h1>Execution Graph Profiler Report</h1>
    <span class="srctag decl">{badge}</span>
    <span class="meta trunc" style="max-width:46vw" title="{html.escape(src_path_str)}">{html.escape(str(rep_title))}</span>
    <span class="sep"></span>
    <span class="meta">{html.escape(str(src_kind))} · {len(ranks)} rank{"s" if len(ranks) != 1 else ""} · {html.escape(win_txt)}</span>
    <button id="theme-btn" class="ghost" title="Toggle light/dark theme">◐</button>
  </header>
  <div class="telemetry">
    <span><b>source</b> {html.escape(src_path_str or "in-memory")}</span>
    <span><b>ops</b> {int(obs_sum.get("op_nodes") or 0):,}</span>
    <span><b>kernels</b> {int(obs_sum.get("kernel_events") or 0):,}</span>
    <span><b>generated</b> {html.escape(str(gen_at))}</span>
  </div>
  <main id="app"></main>
  <div class="mg-footer">Generated offline by profiler_rsi execution-graph (schema {html.escape(schema_ver)}) · zero external dependencies</div>
  <div id="tip" class="tip" hidden></div>
  <script id="execution-graph-data" type="application/json">{data_json}</script>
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
      var next = dark ? "light" : "dark";
      root.setAttribute("data-theme", next);
      try {{ localStorage.setItem("profiler_rsi_theme", next); }} catch (_) {{}}
    }});
    var payload = JSON.parse(document.getElementById("execution-graph-data").textContent);
    window.ExecutionGraphCharts.renderReport(document.getElementById("app"), payload, {{ standalone: true }});
  }})();
  </script>
</body>
</html>
"""


def write_html_report(payload: dict[str, Any], output_path: str | Path, *, title: str | None = None) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rendered = render_html(payload, title=title)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(out.parent),
            prefix=f".{out.name}.",
            suffix=".tmp",
            delete=False,
        ) as tf:
            tmp_path = Path(tf.name)
            tf.write(rendered)
            tf.flush()
        os.replace(tmp_path, out)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
    return out
