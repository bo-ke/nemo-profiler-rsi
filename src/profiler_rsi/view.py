"""profiler_rsi.view — the comparison product (experiment library · compare · profile).

    profiler_rsi view [--dir <trace root>] [--manifest <ladder.json>]
                      [--host 0.0.0.0] [--public-host <ip>] [--port 8351]
                      [--tracelight-url http://<ip>:8737]

An SPA (viewer/static/) over a small JSON API. The manifest is the persistent
store (add/remove experiments rewrite it). Single-trace interactive timelines are
NOT rendered here — that is `tracelight serve`'s job; each experiment deep-links
to it via --tracelight-url. Design system is base.css (shared with the erndata
cook-view family).

uvicorn+starlette required (the host's stdlib http.server is ACL-patched; see the
serve-files-on-patched-host skill).
"""

import argparse
import atexit
import os
from pathlib import Path
import subprocess
import time

import httpx
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from profiler_rsi import compare, tools
from profiler_rsi.mgraph import cache as mgraph_cache
from profiler_rsi.mgraph import cli as mgraph_cli
from profiler_rsi.mgraph import export_trace as mgraph_export
from profiler_rsi.mgraph import passes as mgraph_passes
from profiler_rsi.mgraph import report_html as mgraph_report

# tracelight (the single-trace timeline UI) refuses to be framed: it sends
# X-Frame-Options: DENY and CSP frame-ancestors 'none'. To embed its timeline in
# an experiment's profile page we reverse-proxy it under /tl/ on our own origin
# and drop those two headers. tracelight uses relative asset/API URLs
# ("style.css", "api/tiles", …), so serving its index at /tl/ keeps every
# sub-request under /tl/ and thus proxied too.
_HOP_BY_HOP = {"content-encoding", "content-length", "transfer-encoding",
               "connection", "keep-alive", "x-frame-options", "content-security-policy"}

_STATIC = Path(__file__).resolve().parent / "viewer" / "static"
_DEFAULT_MANIFEST = Path(__file__).resolve().parent / "examples" / "dsv4_ladder.json"


def _safe_target(base: Path, rel: str) -> Path | None:
    target = (base / rel).resolve()
    if base == target or base in target.parents:
        return target
    return None


async def shell(request):
    return FileResponse(_STATIC / "index.html")


async def api_meta(request):
    st = request.app.state
    m = compare.load_manifest(st.manifest_path)
    return JSONResponse({"trace_root": str(st.base), "manifest_name": Path(st.manifest_path).name,
                         "title": m.get("title", ""), "subtitle": m.get("subtitle", ""),
                         "count": len(m["strategies"]), "baseline": m.get("baseline"),
                         "tracelight_url": st.tracelight_url, "palette": compare.palette()})


async def api_library(request):
    st = request.app.state
    return JSONResponse(compare.library(compare.load_manifest(st.manifest_path), st.base))


async def api_compare(request):
    st = request.app.state
    ids = [i for i in request.query_params.get("ids", "").split(",") if i]
    return JSONResponse(compare.build_comparison(compare.load_manifest(st.manifest_path), st.base, ids or None))


async def api_exp(request):
    st = request.app.state
    rec = compare.exp(compare.load_manifest(st.manifest_path), st.base, request.path_params["id"])
    return JSONResponse(rec) if rec else PlainTextResponse("not found", status_code=404)


async def api_add(request):
    st = request.app.state
    try:
        entry = await request.json()
        compare.add_strategy(st.manifest_path, entry)
    except Exception as e:
        return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=400)
    return JSONResponse(compare.library(compare.load_manifest(st.manifest_path), st.base))


async def api_remove(request):
    st = request.app.state
    try:
        compare.remove_strategy(st.manifest_path, request.path_params["id"])
    except Exception as e:
        return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=400)
    return JSONResponse(compare.library(compare.load_manifest(st.manifest_path), st.base))


async def tl_proxy(request):
    """Reverse-proxy tracelight under /tl/, stripping its anti-framing headers."""
    st = request.app.state
    if not st.tracelight_url:
        return PlainTextResponse("tracelight not configured", status_code=404)
    rel = request.path_params.get("path", "")
    url = f"{st.tracelight_url}/{rel}"
    if request.url.query:
        url += "?" + request.url.query
    try:
        r = await st.http.get(url)
    except Exception as e:
        return PlainTextResponse(f"tracelight unreachable: {e}", status_code=502)
    headers = {k: v for k, v in r.headers.items() if k.lower() not in _HOP_BY_HOP}
    return Response(content=r.content, status_code=r.status_code,
                    headers=headers, media_type=r.headers.get("content-type"))


def _discover_mgraph_items(base: Path, manifest_path: str) -> list[dict]:
    """Discover ``.mgraph.json`` caches and supported traces under ``base`` + manifest."""
    items: list[dict] = []
    seen_rel: set[str] = set()

    def _add_item(rel: str, label: str, target: Path, *, exp_id: str | None = None) -> None:
        if rel in seen_rel:
            return
        seen_rel.add(rel)
        cpath = target if mgraph_cache.is_cache_file(target) else mgraph_cache.default_cache_path(target)
        has_cache = cpath.is_file()
        meta = {"ranks": [], "span_ms": None, "source_kind": None, "has_what_if": False}
        if has_cache:
            try:
                p = mgraph_cache.load_cache(cpath)
                summ = (p.get("observe") or {}).get("summary") or {}
                meta["ranks"] = summ.get("ranks") or []
                meta["span_ms"] = summ.get("step_span_ms")
                meta["source_kind"] = summ.get("source_kind")
                meta["has_what_if"] = bool(p.get("what_if"))
                if not label:
                    label = p.get("title") or rel
            except Exception:
                has_cache = False
        items.append({
            "rel_path": rel,
            "label": label or rel,
            "exp_id": exp_id,
            "has_cache": has_cache,
            "ranks": meta["ranks"],
            "rank_count": len(meta["ranks"]),
            "span_ms": meta["span_ms"],
            "source_kind": meta["source_kind"],
            "has_what_if": meta["has_what_if"],
        })

    # 1. Manifest entries with traces
    try:
        m = compare.load_manifest(manifest_path)
        for s in m.get("strategies", []):
            tr = s.get("trace")
            if not tr:
                continue
            tp = _safe_target(base, tr)
            if tp is not None and (tp.exists() or mgraph_cache.default_cache_path(tp).is_file()):
                _add_item(tr, s.get("label") or s["id"], tp, exp_id=s["id"])
    except Exception:
        pass

    # 2. Auto-discover .mgraph.json caches & multi-rank Chrome trace dirs up to depth 4
    def _walk(cur: Path, depth: int) -> None:
        if depth > 4 or not cur.is_dir():
            return
        try:
            entries = sorted(cur.iterdir())
        except OSError:
            return
        # Directory-level .mgraph.json cache -> represent the directory itself
        dir_cache = cur / mgraph_cache.DIR_CACHE_NAME
        if dir_cache.is_file():
            rel = str(cur.relative_to(base)) if cur != base else "."
            _add_item(rel, f"{cur.name} (multi-rank)", cur)
        for e in entries:
            if e.is_file() and mgraph_cache.is_cache_file(e) and e.name != mgraph_cache.DIR_CACHE_NAME:
                # Pair with raw trace if present, else expose the cache file directly
                raw_name = e.name[: -len(mgraph_cache.CACHE_SUFFIX)]
                raw_p = e.with_name(raw_name)
                target = raw_p if raw_p.is_file() else e
                rel = str(target.relative_to(base))
                _add_item(rel, target.name, target)
            elif e.is_file() and (e.name.endswith(".json.gz") or e.name.endswith(".sqlite")):
                # Only surface top-level or standalone traces if no dir cache already covers them
                if not dir_cache.is_file() or e.name == "rank-0.json.gz":
                    rel = str(e.relative_to(base))
                    _add_item(rel, e.name, e)
            elif e.is_dir() and not e.name.startswith("."):
                _walk(e, depth + 1)

    _walk(base, 0)
    # Prefer cached multi-rank items first
    items.sort(key=lambda x: (not x["has_cache"], -x["rank_count"], x["rel_path"]))
    return items


def _resolve_mgraph_target(st, rel_path: str | None, exp_id: str | None) -> tuple[Path | None, str]:
    if exp_id:
        m = compare.load_manifest(st.manifest_path)
        for s in m.get("strategies", []):
            if s["id"] == exp_id and s.get("trace"):
                rel_path = s["trace"]
                break
    if not rel_path:
        return None, ""
    target = _safe_target(st.base, rel_path)
    return target, rel_path


def _load_or_compute_mgraph(target: Path, *, compute: bool, what_if: bool) -> dict:
    if mgraph_cache.is_cache_file(target):
        return {"status": "ok", "cached": True, "payload": mgraph_cache.load_cache(target)}
    cpath = mgraph_cache.default_cache_path(target)
    if cpath.is_file() and not compute:
        return {"status": "ok", "cached": True, "payload": mgraph_cache.load_cache(cpath)}
    if not compute:
        return {
            "status": "uncached",
            "path": str(target),
            "hint": "Click 'Analyze' to build .mgraph.json cache (or run `profiler_rsi mgraph report` via CLI).",
        }
    inst = mgraph_cli.load_auto(target)
    payload = mgraph_cache.build_cache_payload(
        inst,
        trace_path=target,
        run_diagnose=True,
        what_if_mode="on" if what_if else "auto",
    )
    try:
        mgraph_cache.save_cache(payload, cpath)
    except OSError:
        pass
    return {"status": "ok", "cached": False, "payload": payload}


async def api_mgraph_list(request):
    st = request.app.state
    items = await run_in_threadpool(_discover_mgraph_items, st.base, st.manifest_path)
    return JSONResponse({"root": str(st.base), "items": items})


async def api_mgraph_data(request):
    st = request.app.state
    rel = request.query_params.get("path")
    exp_id = request.query_params.get("exp")
    compute = request.query_params.get("compute") in ("1", "true", "yes")
    what_if = request.query_params.get("what_if") in ("1", "true", "yes")
    target, resolved_rel = _resolve_mgraph_target(st, rel, exp_id)
    if target is None or (not target.exists() and not mgraph_cache.default_cache_path(target).is_file()):
        return JSONResponse({"error": f"trace not found: {resolved_rel or exp_id}"}, status_code=404)
    try:
        res = await run_in_threadpool(_load_or_compute_mgraph, target, compute=compute, what_if=what_if)
    except Exception as e:
        return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=500)
    res["rel_path"] = resolved_rel
    return JSONResponse(res)


async def api_mgraph_compare(request):
    st = request.app.state
    b_rel = request.query_params.get("base")
    c_rel = request.query_params.get("cand")
    b_exp = request.query_params.get("base_exp")
    c_exp = request.query_params.get("cand_exp")
    b_target, b_name = _resolve_mgraph_target(st, b_rel, b_exp)
    c_target, c_name = _resolve_mgraph_target(st, c_rel, c_exp)
    if b_target is None or c_target is None:
        return JSONResponse({"error": "both base and cand trace paths are required"}, status_code=400)
    b_res = await run_in_threadpool(_load_or_compute_mgraph, b_target, compute=False, what_if=False)
    c_res = await run_in_threadpool(_load_or_compute_mgraph, c_target, compute=False, what_if=False)
    if b_res["status"] != "ok" or c_res["status"] != "ok":
        return JSONResponse(
            {
                "status": "uncached",
                "base_status": b_res["status"],
                "cand_status": c_res["status"],
                "hint": "Both traces need cached .mgraph.json first.",
            }
        )
    payload = dict(c_res["payload"])
    payload["compare"] = mgraph_passes.compare_observations(
        b_res["payload"].get("observe") or {},
        c_res["payload"].get("observe") or {},
    )
    payload["title"] = f"{Path(b_name).name} vs {Path(c_name).name}"
    return JSONResponse({"status": "ok", "payload": payload})


async def api_mgraph_report(request):
    st = request.app.state
    rel = request.query_params.get("path")
    exp_id = request.query_params.get("exp")
    target, resolved_rel = _resolve_mgraph_target(st, rel, exp_id)
    if target is None:
        return PlainTextResponse("not found", status_code=404)
    res = await run_in_threadpool(_load_or_compute_mgraph, target, compute=False, what_if=False)
    if res["status"] != "ok":
        return PlainTextResponse("trace not analyzed yet; analyze first", status_code=409)
    html_text = mgraph_report.render_html(res["payload"])
    fname = f"{Path(resolved_rel).name or 'mgraph'}_report.html"
    return HTMLResponse(
        html_text,
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


def _build_overlay_file(target: Path, *, diagnose: bool) -> Path:
    out = (
        target / ".mgraph-overlay.json.gz"
        if target.is_dir()
        else target.with_name(target.name + ".mgraph-overlay.json.gz")
    )
    if out.is_file() and out.stat().st_size > 0:
        return out
    inst = mgraph_cli.load_auto(target)
    mgraph_export.write_perfetto_overlay(inst, out, run_diagnose=diagnose)
    return out


async def api_mgraph_export_trace(request):
    st = request.app.state
    rel = request.query_params.get("path")
    exp_id = request.query_params.get("exp")
    diagnose = request.query_params.get("diagnose", "1") in ("1", "true", "yes")
    target, resolved_rel = _resolve_mgraph_target(st, rel, exp_id)
    if target is None or not target.exists():
        return PlainTextResponse("not found", status_code=404)
    try:
        out_path = await run_in_threadpool(_build_overlay_file, target, diagnose=diagnose)
    except Exception as e:
        return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=500)
    fname = f"{Path(resolved_rel).name or 'mgraph'}_overlay.json.gz"
    return FileResponse(out_path, filename=fname, media_type="application/gzip")


async def download(request):
    base: Path = request.app.state.base
    target = _safe_target(base, request.query_params.get("path", ""))
    if target is None or not target.is_file():
        return PlainTextResponse("not found", status_code=404)
    return FileResponse(target, filename=target.name)


def build_app(out_dir, public_base, tracelight_url, manifest_path) -> Starlette:
    base = Path(out_dir).resolve()
    base.mkdir(parents=True, exist_ok=True)
    app = Starlette(routes=[
        Route("/", shell),
        Route("/api/meta", api_meta),
        Route("/api/library", api_library),
        Route("/api/compare", api_compare),
        Route("/api/exp/{id}", api_exp, methods=["GET"]),
        Route("/api/exp", api_add, methods=["POST"]),
        Route("/api/exp/{id}", api_remove, methods=["DELETE"]),
        Route("/api/mgraph/list", api_mgraph_list),
        Route("/api/mgraph/data", api_mgraph_data),
        Route("/api/mgraph/compare", api_mgraph_compare),
        Route("/api/mgraph/report", api_mgraph_report),
        Route("/api/mgraph/export-trace", api_mgraph_export_trace),
        Route("/download", download),
        Route("/tl/{path:path}", tl_proxy, methods=["GET"]),
        Mount("/static", app=StaticFiles(directory=str(_STATIC)), name="static"),
    ])
    app.state.base = base
    app.state.public_base = public_base.rstrip("/")
    app.state.manifest_path = str(manifest_path)
    app.state.tracelight_url = (tracelight_url or "").rstrip("/")
    app.state.http = httpx.AsyncClient(timeout=httpx.Timeout(60.0), follow_redirects=True)
    return app


def _default_host() -> str:
    import socket
    try:
        return socket.gethostbyname(socket.gethostname())
    except Exception:
        return "0.0.0.0"


def _port_open(port: int, host: str = "127.0.0.1") -> bool:
    import socket
    try:
        with socket.create_connection((host, port), timeout=0.2):
            return True
    except OSError:
        return False


def _maybe_start_managed_tracelight(out_dir: str, public_host: str, port: int = 8737) -> str:
    """Auto-launch external ``tracelight serve`` as a managed child process if installed."""
    if _port_open(port):
        return f"http://{public_host}:{port}"
    tl_bin = tools.find_tool("tracelight")
    if not tl_bin:
        return ""
    try:
        proc = subprocess.Popen(
            [tl_bin, "serve", "--root", str(Path(out_dir).resolve()), "--host", "127.0.0.1", "--port", str(port)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        return ""

    def _stop() -> None:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()

    atexit.register(_stop)
    for _ in range(15):
        if _port_open(port):
            return f"http://127.0.0.1:{port}"
        if proc.poll() is not None:
            return ""
        time.sleep(0.15)
    return ""


def main(argv=None):
    ap = argparse.ArgumentParser(prog="profiler_rsi.view")
    ap.add_argument("--dir", default="/root/paddlejob/workspace/env_run/outputs/profiler_rsi",
                    help="trace root (manifest trace paths are relative to this)")
    ap.add_argument("--manifest", default=str(_DEFAULT_MANIFEST), help="strategy-ladder manifest JSON")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--public-host", default=os.environ.get("PROFILER_RSI_VIEW_HOST") or _default_host())
    ap.add_argument("--port", type=int, default=int(os.environ.get("PROFILER_RSI_VIEW_PORT", "8351")))
    ap.add_argument("--tracelight-url", default=os.environ.get("PROFILER_RSI_TRACELIGHT_URL", ""))
    ap.add_argument("--no-auto-tracelight", action="store_true", help="Do not auto-spawn local tracelight binary")
    args = ap.parse_args(argv)

    import uvicorn
    public = f"http://{args.public_host}:{args.port}"
    if args.tracelight_url:
        tl = args.tracelight_url
    elif not args.no_auto_tracelight:
        tl = _maybe_start_managed_tracelight(args.dir, args.public_host, 8737)
    else:
        tl = ""
    print(f"[profiler_rsi.view] {public} · manifest {args.manifest} · dir {args.dir} · tracelight {tl or 'off'}")
    uvicorn.run(build_app(args.dir, public, tl, args.manifest), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
