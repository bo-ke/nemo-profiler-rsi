/* Execution Graph interactive SVG charts & report renderer (pure vanilla JS, zero CDN/build).
   Shared by standalone offline HTML reports (execution_graph/report_html.py) and profiler_rsi view.
   Uses base.css design tokens so light/dark themes and CVD-safe palette come for free. */
(function (global) {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";

  // Contract A canonical 8+1 L1 taxonomy palette — unified NVIDIA × Cauldron architectural palette
  const L1_PALETTE = {
    gemm:        { light: "#5b9400", dark: "#76b900", en: "GEMM",        zh: "GEMM" },
    attn:        { light: "#1d5fa7", dark: "#4c89d1", en: "Attention",   zh: "注意力" },
    gdn:         { light: "#0d7a5f", dark: "#1fa884", en: "GDN/FLA",     zh: "GDN/线性注意力" },
    moe:         { light: "#4e5a9e", dark: "#6b77c7", en: "MoE",         zh: "MoE" },
    comm:        { light: "#c23333", dark: "#d95353", en: "Comm",        zh: "通信" },
    norm:        { light: "#4b7a57", dark: "#6e9b78", en: "Norm",        zh: "归一化" },
    dma:         { light: "#2a6f8e", dark: "#4b93b3", en: "DMA",         zh: "DMA 拷贝" },
    elementwise: { light: "#5a6370", dark: "#717b8a", en: "Elem/Mem",    zh: "逐元素" },
    other:       { light: "#9898a0", dark: "#4b525e", en: "Other",       zh: "其它" },
  };

  const CAT_COLORS = {
    "attn": "var(--s1)",
    "comm": "var(--s8)",
    "gemm": "var(--s3)",
    "gdn": "var(--s6)",
    "moe": "var(--s7)",
    "norm": "var(--s4)",
    "elementwise": "var(--ink-2)",
    "dma": "var(--s2)",
    "other": "var(--s-other)",
    "GEMM/FP8": "var(--s3)",
    "GEMM": "var(--s3)",
    "QSA/Attn": "var(--s1)",
    "Attention": "var(--s1)",
    "GDN/FLA": "var(--s6)",
    "MoE": "var(--s7)",
    "Comm": "var(--s8)",
    "Norm": "var(--s4)",
    "Elementwise/Mem": "var(--ink-2)",
    "Elementwise": "var(--ink-2)",
    "Memcpy_DtoH": "var(--s2)",
    "Memcpy_HtoD": "var(--s6)",
    "Memcpy_DtoD": "var(--s-other)",
    "Memset": "var(--pad-tail)",
    "CrossEntropy": "var(--s5)",
    "Other": "var(--s-other)",
  };

  function l1KeyFromLegacy(cat) {
    const s = String(cat || "").toLowerCase();
    if (s in L1_PALETTE) return s;
    if (s.includes("attn") || s.includes("qsa") || s.includes("flash") || s.includes("注意")) return "attn";
    if (s.includes("comm") || s.includes("nccl") || s.includes("通信")) return "comm";
    if (s.includes("gdn") || s.includes("fla")) return "gdn";
    if (s.includes("moe") || s.includes("expert")) return "moe";
    if (s.includes("gemm") || s.includes("matmul") || s.includes("fp8")) return "gemm";
    if (s.includes("norm") || s.includes("cross")) return "norm";
    if (s.includes("memcpy") || s.includes("dma") || s.includes("h2d") || s.includes("d2h") || s.includes("memset")) return "dma";
    if (s.includes("element") || s.includes("copy") || s.includes("mem")) return "elementwise";
    return "other";
  }

  function l1Color(key, dark) {
    const k = l1KeyFromLegacy(key);
    const p = L1_PALETTE[k] || L1_PALETTE.other;
    return dark ? p.dark : p.light;
  }

  function readCssTokens() {
    if (typeof getComputedStyle !== "function" || !document.documentElement) {
      return {
        plane: "#f7f7f4", surface: "#ffffff", panel2: "#f3f3ee", grid: "#e4e3dc", rule: "#d5d4cc",
        ink: "#18181b", ink2: "#52525b", ink3: "#8a8a93", accent: "#0d7a5f", accentWash: "rgba(13,122,95,0.12)",
        blue: "#1d5fa7", amber: "#b45309", crimson: "#c23333",
        s1: "#1d5fa7", s2: "#d97706", s3: "#0d7a5f", s4: "#b45309",
        s5: "#be4b82", s6: "#0f766e", s7: "#5b4bb7", s8: "#c23333", other: "#8a8a93",
        mono: "monospace", sans: "sans-serif",
      };
    }
    const cs = getComputedStyle(document.documentElement);
    const g = (k, fb) => (cs.getPropertyValue(k) || "").trim() || fb;
    return {
      plane: g("--plane", "#f7f7f4"),
      surface: g("--surface", "#ffffff"),
      panel2: g("--panel2", "#f3f3ee"),
      grid: g("--grid", "#e4e3dc"),
      rule: g("--rule", "#d5d4cc"),
      ink: g("--ink", "#18181b"),
      ink2: g("--ink-2", "#52525b"),
      ink3: g("--ink-3", "#8a8a93"),
      accent: g("--accent", "#0d7a5f"),
      accentWash: g("--accent-wash", "rgba(13,122,95,0.12)"),
      blue: g("--blue", "#1d5fa7"),
      amber: g("--amber", "#b45309"),
      crimson: g("--crimson", "#c23333"),
      s1: g("--s1", "#1d5fa7"),
      s2: g("--s2", "#d97706"),
      s3: g("--s3", "#0d7a5f"),
      s4: g("--s4", "#b45309"),
      s5: g("--s5", "#be4b82"),
      s6: g("--s6", "#0f766e"),
      s7: g("--s7", "#5b4bb7"),
      s8: g("--s8", "#c23333"),
      other: g("--s-other", "#8a8a93"),
      mono: g("--mono", "monospace"),
      sans: g("--sans", "sans-serif"),
    };
  }

  const CLEANUPS = new WeakMap();

  function cleanup(container) {
    if (!container) return;
    const fns = CLEANUPS.get(container);
    if (fns) {
      CLEANUPS.delete(container);
      for (const fn of fns) {
        try { fn(); } catch (_) {}
      }
    }
    hideTip();
  }

  function hexToRgba(color, alpha) {
    const s = String(color || "").trim();
    const m = /^#([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(s);
    if (!m) return color;
    let hex = m[1];
    if (hex.length === 3) hex = hex[0] + hex[0] + hex[1] + hex[1] + hex[2] + hex[2];
    const r = parseInt(hex.slice(0, 2), 16);
    const g = parseInt(hex.slice(2, 4), 16);
    const b = parseInt(hex.slice(4, 6), 16);
    return `rgba(${r},${g},${b},${alpha})`;
  }

  function isDarkSurface(tk) {
    const t = document.documentElement && document.documentElement.dataset && document.documentElement.dataset.theme;
    if (t === "dark") return true;
    if (t === "light") return false;
    const s = String((tk && tk.plane) || "").trim();
    const m = /^#([0-9a-f]{6})$/i.exec(s);
    if (m) {
      const r = parseInt(m[1].slice(0, 2), 16);
      const g = parseInt(m[1].slice(2, 4), 16);
      const b = parseInt(m[1].slice(4, 6), 16);
      return (0.299 * r + 0.587 * g + 0.114 * b) < 128;
    }
    return !!(typeof window !== "undefined" && window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches);
  }

  function makeHatchPattern(ctx, bg, stripe) {
    const p = document.createElement("canvas");
    p.width = 6;
    p.height = 6;
    const pc = p.getContext && p.getContext("2d");
    if (!pc) return bg;
    pc.fillStyle = bg;
    pc.fillRect(0, 0, 6, 6);
    pc.strokeStyle = stripe;
    pc.lineWidth = 1.05;
    pc.beginPath();
    pc.moveTo(-1, 5); pc.lineTo(5, -1);
    pc.moveTo(1, 7); pc.lineTo(7, 1);
    pc.stroke();
    return (ctx.createPattern && ctx.createPattern(p, "repeat")) || bg;
  }

  function catColor(cat) {
    if (CAT_COLORS[cat]) return CAT_COLORS[cat];
    let h = 0;
    const s = String(cat || "Other");
    for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) >>> 0;
    const fallbacks = ["var(--s1)", "var(--s2)", "var(--s3)", "var(--s4)", "var(--s5)", "var(--s6)", "var(--s7)", "var(--s8)"];
    return fallbacks[h % fallbacks.length];
  }

  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtMs(v, digits) {
    if (v == null || !isFinite(v)) return "n/a";
    const d = digits == null ? 1 : digits;
    return Number(v).toFixed(d) + " ms";
  }

  function fmtNum(v, digits) {
    if (v == null || !isFinite(v)) return "n/a";
    return Number(v).toFixed(digits == null ? 2 : digits);
  }

  function fmtSigned(v, suffix, digits) {
    if (v == null || !isFinite(v)) return "n/a";
    const n = Number(v);
    const sign = n > 0 ? "+" : "";
    return sign + n.toFixed(digits == null ? 1 : digits) + (suffix || "");
  }

  function el(tag, attrs, children) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v == null) continue;
        if (k === "class") node.className = v;
        else if (k === "html") node.innerHTML = v;
        else if (k === "text") node.textContent = v;
        else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
        else node.setAttribute(k, String(v));
      }
    }
    if (children) {
      for (const c of Array.isArray(children) ? children : [children]) {
        if (c == null) continue;
        node.appendChild(typeof c === "string" ? document.createTextNode(c) : c);
      }
    }
    return node;
  }

  function svgEl(tag, attrs, children) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v == null) continue;
        if (k === "text") node.textContent = v;
        else node.setAttribute(k, String(v));
      }
    }
    if (children) {
      for (const c of Array.isArray(children) ? children : [children]) {
        if (c == null) continue;
        node.appendChild(typeof c === "string" ? document.createTextNode(c) : c);
      }
    }
    return node;
  }

  // Shared floating tooltip (#tip)
  function getTip() {
    let tip = document.getElementById("tip");
    if (!tip) {
      tip = el("div", { id: "tip", class: "tip", hidden: "" });
      document.body.appendChild(tip);
    } else if (tip.classList && !tip.classList.contains("tip")) {
      tip.classList.add("tip");
    }
    return tip;
  }

  function showTip(ev, html) {
    const tip = getTip();
    tip.dataset.owner = "execution_graph";
    tip.innerHTML = html;
    tip.hidden = false;
    tip.style.display = "block";
    const pad = 14;
    const vw = (typeof window !== "undefined" && window.innerWidth) || 1024;
    const vh = (typeof window !== "undefined" && window.innerHeight) || 768;
    const cx = ev && typeof ev.clientX === "number" ? ev.clientX : 0;
    const cy = ev && typeof ev.clientY === "number" ? ev.clientY : 0;
    let x = cx + pad;
    let y = cy + pad;
    const rect = tip.getBoundingClientRect ? tip.getBoundingClientRect() : { width: 0, height: 0 };
    if (x + rect.width + 8 > vw) x = Math.max(8, cx - rect.width - pad);
    if (y + rect.height + 8 > vh) y = Math.max(8, cy - rect.height - pad);
    x = Math.max(8, x);
    y = Math.max(8, y);
    tip.style.left = x + "px";
    tip.style.top = y + "px";
  }

  function hideTip() {
    const tip = document.getElementById("tip");
    if (tip) {
      delete tip.dataset.owner;
      tip.hidden = true;
      tip.style.display = "none";
    }
  }

  function bindTip(node, htmlFn) {
    node.addEventListener("mouseenter", (ev) => showTip(ev, typeof htmlFn === "function" ? htmlFn(ev) : htmlFn));
    node.addEventListener("mousemove", (ev) => showTip(ev, typeof htmlFn === "function" ? htmlFn(ev) : htmlFn));
    node.addEventListener("mouseleave", hideTip);
  }

  // ---------- Shared Analytical & Handoff Helpers ----------
  function obsRankCount(obs) {
    const s = (obs && obs.summary) || {};
    if (Array.isArray(s.ranks) && s.ranks.length) return s.ranks.length;
    if (obs && Array.isArray(obs.per_rank_summary) && obs.per_rank_summary.length) return obs.per_rank_summary.length;
    return 1;
  }

  function perRankMetric(obj, perRankKey, rawKey, nRanks) {
    if (!obj) return 0;
    if (perRankKey && obj[perRankKey] != null && isFinite(Number(obj[perRankKey]))) {
      return Number(obj[perRankKey]);
    }
    if (rawKey && obj[rawKey] != null && isFinite(Number(obj[rawKey]))) {
      const denom = Math.max(1, Number(obj.rank_count || nRanks || 1));
      return Number(obj[rawKey]) / denom;
    }
    return 0;
  }

  function isInitTeardownOp(name) {
    return /ncclCommInit|cuInit|cudaFree|cudaHostAlloc|cudaMalloc|ProcessGroupNCCL.*init/i.test(String(name || ""));
  }

  function cleanOpStem(name) {
    let s = String(name || "").trim();
    if (!s) return "";
    s = s.replace(/^void\s+/, "");
    // Strip template args & function signatures cleanly without mid-word truncation
    const parenIdx = s.indexOf("(");
    if (parenIdx > 0) s = s.slice(0, parenIdx);
    const ltIdx = s.indexOf("<");
    if (ltIdx > 0) s = s.slice(0, ltIdx);
    // Keep last namespace segment if C++ scoped
    if (s.includes("::")) {
      const parts = s.split("::").filter(Boolean);
      s = parts[parts.length - 1] || s;
    }
    s = s.trim();
    const m = /[A-Za-z_][A-Za-z0-9_]{2,}/.exec(s);
    return m ? m[0] : s.slice(0, 48);
  }

  function shellQuote(val) {
    const s = String(val == null ? "" : val);
    if (/^[A-Za-z0-9_./:@+-]+$/.test(s)) return s;
    return "'" + s.replace(/'/g, "'\\''") + "'";
  }

  function buildRsiProbeCmd(target, pOpts) {
    const o = pOpts || {};
    const tgt = target || "<trace_path>";
    const parts = ["profiler_rsi", "query", shellQuote(tgt)];
    if (o.lo != null && o.hi != null && isFinite(Number(o.lo)) && isFinite(Number(o.hi)) && Number(o.hi) > Number(o.lo)) {
      parts.push("--window", Number(o.lo).toFixed(2), Number(o.hi).toFixed(2));
    }
    if (o.rank != null && o.rank !== "") {
      parts.push("--rank", String(o.rank));
    }
    if (o.lane) {
      parts.push("--lane", String(o.lane));
    }
    if (o.op) {
      const stem = cleanOpStem(o.op);
      if (stem) parts.push("--op", shellQuote(stem));
    }
    parts.push("--json");
    return parts.join(" ");
  }

  function buildDeepLinkUrl(expId, target, params) {
    const p = params || {};
    const qs = new URLSearchParams();
    if (!expId && target) qs.set("target", String(target));
    if (p.lo != null && isFinite(Number(p.lo))) qs.set("lo", Number(p.lo).toFixed(2));
    if (p.hi != null && isFinite(Number(p.hi))) qs.set("hi", Number(p.hi).toFixed(2));
    if (p.rank != null && p.rank !== "") qs.set("rank", String(p.rank));
    if (p.mode === "single" || p.mode === "multi" || p.mode === "graph") qs.set("mode", p.mode);
    if (p.spot) qs.set("spot", String(p.spot));
    const hash = expId
      ? `#/exp/${encodeURIComponent(expId)}${qs.toString() ? "?" + qs.toString() : ""}`
      : `#/exp?${qs.toString()}`;
    if (typeof window !== "undefined" && window.location && /^https?:/.test(window.location.protocol)) {
      return `${window.location.origin}${window.location.pathname}${hash}`;
    }
    return hash;
  }

  function copyToClipboard(text, btn, onToast, toastMsg) {
    const done = () => {
      if (btn) {
        const orig = btn.dataset.origLabel || btn.textContent;
        btn.dataset.origLabel = orig;
        btn.textContent = "已复制 ✓";
        clearTimeout(btn._cpTimer);
        btn._cpTimer = setTimeout(() => { btn.textContent = orig; }, 1400);
      }
      if (typeof onToast === "function") onToast(toastMsg || "已复制到剪贴板");
    };
    try {
      if (typeof navigator !== "undefined" && navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
        navigator.clipboard.writeText(text).then(done).catch(() => fallbackCopy(text, done));
        return;
      }
    } catch (_) {}
    fallbackCopy(text, done);
  }

  function fallbackCopy(text, onDone) {
    try {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      if (document.execCommand) document.execCommand("copy");
      document.body.removeChild(ta);
    } catch (_) {}
    if (typeof onDone === "function") onDone();
  }

  function pickWorstBarrier(barriers, spanMs, pgFilter) {
    if (!Array.isArray(barriers) || !barriers.length) return null;
    const valid = barriers.filter((b) => {
      if (!b || b.t_ms == null || !isFinite(Number(b.t_ms))) return false;
      if (pgFilter && String(b.pg || "") !== String(pgFilter)) return false;
      return true;
    });
    if (!valid.length) return null;
    const loBound = spanMs * 0.01;
    const hiBound = spanMs * 0.98;
    const steady = valid.filter((b) => Number(b.t_ms) >= loBound && Number(b.t_ms) <= hiBound);
    const pool = steady.length ? steady : valid;
    let best = null;
    let bestSc = -1;
    for (const b of pool) {
      const sc = Number(b.wait_ms || 0) * 1.5 + Number(b.dur_ms || 0);
      if (sc > bestSc) { bestSc = sc; best = b; }
    }
    return best;
  }

  // ---------- 1. KPI Stat Tiles ----------
  function renderSummaryTiles(obs, diag) {
    const s = obs.summary || {};
    const cp = obs.critical_path || {};
    const co = obs.comm_overlap || {};
    const hs = obs.host_submission_stalls || {};
    const ds = obs.device_sync_serialization || {};
    const dma = obs.dma_window_analysis || {};
    const sb = obs.sync_bubbles || {};
    const wo = (obs.module_overlap && obs.module_overlap.wall_overlap) || {};
    const ranks = s.ranks || [];
    const nRanks = obsRankCount(obs);

    const spanMs = Number(wo.span_ms || s.step_span_ms || 0);
    const cpMs = Number(cp.path_length_ms || 0);
    const cpPct = spanMs > 0 ? (100 * cpMs / spanMs) : 0;
    const busyPct = wo.gpu_busy_pct != null ? Number(wo.gpu_busy_pct) : Number(hs.gpu_busy_pct || 0);
    const pureCompPct = Number(wo.compute_only_pct || 0);
    const ovCompPct = Number(wo.compute_comm_overlap_pct || 0) + Number(wo.compute_dma_overlap_pct || 0);
    const compCovPct = pureCompPct + ovCompPct;
    const commRec = (co.comm_by_kind && Object.values(co.comm_by_kind)[0]) || null;
    const commExp = wo.comm_only_exposed_ms != null ? Number(wo.comm_only_exposed_ms) : Number(co.total_exposed_comm_ms || 0);
    const commWait = commRec ? Number(commRec.barrier_wait_per_rank_ms || 0) : 0;
    const commCov = wo.comm_overlap_ratio_pct != null ? Number(wo.comm_overlap_ratio_pct) : (commRec ? Number(commRec.coverage_pct || 0) : 0);
    const dmaExp = wo.dma_only_exposed_ms != null ? Number(wo.dma_only_exposed_ms) : Number(co.total_exposed_memcpy_ms || 0);
    const holPerRk = perRankMetric(dma, "hol_blocked_per_rank_ms", "hol_blocked_ms", nRanks);
    const syncDrainPerRk = perRankMetric(sb, "sync_drain_bubble_per_rank_ms", "sync_drain_bubble_ms", nRanks);
    const hostStallPerRk = perRankMetric(hs, "host_submission_stall_per_rank_ms", "host_submission_stall_ms", nRanks);
    const serialAsyncPerRk = perRankMetric(ds, "serialized_async_per_rank_ms", "serialized_async_ms", nRanks);
    const nRoots = diag ? Number(diag.root_cause_count || 0) : 0;

    const tiles = [
      {
        k: "Step Span",
        v: fmtMs(spanMs, 1),
        sub: `${ranks.length} rank${ranks.length === 1 ? "" : "s"} · ${(s.kernel_events || 0).toLocaleString()} kernels`,
      },
      {
        k: "Critical Path |P|",
        v: fmtMs(cpMs, 1),
        sub: `${cpPct.toFixed(1)}% of span · gap+skew ${fmtMs(cp.gap_and_skew_ms, 1)}`,
        meter: Math.min(100, cpPct),
      },
      {
        k: "GPU Busy",
        v: (wo.gpu_busy_pct != null || hs.applicable) ? `${busyPct.toFixed(1)}%` : "n/a",
        sub: wo.compute_only_pct != null
          ? `compute cov ${compCovPct.toFixed(1)}% (pure ${pureCompPct.toFixed(1)}% + ov ${ovCompPct.toFixed(1)}%)`
          : (hs.applicable ? `idle ${fmtMs(perRankMetric(hs, "gpu_idle_per_rank_ms", "gpu_idle_ms", nRanks), 1)}/rk · host ${fmtMs(hostStallPerRk, 1)}/rk` : "no KernelIR"),
        meter: (wo.gpu_busy_pct != null || hs.applicable) ? Math.min(100, busyPct) : null,
        flag: (wo.gpu_busy_pct != null || hs.applicable) && busyPct < 88,
      },
      {
        k: "Exposed Comm",
        v: fmtMs(commExp, 1),
        sub: `${spanMs > 0 ? (100 * commExp / spanMs).toFixed(1) : "0.0"}% span · wait ${fmtMs(commWait, 1)} · ov ${commCov.toFixed(1)}%`,
        flag: spanMs > 0 && commExp / spanMs > 0.08,
      },
      {
        k: "Exposed DMA",
        v: fmtMs(dmaExp, 1),
        sub: holPerRk >= 0.5 ? `HoL ${fmtMs(holPerRk, 1)}/rk` : `${spanMs > 0 ? (100 * dmaExp / spanMs).toFixed(1) : "0.0"}% span · bidir ${fmtNum(dma.bidir_dma_overlap_pct_of_min || 0, 1)}%`,
        flag: holPerRk > 5 || (spanMs > 0 && dmaExp / spanMs > 0.05),
      },
      {
        k: "Sync & Serialization",
        v: `${fmtMs(syncDrainPerRk + serialAsyncPerRk, 1)}/rk`,
        sub: `drain ${fmtMs(syncDrainPerRk, 1)}/rk · devSync ${fmtMs(serialAsyncPerRk, 1)}/rk` + (diag ? ` · ${nRoots} roots` : ""),
        flag: syncDrainPerRk > 200 || serialAsyncPerRk > 20,
      },
    ];

    const grid = el("div", { class: "stats" });
    for (const t of tiles) {
      const st = el("div", { class: "stat" + (t.flag ? " flag" : "") }, [
        el("div", { class: "k", text: t.k }),
        el("div", { class: "v", text: t.v }),
        el("div", { class: "sub", text: t.sub }),
      ]);
      if (t.meter != null) {
        const m = el("div", { class: "meter" }, [el("i", { style: `width:${t.meter.toFixed(1)}%` })]);
        st.appendChild(m);
      }
      grid.appendChild(st);
    }
    return grid;
  }

  // ---------- 1.5 NEW View 0A: Wall-Clock Compute / Comm / DMA Overlap ----------
  function renderWallOverlapCard(obs) {
    const mo = obs.module_overlap || {};
    const wo = mo.wall_overlap || {};
    if (!mo.applicable || !wo.span_ms) return null;

    const co = obs.comm_overlap || {};
    const commRec = (co.comm_by_kind && Object.values(co.comm_by_kind)[0]) || null;
    const bodyCovPct = commRec ? Number(commRec.coverage_pct || 0) : null;
    const waitMs = commRec ? Number(commRec.barrier_wait_per_rank_ms || 0) : 0;
    const memcpyMap = co.memcpy_by_kind || {};
    const h2dCov = memcpyMap.Memcpy_HtoD ? Number(memcpyMap.Memcpy_HtoD.coverage_pct || 0) : null;
    const d2hCov = memcpyMap.Memcpy_DtoH ? Number(memcpyMap.Memcpy_DtoH.coverage_pct || 0) : null;

    const card = el("section", { class: "card" });
    card.appendChild(
      el("div", { class: "head" }, [
        el("h2", { text: "计算 · 通信 · DMA Overlap 墙钟总览（100% 墙钟守恒）" }),
        el("span", { class: "grow" }),
        el("span", {
          class: "meta",
          text: `Span ${fmtMs(wo.span_ms, 1)} · 多流并发度 ${fmtNum(wo.stream_concurrency_x, 2)}× · GPU Busy ${fmtNum(wo.gpu_busy_pct, 1)}%`,
        }),
      ])
    );

    const segs = [
      { k: "纯计算 (Compute Only)", ms: wo.compute_only_ms, pct: wo.compute_only_pct, c: "var(--blue)" },
      { k: "计算∩通信重叠 (Overlap)", ms: wo.compute_comm_overlap_ms, pct: wo.compute_comm_overlap_pct, c: "var(--accent)" },
      { k: "计算∩DMA重叠 (Overlap)", ms: wo.compute_dma_overlap_ms, pct: wo.compute_dma_overlap_pct, c: "var(--s6)" },
      { k: "暴露通信 (Exposed Comm)", ms: wo.comm_only_exposed_ms, pct: wo.comm_only_exposed_pct, c: "var(--crimson)" },
      { k: "暴露DMA (Exposed DMA)", ms: wo.dma_only_exposed_ms, pct: wo.dma_only_exposed_pct, c: "var(--s2)" },
      { k: "GPU 空闲 (Idle)", ms: wo.gpu_idle_ms, pct: wo.gpu_idle_pct, c: "var(--pad-span)" },
    ];

    const bar = el("div", { class: "catbar", style: "height:30px" });
    const legend = el("div", { class: "mg-legend" });
    for (const s of segs) {
      const pct = Number(s.pct || 0);
      const ms = Number(s.ms || 0);
      if (pct > 0.05) {
        const seg = el("div", { class: "seg", style: `width:${pct.toFixed(2)}%;background:${s.c}` });
        bindTip(seg, `<b>${esc(s.k)}</b><br>${fmtMs(ms, 2)} (${pct.toFixed(2)}% of step span)`);
        bar.appendChild(seg);
      }
      legend.appendChild(
        el("span", { class: "mg-leg-item" }, [
          el("i", { class: "kdot", style: `background:${s.c}` }),
          `${s.k}: ${fmtMs(ms, 1)} (${pct.toFixed(1)}%)`,
        ])
      );
    }
    card.append(bar, legend);

    // 3 dedicated Overlap Efficiency Cards
    const ovGrid = el("div", { class: "stats", style: "margin-top:12px" });
    ovGrid.append(
      el("div", { class: "stat" + (Number(wo.comm_overlap_ratio_pct || 0) < 20 && Number(wo.comm_total_union_ms || 0) > 50 ? " flag" : "") }, [
        el("div", { class: "k", text: "算通重叠率 (Compute ∩ Comm)" }),
        el("div", { class: "v", text: `${fmtNum(wo.comm_overlap_ratio_pct, 1)}%` }),
        el("div", {
          class: "sub",
          text: `重叠 ${fmtMs(wo.compute_comm_overlap_ms, 1)} / 通信并集 ${fmtMs(wo.comm_total_union_ms, 1)}` +
            (bodyCovPct != null ? ` · 扣 wait(${fmtMs(waitMs, 0)}) 后传输重叠 ${bodyCovPct.toFixed(1)}%` : ""),
        }),
        el("div", { class: "meter" }, [el("i", { style: `width:${Math.min(100, Number(wo.comm_overlap_ratio_pct || 0)).toFixed(1)}%` })]),
      ]),
      el("div", { class: "stat" + (Number(wo.dma_overlap_ratio_pct || 0) < 35 && Number(wo.dma_total_union_ms || 0) > 50 ? " flag" : "") }, [
        el("div", { class: "k", text: "计算-DMA 重叠率 (Compute ∩ DMA)" }),
        el("div", { class: "v", text: `${fmtNum(wo.dma_overlap_ratio_pct, 1)}%` }),
        el("div", {
          class: "sub",
          text: `DMA 并集 ${fmtMs(wo.dma_total_union_ms, 1)} · 暴露 ${fmtMs(wo.dma_only_exposed_ms, 1)}` +
            (h2dCov != null || d2hCov != null ? ` · H2D ${fmtNum(h2dCov, 0)}% / D2H ${fmtNum(d2hCov, 0)}%` : ""),
        }),
        el("div", { class: "meter" }, [el("i", { style: `width:${Math.min(100, Number(wo.dma_overlap_ratio_pct || 0)).toFixed(1)}%` })]),
      ]),
      el("div", { class: "stat" }, [
        el("div", { class: "k", text: "多流并发度 & 有效计算占比" }),
        el("div", { class: "v", text: `${fmtNum(wo.stream_concurrency_x, 2)}×` }),
        el("div", {
          class: "sub",
          text: `计算总覆盖 ${fmtNum(Number(wo.compute_only_pct || 0) + Number(wo.compute_comm_overlap_pct || 0) + Number(wo.compute_dma_overlap_pct || 0), 1)}% · 暴露阻塞(通+DMA) ${fmtMs(Number(wo.comm_only_exposed_ms || 0) + Number(wo.dma_only_exposed_ms || 0), 1)}`,
        }),
      ])
    );
    card.appendChild(ovGrid);
    return card;
  }

  // ---------- 1.6 NEW View 0B: Phase & Module Breakdown (Compute / Comm / DMA) ----------
  function renderModulePhaseCard(obs) {
    const mo = obs.module_overlap || {};
    if (!mo.applicable) return null;
    const phases = mo.phase_breakdown || [];
    const mods = mo.module_breakdown || [];
    const scopes = mo.cpu_scope_breakdown || [];
    if (!phases.length && !mods.length) return null;

    const card = el("section", { class: "card" });
    let modView = "module"; // "module" | "scope"
    const btnMod = el("button", { class: "primary", text: "按功能模块" });
    const btnScope = el("button", { text: "按 PyTorch Autograd/Op Scope" });
    const btnBar = el("div", { class: "btns" }, [btnMod, btnScope]);

    card.appendChild(
      el("div", { class: "head" }, [
        el("h2", { text: "训练阶段 & 模块耗时拆解（每卡 GPU 时间：计算 | 通信 | DMA）" }),
        el("span", { class: "grow" }),
        btnBar,
      ])
    );

    card.appendChild(
      el("div", { class: "mg-legend", style: "margin-top:0;margin-bottom:10px" }, [
        el("span", { class: "mg-leg-item" }, [el("i", { class: "kdot", style: "background:var(--s1)" }), "计算 (Compute)"]),
        el("span", { class: "mg-leg-item" }, [el("i", { class: "kdot", style: "background:var(--s8)" }), "通信 (Comm)"]),
        el("span", { class: "mg-leg-item" }, [el("i", { class: "kdot", style: "background:var(--s2)" }), "拷贝 (DMA H2D/D2H)"]),
      ])
    );

    // Phase breakdown strip
    if (phases.length) {
      const pWrap = el("div", { class: "mg-subpanel", style: "margin-bottom:12px" });
      pWrap.appendChild(
        el("div", { class: "mg-subhead" }, [
          el("b", { text: "训练阶段耗时（Forward / Backward 含重算 / Optimizer）" }),
          el("span", { class: "hint", text: "按 host launch 所在 PyTorch 阶段归因每卡 GPU kernel 耗时" }),
        ])
      );
      const maxP = Math.max(...phases.map((r) => Number(r.per_rank_ms || 0)), 1e-6);
      const pList = el("div", { class: "mg-bars" });
      for (const r of phases) {
        const tot = Number(r.per_rank_ms || 0);
        const wC = (100 * Number(r.compute_ms || 0)) / maxP;
        const wCm = (100 * Number(r.comm_ms || 0)) / maxP;
        const wD = (100 * Number(r.dma_ms || 0)) / maxP;
        const sb = el("div", { class: "mg-stackbar" }, [
          wC > 0 ? el("span", { style: `width:${wC.toFixed(2)}%;background:var(--s1)` }) : null,
          wCm > 0 ? el("span", { style: `width:${wCm.toFixed(2)}%;background:var(--s8)` }) : null,
          wD > 0 ? el("span", { style: `width:${wD.toFixed(2)}%;background:var(--s2)` }) : null,
        ]);
        const row = el("div", { class: "mg-brow mg-brow-phase" }, [
          el("div", { class: "mg-blab trunc", title: r.phase, text: r.phase }),
          sb,
          el("div", { class: "mg-bval", text: `${fmtMs(tot, 1)} (${fmtNum(r.pct_of_gpu, 1)}%)` }),
        ]);
        bindTip(
          row,
          `<b>${esc(r.phase)}</b><br>Total: ${fmtMs(tot, 2)} (${fmtNum(r.pct_of_gpu, 2)}% of GPU time)<br>` +
          `Compute: ${fmtMs(r.compute_ms, 2)} · Comm: ${fmtMs(r.comm_ms, 2)} · DMA: ${fmtMs(r.dma_ms, 2)}<br>` +
          `On Critical Path: ${fmtMs(r.on_cp_ms, 2)} · Kernels: ${Number(r.count || 0)}`
        );
        pList.appendChild(row);
      }
      pWrap.appendChild(pList);
      card.appendChild(pWrap);
    }

    // Module / Scope table
    const tblHost = el("div", { class: "scroll", style: "max-height:360px" });
    card.appendChild(tblHost);

    function drawModTable() {
      tblHost.innerHTML = "";
      const rows = modView === "module" ? mods : scopes;
      const key = modView === "module" ? "module" : "scope";
      const maxM = Math.max(...rows.map((r) => Number(r.per_rank_ms || 0)), 1e-6);

      const tbl = el("table");
      tbl.appendChild(
        el("thead", null, [
          el("tr", null, [
            el("th", { text: modView === "module" ? "功能模块" : "PyTorch Autograd / CPU Scope" }),
            el("th", { style: "width:34%", text: "计算 | 通信 | DMA (ms/rk)" }),
            el("th", { class: "num", text: "总耗时" }),
            el("th", { class: "num", text: "占比%" }),
            el("th", { class: "num", text: "计算" }),
            el("th", { class: "num", text: "通信" }),
            el("th", { class: "num", text: "DMA" }),
            el("th", { class: "num", text: "CP ms" }),
          ]),
        ])
      );
      const tb = el("tbody");
      for (const r of rows) {
        const wC = (100 * Number(r.compute_ms || 0)) / maxM;
        const wCm = (100 * Number(r.comm_ms || 0)) / maxM;
        const wD = (100 * Number(r.dma_ms || 0)) / maxM;
        const sb = el("div", { class: "mg-stackbar" }, [
          wC > 0 ? el("span", { style: `width:${wC.toFixed(2)}%;background:var(--s1)` }) : null,
          wCm > 0 ? el("span", { style: `width:${wCm.toFixed(2)}%;background:var(--s8)` }) : null,
          wD > 0 ? el("span", { style: `width:${wD.toFixed(2)}%;background:var(--s2)` }) : null,
        ]);
        const tr = el("tr", null, [
          el("td", { class: "knm", title: r[key], text: r[key] }),
          el("td", null, [sb]),
          el("td", { class: "num", style: "font-weight:600", text: fmtNum(r.per_rank_ms, 1) }),
          el("td", { class: "num", text: fmtNum(r.pct_of_gpu, 1) + "%" }),
          el("td", { class: "num", text: fmtNum(r.compute_ms, 1) }),
          el("td", { class: "num", style: Number(r.comm_ms || 0) > 100 ? "color:var(--s8)" : "", text: fmtNum(r.comm_ms, 1) }),
          el("td", { class: "num", style: Number(r.dma_ms || 0) > 100 ? "color:var(--s2)" : "", text: fmtNum(r.dma_ms, 1) }),
          el("td", { class: "num", text: fmtNum(r.on_cp_ms, 1) }),
        ]);
        bindTip(
          tr,
          `<b>${esc(r[key])}</b><br>Total: ${fmtMs(r.per_rank_ms, 2)} (${fmtNum(r.pct_of_gpu, 2)}%)<br>` +
          `Compute: ${fmtMs(r.compute_ms, 2)} · Comm: ${fmtMs(r.comm_ms, 2)} · DMA: ${fmtMs(r.dma_ms, 2)}<br>` +
          `On Critical Path: ${fmtMs(r.on_cp_ms, 2)} · Kernels: ${Number(r.count || 0)}`
        );
        tb.appendChild(tr);
      }
      tbl.appendChild(tb);
      tblHost.appendChild(tbl);
    }

    btnMod.addEventListener("click", () => {
      modView = "module";
      btnMod.classList.add("primary");
      btnScope.classList.remove("primary");
      drawModTable();
    });
    btnScope.addEventListener("click", () => {
      modView = "scope";
      btnScope.classList.add("primary");
      btnMod.classList.remove("primary");
      drawModTable();
    });

    drawModTable();
    return card;
  }

  // ---------- 1.7 True NVIDIA Nsight Systems / HTA Interactive Overlap Swimlane (swimlane.v2 + v1 compat) ----------
  function normalizeSwimlane(raw) {
    if (!raw || typeof raw !== "object") return null;

    // Contract B: swimlane.v2
    if (raw.schema === "swimlane.v2") {
      const spanMs = Math.max(Number(raw.step_span_ms || raw.span_ms || 0), 1e-3);
      if (!isFinite(spanMs) || spanMs <= 0) return null;
      const focus = raw.focus || {};
      const ovPerRank = raw.overview_per_rank || focus.per_rank || {};
      const rawRanks = (Array.isArray(raw.ranks) && raw.ranks.length)
        ? raw.ranks
        : Object.keys(focus.per_rank || ovPerRank || {});
      const ranks = rawRanks.map((r) => String(r));
      if (!ranks.length) return null;
      const defaultRank = raw.default_rank != null ? String(raw.default_rank) : ranks[0];
      const fw = raw.focus_window || {
        lo_ms: Number(focus.lo_ms || 0),
        hi_ms: Number(focus.hi_ms || spanMs),
        span_ms: Math.max(1e-3, Number(focus.hi_ms || spanMs) - Number(focus.lo_ms || 0)),
        reason: "hotspot",
      };
      const bookmarks = (Array.isArray(raw.phase_bookmarks) ? raw.phase_bookmarks : [])
        .filter((b) => b && isFinite(Number(b.start_ms)) && isFinite(Number(b.end_ms)) && Number(b.end_ms) > Number(b.start_ms))
        .map((b) => ({
          phase: String(b.phase || b.name || "phase"),
          start_ms: Math.max(0, Number(b.start_ms)),
          end_ms: Math.min(spanMs, Number(b.end_ms)),
          dur_ms: Math.max(0, Number(b.dur_ms != null ? b.dur_ms : (Number(b.end_ms) - Number(b.start_ms)))),
        }));
      const focusNames = Array.isArray(focus.names) ? focus.names : (Array.isArray(raw.names) ? raw.names : []);
      const ovNames = Array.isArray(raw.overview_names) ? raw.overview_names : focusNames;
      return {
        schema: "swimlane.v2",
        spanMs,
        ranks,
        defaultRank: ranks.includes(defaultRank) ? defaultRank : ranks[0],
        hasLiveIndex: Boolean(raw.has_live_index),
        minimap: raw.minimap || null,
        focusWindow: {
          lo_ms: Math.max(0, Number(fw.lo_ms || 0)),
          hi_ms: Math.min(spanMs, Number(fw.hi_ms != null ? fw.hi_ms : spanMs)),
          reason: String(fw.reason || "hotspot"),
        },
        focus: {
          lo_ms: Number(focus.lo_ms != null ? focus.lo_ms : fw.lo_ms || 0),
          hi_ms: Number(focus.hi_ms != null ? focus.hi_ms : fw.hi_ms || spanMs),
          lod_ms: Number(focus.lod_ms || 0),
          names: focusNames,
          per_rank: focus.per_rank || ovPerRank,
          barriers: Array.isArray(focus.barriers) ? focus.barriers : [],
          syncs: Array.isArray(focus.syncs) ? focus.syncs : [],
        },
        overview: {
          lo_ms: 0,
          hi_ms: spanMs,
          names: ovNames,
          per_rank: ovPerRank,
          barriers: (raw.minimap && Array.isArray(raw.minimap.top_barriers)) ? raw.minimap.top_barriers : (Array.isArray(focus.barriers) ? focus.barriers : []),
          syncs: Array.isArray(focus.syncs) ? focus.syncs : [],
        },
        bookmarks,
      };
    }

    // Backward-compatible swimlane.v1 normalizer
    if (!raw.applicable || !raw.span_ms || !raw.lanes) return null;
    const spanMs = Math.max(Number(raw.span_ms || 0), 1e-3);
    const rawRanks = (Array.isArray(raw.ranks) && raw.ranks.length) ? raw.ranks : Object.keys(raw.lanes || {});
    const ranks = rawRanks.map((r) => String(r));
    if (!ranks.length) return null;
    const cats = raw.categories || [];
    const pgs = raw.pg_names || [];
    const v1OvToV2 = [1, 2, 4, 3, 3, 5];

    const perRank = {};
    for (const rk of ranks) {
      const rl = raw.lanes[rk] || {};
      const comp = (rl.compute || []).map((it) => {
        const cname = cats[it[2]] || "Other";
        return [Number(it[0]), Number(it[1]), l1KeyFromLegacy(cname), cname];
      });
      const comm = [];
      for (const w of (rl.comm_wait || [])) {
        const pg = pgs[w[2]] || "Comm";
        comm.push([Number(w[0]), Number(w[1]), Number(w[1]), "Wait", pg, 0]);
      }
      for (const b of (rl.comm_body || [])) {
        const pg = pgs[b[2]] || "Comm";
        comm.push([Number(b[0]), Number(b[1]), Number(b[0]), "Comm", pg, 0]);
      }
      comm.sort((a, b) => a[0] - b[0]);
      const h2d = (rl.h2d || []).map((it) => [Number(it[0]), Number(it[1]), "H2D"]);
      const d2h = (rl.d2h || []).map((it) => [Number(it[0]), Number(it[1]), "D2H"]);
      const overlap = (rl.overlap || []).map((it) => [Number(it[0]), Number(it[1]), v1OvToV2[it[2]] != null ? v1OvToV2[it[2]] : 1]);
      perRank[rk] = { compute: comp, comm, h2d, d2h, overlap };
    }

    const barriers = (raw.barriers || []).map((b) => ({
      t_ms: Number(b[0]),
      start_ms: Math.max(0, Number(b[0]) - Number(b[3] || 0)),
      end_ms: Math.min(spanMs, Number(b[0]) + Number(b[4] || 0)),
      wait_ms: Number(b[3] || 0),
      dur_ms: Number(b[4] || 0),
      op: String(b[2] || "Comm"),
      pg: String(pgs[b[1]] || "Comm"),
      straggler_rank: Number(b[5] || 0),
      straggler_arrive_ms: Number(b[0]),
    }));

    const syncs = (raw.syncs || []).map((s) => ({
      t_ms: Number(s[0]),
      dur_ms: Number(s[1] || 0),
      rank: Number(s[2] || 0),
      blocked_ms: Number(s[1] || 0),
      kind: String(s[3] || "Sync"),
    }));

    const bookmarks = [];
    const sortedBm = (Array.isArray(raw.phase_bookmarks) ? raw.phase_bookmarks : [])
      .filter((b) => b && isFinite(Number(b.start_ms)) && isFinite(Number(b.end_ms)) && Number(b.end_ms) > Number(b.start_ms))
      .map((b) => ({
        phase: String(b.phase || b.name || "phase"),
        start_ms: Math.max(0, Number(b.start_ms)),
        end_ms: Math.min(spanMs, Number(b.end_ms)),
        dur_ms: Number(b.end_ms) - Number(b.start_ms),
      }))
      .sort((a, b) => a.start_ms - b.start_ms || b.dur_ms - a.dur_ms);
    for (const bm of sortedBm) {
      const prev = bookmarks[bookmarks.length - 1];
      if (prev && prev.phase === bm.phase && Math.abs(prev.start_ms - bm.start_ms) < 5 && Math.abs(prev.end_ms - bm.end_ms) < 5) {
        if (bm.dur_ms > prev.dur_ms) bookmarks[bookmarks.length - 1] = bm;
        continue;
      }
      bookmarks.push(bm);
      if (bookmarks.length >= 10) break;
    }

    const nBins = 120;
    const binMs = spanMs / nBins;
    const compR = new Array(nBins).fill(0);
    const commR = new Array(nBins).fill(0);
    const dmaR = new Array(nBins).fill(0);
    const idleR = new Array(nBins).fill(1);
    const r0 = perRank[ranks[0]] || {};
    const fillBins = (spans, arr) => {
      for (const sp of spans || []) {
        const b0 = Math.max(0, Math.floor(sp[0] / binMs));
        const b1 = Math.min(nBins - 1, Math.floor(sp[1] / binMs));
        for (let bi = b0; bi <= b1; bi++) {
          const ov = Math.min(sp[1], (bi + 1) * binMs) - Math.max(sp[0], bi * binMs);
          if (ov > 0) arr[bi] = Math.min(1, arr[bi] + ov / binMs);
        }
      }
    };
    fillBins(r0.compute, compR);
    fillBins(r0.comm, commR);
    fillBins([...(r0.h2d || []), ...(r0.d2h || [])], dmaR);
    for (let i = 0; i < nBins; i++) {
      idleR[i] = Math.max(0, 1 - Math.min(1, compR[i] + commR[i] + dmaR[i]));
    }
    const topBarriers = [...barriers].sort((a, b) => (b.wait_ms * 1.5 + b.dur_ms) - (a.wait_ms * 1.5 + a.dur_ms)).slice(0, 24);
    const fw = { lo_ms: 0, hi_ms: spanMs, reason: "full_step" };

    return {
      schema: "swimlane.v1",
      spanMs,
      ranks,
      defaultRank: ranks[0],
      hasLiveIndex: false,
      minimap: {
        bin_ms: binMs,
        n_bins: nBins,
        compute_ratio: compR,
        comm_ratio: commR,
        dma_ratio: dmaR,
        idle_ratio: idleR,
        phases: bookmarks.map((b) => ({ phase: b.phase, start_ms: b.start_ms, end_ms: b.end_ms })),
        top_barriers: topBarriers,
      },
      focusWindow: fw,
      focus: { lo_ms: 0, hi_ms: spanMs, lod_ms: 0, names: [], per_rank: perRank, barriers, syncs },
      overview: { lo_ms: 0, hi_ms: spanMs, names: [], per_rank: perRank, barriers: topBarriers, syncs },
      bookmarks,
    };
  }

  function nsightPalette(nsDark) {
    if (nsDark) {
      return {
        dark: true,
        bg: "#161920",
        gutterBg: "#1c2028",
        gutterAlt: "#191d24",
        rulerBg: "#1a1e26",
        laneBgA: "#161920",
        laneBgB: "#1a1e26",
        mmBg: "#13161c",
        mmPlotBg: "#181c24",
        grid: "#262c38",
        gridSub: "#1e232d",
        border: "#2d3442",
        gutterDiv: "#353d4d",
        treeLine: "#434c5e",
        ink: "#eceef2",
        ink2: "#9aa2b1",
        ink3: "#676f7e",
        nvGreen: "#76b900",
        nvGreenHi: "#8cd600",
        nvGreenWash: "rgba(118,185,0,0.14)",
        nvGreenStrong: "rgba(118,185,0,0.26)",
        commWait: "#d9902b",
        commWaitBg: "rgba(217,144,43,0.18)",
        commBody: "#d95353",
        dmaH2d: "#4b93b3",
        dmaD2h: "#c47a47",
        syncCol: "#d95353",
        barrierCol: "#d9902b",
        ovPureComp: "#76b900",
        ovCompComm: "#1fa884",
        ovExpComm: "#d95353",
        ovCompDma: "#4c89d1",
        ovExpDma: "#d9902b",
        scrim: "rgba(6,7,9,0.62)",
        edgeDark: "rgba(0,0,0,0.44)",
        edgeTop: "rgba(255,255,255,0.15)",
        pillBg: "#191c22",
        pillBd: "#2b303c",
        waitTextBg: "rgba(12,13,15,0.82)",
      };
    }
    return {
      dark: false,
      bg: "#ffffff",
      gutterBg: "#f3f3ee",
      gutterAlt: "#ecebe4",
      rulerBg: "#f7f7f4",
      laneBgA: "#ffffff",
      laneBgB: "#fafaf7",
      mmBg: "#f3f3ee",
      mmPlotBg: "#ffffff",
      grid: "#e4e3dc",
      gridSub: "#efeee8",
      border: "#d5d4cc",
      gutterDiv: "#d5d4cc",
      treeLine: "#a1a19a",
      ink: "#18181b",
      ink2: "#52525b",
      ink3: "#7c7c85",
      nvGreen: "#5b9400",
      nvGreenHi: "#76b900",
      nvGreenWash: "rgba(91,148,0,0.12)",
      nvGreenStrong: "rgba(91,148,0,0.22)",
      commWait: "#b45309",
      commWaitBg: "rgba(180,83,9,0.12)",
      commBody: "#c23333",
      dmaH2d: "#2a6f8e",
      dmaD2h: "#a65e2e",
      syncCol: "#c23333",
      barrierCol: "#b45309",
      ovPureComp: "#5b9400",
      ovCompComm: "#0d7a5f",
      ovExpComm: "#c23333",
      ovCompDma: "#1d5fa7",
      ovExpDma: "#b45309",
      scrim: "rgba(24,24,27,0.14)",
      edgeDark: "rgba(24,24,27,0.20)",
      edgeTop: "rgba(255,255,255,0.26)",
      pillBg: "#eae9e2",
      pillBd: "#d5d4cc",
      waitTextBg: "rgba(255,255,255,0.86)",
    };
  }

  function l1LabelInk(key, nsDark) {
    if (!nsDark) return "#ffffff";
    const k = l1KeyFromLegacy(key);
    if (k === "gemm") return "#0c0d0f";
    return "#f4f6f9";
  }

  function fmtDurAdaptive(durMs) {
    const d = Math.max(0, Number(durMs || 0));
    if (!isFinite(d)) return "n/a";
    if (d < 0.001) return `${(d * 1e6).toFixed(0)} ns`;
    if (d < 1.0) return `${(d * 1000).toFixed(d < 0.1 ? 1 : 0)} us`;
    if (d < 1000) return `${d.toFixed(d < 10 ? 2 : 1)} ms`;
    return `${(d / 1000).toFixed(3)} s`;
  }

  function fmtRulerTick(ms, vSpan) {
    if (vSpan < 2) {
      const us = ms * 1000;
      const dec = vSpan < 0.15 ? 1 : 0;
      return `${us.toFixed(dec)}us`;
    }
    if (vSpan < 10000) {
      const dec = vSpan < 5 ? 2 : (vSpan < 60 ? 1 : 0);
      return `${ms.toFixed(dec)}ms`;
    }
    return `${(ms / 1000).toFixed(vSpan < 30000 ? 2 : 1)}s`;
  }

  function fmtCrosshairTime(ms, vSpan) {
    if (vSpan < 2) return `${(ms * 1000).toFixed(1)} us`;
    if (vSpan < 100) return `${ms.toFixed(2)} ms`;
    if (vSpan < 10000) return `${ms.toFixed(1)} ms`;
    return `${(ms / 1000).toFixed(3)} s`;
  }

  function computeNiceTicks(lo, hi, targetCount) {
    const span = Math.max(1e-9, hi - lo);
    const rawStep = span / Math.max(2, targetCount);
    const pow10 = Math.pow(10, Math.floor(Math.log10(rawStep)));
    const mults = [1, 2, 2.5, 5, 10];
    let step = 10 * pow10;
    for (const m of mults) {
      if (m * pow10 >= rawStep) { step = m * pow10; break; }
    }
    const first = Math.ceil(lo / step - 1e-9) * step;
    const majors = [];
    for (let v = first; v <= hi + step * 1e-6 && majors.length < 32; v += step) {
      if (v >= lo - 1e-9 && v <= hi + 1e-9) majors.push(v);
    }
    const subDiv = Math.abs((step / pow10) - 2.5) < 0.01 ? 5 : 4;
    const minorStep = step / subDiv;
    const minors = [];
    const mStart = Math.ceil(lo / minorStep - 1e-9) * minorStep;
    for (let v = mStart; v <= hi + minorStep * 1e-6 && minors.length < 160; v += minorStep) {
      if (v >= lo && v <= hi) minors.push(v);
    }
    return { step, majors, minors };
  }

  function mergeIntervalsClamped(list, lo, hi) {
    if (!list || !list.length || hi <= lo) return [];
    const segs = [];
    for (let i = 0; i < list.length; i++) {
      const it = list[i];
      const s = Math.max(lo, Number(it[0]));
      const e = Math.min(hi, Number(it[1]));
      if (e > s) segs.push([s, e]);
    }
    if (!segs.length) return [];
    segs.sort((a, b) => a[0] - b[0]);
    const out = [segs[0]];
    for (let i = 1; i < segs.length; i++) {
      const prev = out[out.length - 1];
      if (segs[i][0] <= prev[1]) {
        if (segs[i][1] > prev[1]) prev[1] = segs[i][1];
      } else {
        out.push(segs[i]);
      }
    }
    return out;
  }

  function sumIntervals(merged) {
    let tot = 0;
    for (let i = 0; i < merged.length; i++) tot += (merged[i][1] - merged[i][0]);
    return tot;
  }

  function intersectMergedMs(a, b) {
    let i = 0, j = 0, tot = 0;
    while (i < a.length && j < b.length) {
      const lo = Math.max(a[i][0], b[j][0]);
      const hi = Math.min(a[i][1], b[j][1]);
      if (hi > lo) tot += (hi - lo);
      if (a[i][1] < b[j][1]) i++; else j++;
    }
    return tot;
  }

  function unionMerged(lists) {
    const all = [];
    for (const l of lists) {
      if (!l) continue;
      for (let i = 0; i < l.length; i++) all.push(l[i]);
    }
    if (!all.length) return [];
    all.sort((a, b) => a[0] - b[0]);
    const out = [[all[0][0], all[0][1]]];
    for (let i = 1; i < all.length; i++) {
      const prev = out[out.length - 1];
      if (all[i][0] <= prev[1]) {
        if (all[i][1] > prev[1]) prev[1] = all[i][1];
      } else {
        out.push([all[i][0], all[i][1]]);
      }
    }
    return out;
  }

  function computeRangeBreakdown(rl, lo, hi) {
    const dur = Math.max(1e-6, hi - lo);
    const mComp = mergeIntervalsClamped(rl && rl.compute, lo, hi);
    const mComm = mergeIntervalsClamped(rl && rl.comm, lo, hi);
    const mH2d = mergeIntervalsClamped(rl && rl.h2d, lo, hi);
    const mD2h = mergeIntervalsClamped(rl && rl.d2h, lo, hi);
    const mDma = unionMerged([mH2d, mD2h]);
    const mBusy = unionMerged([mComp, mComm, mDma]);
    const compMs = sumIntervals(mComp);
    const commMs = sumIntervals(mComm);
    const dmaMs = sumIntervals(mDma);
    const ovCCMs = intersectMergedMs(mComp, mComm);
    const ovCDMs = intersectMergedMs(mComp, mDma);
    const busyMs = sumIntervals(mBusy);
    const idleMs = Math.max(0, dur - busyMs);
    return {
      durMs: dur,
      compPct: (100 * compMs) / dur,
      commPct: (100 * commMs) / dur,
      ovPct: (100 * (ovCCMs + ovCDMs)) / dur,
      ovCCPct: (100 * ovCCMs) / dur,
      dmaPct: (100 * dmaMs) / dur,
      busyPct: (100 * busyMs) / dur,
      idlePct: (100 * idleMs) / dur,
      compMs, commMs, dmaMs, ovCCMs, busyMs, idleMs,
    };
  }

  // ---------- Execution Graph Folded Execution DAG & Causal Chain Helpers ----------
  const MG_PHASE_ORDER = ["forward", "backward", "grad_sync", "optimizer", "step"];
  const MG_PHASE_LABELS = {
    forward: "Forward",
    backward: "Backward",
    grad_sync: "GradSync",
    optimizer: "Optimizer",
    step: "Step",
  };

  function normalizePhaseKey(raw) {
    const s = String(raw || "").toLowerCase();
    if (!s) return "step";
    if (s.includes("grad") || s.includes("allreduce") || s.includes("reduce_scatter") || s.includes("sync")) return "grad_sync";
    if (s.includes("opt") || s.includes("adam") || s.includes("clip")) return "optimizer";
    if (s.includes("bwd") || s.includes("back")) return "backward";
    if (s.includes("fwd") || s.includes("forw")) return "forward";
    if (s in MG_PHASE_LABELS) return s;
    return "step";
  }

  function shortPgLabel(pg) {
    const raw = String(pg || "").trim();
    if (!raw) return "NCCL";
    const s = raw.replace(/\[[^\]]*\]/g, "").trim();
    const u = s.toUpperCase();
    if (u === "GTP_REMAT" || u.startsWith("GTP_WEIGHT_REMAT")) return "GTP";
    if (
      u === "EXPT_GTP_REMAT" ||
      u === "EXPERT_GTP_REMAT" ||
      u.startsWith("EXPERT_GTP_WEIGHT_REMAT") ||
      u.startsWith("EXPT_GTP_WEIGHT_REMAT") ||
      u.startsWith("EGTP")
    ) {
      return "EGTP";
    }
    if (u.startsWith("DATA_PARALLEL_GROUP_WITH_") && u.includes("GTP")) return "DP+GTP";
    if (u.includes("EXPERT_DATA") || u === "EDP") return "EDP";
    if (u.includes("EXPERT") || u === "EP") return "EP";
    if (u.includes("CONTEXT") || u === "CP") return "CP";
    if (u.includes("TENSOR") || u === "TP") return "TP";
    if (u.includes("PIPELINE") || u === "PP") return "PP";
    if (u.includes("DATA") || u === "DP") return "DP";
    return s.length > 14 ? s.slice(0, 12) + "…" : s;
  }

  function matchesSpotlightPg(spot, pg) {
    if (!spot || !String(spot).startsWith("comm_pg:")) return false;
    const want = String(spot).slice(8).trim();
    const raw = String(pg || "").trim();
    if (!want || !raw) return false;
    if (raw === want) return true;
    const norm = (v) => v.replace(/\[[^\]]*\]/g, "").trim().toLowerCase();
    return norm(raw) === norm(want);
  }

  function truncateSvgText(text, maxChars) {
    const s = String(text || "");
    if (s.length <= maxChars) return s;
    return s.slice(0, Math.max(2, maxChars - 1)) + "…";
  }

  function finiteNum(v, fb) {
    const n = Number(v);
    return isFinite(n) ? n : (fb == null ? 0 : fb);
  }

  function validWindowPair(win, spanMs) {
    if (!Array.isArray(win) || win.length < 2) return null;
    const lo = Number(win[0]), hi = Number(win[1]);
    if (!isFinite(lo) || !isFinite(hi)) return null;
    if (hi > lo) return [Math.max(0, lo), Math.min(spanMs > 0 ? spanMs : hi, hi)];
    if (lo >= 0) return [Math.max(0, lo - 25), Math.min(spanMs > 0 ? spanMs : lo + 50, lo + 50)];
    return null;
  }

  function synthesizeExecutionGraphView(obs, diag, sw) {
    const s = (obs && obs.summary) || {};
    const cp = (obs && obs.critical_path) || {};
    const mo = (obs && obs.module_overlap) || {};
    const co = (obs && obs.comm_overlap) || {};
    const kh = (obs && obs.kernel_hotspots) || {};
    const sb = (obs && obs.sync_bubbles) || {};
    const ds = (obs && obs.device_sync_serialization) || {};
    const nRanks = obsRankCount(obs);
    const spanMs = Math.max(finiteNum(s.step_span_ms || cp.step_span_ms || (sw && sw.spanMs), 1), 1e-3);
    const cpTotalMs = Math.max(0, finiteNum(cp.path_length_ms, 0));
    const bookmarks = (sw && Array.isArray(sw.bookmarks)) ? sw.bookmarks : [];

    // 1. Build ordered phases
    const bmByPhase = {};
    for (const bm of bookmarks) {
      const pk = normalizePhaseKey(bm.phase);
      const st = finiteNum(bm.start_ms, 0), en = finiteNum(bm.end_ms, st);
      if (!bmByPhase[pk]) bmByPhase[pk] = { start_ms: st, end_ms: en };
      else {
        bmByPhase[pk].start_ms = Math.min(bmByPhase[pk].start_ms, st);
        bmByPhase[pk].end_ms = Math.max(bmByPhase[pk].end_ms, en);
      }
    }

    const phaseMap = {};
    const rawPhaseRows = Array.isArray(mo.phase_breakdown) ? mo.phase_breakdown : [];
    for (const pr of rawPhaseRows) {
      const pk = normalizePhaseKey(pr.phase);
      const dur = finiteNum(pr.per_rank_ms, 0);
      const onCp = finiteNum(pr.on_cp_ms, 0);
      if (!phaseMap[pk]) {
        phaseMap[pk] = {
          key: pk,
          label: MG_PHASE_LABELS[pk] || String(pr.phase || pk),
          dur_ms: dur,
          pct_of_step: finiteNum(pr.pct_of_step, (100 * dur) / spanMs),
          on_cp_ms: onCp,
        };
      } else {
        phaseMap[pk].dur_ms += dur;
        phaseMap[pk].pct_of_step += finiteNum(pr.pct_of_step, (100 * dur) / spanMs);
        phaseMap[pk].on_cp_ms += onCp;
      }
    }
    let phases = MG_PHASE_ORDER.filter((k) => phaseMap[k]).map((k) => phaseMap[k]);
    if (!phases.length && bookmarks.length) {
      for (const pk of MG_PHASE_ORDER) {
        if (!bmByPhase[pk]) continue;
        const d = Math.max(0, bmByPhase[pk].end_ms - bmByPhase[pk].start_ms);
        phases.push({
          key: pk,
          label: MG_PHASE_LABELS[pk] || pk,
          start_ms: bmByPhase[pk].start_ms,
          end_ms: bmByPhase[pk].end_ms,
          dur_ms: d,
          pct_of_step: (100 * d) / spanMs,
          on_cp_ms: 0,
        });
      }
    }
    if (!phases.length) {
      phases = [{
        key: "step",
        label: "Step",
        start_ms: 0,
        end_ms: spanMs,
        dur_ms: spanMs,
        pct_of_step: 100,
        on_cp_ms: cpTotalMs,
      }];
    }
    // Fill start_ms / end_ms cleanly
    let cursor = 0;
    const totalPhaseDur = phases.reduce((a, p) => a + Math.max(0, p.dur_ms), 0) || spanMs;
    for (const ph of phases) {
      if (bmByPhase[ph.key] && bmByPhase[ph.key].end_ms > bmByPhase[ph.key].start_ms) {
        ph.start_ms = bmByPhase[ph.key].start_ms;
        ph.end_ms = bmByPhase[ph.key].end_ms;
      } else if (ph.start_ms == null || ph.end_ms == null) {
        const w = (Math.max(0, ph.dur_ms) / totalPhaseDur) * spanMs;
        ph.start_ms = cursor;
        ph.end_ms = Math.min(spanMs, cursor + w);
        cursor = ph.end_ms;
      }
    }

    const phaseByKey = {};
    for (const ph of phases) phaseByKey[ph.key] = ph;
    const defaultPhase = (phaseByKey.backward && "backward") || (phaseByKey.forward && "forward") || phases[0].key;
    const firstPhase = phases[0].key;
    const hotspots = Array.isArray(kh.hotspots) ? kh.hotspots : [];
    const rootCauses = (diag && Array.isArray(diag.root_causes)) ? diag.root_causes : [];

    function pickPhaseForName(name, isComm) {
      const s0 = String(name || "").toLowerCase();
      if (phaseByKey.optimizer && (s0.includes("adam") || s0.includes("optim") || s0.includes("clip"))) return "optimizer";
      if (phaseByKey.grad_sync && isComm && (s0.includes("dp") || s0.includes("data") || s0.includes("reduce_scatter") || s0.includes("allgather"))) return "grad_sync";
      if (phaseByKey.backward && (s0.includes("bwd") || s0.includes("back") || s0.includes("grad"))) return "backward";
      if (phaseByKey.forward && (s0.includes("fwd") || s0.includes("forw") || s0.includes("embed"))) return "forward";
      return defaultPhase;
    }

    function matchRootCause(label, l1Key, phaseKey) {
      let best = 0;
      const lbl = String(label || "").toLowerCase();
      for (const rc of rootCauses) {
        const op = String(rc.op || "").toLowerCase();
        const rkL1 = l1KeyFromLegacy(rc.kind || rc.op || "");
        const ev = finiteNum(rc.evidence_ms, 0);
        if (ev <= 0) continue;
        if ((lbl && op.includes(lbl.split(" ")[0])) || (rkL1 === l1Key && normalizePhaseKey(op) === phaseKey)) {
          if (ev > best) best = ev;
        }
      }
      return best;
    }

    const nodes = [];
    const edges = [];
    const colCounter = {};
    const nextCol = (phKey) => {
      colCounter[phKey] = (colCounter[phKey] || 0) + 1;
      return colCounter[phKey];
    };

    // 2. Compute semantic nodes from module_breakdown or top kernel hotspots
    const modRows = Array.isArray(mo.module_breakdown) ? mo.module_breakdown.slice(0, 8) : [];
    if (modRows.length) {
      for (let i = 0; i < modRows.length; i++) {
        const m = modRows[i];
        const label = String(m.module || `Module ${i + 1}`);
        const l1 = l1KeyFromLegacy(label);
        if (l1 === "comm" || l1 === "dma") continue;
        const perRk = finiteNum(m.compute_ms != null && m.compute_ms > 0 ? m.compute_ms : m.per_rank_ms, 0);
        if (perRk <= 0.05) continue;
        const cpMs = finiteNum(m.on_cp_ms, 0);
        const matchK = hotspots.find((h) => l1KeyFromLegacy(h.category || h.name) === l1) || null;
        const phKey = pickPhaseForName(matchK ? matchK.name : label, false);
        const phObj = phaseByKey[phKey] || phases[0];
        const win = (matchK && matchK.peak_start_ms != null && matchK.peak_end_ms != null)
          ? [finiteNum(matchK.peak_start_ms, phObj.start_ms), finiteNum(matchK.peak_end_ms, phObj.end_ms)]
          : [phObj.start_ms, phObj.end_ms];
        const rcEv = matchRootCause(label, l1, phKey);
        nodes.push({
          id: `fb_mod_${i}`,
          phase: phKey,
          col_order: nextCol(phKey),
          label,
          kind: "compute",
          l1,
          per_rank_ms: perRk,
          cp_ms: cpMs,
          cp_share_pct: cpTotalMs > 0 ? (100 * cpMs) / cpTotalMs : 0,
          pct_of_step: (100 * perRk) / spanMs,
          calls_per_rank: Math.round(finiteNum(m.count, 0) / Math.max(1, nRanks)),
          skew: matchK ? finiteNum(matchK.rank_skew_ratio, 1) : 1.0,
          is_on_cp: cpMs > 0.5,
          is_root_cause: rcEv > 0,
          root_evidence_ms: rcEv,
          peak_window_ms: win,
          peak_rank: matchK && matchK.peak_rank != null ? matchK.peak_rank : (sw ? sw.defaultRank : 0),
          op_regex: matchK ? cleanOpStem(matchK.name) : cleanOpStem(label),
          top_raw_name: matchK ? String(matchK.name || label) : label,
          pg: "",
        });
      }
    }
    if (!nodes.length && hotspots.length) {
      for (let i = 0; i < Math.min(8, hotspots.length); i++) {
        const h = hotspots[i];
        const l1 = l1KeyFromLegacy(h.category || h.name);
        const kind = l1 === "comm" ? "comm" : (l1 === "dma" ? "dma" : "compute");
        const perRk = finiteNum(h.per_rank_ms, finiteNum(h.total_ms, 0) / Math.max(1, nRanks));
        const cpMs = finiteNum(h.on_critical_path_ms, 0);
        const phKey = pickPhaseForName(h.name, kind === "comm");
        const phObj = phaseByKey[phKey] || phases[0];
        const win = (h.peak_start_ms != null && h.peak_end_ms != null)
          ? [finiteNum(h.peak_start_ms, phObj.start_ms), finiteNum(h.peak_end_ms, phObj.end_ms)]
          : [phObj.start_ms, phObj.end_ms];
        const rcEv = matchRootCause(h.name, l1, phKey);
        nodes.push({
          id: `fb_k_${i}`,
          phase: phKey,
          col_order: nextCol(phKey),
          label: cleanOpStem(h.name) || String(h.category || `Kernel ${i + 1}`),
          kind,
          l1,
          per_rank_ms: perRk,
          cp_ms: cpMs,
          cp_share_pct: cpTotalMs > 0 ? (100 * cpMs) / cpTotalMs : 0,
          pct_of_step: (100 * perRk) / spanMs,
          calls_per_rank: Math.round(finiteNum(h.count, 0) / Math.max(1, nRanks)),
          skew: finiteNum(h.rank_skew_ratio, 1),
          is_on_cp: cpMs > 0.5,
          is_root_cause: rcEv > 0,
          root_evidence_ms: rcEv,
          peak_window_ms: win,
          peak_rank: h.peak_rank != null ? h.peak_rank : (sw ? sw.defaultRank : 0),
          op_regex: cleanOpStem(h.name),
          top_raw_name: String(h.name || ""),
          pg: "",
        });
      }
    }
    // Ensure at least one compute node exists if trace only had phases/summary
    if (!nodes.length) {
      for (let i = 0; i < phases.length; i++) {
        const ph = phases[i];
        nodes.push({
          id: `fb_ph_${ph.key}`,
          phase: ph.key,
          col_order: 1,
          label: `${ph.label} Compute`,
          kind: "compute",
          l1: "gemm",
          per_rank_ms: finiteNum(ph.dur_ms, spanMs / phases.length),
          cp_ms: finiteNum(ph.on_cp_ms, cpTotalMs / phases.length),
          cp_share_pct: cpTotalMs > 0 ? (100 * finiteNum(ph.on_cp_ms, 0)) / cpTotalMs : 0,
          pct_of_step: finiteNum(ph.pct_of_step, 100 / phases.length),
          calls_per_rank: 0,
          skew: 1.0,
          is_on_cp: true,
          is_root_cause: false,
          root_evidence_ms: 0,
          peak_window_ms: [ph.start_ms, ph.end_ms],
          peak_rank: sw ? sw.defaultRank : 0,
          op_regex: "",
          top_raw_name: ph.label,
          pg: "",
        });
      }
    }

    // 3. Dedicated Collective PG nodes from comm_by_pg
    const commPgs = Object.entries(co.comm_by_pg || {})
      .sort((a, b) => finiteNum(b[1] && b[1].raw_per_rank_ms, 0) - finiteNum(a[1] && a[1].raw_per_rank_ms, 0))
      .slice(0, 4);
    const commNodes = [];
    for (let i = 0; i < commPgs.length; i++) {
      const [pgName, pgInfo] = commPgs[i];
      if (!pgInfo) continue;
      const rawMs = finiteNum(pgInfo.raw_per_rank_ms, 0);
      if (rawMs <= 0.05) continue;
      const waitMs = finiteNum(pgInfo.barrier_wait_per_rank_ms, 0);
      const bodyMs = finiteNum(pgInfo.comm_body_per_rank_ms, Math.max(0, rawMs - waitMs));
      const expMs = finiteNum(pgInfo.exposed_per_rank_ms, bodyMs);
      const wb = pgInfo.worst_barrier || null;
      const phKey = pickPhaseForName(pgName, true);
      const phObj = phaseByKey[phKey] || phases[0];
      const wWin = wb && wb.start_ms != null && wb.end_ms != null
        ? [finiteNum(wb.start_ms, phObj.start_ms), finiteNum(wb.end_ms, phObj.end_ms)]
        : [phObj.start_ms, phObj.end_ms];
      const shortPg = shortPgLabel(pgName);
      const cn = {
        id: `fb_pg_${i}`,
        phase: phKey,
        col_order: nextCol(phKey) + 1,
        label: `NCCL ${shortPg}`,
        kind: "comm",
        l1: "comm",
        per_rank_ms: rawMs,
        cp_ms: expMs,
        cp_share_pct: cpTotalMs > 0 ? Math.min(100, (100 * expMs) / cpTotalMs) : 0,
        pct_of_step: (100 * rawMs) / spanMs,
        calls_per_rank: Math.round(finiteNum(pgInfo.count, 0) / Math.max(1, nRanks)),
        skew: waitMs > 0 && bodyMs > 0 ? Number((1 + waitMs / Math.max(1, bodyMs)).toFixed(2)) : 1.0,
        is_on_cp: expMs > 0.5 || waitMs > 0.5,
        is_root_cause: false,
        root_evidence_ms: 0,
        peak_window_ms: wWin,
        peak_rank: wb && wb.straggler_rank != null ? wb.straggler_rank : (sw ? sw.defaultRank : 0),
        op_regex: "nccl",
        top_raw_name: pgName,
        pg: pgName,
        _pgStats: { shortPg, waitMs, bodyMs, expMs, straggler: wb ? wb.straggler_rank : null, count: finiteNum(pgInfo.count, 0), wWin },
      };
      nodes.push(cn);
      commNodes.push(cn);
    }

    // 4. DMA nodes from memcpy_by_kind
    const dmaEntries = Object.entries(co.memcpy_by_kind || {})
      .sort((a, b) => finiteNum(b[1] && b[1].total_per_rank_ms, 0) - finiteNum(a[1] && a[1].total_per_rank_ms, 0))
      .slice(0, 2);
    const dmaNodes = [];
    for (let i = 0; i < dmaEntries.length; i++) {
      const [dk, dv] = dmaEntries[i];
      if (!dv) continue;
      const totMs = finiteNum(dv.total_per_rank_ms, 0);
      if (totMs <= 0.5) continue;
      const expMs = finiteNum(dv.exposed_per_rank_ms, 0);
      const phKey = dk.includes("HtoD") ? firstPhase : (phaseByKey.optimizer ? "optimizer" : defaultPhase);
      const phObj = phaseByKey[phKey] || phases[0];
      const dn = {
        id: `fb_dma_${i}`,
        phase: phKey,
        col_order: nextCol(phKey),
        label: dk.replace("Memcpy_", "DMA "),
        kind: "dma",
        l1: "dma",
        per_rank_ms: totMs,
        cp_ms: expMs,
        cp_share_pct: cpTotalMs > 0 ? Math.min(100, (100 * expMs) / cpTotalMs) : 0,
        pct_of_step: (100 * totMs) / spanMs,
        calls_per_rank: Math.round(finiteNum(dv.count, 0) / Math.max(1, nRanks)),
        skew: 1.0,
        is_on_cp: expMs > 1.0,
        is_root_cause: false,
        root_evidence_ms: 0,
        peak_window_ms: [phObj.start_ms, phObj.end_ms],
        peak_rank: sw ? sw.defaultRank : 0,
        op_regex: dk,
        top_raw_name: dk,
        pg: "",
      };
      nodes.push(dn);
      dmaNodes.push(dn);
    }

    // 5. Synthesize clean DAG edges
    const computeNodes = nodes.filter((n) => n.kind === "compute");
    const phaseIdxMap = {};
    phases.forEach((p, idx) => { phaseIdxMap[p.key] = idx; });
    computeNodes.sort((a, b) => (phaseIdxMap[a.phase] - phaseIdxMap[b.phase]) || (a.col_order - b.col_order));
    for (let i = 0; i < computeNodes.length - 1; i++) {
      const a = computeNodes[i], b = computeNodes[i + 1];
      edges.push({
        src: a.id,
        dst: b.id,
        kind: "stream_order",
        count: Math.max(1, Math.min(a.calls_per_rank || 1, b.calls_per_rank || 1)),
        on_cp: Boolean(a.is_on_cp && b.is_on_cp),
        is_back_edge: false,
        pg: "",
        wait_ms: 0,
        body_ms: 0,
        exposed_ms: 0,
        straggler_rank: null,
        blocked_ms: 0,
        label: "",
        worst_window_ms: null,
      });
    }
    for (let i = 0; i < commNodes.length; i++) {
      const cn = commNodes[i];
      const st = cn._pgStats;
      const samePhaseComp = computeNodes.filter((n) => n.phase === cn.phase);
      const anchor = samePhaseComp[i % Math.max(1, samePhaseComp.length)] || computeNodes[0];
      if (anchor) {
        edges.push({
          src: anchor.id,
          dst: cn.id,
          kind: "collective",
          count: st.count,
          on_cp: cn.is_on_cp,
          is_back_edge: false,
          pg: cn.pg,
          wait_ms: st.waitMs,
          body_ms: st.bodyMs,
          exposed_ms: st.expMs,
          straggler_rank: st.straggler,
          blocked_ms: 0,
          label: `${st.shortPg} · w ${Math.round(st.waitMs)} / c ${Math.round(st.bodyMs)} ms`,
          worst_window_ms: st.wWin,
        });
      }
      delete cn._pgStats;
    }
    const syncDrain = perRankMetric(sb, "sync_drain_bubble_per_rank_ms", "sync_drain_bubble_ms", nRanks)
      + perRankMetric(ds, "serialized_async_per_rank_ms", "serialized_async_ms", nRanks);
    if (dmaNodes.length && computeNodes.length) {
      const topBubble = Array.isArray(sb.top_bubbles) && sb.top_bubbles[0];
      const bWin = topBubble && topBubble.start_ms != null
        ? [Math.max(0, finiteNum(topBubble.start_ms, 0) - 30), finiteNum(topBubble.start_ms, 0) + 90]
        : dmaNodes[0].peak_window_ms;
      edges.push({
        src: dmaNodes[0].id,
        dst: computeNodes[0].id,
        kind: "sync_dma",
        count: Math.max(1, dmaNodes[0].calls_per_rank || 1),
        on_cp: syncDrain > 1 || dmaNodes[0].is_on_cp,
        is_back_edge: phaseIdxMap[dmaNodes[0].phase] > phaseIdxMap[computeNodes[0].phase],
        pg: "",
        wait_ms: 0,
        body_ms: 0,
        exposed_ms: dmaNodes[0].cp_ms,
        straggler_rank: topBubble ? topBubble.rank : null,
        blocked_ms: syncDrain,
        label: syncDrain > 0.5 ? `Sync/DMA · ${syncDrain.toFixed(1)} ms` : "Sync/DMA",
        worst_window_ms: bWin,
      });
    }

    // 6. Causal chain fallback (root causes or CP backbone)
    const ccNodes = [];
    const ccEdges = [];
    const usableRoots = rootCauses.filter((r) => r && finiteNum(r.start_ms, 0) <= spanMs * 0.98).slice(0, 3);
    let ccMode = "critical_path_backbone";
    let ccNote = "Client-side fallback graph synthesized from cached summary (re-ingest trace for exact Execution Graph IR edges).";

    if (usableRoots.length) {
      ccMode = "root_cause_propagation";
      ccNote = `慢卡因果链 (fallback 视图 · ${diag.root_cause_count || usableRoots.length} root causes)`;
      const r0 = usableRoots[0];
      const r0Start = finiteNum(r0.start_ms, 0);
      ccNodes.push({
        id: "cc_rc_0",
        raw_node_id: String(r0.node_id || ""),
        rank: r0.rank != null ? r0.rank : 0,
        op: String(r0.op || r0.kind || "Root Cause"),
        label: String(r0.op || r0.kind || "Root Cause"),
        l1: l1KeyFromLegacy(r0.kind || r0.op || ""),
        kind: "compute",
        start_ms: r0Start,
        dur_ms: finiteNum(r0.duration_ms, 0),
        delta_d_ms: finiteNum(r0.delta_d_ms, 0),
        delta_g_ms: finiteNum(r0.delta_g_ms, 0),
        evidence_ms: finiteNum(r0.evidence_ms, finiteNum(r0.local_delay_ms, 0)),
        role: "root_cause",
        window_ms: [Math.max(0, r0Start - 40), Math.min(spanMs, r0Start + Math.max(60, finiteNum(r0.duration_ms, 20) + 60))],
      });
      // Add worst collective barrier if available
      const worstPg = commPgs[0] && commPgs[0][1] && commPgs[0][1].worst_barrier;
      if (worstPg) {
        const bStart = finiteNum(worstPg.start_ms || worstPg.t_ms, r0Start + 10);
        const bEnd = finiteNum(worstPg.end_ms, bStart + finiteNum(worstPg.dur_ms, 5));
        ccNodes.push({
          id: "cc_bar_0",
          raw_node_id: "",
          rank: worstPg.straggler_rank != null ? worstPg.straggler_rank : (r0.rank != null ? r0.rank : 0),
          op: `${shortPgLabel(commPgs[0][0])} Rendezvous`,
          label: `${shortPgLabel(commPgs[0][0])} Barrier`,
          l1: "comm",
          kind: "comm",
          start_ms: bStart,
          dur_ms: finiteNum(worstPg.dur_ms, bEnd - bStart),
          delta_d_ms: 0,
          delta_g_ms: finiteNum(worstPg.wait_ms, 0),
          evidence_ms: finiteNum(worstPg.wait_ms, 0),
          role: "straggler_barrier",
          window_ms: [Math.max(0, bStart - 30), Math.min(spanMs, bEnd + 50)],
        });
        ccEdges.push({
          src: "cc_rc_0",
          dst: "cc_bar_0",
          kind: "collective",
          wait_ms: finiteNum(worstPg.wait_ms, 0),
          label: `collective wait w_p = ${fmtDurAdaptive(worstPg.wait_ms)}`,
        });
      }
      // Append top CP downstream node
      const topCpNode = [...nodes].sort((a, b) => finiteNum(b.cp_ms, 0) - finiteNum(a.cp_ms, 0))[0];
      if (topCpNode) {
        ccNodes.push({
          id: "cc_cp_0",
          raw_node_id: topCpNode.id,
          rank: topCpNode.peak_rank != null ? topCpNode.peak_rank : 0,
          op: topCpNode.top_raw_name || topCpNode.label,
          label: topCpNode.label,
          l1: topCpNode.l1,
          kind: topCpNode.kind,
          start_ms: Array.isArray(topCpNode.peak_window_ms) ? finiteNum(topCpNode.peak_window_ms[0], 0) : 0,
          dur_ms: finiteNum(topCpNode.cp_ms, topCpNode.per_rank_ms),
          delta_d_ms: 0,
          delta_g_ms: 0,
          evidence_ms: finiteNum(topCpNode.cp_ms, 0),
          role: "propagated_cp",
          window_ms: topCpNode.peak_window_ms || [0, spanMs],
        });
        ccEdges.push({
          src: ccNodes[ccNodes.length - 2].id,
          dst: "cc_cp_0",
          kind: "stream_order",
          wait_ms: 0,
          label: "stream_order (CP)",
        });
      }
    } else {
      const cpNodes = nodes.filter((n) => n.is_on_cp).slice(0, 8);
      const list = cpNodes.length ? cpNodes : nodes.slice(0, 6);
      for (let i = 0; i < list.length; i++) {
        const n = list[i];
        ccNodes.push({
          id: `cc_bb_${i}`,
          raw_node_id: n.id,
          rank: n.peak_rank != null ? n.peak_rank : 0,
          op: n.top_raw_name || n.label,
          label: n.label,
          l1: n.l1,
          kind: n.kind,
          start_ms: Array.isArray(n.peak_window_ms) ? finiteNum(n.peak_window_ms[0], 0) : 0,
          dur_ms: finiteNum(n.cp_ms || n.per_rank_ms, 0),
          delta_d_ms: 0,
          delta_g_ms: 0,
          evidence_ms: finiteNum(n.cp_ms, 0),
          role: n.kind === "comm" ? "straggler_barrier" : "propagated_cp",
          window_ms: n.peak_window_ms || [0, spanMs],
        });
        if (i > 0) {
          ccEdges.push({
            src: `cc_bb_${i - 1}`,
            dst: `cc_bb_${i}`,
            kind: n.kind === "comm" ? "collective" : (n.kind === "dma" ? "sync" : "stream_order"),
            wait_ms: 0,
            label: n.kind === "comm" ? "collective" : "stream_order",
          });
        }
      }
    }

    return {
      schema: "execution_graph_view.v1",
      _synthesized: true,
      stats: {
        raw_op_nodes: finiteNum(s.op_nodes, 0),
        raw_edges: finiteNum(s.edges, 0),
        folded_nodes: nodes.length,
        folded_edges: edges.length,
        n_ranks: nRanks,
        step_span_ms: spanMs,
        critical_path_ms: cpTotalMs,
        clock_alignment_mode: String((s.flags && s.flags.clock_alignment_mode) || ""),
      },
      phases,
      nodes,
      edges,
      causal_chain: {
        available: ccNodes.length > 0,
        mode: ccMode,
        note: ccNote,
        nodes: ccNodes,
        edges: ccEdges,
      },
    };
  }

  function resolveExecutionGraphView(obs, diag, sw) {
    const raw = obs && obs.execution_graph_view;
    if (raw && Array.isArray(raw.nodes) && raw.nodes.length > 0) {
      return {
        schema: raw.schema || "execution_graph_view.v1",
        _synthesized: false,
        stats: raw.stats || {},
        phases: Array.isArray(raw.phases) ? raw.phases : [],
        nodes: raw.nodes,
        edges: Array.isArray(raw.edges) ? raw.edges : [],
        causal_chain: raw.causal_chain || { available: false, mode: "critical_path_backbone", note: "", nodes: [], edges: [] },
      };
    }
    return synthesizeExecutionGraphView(obs, diag, sw);
  }

  function detectUrlGraphMode() {
    try {
      if (typeof window === "undefined" || !window.location) return false;
      const hash = String(window.location.hash || "");
      const qIdx = hash.indexOf("?");
      if (qIdx >= 0) {
        const qs = new URLSearchParams(hash.slice(qIdx + 1));
        if (qs.get("mode") === "graph") return true;
      }
      const search = String(window.location.search || "");
      if (search) {
        const qs2 = new URLSearchParams(search.replace(/^\?/, ""));
        if (qs2.get("mode") === "graph") return true;
      }
    } catch (_) {}
    return false;
  }

  let MG_SVG_MARKER_SEQ = 0;

  function renderOverlapSwimlaneCard(obs, sourceInfo, registerCleanup, opts) {
    const sw = normalizeSwimlane(obs.overlap_swimlane);
    if (!sw) return null;

    const options = opts || {};
    const ranks = sw.ranks;
    const spanMs = sw.spanMs;
    const bookmarks = sw.bookmarks;
    const minimapData = sw.minimap;
    const fw = sw.focusWindow;
    const focusSpan = fw.hi_ms - fw.lo_ms;
    const hasDistinctFocus = focusSpan < spanMs * 0.92;

    const liveTarget = options.target || (sourceInfo && sourceInfo.rel_path) || null;
    const probeTarget = (sourceInfo && sourceInfo.path) || liveTarget || "<trace_path>";
    const expId = options.expId || "";
    const onToast = options.onToast || null;
    const initialView = options.initialView || null;
    const liveEndpoint = options.liveTimelineUrl || "/api/timeline";
    const canLiveFetch = Boolean(
      !options.standalone &&
      sw.hasLiveIndex &&
      liveTarget &&
      typeof fetch === "function" &&
      (options.liveTimelineUrl || (typeof window !== "undefined" && window.location && /^https?:/.test(window.location.protocol)))
    );

    let mode = (initialView && initialView.mode === "graph") || ((!initialView || !initialView.mode) && detectUrlGraphMode())
      ? "graph"
      : ((initialView && initialView.mode === "multi" && ranks.length > 1) ? "multi" : "single");
    let graphSubView = "dag"; // "dag" | "causal"
    let graphOnlyCp = false; // focus hotspots (CP >= 5% / comm / root)
    let graphShowAllEdges = false; // default false: show bottleneck edges at rest, reveal stream_order on hover/select
    let graphShowMinor = false; // default false: fold <1.2% non-root compute/dma noise into compact pill
    let graphSelected = null; // { kind: "node"|"edge"|"cc_node", data: ... }
    let graphWhatIfScale = 0.5;
    let mgViewCache = null;
    function getMgView() {
      if (!mgViewCache) mgViewCache = resolveExecutionGraphView(obs, options.diag || null, sw);
      return mgViewCache;
    }
    let curRank = (initialView && initialView.rank != null && ranks.includes(String(initialView.rank)))
      ? String(initialView.rank)
      : (sw.defaultRank || ranks[0]);
    let showBarriers = true;
    let nsDark = options.nsightDark ? true : (options.nsightLight ? false : isDarkSurface(readCssTokens()));
    let nsDarkManual = Boolean(options.nsightDark || options.nsightLight);
    let viewLo = fw.lo_ms;
    let viewHi = fw.hi_ms;
    let hasInitialWindow = false;
    if (initialView && initialView.lo != null && initialView.hi != null && isFinite(initialView.lo) && isFinite(initialView.hi) && initialView.hi > initialView.lo) {
      const minSpan = Math.max(0.2, spanMs * 0.0001);
      const s0 = Math.max(minSpan, Math.min(spanMs, initialView.hi - initialView.lo));
      const a0 = Math.max(0, Math.min(spanMs - s0, initialView.lo));
      viewLo = a0;
      viewHi = a0 + s0;
      hasInitialWindow = true;
    }
    let hoverX = null;
    let hoverY = null;
    let isHovered = false;
    let dragStart = null;
    let dragCur = null;
    let dragMode = null; // "caliper" | "zoom"
    let panAnchor = null;
    let mmDrag = null; // { kind: 'move'|'left'|'right', startX, lo, hi }
    let caliper = null; // { lo, hi } pinned measurement range
    let pinnedEvent = null; // { kind, rank, s, e, ... }
    let lockedCat = (initialView && initialView.spot) ? String(initialView.spot) : null; // clicked spotlight category key
    let hoverCat = null;  // hovered spotlight category key
    let lastCssW = 1040;
    let lastPadL = 190;
    let lastObservedW = 0;
    let cachedHatchKey = null;
    let cachedHatchPat = null;
    let rafId = null;
    let disposed = false;

    // Live /api/timeline streaming state
    let liveSlice = null;
    let liveTimer = null;
    let liveAbort = null;
    let liveStateText = sw.schema === "swimlane.v2"
      ? (canLiveFetch ? "● 热点高清 · 实时索引就绪" : "● 热点高清 (内嵌)")
      : "○ 概览模式";
    let liveStateClass = sw.schema === "swimlane.v2" ? "live" : "";

    const card = el("section", { class: "card" });

    // Mode switch: [ 单卡多流 | 多卡同步 | 执行因果图 ]
    const btnSingle = el("button", { class: mode === "single" ? "active" : "", text: "单卡多流 (NVTX/CUDA/NCCL/DMA)" });
    const btnMulti = el("button", { class: mode === "multi" ? "active" : "", text: `多卡同步 (${ranks.length} Ranks + Rendezvous)` });
    const btnGraph = el("button", { class: mode === "graph" ? "active" : "", text: "执行因果图", title: "折叠执行流 DAG 与关键路径/慢卡因果链" });
    const modeTabs = el("div", { class: "mg-seg-tabs" }, ranks.length > 1 ? [btnSingle, btnMulti, btnGraph] : [btnSingle, btnGraph]);

    const rankSel = el("select");
    for (const r of ranks) {
      rankSel.appendChild(el("option", { value: r, text: `Rank ${r}` }));
    }
    rankSel.value = curRank;
    const rankWrap = el("label", { style: (mode === "single" && ranks.length > 1) ? "" : "display:none" }, ["GPU", rankSel]);

    // Light / Dark canvas surface toggle pill (follows page theme by default)
    const btnNsLight = el("button", { class: !nsDark ? "active" : "", text: "Light", title: "浅色高对比画布（与 Cauldron 浅色主题一致）" });
    const btnNsDark = el("button", { class: nsDark ? "active" : "", text: "Dark", title: "深色高对比画布" });
    const themeTabs = el("div", { class: "mg-seg-tabs" }, [btnNsLight, btnNsDark]);

    const barChk = el("input", { type: "checkbox", checked: "" });
    const barLbl = el("label", null, [barChk, "Rendezvous / Sync"]);

    const livePill = el("span", { class: "mg-live-pill " + liveStateClass, text: liveStateText });

    const btnZIn = el("button", { text: "＋", title: "放大 (+)" });
    const btnZOut = el("button", { text: "－", title: "缩小 (-)" });
    const btnReset = el("button", { text: "全步", title: "查看全步 (0)" });
    const btnCopyLink = el("button", { class: "mg-copy-btn", text: "复制链接", title: "复制当前泳道视口深链接 (#/exp/...?lo=&hi=&rank=&mode=)" });
    const btnCopyProbe = el("button", { class: "mg-copy-btn", text: "复制 RSI Probe", title: "复制当前窗口的 Agent-RSI CLI 探针命令 (profiler_rsi query ...)" });
    const winReadout = el("span", { class: "meta", text: `${viewLo.toFixed(1)} – ${viewHi.toFixed(1)} ms` });

    function spotToLane(sp) {
      if (!sp) return "";
      if (sp === "comm_wait" || sp === "comm_body" || sp === "comm" || String(sp).startsWith("comm_pg:")) return "comm";
      if (sp === "dma") return "dma";
      if (sp === "overlap") return "";
      return "compute";
    }

    btnCopyLink.addEventListener("click", () => {
      const url = buildDeepLinkUrl(expId, liveTarget, mode === "graph"
        ? { mode: "graph" }
        : {
            lo: viewLo,
            hi: viewHi,
            rank: mode === "single" ? curRank : undefined,
            mode,
            spot: lockedCat || undefined,
          });
      copyToClipboard(url, btnCopyLink, onToast, mode === "graph" ? "已复制 Execution Graph 视图深链接" : "已复制泳道深链接");
    });
    btnCopyProbe.addEventListener("click", () => {
      if (mode === "graph" && graphSelected) {
        const cmd = buildGraphSelectionProbe(graphSelected);
        copyToClipboard(cmd, btnCopyProbe, onToast, "已复制选中节点/边 RSI Probe 命令");
        return;
      }
      const cmd = buildRsiProbeCmd(probeTarget, {
        lo: viewLo,
        hi: viewHi,
        rank: mode === "single" ? curRank : undefined,
        lane: spotToLane(lockedCat),
      });
      copyToClipboard(cmd, btnCopyProbe, onToast, "已复制 Agent-RSI Probe 命令");
    });

    const headHint = el("span", {
      class: "hint",
      html: "<kbd>拖拽</kbd>标尺测距 · <kbd>Alt+拖</kbd>直接放大 · <kbd>Shift+拖</kbd>/<kbd>←→</kbd>平移 · <kbd>点击块</kbd>检视明细 · <kbd>滚轮</kbd>/<kbd>±</kbd>缩放 · <kbd>Esc</kbd>清除",
    });
    const headChildren = [
      el("h2", null, [
        el("span", { class: "mg-nsight-tag" }, [el("i"), "NSIGHT"]),
        "多流计算 · 通信 · Execution Graph 因果时间线",
      ]),
      el("span", { class: "grow" }),
      headHint,
    ];
    if (options.exportTraceUrl) {
      headChildren.push(
        el("a", {
          class: "ghost",
          href: options.exportTraceUrl,
          style: "padding:3px 9px;border-radius:5px;font-size:11.5px;text-decoration:none",
          title: "导出轻量 5 轨 .json.gz 增强时间线（离线本地精查）",
          text: "导出 .json.gz ↓",
        })
      );
    }
    card.appendChild(el("div", { class: "head" }, headChildren));

    const ctrl = el("div", { class: "mg-swim-ctrl" }, [
      modeTabs,
      rankWrap,
      themeTabs,
      barLbl,
      livePill,
      el("span", { class: "grow" }),
      winReadout,
      el("div", { class: "btns" }, [btnZIn, btnZOut, btnReset, btnCopyLink, btnCopyProbe]),
    ]);
    card.appendChild(ctrl);

    // Quick-jump preset pills: 热点聚焦 (~250ms) | 1s | 全步 | Phase bookmarks
    let phaseBtns = [];
    let activePresetKey = hasInitialWindow ? "" : (hasDistinctFocus ? "focus" : "all");
    function syncPhaseHighlight() {
      for (const item of phaseBtns) {
        item.btn.classList.toggle("active", item.key === activePresetKey);
      }
    }
    const pBar = el("div", { class: "mg-phases" }, [el("span", { class: "meta", text: "视口快跳:" })]);
    if (hasDistinctFocus) {
      const fBtn = el("button", {
        class: "mg-phase-btn active",
        title: `高分辨率热点聚焦: ${fw.lo_ms.toFixed(1)} – ${fw.hi_ms.toFixed(1)} ms (${fw.reason})`,
        text: `热点聚焦 (${focusSpan >= 1000 ? (focusSpan / 1000).toFixed(2) + "s" : focusSpan.toFixed(0) + "ms"})`,
      });
      fBtn.addEventListener("click", () => {
        activePresetKey = "focus";
        caliper = null;
        clampView(fw.lo_ms, fw.hi_ms);
        syncPhaseHighlight();
        renderCaliperBar();
        draw();
        scheduleLiveFetch(0);
      });
      pBar.appendChild(fBtn);
      phaseBtns.push({ key: "focus", btn: fBtn });
    }
    if (spanMs > 1250 && (!hasDistinctFocus || focusSpan < 850)) {
      const btn1s = el("button", {
        class: "mg-phase-btn",
        title: "以当前焦点为中心查看 1s 视口",
        text: "1s 窗口",
      });
      btn1s.addEventListener("click", () => {
        activePresetKey = "win1s";
        caliper = null;
        const mid = (viewLo + viewHi) * 0.5;
        clampView(mid - 500, mid + 500);
        syncPhaseHighlight();
        renderCaliperBar();
        draw();
        scheduleLiveFetch(0);
      });
      pBar.appendChild(btn1s);
      phaseBtns.push({ key: "win1s", btn: btn1s });
    }
    const allBtn = el("button", {
      class: "mg-phase-btn" + (hasDistinctFocus ? "" : " active"),
      text: `全步 (${spanMs >= 1000 ? (spanMs / 1000).toFixed(2) + "s" : spanMs.toFixed(0) + "ms"})`,
    });
    allBtn.addEventListener("click", () => {
      activePresetKey = "all";
      caliper = null;
      clampView(0, spanMs);
      syncPhaseHighlight();
      renderCaliperBar();
      draw();
      scheduleLiveFetch(0);
    });
    pBar.appendChild(allBtn);
    phaseBtns.push({ key: "all", btn: allBtn });

    const nameCounts = {};
    for (let i = 0; i < bookmarks.length; i++) {
      const bm = bookmarks[i];
      nameCounts[bm.phase] = (nameCounts[bm.phase] || 0) + 1;
      const dur = bm.end_ms - bm.start_ms;
      const key = "bm_" + i;
      const label = `${bm.phase}${nameCounts[bm.phase] > 1 ? "#" + nameCounts[bm.phase] : ""} (${dur >= 1000 ? (dur / 1000).toFixed(2) + "s" : dur.toFixed(0) + "ms"})`;
      const b = el("button", {
        class: "mg-phase-btn",
        title: `${bm.phase}: ${bm.start_ms.toFixed(1)} – ${bm.end_ms.toFixed(1)} ms`,
        text: label,
      });
      b.addEventListener("click", () => {
        activePresetKey = key;
        caliper = null;
        const pad = Math.max(4, dur * 0.03);
        clampView(bm.start_ms - pad, bm.end_ms + pad);
        syncPhaseHighlight();
        renderCaliperBar();
        draw();
        scheduleLiveFetch(0);
      });
      pBar.appendChild(b);
      phaseBtns.push({ key, btn: b });
    }
    card.appendChild(pBar);

    // Top 48px Minimap + Main High-Res Nsight Canvas inside framed wrap
    const minimapCanvas = el("canvas", {
      class: "mg-minimap",
      "aria-label": "Full-step Nsight overview minimap",
    });
    const canvas = el("canvas", {
      class: "mg-main-canvas",
      tabindex: "0",
      role: "img",
      "aria-label": "NVIDIA Nsight Systems Compute / Comm / Barrier Overlap Swimlane",
    });
    const canvasWrap = el("div", { class: "mg-canvas-wrap" + (nsDark ? "" : " mg-nsight-light") }, [minimapCanvas, canvas]);
    card.appendChild(canvasWrap);

    // Interactive Clickable L1 Legend / Category Spotlight bar
    const SPOTLIGHT_ITEMS = [
      { key: null,        label: "All",            colorDark: "#76b900", colorLight: "#5b9400", isAll: true },
      { key: "gemm",      label: "GEMM",           colorDark: "#76b900", colorLight: "#5b9400" },
      { key: "attn",      label: "Attention",      colorDark: "#4c89d1", colorLight: "#1d5fa7" },
      { key: "gdn",       label: "GDN/FLA",        colorDark: "#1fa884", colorLight: "#0d7a5f" },
      { key: "moe",       label: "MoE",            colorDark: "#6b77c7", colorLight: "#4e5a9e" },
      { key: "norm",      label: "Norm",           colorDark: "#6e9b78", colorLight: "#4b7a57" },
      { key: "elementwise", label: "Elem/Mem",     colorDark: "#717b8a", colorLight: "#5a6370" },
      { key: "dma",       label: "DMA",            colorDark: "#4b93b3", colorLight: "#2a6f8e" },
      { key: "comm_wait", label: "Comm Wait w_p",  colorDark: "#d9902b", colorLight: "#b45309", hatch: true },
      { key: "comm_body", label: "Comm Body c_p",  colorDark: "#d95353", colorLight: "#c23333" },
      { key: "overlap",   label: "Overlap C∩Comm", colorDark: "#1fa884", colorLight: "#0d7a5f" },
    ];
    const l1Bar = el("div", { class: "mg-l1-bar mg-legend" });
    const l1Chips = [];

    function activeSpotlight() {
      return hoverCat != null ? hoverCat : lockedCat;
    }

    const pgSpotDot = el("i", { class: "mg-l1-sw" });
    const pgSpotTxt = el("span", { text: "" });
    const pgSpotChip = el("button", {
      class: "mg-l1-chip active",
      hidden: "",
      title: "点击清除 Process Group 高亮 (Esc)",
    }, [pgSpotDot, pgSpotTxt]);
    pgSpotChip.addEventListener("click", () => {
      lockedCat = null;
      hoverCat = null;
      syncL1Chips();
      draw();
    });

    function syncL1Chips() {
      const act = activeSpotlight();
      const isPgAct = act != null && String(act).startsWith("comm_pg:");
      for (const ch of l1Chips) {
        const col = nsDark ? ch.item.colorDark : ch.item.colorLight;
        if (ch.sw) {
          if (ch.item.hatch) {
            ch.sw.style.background = `repeating-linear-gradient(-45deg,${col},${col} 2px,transparent 2px,transparent 4px)`;
            ch.sw.style.border = `1px solid ${col}`;
          } else {
            ch.sw.style.background = col;
          }
        }
        const isActive = ch.item.isAll ? (lockedCat == null) : (lockedCat === ch.item.key);
        const isDimmed = act != null && !ch.item.isAll && ch.item.key !== act;
        ch.btn.classList.toggle("active", isActive);
        ch.btn.classList.toggle("dimmed", isDimmed);
      }
      if (isPgAct) {
        const pgRaw = String(act).slice(8);
        pgSpotDot.style.background = nsDark ? "#d95353" : "#c23333";
        pgSpotTxt.textContent = `PG: ${shortPgLabel(pgRaw)} ×`;
        pgSpotChip.title = `当前高亮 ${pgRaw}（点击或按 Esc 清除）`;
        pgSpotChip.hidden = false;
      } else {
        pgSpotChip.hidden = true;
      }
    }

    for (const item of SPOTLIGHT_ITEMS) {
      const swDot = item.isAll ? null : el("i", { class: "mg-l1-sw" });
      const chip = el("button", {
        class: "mg-l1-chip" + (item.isAll ? " active" : ""),
        title: item.isAll ? "显示全部类别" : `悬停预览 / 点击高亮 ${item.label}（其余类别变暗）`,
      }, swDot ? [swDot, item.label] : [item.label]);
      chip.addEventListener("mouseenter", () => {
        if (item.isAll) return;
        hoverCat = item.key;
        syncL1Chips();
        draw();
      });
      chip.addEventListener("mouseleave", () => {
        if (hoverCat === item.key) {
          hoverCat = null;
          syncL1Chips();
          draw();
        }
      });
      chip.addEventListener("click", () => {
        if (item.isAll) lockedCat = null;
        else lockedCat = (lockedCat === item.key) ? null : item.key;
        hoverCat = null;
        syncL1Chips();
        draw();
      });
      l1Bar.appendChild(chip);
      l1Chips.push({ item, btn: chip, sw: swDot });
    }
    l1Bar.appendChild(pgSpotChip);
    syncL1Chips();
    card.appendChild(l1Bar);

    // Live Range Measurement Caliper Strip (hidden until drag-measure active)
    const caliperBar = el("div", { class: "mg-caliper-bar" + (nsDark ? "" : " light"), hidden: "" });
    card.appendChild(caliperBar);

    // Pinned Nsight Event Inspector Strip (below canvas)
    const inspectorStrip = el("div", { class: "mg-inspector empty" + (nsDark ? "" : " light") });
    card.appendChild(inspectorStrip);

    // ── Execution Graph Folded Execution DAG & Causal Chain Container (3rd Mode Tab) ──
    const btnSubDag = el("button", { class: "active", text: "执行流 IR 架构图" });
    const btnSubCausal = el("button", { text: "慢卡因果链" });
    const graphSubTabs = el("div", { class: "mg-graph-subtabs" }, [btnSubDag, btnSubCausal]);
    const allEdgesChk = el("input", { type: "checkbox" });
    const allEdgesLbl = el("label", { class: "mg-graph-cpchk", title: "默认只常显 Collective / Sync 瓶颈边，悬停或点击节点时再亮出该节点的全部流序边；勾选可常显全部流序边" }, [allEdgesChk, "全部流序边"]);
    const showMinorChk = el("input", { type: "checkbox" });
    const showMinorLbl = el("label", { class: "mg-graph-cpchk", title: "展开占比 < 1.2% 的次要计算/DMA 碎片节点" }, [showMinorChk, "展开次要算子"]);
    const cpOnlyChk = el("input", { type: "checkbox" });
    const cpOnlyLbl = el("label", { class: "mg-graph-cpchk", title: "聚焦关键路径占比 ≥ 5% 的主热点、跨卡通信与根因节点，其余淡化" }, [cpOnlyChk, "聚焦主热点"]);
    const graphSummarySpan = el("span", { class: "mg-graph-summary" });
    const graphBar = el("div", { class: "mg-graph-bar" }, [
      graphSubTabs,
      allEdgesLbl,
      showMinorLbl,
      cpOnlyLbl,
      el("span", { class: "grow" }),
      graphSummarySpan,
    ]);
    const graphNoteBar = el("div", { class: "mg-cc-note", hidden: "" });
    const graphSvgHost = el("div", { class: "mg-graph-svg-host" });
    const graphLegend = el("div", { class: "mg-graph-leg" });
    const graphSurface = el("div", { class: "mg-graph-wrap" + (nsDark ? "" : " mg-nsight-light") }, [
      graphBar,
      graphNoteBar,
      graphSvgHost,
      graphLegend,
    ]);
    const graphInspector = el("div", { class: "mg-inspector mg-graph-insp empty" + (nsDark ? "" : " light") });
    const graphWrap = el("div", { class: "mg-graph-container", hidden: "" }, [graphSurface, graphInspector]);
    card.appendChild(graphWrap);

    function graphSelectionWindow(sel) {
      const mg = getMgView();
      const sMs = Math.max(spanMs, finiteNum(mg.stats && mg.stats.step_span_ms, spanMs));
      if (!sel || !sel.data) return [fw.lo_ms, fw.hi_ms];
      if (sel.kind === "node") {
        const w = validWindowPair(sel.data.peak_window_ms, sMs);
        if (w) return w;
        const ph = (mg.phases || []).find((p) => p.key === sel.data.phase);
        if (ph && isFinite(Number(ph.start_ms)) && isFinite(Number(ph.end_ms)) && Number(ph.end_ms) > Number(ph.start_ms)) {
          return [Number(ph.start_ms), Number(ph.end_ms)];
        }
      } else if (sel.kind === "edge") {
        const w = validWindowPair(sel.data.worst_window_ms, sMs);
        if (w) return w;
        const dstNode = (mg.nodes || []).find((n) => n.id === sel.data.dst);
        const w2 = dstNode && validWindowPair(dstNode.peak_window_ms, sMs);
        if (w2) return w2;
      } else if (sel.kind === "cc_node") {
        const w = validWindowPair(sel.data.window_ms, sMs);
        if (w) return w;
        if (sel.data.start_ms != null && isFinite(Number(sel.data.start_ms))) {
          const st = Number(sel.data.start_ms);
          const dur = Math.max(5, finiteNum(sel.data.dur_ms, 10));
          return [Math.max(0, st - 30), Math.min(sMs, st + dur + 60)];
        }
      }
      return [fw.lo_ms, fw.hi_ms];
    }

    function buildGraphSelectionProbe(sel) {
      const win = graphSelectionWindow(sel);
      const d = (sel && sel.data) || {};
      let rankVal = undefined;
      let laneVal = "";
      let opVal = "";
      if (sel.kind === "node") {
        if (d.peak_rank != null) rankVal = d.peak_rank;
        laneVal = d.kind === "comm" ? "comm" : (d.kind === "dma" ? "dma" : "compute");
        opVal = d.op_regex || d.top_raw_name || d.label || "";
      } else if (sel.kind === "edge") {
        if (d.straggler_rank != null) rankVal = d.straggler_rank;
        laneVal = d.kind === "collective" ? "comm" : (d.kind === "sync_dma" ? "dma" : "");
        opVal = d.pg || d.label || "";
      } else if (sel.kind === "cc_node") {
        if (d.rank != null) rankVal = d.rank;
        laneVal = d.kind === "comm" ? "comm" : (d.kind === "dma" ? "dma" : "compute");
        opVal = d.op || d.label || "";
      }
      return buildRsiProbeCmd(probeTarget, {
        lo: win[0],
        hi: win[1],
        rank: rankVal,
        lane: laneVal,
        op: opVal,
      });
    }

    function jumpFromGraphSelection(sel) {
      if (!sel || !sel.data || !card._swimApi) return;
      const d = sel.data;
      const win = graphSelectionWindow(sel);
      const rawDur = Math.max(0, win[1] - win[0]);
      const pad = rawDur < 20 ? 35 : Math.min(120, rawDur * 0.15);
      const jumpLo = Math.max(0, win[0] - pad);
      const jumpHi = Math.min(spanMs, win[1] + pad);
      let targetMode = "single";
      let targetRank = curRank;
      let spotlight = null;

      if (sel.kind === "edge") {
        if (d.kind === "collective") {
          targetMode = ranks.length > 1 ? "multi" : "single";
          spotlight = "comm_wait";
        } else if (d.kind === "sync_dma") {
          targetMode = "single";
          spotlight = "dma";
        }
        if (d.straggler_rank != null && ranks.includes(String(d.straggler_rank))) targetRank = String(d.straggler_rank);
      } else if (sel.kind === "node") {
        if ((d.is_root_cause || d.kind === "comm") && ranks.length > 1) targetMode = "multi";
        else targetMode = "single";
        if (d.peak_rank != null && ranks.includes(String(d.peak_rank))) targetRank = String(d.peak_rank);
        if (d.kind === "comm") spotlight = "comm_body";
        else if (d.kind === "dma") spotlight = "dma";
        else if (d.l1) spotlight = l1KeyFromLegacy(d.l1);
      } else if (sel.kind === "cc_node") {
        if ((d.role === "root_cause" || d.role === "straggler_barrier") && ranks.length > 1) targetMode = "multi";
        else targetMode = "single";
        if (d.rank != null && ranks.includes(String(d.rank))) targetRank = String(d.rank);
        if (d.role === "straggler_barrier" || d.kind === "comm") spotlight = "comm_wait";
        else if (d.l1 || d.kind) spotlight = l1KeyFromLegacy(d.l1 || d.kind);
      }
      card._swimApi.jumpTo(jumpLo, jumpHi, {
        mode: targetMode,
        rank: targetRank,
        spotlight,
        caliperLo: rawDur >= 0.5 && rawDur <= spanMs * 0.4 ? win[0] : null,
        caliperHi: rawDur >= 0.5 && rawDur <= spanMs * 0.4 ? win[1] : null,
      });
    }

    function renderGraphInspector() {
      const mg = getMgView();
      const p = nsightPalette(nsDark);
      const stepMs = Math.max(finiteNum(mg.stats && mg.stats.step_span_ms, spanMs), 1e-6);
      graphInspector.className = "mg-inspector mg-graph-insp" + (graphSelected ? "" : " empty") + (nsDark ? "" : " light");
      graphInspector.innerHTML = "";

      if (!graphSelected || !graphSelected.data) {
        const nodes = mg.nodes || [];
        const topRc = nodes.find((n) => n.is_root_cause) || null;
        const topCp = [...nodes].sort((a, b) => finiteNum(b.cp_ms, 0) - finiteNum(a.cp_ms, 0))[0] || null;
        const promptRow = el("div", { style: "display:flex;flex-wrap:wrap;align-items:center;gap:6px 10px" }, [
          el("span", { text: "点击上方 DAG 节点或 Collective/Sync 边：检视明细 · 实时 What-If 加速推演 · 跳转泳道精查 · 复制 RSI Probe" }),
        ]);
        if (topCp) {
          const qb = el("button", { class: "mg-graph-quick-btn", text: `快选 Top CP: ${truncateSvgText(topCp.label, 22)}` });
          qb.addEventListener("click", () => {
            graphSelected = { kind: "node", data: topCp };
            renderGraphView();
          });
          promptRow.appendChild(qb);
        }
        if (topRc && (!topCp || topRc.id !== topCp.id)) {
          const qbRc = el("button", { class: "mg-graph-quick-btn", text: `快选 Root Cause: ${truncateSvgText(topRc.label, 20)}` });
          qbRc.addEventListener("click", () => {
            graphSelected = { kind: "node", data: topRc };
            renderGraphView();
          });
          promptRow.appendChild(qbRc);
        }
        graphInspector.appendChild(promptRow);
        return;
      }

      const sel = graphSelected;
      const d = sel.data;
      let badgeTxt = "";
      let badgeBg = p.nvGreen;
      let badgeFg = "#0c0d0f";
      let titleTxt = "";
      let effectiveCpMs = 0;
      const metrics = [];

      if (sel.kind === "node") {
        const l1k = l1KeyFromLegacy(d.l1 || d.kind);
        badgeTxt = d.is_root_cause ? "ROOT CAUSE" : ((L1_PALETTE[l1k] && L1_PALETTE[l1k].en) || String(d.kind || "NODE").toUpperCase());
        badgeBg = d.is_root_cause ? p.commBody : l1Color(l1k, nsDark);
        badgeFg = d.is_root_cause ? "#ffffff" : l1LabelInk(l1k, nsDark);
        titleTxt = d.top_raw_name && d.top_raw_name !== d.label ? `${d.label}  ·  ${d.top_raw_name}` : String(d.label || d.id);
        effectiveCpMs = Math.max(0, finiteNum(d.cp_ms, 0));
        metrics.push(["Phase", MG_PHASE_LABELS[d.phase] || d.phase || "—"]);
        metrics.push(["ms/rk", fmtDurAdaptive(d.per_rank_ms)]);
        metrics.push(["CP ms", fmtDurAdaptive(d.cp_ms)]);
        metrics.push(["CP%", `${fmtNum(d.cp_share_pct, 1)}%`]);
        metrics.push(["Step%", `${fmtNum(d.pct_of_step, 1)}%`]);
        metrics.push(["Calls/rk", Math.round(finiteNum(d.calls_per_rank, 0)).toLocaleString()]);
        metrics.push(["Skew", `${fmtNum(finiteNum(d.skew, 1), 2)}×`]);
        if (d.pg) metrics.push(["PG", String(d.pg)]);
        if (d.is_root_cause && finiteNum(d.root_evidence_ms, 0) > 0) {
          metrics.push(["Root Evid", `+${fmtDurAdaptive(d.root_evidence_ms)}`]);
        }
        if (d.peak_rank != null) metrics.push(["Peak Rank", `Rank ${d.peak_rank}`]);
      } else if (sel.kind === "edge") {
        const isColl = d.kind === "collective";
        badgeTxt = isColl ? `COLLECTIVE · ${shortPgLabel(d.pg)}` : (d.kind === "sync_dma" ? "SYNC / DMA" : "STREAM ORDER");
        badgeBg = isColl ? p.commBody : (d.kind === "sync_dma" ? p.barrierCol : p.nvGreen);
        badgeFg = isColl ? "#ffffff" : "#0c0d0f";
        const srcNode = (mg.nodes || []).find((n) => n.id === d.src);
        const dstNode = (mg.nodes || []).find((n) => n.id === d.dst);
        titleTxt = `${srcNode ? srcNode.label : d.src}  →  ${dstNode ? dstNode.label : d.dst}`;
        effectiveCpMs = d.on_cp ? Math.max(0, finiteNum(d.exposed_ms || d.blocked_ms || d.wait_ms || d.body_ms, 0)) : 0;
        if (d.pg) metrics.push(["PG", String(d.pg)]);
        if (isColl || finiteNum(d.wait_ms, 0) > 0 || finiteNum(d.body_ms, 0) > 0) {
          metrics.push(["PG Wait w_p", fmtDurAdaptive(d.wait_ms)]);
          metrics.push(["Body c_p", fmtDurAdaptive(d.body_ms)]);
          metrics.push(["Exposed", fmtDurAdaptive(d.exposed_ms)]);
        }
        if (finiteNum(d.blocked_ms, 0) > 0) metrics.push(["Blocked", fmtDurAdaptive(d.blocked_ms)]);
        if (d.straggler_rank != null) metrics.push(["Straggler", `Rank ${d.straggler_rank}`]);
        metrics.push(["Count", Math.round(finiteNum(d.count, 0)).toLocaleString()]);
        metrics.push(["On CP", d.on_cp ? "Yes (P)" : "No"]);
      } else if (sel.kind === "cc_node") {
        const isRc = d.role === "root_cause";
        const isBar = d.role === "straggler_barrier";
        badgeTxt = isRc ? "ROOT CAUSE" : (isBar ? "STRAGGLER BARRIER" : "CRITICAL PATH");
        badgeBg = isRc ? p.commBody : (isBar ? p.barrierCol : p.nvGreen);
        badgeFg = isRc ? "#ffffff" : "#0c0d0f";
        titleTxt = d.op && d.op !== d.label ? `${d.label}  ·  ${d.op}` : String(d.label || d.op || d.id);
        effectiveCpMs = Math.max(0, finiteNum(d.evidence_ms, finiteNum(d.dur_ms, 0)));
        if (d.rank != null) metrics.push(["Rank", `Rank ${d.rank}`]);
        if (d.start_ms != null) metrics.push(["Start", `${fmtNum(d.start_ms, 2)} ms`]);
        metrics.push(["Dur", fmtDurAdaptive(d.dur_ms)]);
        if (finiteNum(d.delta_d_ms, 0) !== 0) metrics.push(["+Δd", fmtSigned(d.delta_d_ms, " ms", 2)]);
        if (finiteNum(d.delta_g_ms, 0) !== 0) metrics.push(["+Δg", fmtSigned(d.delta_g_ms, " ms", 2)]);
        if (finiteNum(d.evidence_ms, 0) > 0) metrics.push(["Evidence", fmtDurAdaptive(d.evidence_ms)]);
      }

      const btnJump = el("button", { class: "mg-caliper-btn", text: "跳转泳道精查 ↗", title: "切回泳道并定位至峰值/最慢窗口，自动高亮所属 L1 类别" });
      btnJump.addEventListener("click", () => jumpFromGraphSelection(sel));
      const btnProbe = el("button", { class: "mg-copy-btn", text: "复制 RSI Probe", title: "复制该节点/边的 profiler_rsi query 探针命令" });
      btnProbe.addEventListener("click", () => {
        copyToClipboard(buildGraphSelectionProbe(sel), btnProbe, onToast, "已复制节点/边 RSI Probe 命令");
      });
      const irJsonPre = el("pre", { class: "mg-ir-json", hidden: "" });
      irJsonPre.hidden = true;
      const btnIrJson = el("button", { class: "mg-copy-btn", text: "IR JSON", title: "展开/收起当前对象的底层 Execution Graph IR 结构 JSON" });
      btnIrJson.addEventListener("click", () => {
        const nextHidden = !irJsonPre.hidden;
        irJsonPre.hidden = nextHidden;
        btnIrJson.classList.toggle("active", !nextHidden);
        if (!nextHidden && !irJsonPre.textContent) {
          const edgesAll = mg.edges || [];
          const snap = sel.kind === "node"
            ? {
                ir_layer: "OperationIR (folded OpNode) -> KernelIR",
                node: d,
                in_edges: edgesAll.filter((e) => e.dst === d.id),
                out_edges: edgesAll.filter((e) => e.src === d.id),
              }
            : (sel.kind === "edge"
              ? { ir_layer: "OperationIR Edge", edge: d }
              : { ir_layer: "OperationIR Raw OpNode Instance (Root-Cause / CP)", op_node: d });
          irJsonPre.textContent = JSON.stringify(snap, null, 2);
        }
      });
      const btnClr = el("button", { class: "mg-caliper-clr", text: "×", title: "清除选中" });
      btnClr.addEventListener("click", () => {
        graphSelected = null;
        renderGraphView();
      });

      const headRow = el("div", { class: "mg-insp-head" }, [
        el("span", { class: "mg-insp-badge", style: `background:${badgeBg};color:${badgeFg}`, text: badgeTxt }),
        el("span", { class: "mg-insp-sym", title: titleTxt, text: titleTxt }),
        btnJump,
        btnProbe,
        btnIrJson,
        btnClr,
      ]);
      graphInspector.appendChild(headRow);

      const gridRow = el("div", { class: "mg-insp-grid" });
      for (const [k, v] of metrics) {
        gridRow.appendChild(el("span", null, [`${k}: `, el("b", { text: String(v) })]));
      }
      graphInspector.appendChild(gridRow);

      // Live Graph What-If Speedup Slider (0.2x - 1.0x, step 0.05x)
      const slider = el("input", {
        type: "range",
        class: "mg-whatif-slider",
        min: "0.2",
        max: "1.0",
        step: "0.05",
        value: String(graphWhatIfScale),
        "aria-label": "What-If speedup scale slider",
      });
      slider.value = String(graphWhatIfScale);
      const scaleReadout = el("span", { class: "mg-insp-chip" });
      const impactReadout = el("span");

      function updateWhatIfReadout() {
        const sc = Math.max(0.2, Math.min(1.0, finiteNum(slider.value, 0.5)));
        graphWhatIfScale = sc;
        const spd = 1 / sc;
        scaleReadout.textContent = `耗时缩放 ${sc.toFixed(2)}× (${spd.toFixed(2)}× 加速)`;
        if (effectiveCpMs <= 0.001) {
          impactReadout.className = "mg-whatif-warn";
          impactReadout.textContent = "⚠ 非关键路径节点：单独加速不缩短整步 (CP = 0.0 ms · Δstep = 0.0 ms)";
        } else {
          const savedMs = (1 - sc) * effectiveCpMs;
          const relPct = (100 * savedMs) / stepMs;
          impactReadout.className = "mg-whatif-gain";
          impactReadout.textContent = `关键路径上界收益: Δstep ≈ -${savedMs.toFixed(1)} ms (-${relPct.toFixed(2)}% of ${fmtDurAdaptive(stepMs)})`;
        }
      }
      slider.addEventListener("input", updateWhatIfReadout);
      updateWhatIfReadout();

      const wiRow = el("div", { class: "mg-whatif-bar" }, [
        el("span", { style: "font-weight:600", text: "What-If 加速推演" }),
        slider,
        scaleReadout,
        impactReadout,
      ]);
      graphInspector.appendChild(wiRow);

      // Two-Layer Execution Graph IR Inspector: OperationIR adjacency walk + OperationIR(1):KernelIR(N) breakdown
      const irPanel = el("div", { class: "mg-ir-panel" });
      const nodeMap = new Map((mg.nodes || []).map((n) => [n.id, n]));
      const allEdges = mg.edges || [];

      const mkHopBtn = (targetNode, prefix, edgeTag, edgeKind) => {
        const cls = "mg-ir-hop" + (edgeKind === "collective" ? " coll" : (edgeKind === "sync_dma" ? " sync" : ""));
        const txt = `${prefix}${truncateSvgText(targetNode ? targetNode.label : "?", 18)}${edgeTag ? ` · ${edgeTag}` : ""}`;
        const btn = el("button", { class: cls, text: txt, title: targetNode ? `沿 IR 边跳转至 ${targetNode.id} (${targetNode.label})` : txt });
        if (targetNode) {
          btn.addEventListener("click", () => {
            graphSelected = { kind: "node", data: targetNode };
            renderGraphView();
          });
        }
        return btn;
      };

      const edgeShortTag = (e) => {
        if (e.kind === "collective") {
          const pg = shortPgLabel(e.pg);
          return `${pg} w${fmtNum(e.wait_ms, 0)}/c${fmtNum(e.body_ms, 0)}ms`;
        }
        if (e.kind === "sync_dma") return `sync ${fmtNum(e.blocked_ms, 1)}ms`;
        return e.on_cp ? `stream(P) ×${e.count || 1}` : `stream ×${e.count || 1}`;
      };

      if (sel.kind === "node") {
        const inEdges = allEdges.filter((e) => e.dst === d.id);
        const outEdges = allEdges.filter((e) => e.src === d.id);
        const irm = d.ir_meta || {};

        // 1. OperationIR coordinates & adjacency walk
        const adjSec = el("div", { class: "mg-ir-sec" });
        const coordChips = [
          el("span", { class: "mg-ir-title", text: "OperationIR 邻接与坐标" }),
          el("span", { class: "mg-insp-chip", text: `id=${d.id}` }),
        ];
        if (irm.op_nodes != null) coordChips.push(el("span", { class: "mg-insp-chip", text: `OpNodes=${Number(irm.op_nodes).toLocaleString()}` }));
        if (irm.kernels != null) coordChips.push(el("span", { class: "mg-insp-chip", text: `Kernels=${Number(irm.kernels).toLocaleString()}` }));
        if (Array.isArray(irm.streams) && irm.streams.length) {
          coordChips.push(el("span", { class: "mg-insp-chip", text: `Streams=[${irm.streams.join(",")}]` }));
        }
        if (irm.layers > 0) coordChips.push(el("span", { class: "mg-insp-chip", text: `Layers=${irm.layers}` }));
        if (irm.mbs > 0) coordChips.push(el("span", { class: "mg-insp-chip", text: `MBs=${irm.mbs}` }));
        adjSec.appendChild(el("div", { class: "mg-ir-head" }, coordChips));

        const flowRow = el("div", { class: "mg-ir-flow" });
        const inGrp = el("div", { class: "mg-ir-group" }, [
          el("span", { class: "mg-ir-lbl", text: `上游 In (${inEdges.length})` }),
        ]);
        if (!inEdges.length) {
          inGrp.appendChild(el("span", { class: "mg-ir-none", text: "起点（无前驱边）" }));
        } else {
          for (const e of inEdges.slice(0, 4)) {
            inGrp.appendChild(mkHopBtn(nodeMap.get(e.src), "← ", edgeShortTag(e), e.kind));
          }
        }
        const curPill = el("span", { class: "mg-ir-cur", text: truncateSvgText(d.label || d.id, 20) });
        const outGrp = el("div", { class: "mg-ir-group" }, [
          el("span", { class: "mg-ir-lbl", text: `下游 Out (${outEdges.length})` }),
        ]);
        if (!outEdges.length) {
          outGrp.appendChild(el("span", { class: "mg-ir-none", text: "终点（无后继边）" }));
        } else {
          for (const e of outEdges.slice(0, 4)) {
            outGrp.appendChild(mkHopBtn(nodeMap.get(e.dst), "", `${edgeShortTag(e)} →`, e.kind));
          }
        }
        flowRow.append(inGrp, curPill, outGrp);
        adjSec.appendChild(flowRow);
        irPanel.appendChild(adjSec);

        // 2. OperationIR (1) : KernelIR (N) constituent breakdown
        let kList = Array.isArray(d.kernels) && d.kernels.length ? d.kernels : null;
        let kApprox = false;
        if (!kList) {
          const hsList = (obs.kernel_hotspots && obs.kernel_hotspots.hotspots) || [];
          const l1k = l1KeyFromLegacy(d.l1 || d.kind);
          const matched = hsList.filter((h) => {
            if (d.top_raw_name && h.name === d.top_raw_name) return true;
            return l1KeyFromLegacy(h.category) === l1k;
          }).slice(0, 4);
          if (matched.length) {
            kApprox = true;
            const totM = matched.reduce((a, h) => a + finiteNum(h.per_rank_ms, 0), 0) || 1;
            kList = matched.map((h) => ({
              name: h.name,
              ms_rk: finiteNum(h.per_rank_ms, 0),
              pct: (100 * finiteNum(h.per_rank_ms, 0)) / totM,
              calls_rk: Math.round(finiteNum(h.count, 0) / Math.max(1, finiteNum(h.active_ranks, ranks.length))),
              mean_us: finiteNum(h.mean_us, 0),
            }));
          }
        }
        if (kList && kList.length) {
          const kSec = el("div", { class: "mg-ir-sec" });
          kSec.appendChild(
            el("div", { class: "mg-ir-head" }, [
              el("span", { class: "mg-ir-title", text: `KernelIR 下挂核构成 (1 OpNode : ${kList.length}${irm.kernels ? ` / ${Number(irm.kernels).toLocaleString()} calls` : ""} Kernels)` }),
              ...(kApprox ? [el("span", { class: "mg-ir-none", text: "旧缓存近似归因（重新 ingest 后按阶段精确拆解）" })] : []),
            ])
          );
          const l1Col = l1Color(d.l1 || d.kind, nsDark);
          const kt = el("table", { class: "mg-ir-tbl" });
          kt.appendChild(
            el("thead", null, [
              el("tr", null, [
                el("th", { text: "KernelIR 核符号" }),
                el("th", { class: "num", text: "节点内占比" }),
                el("th", { class: "num", text: "ms/rk" }),
                el("th", { class: "num", text: "Calls/rk" }),
                el("th", { class: "num", text: "Avg µs" }),
              ]),
            ])
          );
          const kb = el("tbody");
          for (const k of kList) {
            const pctVal = Math.max(0, Math.min(100, finiteNum(k.pct, 0)));
            const barWrap = el("span", { class: "mg-ir-bar-wrap" }, [
              el("span", { class: "mg-ir-bar-fill", style: `width:${pctVal.toFixed(1)}%;background:${l1Col}` }),
            ]);
            kb.appendChild(
              el("tr", null, [
                el("td", { class: "mg-ir-knm", title: k.name, text: truncateSvgText(k.name, 48) }),
                el("td", { class: "num" }, [barWrap, ` ${pctVal.toFixed(1)}%`]),
                el("td", { class: "num", text: fmtNum(k.ms_rk, 2) }),
                el("td", { class: "num", text: String(k.calls_rk != null ? k.calls_rk : "—") }),
                el("td", { class: "num", text: fmtNum(k.mean_us, 1) }),
              ])
            );
          }
          kt.appendChild(kb);
          kSec.appendChild(kt);
          irPanel.appendChild(kSec);
        }
      } else if (sel.kind === "edge") {
        const adjSec = el("div", { class: "mg-ir-sec" });
        adjSec.appendChild(
          el("div", { class: "mg-ir-head" }, [
            el("span", { class: "mg-ir-title", text: "OperationIR 依赖边端点" }),
            el("span", { class: "mg-insp-chip", text: `kind=${d.kind}` }),
            ...(d.is_back_edge ? [el("span", { class: "mg-insp-chip", text: "back_edge (loop)" })] : []),
          ])
        );
        const flowRow = el("div", { class: "mg-ir-flow" }, [
          mkHopBtn(nodeMap.get(d.src), "源节点: ", "", d.kind),
          el("span", { class: "mg-ir-cur", text: `── ${edgeShortTag(d)} ──▶` }),
          mkHopBtn(nodeMap.get(d.dst), "目标节点: ", "", d.kind),
        ]);
        adjSec.appendChild(flowRow);
        irPanel.appendChild(adjSec);
      } else if (sel.kind === "cc_node") {
        const cc = mg.causal_chain || {};
        const ccMap = new Map((cc.nodes || []).map((n) => [n.id, n]));
        const ccEdges = cc.edges || [];
        const ccIn = ccEdges.filter((e) => e.dst === d.id);
        const ccOut = ccEdges.filter((e) => e.src === d.id);
        const adjSec = el("div", { class: "mg-ir-sec" });
        adjSec.appendChild(
          el("div", { class: "mg-ir-head" }, [
            el("span", { class: "mg-ir-title", text: "OperationIR 原始 OpNode 因果链" }),
            el("span", { class: "mg-insp-chip", text: `raw_node_id=${d.raw_node_id || d.id}` }),
          ])
        );
        const mkCcHop = (targetCc, prefix) => {
          const btn = el("button", {
            class: "mg-ir-hop" + (targetCc && targetCc.role === "root_cause" ? " coll" : ""),
            text: `${prefix}R${targetCc ? targetCc.rank : "?"} ${truncateSvgText(targetCc ? targetCc.label : "?", 20)}`,
          });
          if (targetCc) {
            btn.addEventListener("click", () => {
              graphSelected = { kind: "cc_node", data: targetCc };
              renderGraphView();
            });
          }
          return btn;
        };
        const flowRow = el("div", { class: "mg-ir-flow" });
        const inGrp = el("div", { class: "mg-ir-group" }, [el("span", { class: "mg-ir-lbl", text: `前驱 (${ccIn.length})` })]);
        if (!ccIn.length) inGrp.appendChild(el("span", { class: "mg-ir-none", text: "链起点" }));
        else ccIn.forEach((e) => inGrp.appendChild(mkCcHop(ccMap.get(e.src), "← ")));
        const outGrp = el("div", { class: "mg-ir-group" }, [el("span", { class: "mg-ir-lbl", text: `后继 (${ccOut.length})` })]);
        if (!ccOut.length) outGrp.appendChild(el("span", { class: "mg-ir-none", text: "链终点" }));
        else ccOut.forEach((e) => outGrp.appendChild(mkCcHop(ccMap.get(e.dst), "→ ")));
        flowRow.append(inGrp, el("span", { class: "mg-ir-cur", text: `R${d.rank} · ${truncateSvgText(d.label || d.op, 18)}` }), outGrp);
        adjSec.appendChild(flowRow);
        irPanel.appendChild(adjSec);
      }

      if (irPanel.children.length) graphInspector.appendChild(irPanel);
      graphInspector.appendChild(irJsonPre);
    }

    function renderDagSvg(mg, p, tk) {
      const markerPrefix = `mgm${++MG_SVG_MARKER_SEQ}`;
      const allNodes = Array.isArray(mg.nodes) ? mg.nodes : [];
      const edges = Array.isArray(mg.edges) ? mg.edges : [];
      let phases = Array.isArray(mg.phases) && mg.phases.length ? mg.phases.slice() : [];
      const knownPh = new Set(phases.map((ph) => ph.key));
      for (const n of allNodes) {
        const pk = n.phase || "step";
        if (!knownPh.has(pk)) {
          knownPh.add(pk);
          phases.push({ key: pk, label: MG_PHASE_LABELS[pk] || pk, dur_ms: 0, pct_of_step: 0, on_cp_ms: 0 });
        }
      }
      if (!phases.length) {
        phases = [{ key: "step", label: "Step", dur_ms: spanMs, pct_of_step: 100, on_cp_ms: 0 }];
      }

      // Map each node into one of 3 clean semantic swimlane bands (isomorphic to Nsight timeline)
      const bandOf = (n) => {
        if (n.kind === "comm") return "comm";
        if (n.kind === "dma" || n.kind === "sync") return "dma";
        return "compute";
      };

      // Nodes directly referenced by a bottleneck edge (collective/sync_dma) or selected stay unfolded
      const protectedIds = new Set();
      if (graphSelected && graphSelected.kind === "node" && graphSelected.data) {
        protectedIds.add(graphSelected.data.id);
      } else if (graphSelected && graphSelected.kind === "edge" && graphSelected.data) {
        protectedIds.add(graphSelected.data.src);
        protectedIds.add(graphSelected.data.dst);
      }
      for (const e of edges) {
        if (e.kind === "collective" || e.kind === "sync_dma") {
          protectedIds.add(e.src);
          protectedIds.add(e.dst);
        }
      }

      const BAND_DEFS = [
        { key: "compute", label: "COMPUTE", sub: "CUDA 算子", accent: p.nvGreen },
        { key: "comm", label: "COLLECTIVE", sub: "NCCL 通信", accent: p.commBody },
        { key: "dma", label: "DMA · SYNC", sub: "搬运 / 阻断", accent: p.dmaH2d || p.barrierCol },
      ];
      const activeBands = BAND_DEFS.filter((b) => allNodes.some((n) => bandOf(n) === b.key));
      if (!activeBands.length) activeBands.push(BAND_DEFS[0]);

      // Group nodes into (phase, band) cells, folding tiny <1.2% non-root/unprotected noise unless expanded
      const cellVisible = {}; // `${phKey}|${bandKey}` -> Node[]
      const cellHidden = {};  // `${phKey}|${bandKey}` -> Node[]
      const visibleNodeSet = new Set();
      let maxNodeMs = 1;
      for (const n of allNodes) {
        const ms = finiteNum(n.per_rank_ms, 0);
        if (ms > maxNodeMs) maxNodeMs = ms;
      }

      for (const ph of phases) {
        for (const bd of activeBands) {
          const ck = `${ph.key}|${bd.key}`;
          const list = allNodes
            .filter((n) => (n.phase || "step") === ph.key && bandOf(n) === bd.key)
            .sort((a, b) =>
              (Number(Boolean(b.is_root_cause)) - Number(Boolean(a.is_root_cause))) ||
              (finiteNum(b.per_rank_ms, 0) - finiteNum(a.per_rank_ms, 0)) ||
              (finiteNum(b.cp_ms, 0) - finiteNum(a.cp_ms, 0)) ||
              String(a.id).localeCompare(String(b.id))
            );
          const vis = [];
          const hid = [];
          for (const n of list) {
            const pct = finiteNum(n.pct_of_step, 0);
            const cpPct = finiteNum(n.cp_share_pct, 0);
            const isSmall = bd.key !== "comm" && pct < 2.0 && cpPct < 2.0 && !n.is_root_cause;
            const overCap = bd.key === "compute" && vis.length >= 5 && pct < 3.0 && !n.is_root_cause;
            const isMinor = !graphShowMinor && (isSmall || overCap) && !(graphSelected && graphSelected.kind === "node" && graphSelected.data && graphSelected.data.id === n.id);
            if (isMinor && list.length > 1) {
              hid.push(n);
            } else {
              vis.push(n);
              visibleNodeSet.add(n.id);
            }
          }
          // Guarantee at least 1 visible node if cell had items
          if (!vis.length && hid.length) {
            const first = hid.shift();
            vis.push(first);
            visibleNodeSet.add(first.id);
          }
          cellVisible[ck] = vis;
          cellHidden[ck] = hid;
        }
      }

      // 1-screen responsive matrix geometry (fits ~1200px cleanly with zero horizontal scroll!)
      const PAD_L = 12;
      const PAD_R = 16;
      const PAD_TOP = 10;
      const GUTTER_W = 86;
      const PHASE_HDR_H = 40;
      const PHASE_GAP = 30; // generous gutter for clean vertical/inter-phase routing
      const nPhases = phases.length;
      const COL_W = nPhases <= 2 ? 320 : (nPhases === 3 ? 286 : 244);
      const CELL_PAD_X = 10;
      const CELL_PAD_Y = 8;
      const NODE_W = COL_W - CELL_PAD_X * 2;
      const NODE_H = 46;
      const ROW_GAP = 6;
      const FOLD_PILL_H = 20;
      const BAND_GAP = 8;

      // Compute uniform band heights across all phase columns
      const bandLayouts = [];
      let curY = PAD_TOP + PHASE_HDR_H + 8;
      for (const bd of activeBands) {
        let maxH = NODE_H + CELL_PAD_Y * 2;
        for (const ph of phases) {
          const ck = `${ph.key}|${bd.key}`;
          const vis = cellVisible[ck] || [];
          const hid = cellHidden[ck] || [];
          const cardsH = vis.length ? (vis.length * NODE_H + (vis.length - 1) * ROW_GAP) : 28;
          const foldH = hid.length ? (ROW_GAP + FOLD_PILL_H) : 0;
          maxH = Math.max(maxH, CELL_PAD_Y * 2 + cardsH + foldH);
        }
        bandLayouts.push({ band: bd, y: curY, h: maxH });
        curY += maxH + BAND_GAP;
      }
      const matrixBot = curY - BAND_GAP;

      // Phase x-coordinates + node placements
      const phaseLayouts = [];
      const nodePos = {};
      let curX = PAD_L + GUTTER_W + 8;
      for (let pi = 0; pi < phases.length; pi++) {
        const ph = phases[pi];
        const phNodeCount = allNodes.filter((n) => (n.phase || "step") === ph.key).length;
        phaseLayouts.push({ phase: ph, x: curX, w: COL_W, nodeCount: phNodeCount, idx: pi });
        for (let bi = 0; bi < bandLayouts.length; bi++) {
          const bl = bandLayouts[bi];
          const ck = `${ph.key}|${bl.band.key}`;
          const vis = cellVisible[ck] || [];
          for (let ri = 0; ri < vis.length; ri++) {
            const n = vis[ri];
            const nx = curX + CELL_PAD_X;
            const ny = bl.y + CELL_PAD_Y + ri * (NODE_H + ROW_GAP);
            nodePos[n.id] = {
              node: n,
              x: nx,
              y: ny,
              w: NODE_W,
              h: NODE_H,
              cx: nx + NODE_W / 2,
              cy: ny + NODE_H / 2,
              phaseIdx: pi,
              bandIdx: bi,
              rowIdx: ri,
              colRight: curX + COL_W,
              colLeft: curX,
            };
          }
        }
        curX += COL_W + PHASE_GAP;
      }

      // Filter & classify edges among visible nodes
      const validEdges = [];
      let bottomTrackCount = 0;
      const rightArcCountByPhase = {};
      for (let i = 0; i < edges.length; i++) {
        const e = edges[i];
        const sp = nodePos[e.src];
        const dp = nodePos[e.dst];
        if (!sp || !dp || e.src === e.dst) continue;
        const isBottleneck = e.kind === "collective" || e.kind === "sync_dma";
        const isCrossPhaseJump = Math.abs(dp.phaseIdx - sp.phaseIdx) >= 2;
        const isBack = Boolean(e.is_back_edge) || dp.phaseIdx < sp.phaseIdx;
        let routeKind = "forward";
        let trackIdx = 0;
        if (isBack || isCrossPhaseJump) {
          routeKind = "bottom";
          if (isBottleneck || graphShowAllEdges) {
            trackIdx = bottomTrackCount++;
          }
        } else if (dp.phaseIdx === sp.phaseIdx) {
          routeKind = "same_phase";
          if (isBottleneck || graphShowAllEdges) {
            const rk = sp.phaseIdx;
            trackIdx = rightArcCountByPhase[rk] || 0;
            rightArcCountByPhase[rk] = trackIdx + 1;
          }
        }
        validEdges.push({ edge: e, sp, dp, isBottleneck, isBack, routeKind, trackIdx, idx: i });
      }

      const extraBottom = bottomTrackCount > 0 ? (28 + Math.min(bottomTrackCount, 5) * 16) : 18;
      const svgW = Math.max(760, curX - PHASE_GAP + PAD_R + 12);
      const svgH = Math.max(260, matrixBot + extraBottom);

      const svg = svgEl("svg", {
        class: "mg-dag-svg" + (graphShowAllEdges ? " mg-dag-show-all-edges" : ""),
        viewBox: `0 0 ${svgW} ${svgH}`,
        width: svgW,
        height: svgH,
        role: "img",
        "aria-label": "Execution Graph Folded Execution Flow IR Matrix",
      });

      // Marker defs
      const defs = svgEl("defs");
      function addMarker(id, fill) {
        defs.appendChild(svgEl("marker", {
          id,
          viewBox: "0 0 10 10",
          refX: "8.5",
          refY: "5",
          markerWidth: "5.5",
          markerHeight: "5.5",
          orient: "auto-start-reverse",
        }, [svgEl("path", { d: "M 0 1.2 L 9 5 L 0 8.8 z", fill })]));
      }
      addMarker(`${markerPrefix}-neu`, p.treeLine);
      addMarker(`${markerPrefix}-cp`, p.nvGreen);
      addMarker(`${markerPrefix}-coll`, p.commBody);
      addMarker(`${markerPrefix}-wait`, p.commWait);
      addMarker(`${markerPrefix}-sync`, p.barrierCol);
      addMarker(`${markerPrefix}-back`, p.ink3);
      svg.appendChild(defs);

      // Background
      svg.appendChild(svgEl("rect", { x: 0, y: 0, width: svgW, height: svgH, fill: p.bg }));

      // 1. Horizontal Semantic Swimlane Band Backgrounds + Left Gutter Labels
      const gBands = svgEl("g", { class: "mg-dag-bands" });
      for (let bi = 0; bi < bandLayouts.length; bi++) {
        const bl = bandLayouts[bi];
        const bd = bl.band;
        // Full-width subtle band row
        gBands.appendChild(svgEl("rect", {
          x: PAD_L,
          y: bl.y,
          width: svgW - PAD_L - PAD_R,
          height: bl.h,
          rx: 3,
          fill: bi % 2 === 0 ? p.laneBgA : p.laneBgB,
          stroke: p.grid,
          "stroke-width": 1,
        }));
        // Left semantic band header block
        gBands.appendChild(svgEl("rect", {
          x: PAD_L,
          y: bl.y,
          width: GUTTER_W,
          height: bl.h,
          rx: 3,
          fill: p.gutterBg,
        }));
        gBands.appendChild(svgEl("rect", {
          x: PAD_L,
          y: bl.y + 6,
          width: 3,
          height: Math.max(12, bl.h - 12),
          rx: 1.5,
          fill: bd.accent,
        }));
        gBands.appendChild(svgEl("text", {
          x: PAD_L + 10,
          y: bl.y + bl.h / 2 - 4,
          fill: p.ink,
          "font-family": tk.mono,
          "font-size": "9.5",
          "font-weight": "700",
          "letter-spacing": "0.03em",
          text: bd.label,
        }));
        gBands.appendChild(svgEl("text", {
          x: PAD_L + 10,
          y: bl.y + bl.h / 2 + 10,
          fill: p.ink3,
          "font-family": tk.sans,
          "font-size": "9.5",
          text: bd.sub,
        }));
      }
      svg.appendChild(gBands);

      // 2. Vertical Phase Columns + Flow Chevrons (Forward -> Backward -> GradSync -> Optimizer)
      const gPhases = svgEl("g", { class: "mg-dag-phases" });
      for (let i = 0; i < phaseLayouts.length; i++) {
        const pl = phaseLayouts[i];
        const ph = pl.phase;
        // Phase header card
        gPhases.appendChild(svgEl("rect", {
          x: pl.x,
          y: PAD_TOP,
          width: pl.w,
          height: PHASE_HDR_H,
          rx: 3,
          fill: p.gutterBg,
          stroke: p.border,
          "stroke-width": 1,
        }));
        // Phase share mini bar along bottom of header
        const phPct = Math.max(0, Math.min(100, finiteNum(ph.pct_of_step, 0)));
        if (phPct > 0.5) {
          gPhases.appendChild(svgEl("rect", {
            x: pl.x + 1,
            y: PAD_TOP + PHASE_HDR_H - 3,
            width: Math.max(4, ((pl.w - 2) * phPct) / 100),
            height: 2.5,
            rx: 1,
            fill: phPct >= 40 ? p.nvGreen : p.ink3,
          }));
        }
        gPhases.appendChild(svgEl("text", {
          x: pl.x + 10,
          y: PAD_TOP + 16,
          fill: p.ink,
          "font-family": tk.sans,
          "font-size": "11.5",
          "font-weight": "700",
          text: String(ph.label || MG_PHASE_LABELS[ph.key] || ph.key).toUpperCase(),
        }));
        const durTxt = finiteNum(ph.dur_ms, 0) > 0
          ? `${fmtDurAdaptive(ph.dur_ms)} (${fmtNum(phPct, 1)}%)`
          : `${pl.nodeCount} nodes`;
        gPhases.appendChild(svgEl("text", {
          x: pl.x + pl.w - 10,
          y: PAD_TOP + 16,
          "text-anchor": "end",
          fill: p.ink2,
          "font-family": tk.mono,
          "font-size": "10",
          "font-weight": "600",
          text: durTxt,
        }));
        const cpPhMs = finiteNum(ph.on_cp_ms, 0);
        gPhases.appendChild(svgEl("text", {
          x: pl.x + 10,
          y: PAD_TOP + 31,
          fill: p.ink3,
          "font-family": tk.mono,
          "font-size": "9",
          text: cpPhMs > 0 ? `CP ${fmtDurAdaptive(cpPhMs)} · ${pl.nodeCount} IR 块` : `${pl.nodeCount} IR 块`,
        }));

        // Subtle column divider + bold directional chevron between consecutive phases
        if (i < phaseLayouts.length - 1) {
          const midX = pl.x + pl.w + PHASE_GAP / 2;
          const midHdrY = PAD_TOP + PHASE_HDR_H / 2;
          gPhases.appendChild(svgEl("line", {
            x1: midX,
            y1: PAD_TOP + PHASE_HDR_H + 8,
            x2: midX,
            y2: matrixBot,
            stroke: p.grid,
            "stroke-width": 1,
            "stroke-dasharray": "3,4",
          }));
          // Macro step flow arrow in header gutter
          gPhases.appendChild(svgEl("path", {
            d: `M ${pl.x + pl.w + 5} ${midHdrY} L ${pl.x + pl.w + PHASE_GAP - 7} ${midHdrY}`,
            fill: "none",
            stroke: p.nvGreen,
            "stroke-width": 1.8,
            "marker-end": `url(#${markerPrefix}-cp)`,
            opacity: "0.75",
          }));
        }
      }
      svg.appendChild(gPhases);

      // Hover / selection highlighting handles BOTH bottleneck edges AND on-demand stream_order edges
      const nodeElems = new Map();
      const edgeElems = [];

      function applyFocusState(focusNodeId, focusEdgeRec) {
        if (!focusNodeId && !focusEdgeRec) {
          svg.classList.remove("mg-dag-hover-active");
          for (const elN of nodeElems.values()) elN.classList.remove("mg-dag-hi");
          for (const itE of edgeElems) itE.g.classList.remove("mg-dag-hi");
          return;
        }
        svg.classList.add("mg-dag-hover-active");
        const hiNodes = new Set();
        if (focusNodeId) hiNodes.add(focusNodeId);
        if (focusEdgeRec) {
          hiNodes.add(focusEdgeRec.src);
          hiNodes.add(focusEdgeRec.dst);
        }
        for (const itE of edgeElems) {
          const hit = focusEdgeRec
            ? (itE.edge === focusEdgeRec.edge)
            : (itE.src === focusNodeId || itE.dst === focusNodeId);
          itE.g.classList.toggle("mg-dag-hi", hit);
          if (hit) {
            hiNodes.add(itE.src);
            hiNodes.add(itE.dst);
          }
        }
        for (const [id, elN] of nodeElems.entries()) {
          elN.classList.toggle("mg-dag-hi", hiNodes.has(id));
        }
      }

      const restoreSelectionHighlight = () => {
        if (graphSelected && graphSelected.kind === "node" && graphSelected.data && nodeElems.has(graphSelected.data.id)) {
          applyFocusState(graphSelected.data.id, null);
        } else if (graphSelected && graphSelected.kind === "edge" && graphSelected.data) {
          const rec = edgeElems.find((it) => it.edge === graphSelected.data);
          if (rec) applyFocusState(null, rec);
          else applyFocusState(null, null);
        } else {
          applyFocusState(null, null);
        }
      };

      // 3. Edges layer (Bottleneck edges always crisp; stream_order hidden at rest unless toggled or node hovered/selected!)
      const gEdges = svgEl("g", { class: "mg-dag-edges" });
      const gEdgePills = svgEl("g", { class: "mg-dag-pills" });
      const placedPills = [];

      for (const ve of validEdges) {
        const { edge: e, sp, dp, isBottleneck, isBack, routeKind, trackIdx } = ve;
        const isColl = e.kind === "collective";
        const isSync = e.kind === "sync_dma";
        const waitMs = finiteNum(e.wait_ms, 0);
        const bodyMs = finiteNum(e.body_ms, 0);
        const isSelected = Boolean(graphSelected && graphSelected.kind === "edge" && graphSelected.data === e);

        let stroke = e.on_cp ? p.nvGreen : p.treeLine;
        let strokeW = isBottleneck ? 2.1 : 1.3;
        let dash = null;
        let marker = e.on_cp ? `url(#${markerPrefix}-cp)` : `url(#${markerPrefix}-neu)`;
        let baseOp = isBottleneck ? 0.92 : (graphShowAllEdges ? 0.45 : 0);

        if (isColl) {
          const waitDom = waitMs > bodyMs && waitMs > 0;
          stroke = waitDom ? p.commWait : p.commBody;
          marker = `url(#${markerPrefix}-${waitDom ? "wait" : "coll"})`;
        } else if (isSync) {
          stroke = p.barrierCol;
          strokeW = 1.9;
          dash = "5,3";
          marker = `url(#${markerPrefix}-sync)`;
        } else if (isBack) {
          dash = "3,3";
          stroke = p.ink3;
          marker = `url(#${markerPrefix}-back)`;
        }
        if (isSelected) {
          stroke = p.nvGreen;
          strokeW = 2.6;
          marker = `url(#${markerPrefix}-cp)`;
          baseOp = 1;
        }

        // Clean geometry: route bottleneck/same-phase arcs via column margin so they never clutter card centers
        let dPath = "";
        let midX = (sp.cx + dp.cx) / 2;
        let midY = (sp.cy + dp.cy) / 2;

        if (routeKind === "bottom") {
          const tSlot = trackIdx % 5;
          const trackY = matrixBot + 16 + tSlot * 15;
          const x1 = sp.cx;
          const y1 = sp.y + sp.h;
          const x2 = dp.cx;
          const y2 = dp.y + dp.h;
          dPath = `M ${x1} ${y1} L ${x1} ${trackY - 6} Q ${x1} ${trackY} ${x1 + (x2 > x1 ? 6 : -6)} ${trackY} L ${x2 + (x2 > x1 ? -6 : 6)} ${trackY} Q ${x2} ${trackY} ${x2} ${trackY - 6} L ${x2} ${y2}`;
          midX = (x1 + x2) / 2;
          midY = trackY;
        } else if (routeKind === "same_phase") {
          // Route neatly along the right gutter of the phase column
          const sideX = sp.colRight + 6 + (trackIdx % 3) * 7;
          const x1 = sp.x + sp.w;
          const y1 = sp.cy;
          const x2 = dp.x + dp.w;
          const y2 = dp.cy;
          dPath = `M ${x1} ${y1} C ${sideX + 12} ${y1}, ${sideX + 12} ${y2}, ${x2} ${y2}`;
          midX = sideX + 5;
          midY = (y1 + y2) / 2;
        } else {
          // Adjacent phase left -> right cubic Bezier through inter-phase gutter
          const x1 = sp.x + sp.w;
          const y1 = sp.cy;
          const x2 = dp.x;
          const y2 = dp.cy;
          const gx = (x1 + x2) / 2;
          dPath = `M ${x1} ${y1} C ${gx} ${y1}, ${gx} ${y2}, ${x2} ${y2}`;
          midX = gx;
          midY = (y1 + y2) / 2;
        }

        const edgeCls = "mg-dag-edge" +
          (isBottleneck ? " mg-dag-edge-clickable mg-dag-edge-key" : " mg-dag-edge-stream");
        const gE = svgEl("g", {
          class: edgeCls,
          opacity: String(baseOp),
        });
        gE.appendChild(svgEl("path", {
          d: dPath,
          fill: "none",
          stroke,
          "stroke-width": strokeW,
          "stroke-dasharray": dash,
          "marker-end": marker,
        }));
        if (isBottleneck || graphShowAllEdges) {
          gE.appendChild(svgEl("path", {
            d: dPath,
            fill: "none",
            stroke: "transparent",
            "stroke-width": "12",
            style: "cursor:pointer",
          }));
        }
        gEdges.appendChild(gE);

        const edgeRec = { g: gE, src: e.src, dst: e.dst, edge: e, isBottleneck };
        edgeElems.push(edgeRec);

        const edgeTipHtml = () => {
          const hdr = isColl
            ? `<b>Collective · ${esc(e.pg || shortPgLabel(e.pg))}</b>`
            : (isSync ? `<b>Sync / DMA 阻断边</b>` : `<b>Stream Order IR 边</b>`);
          let lines = `${hdr}<br>${esc(sp.node.label)} → ${esc(dp.node.label)}`;
          if (isColl) {
            lines += `<br>Wait w_p: <b>${fmtDurAdaptive(waitMs)}</b> · Body c_p: <b>${fmtDurAdaptive(bodyMs)}</b> · Exposed: <b>${fmtDurAdaptive(e.exposed_ms)}</b>`;
            if (e.straggler_rank != null) lines += `<br>Straggler: <b>Rank ${esc(e.straggler_rank)}</b>`;
          } else if (isSync && finiteNum(e.blocked_ms, 0) > 0) {
            lines += `<br>Blocked: <b>${fmtDurAdaptive(e.blocked_ms)}</b>`;
          }
          lines += `<br>Count: ${Math.round(finiteNum(e.count, 0)).toLocaleString()} · ${e.on_cp ? "<b style='color:#76b900'>On Critical Path P</b>" : "Off-CP"}`;
          return lines;
        };

        const bindEdgeInteractive = (targetEl) => {
          bindTip(targetEl, edgeTipHtml);
          targetEl.addEventListener("mouseenter", () => applyFocusState(null, edgeRec));
          targetEl.addEventListener("mouseleave", restoreSelectionHighlight);
          targetEl.addEventListener("click", (ev) => {
            if (ev && ev.stopPropagation) ev.stopPropagation();
            graphSelected = { kind: "edge", data: e };
            renderGraphView();
          });
        };
        if (isBottleneck || graphShowAllEdges) bindEdgeInteractive(gE);

        // Compact edge pill ONLY for high-value bottleneck edges with non-trivial wait/block (keeps canvas airy!)
        if (isBottleneck && (waitMs >= 30 || finiteNum(e.blocked_ms, 0) >= 20 || routeKind === "bottom")) {
          const pillTxt = isColl
            ? `${shortPgLabel(e.pg)} w${Math.round(waitMs)}ms`
            : `Sync ${Math.round(finiteNum(e.blocked_ms, 0))}ms`;
          const pw = Math.max(54, Math.round(pillTxt.length * 5.6 + 10));
          const ph = 15;
          let px = Math.max(PAD_L + GUTTER_W + pw / 2 + 4, Math.min(svgW - PAD_R - pw / 2, midX));
          let py = midY;
          for (let tries = 0; tries < 5; tries++) {
            const collide = placedPills.some((pp) => Math.abs(pp.x - px) < (pp.w + pw) * 0.52 && Math.abs(pp.y - py) < ph + 3);
            if (!collide) break;
            py += (tries % 2 === 0 ? 1 : -1) * (ph + 4) * Math.ceil((tries + 1) / 2);
          }
          py = Math.max(PAD_TOP + PHASE_HDR_H + 10, Math.min(svgH - 10, py));
          placedPills.push({ x: px, y: py, w: pw });

          const gPill = svgEl("g", {
            class: "mg-dag-edge mg-dag-edge-clickable mg-dag-edge-key",
            opacity: String(baseOp),
          });
          gPill.appendChild(svgEl("rect", {
            x: px - pw / 2,
            y: py - ph / 2,
            width: pw,
            height: ph,
            rx: 2,
            fill: nsDark ? "#13161d" : "#ffffff",
            stroke: isSelected ? p.nvGreen : stroke,
            "stroke-width": isSelected ? 1.5 : 1,
          }));
          gPill.appendChild(svgEl("text", {
            x: px,
            y: py + 3.2,
            "text-anchor": "middle",
            fill: stroke,
            "font-family": tk.mono,
            "font-size": "8.8",
            "font-weight": "700",
            text: pillTxt,
          }));
          gEdgePills.appendChild(gPill);
          edgeElems.push({ g: gPill, src: e.src, dst: e.dst, edge: e, isBottleneck });
          bindEdgeInteractive(gPill);
        }
      }
      svg.appendChild(gEdges);

      // 4. Nodes Layer — 3-tier visual weight + proportional time bar + clean 2-line typography
      const gNodes = svgEl("g", { class: "mg-dag-nodes" });
      for (const n of allNodes) {
        const pos = nodePos[n.id];
        if (!pos) continue;
        const l1k = l1KeyFromLegacy(n.l1 || n.kind);
        const accentCol = l1Color(l1k, nsDark);
        const isSelected = Boolean(graphSelected && graphSelected.kind === "node" && graphSelected.data && graphSelected.data.id === n.id);
        const cpShare = finiteNum(n.cp_share_pct, 0);
        const stepPct = finiteNum(n.pct_of_step, 0);
        const msVal = finiteNum(n.per_rank_ms, 0);
        const isHot = cpShare >= 10 || stepPct >= 10 || n.is_root_cause;
        const isMid = !isHot && (cpShare >= 2 || stepPct >= 2 || n.kind === "comm");
        const isCoreFocus = cpShare >= 5 || stepPct >= 5 || n.kind === "comm" || n.is_root_cause;
        const dimmed = graphOnlyCp && !isCoreFocus && !isSelected;

        const gN = svgEl("g", {
          class: "mg-dag-node",
          "data-node-id": String(n.id),
          opacity: dimmed ? "0.22" : (isHot || isMid ? "1" : "0.84"),
        });

        if (isSelected) {
          gN.appendChild(svgEl("rect", {
            x: pos.x - 2.5,
            y: pos.y - 2.5,
            width: pos.w + 5,
            height: pos.h + 5,
            rx: 4,
            fill: "none",
            stroke: p.nvGreen,
            "stroke-width": 1.6,
            opacity: "0.8",
          }));
        }

        // Tiered surface & stroke (stops 30/32 cards from all shouting green!)
        const cardFill = n.is_root_cause
          ? (nsDark ? "#1e1416" : "#fff7f7")
          : (isHot
            ? (nsDark ? "#151a14" : "#f9fcf5")
            : (nsDark ? "#131519" : "#ffffff"));
        const cardStroke = isSelected
          ? p.nvGreen
          : (n.is_root_cause
            ? p.commBody
            : (isHot ? p.nvGreen : p.border));
        const cardStrokeW = isSelected ? 2 : (isHot ? 1.5 : 1);

        gN.appendChild(svgEl("rect", {
          x: pos.x,
          y: pos.y,
          width: pos.w,
          height: pos.h,
          rx: 3,
          fill: cardFill,
          stroke: cardStroke,
          "stroke-width": cardStrokeW,
          "stroke-dasharray": (!isHot && !isMid && !n.is_on_cp) ? "3,2" : null,
        }));

        // Left L1 color accent bar
        gN.appendChild(svgEl("rect", {
          x: pos.x,
          y: pos.y,
          width: isHot ? 4 : 3,
          height: pos.h,
          rx: 1.5,
          fill: n.is_root_cause ? p.commBody : accentCol,
        }));

        // Bottom proportional duration meter (gives instant physical sense of 4040ms vs 75ms!)
        const barW = Math.max(3, Math.round(((pos.w - 14) * Math.min(1, msVal / maxNodeMs))));
        gN.appendChild(svgEl("rect", {
          x: pos.x + 9,
          y: pos.y + pos.h - 6,
          width: pos.w - 14,
          height: 3,
          rx: 1.5,
          fill: nsDark ? "rgba(255,255,255,0.06)" : "rgba(0,0,0,0.06)",
        }));
        gN.appendChild(svgEl("rect", {
          x: pos.x + 9,
          y: pos.y + pos.h - 6,
          width: barW,
          height: 3,
          rx: 1.5,
          fill: n.is_root_cause ? p.commBody : accentCol,
          opacity: isHot ? "0.95" : "0.7",
        }));

        // Line 1: Title (left) + bold ms/rk (right)
        const msTxt = fmtDurAdaptive(msVal);
        const rightReserve = n.is_root_cause ? 86 : 58;
        const maxTitleChars = Math.max(10, Math.floor((pos.w - 14 - rightReserve) / 6.6));
        gN.appendChild(svgEl("text", {
          x: pos.x + 10,
          y: pos.y + 15.5,
          fill: p.ink,
          "font-family": tk.sans,
          "font-size": isHot ? "11.2" : "10.8",
          "font-weight": isHot ? "700" : "600",
          text: truncateSvgText(n.label || n.id, maxTitleChars),
        }));

        if (n.is_root_cause) {
          const rcX = pos.x + pos.w - 58 - 34;
          gN.appendChild(svgEl("rect", {
            x: rcX,
            y: pos.y + 5.5,
            width: 32,
            height: 12.5,
            rx: 2,
            fill: hexToRgba(p.commBody, nsDark ? 0.24 : 0.13),
            stroke: p.commBody,
            "stroke-width": 0.8,
          }));
          gN.appendChild(svgEl("text", {
            x: rcX + 16,
            y: pos.y + 14.5,
            "text-anchor": "middle",
            fill: p.commBody,
            "font-family": tk.mono,
            "font-size": "7.8",
            "font-weight": "700",
            text: "ROOT",
          }));
        }

        gN.appendChild(svgEl("text", {
          x: pos.x + pos.w - 7,
          y: pos.y + 15.5,
          "text-anchor": "end",
          fill: isHot ? p.ink : p.ink2,
          "font-family": tk.mono,
          "font-size": "10.2",
          "font-weight": "700",
          text: msTxt,
        }));

        // Line 2: concise contextual metadata (left) + CP% / Skew (right)
        const callsRk = Math.round(finiteNum(n.calls_per_rank, 0));
        const irK = n.ir_meta && n.ir_meta.kernels ? Number(n.ir_meta.kernels) : 0;
        let subTxt = "";
        if (n.kind === "comm") {
          const ce = edges.find((e) => e.src === n.id && e.kind === "collective");
          if (ce && (finiteNum(ce.wait_ms, 0) > 0 || finiteNum(ce.body_ms, 0) > 0)) {
            subTxt = `w ${Math.round(finiteNum(ce.wait_ms, 0))} / c ${Math.round(finiteNum(ce.body_ms, 0))}ms`;
          } else {
            subTxt = shortPgLabel(n.pg || "NCCL") + (callsRk > 0 ? ` · ${callsRk}/rk` : "");
          }
        } else {
          const l1Label = (L1_PALETTE[l1k] && L1_PALETTE[l1k].en) || l1k;
          subTxt = callsRk > 0 ? `${l1Label} · ${callsRk.toLocaleString()}/rk` : (irK > 0 ? `${l1Label} · ${irK} ker` : l1Label);
        }
        gN.appendChild(svgEl("text", {
          x: pos.x + 10,
          y: pos.y + 31.5,
          fill: p.ink3,
          "font-family": tk.mono,
          "font-size": "9",
          text: truncateSvgText(subTxt, 21),
        }));

        const sk = finiteNum(n.skew, 1);
        const rightSub = n.is_on_cp
          ? (`CP ${cpShare.toFixed(1)}%` + (sk > 1.15 ? ` · ${sk.toFixed(1)}×` : ""))
          : "off-CP";
        gN.appendChild(svgEl("text", {
          x: pos.x + pos.w - 7,
          y: pos.y + 31.5,
          "text-anchor": "end",
          fill: sk > 1.15 ? p.barrierCol : (cpShare >= 5 ? p.nvGreen : p.ink3),
          "font-family": tk.mono,
          "font-size": "9",
          "font-weight": (cpShare >= 5 || sk > 1.15) ? "700" : "500",
          text: rightSub,
        }));

        bindTip(gN, () => {
          let html = `<b>${esc(n.label || n.id)}</b> · ${esc(MG_PHASE_LABELS[n.phase] || n.phase || "")}`;
          html += `<br>Per-Rank: <b>${fmtDurAdaptive(n.per_rank_ms)}</b> (${fmtNum(n.pct_of_step, 1)}% step)`;
          html += `<br>Critical Path: <b>${fmtDurAdaptive(n.cp_ms)}</b> (${fmtNum(n.cp_share_pct, 1)}% of |P|)`;
          html += `<br>Calls/rk: ${callsRk.toLocaleString()} · Skew: <b>${sk.toFixed(2)}×</b>`;
          if (n.ir_meta) html += `<br>IR: <b>${(n.ir_meta.op_nodes || 0).toLocaleString()}</b> OpNodes · <b>${(n.ir_meta.kernels || 0).toLocaleString()}</b> KernelIR`;
          if (n.pg) html += `<br>PG: ${esc(n.pg)}`;
          if (n.is_root_cause) html += `<br><b style="color:#d95353">Root Cause (+${fmtDurAdaptive(n.root_evidence_ms)})</b>`;
          if (n.top_raw_name) html += `<br>Top Kernel: <code>${esc(String(n.top_raw_name).slice(0, 76))}</code>`;
          html += `<br><span style="opacity:.75">悬停高亮全部上下游 IR 边 · 点击检视两层 IR &amp; What-If</span>`;
          return html;
        });

        gN.addEventListener("mouseenter", () => applyFocusState(n.id, null));
        gN.addEventListener("mouseleave", restoreSelectionHighlight);
        gN.addEventListener("click", (ev) => {
          if (ev && ev.stopPropagation) ev.stopPropagation();
          graphSelected = { kind: "node", data: n };
          renderGraphView();
        });

        gNodes.appendChild(gN);
        nodeElems.set(n.id, gN);
      }

      // Render "+N 次要算子" expandable pills for cells that folded tiny noise
      for (const pl of phaseLayouts) {
        for (const bl of bandLayouts) {
          const ck = `${pl.phase.key}|${bl.band.key}`;
          const vis = cellVisible[ck] || [];
          const hid = cellHidden[ck] || [];
          if (!hid.length) continue;
          const sumMs = hid.reduce((acc, x) => acc + finiteNum(x.per_rank_ms, 0), 0);
          const py = bl.y + CELL_PAD_Y + vis.length * (NODE_H + ROW_GAP);
          const px = pl.x + CELL_PAD_X;
          const gFold = svgEl("g", { class: "mg-dag-fold-pill", style: "cursor:pointer" });
          gFold.appendChild(svgEl("rect", {
            x: px,
            y: py,
            width: NODE_W,
            height: FOLD_PILL_H,
            rx: 3,
            fill: p.pillBg,
            stroke: p.border,
            "stroke-width": 0.9,
            "stroke-dasharray": "3,2",
          }));
          gFold.appendChild(svgEl("text", {
            x: px + NODE_W / 2,
            y: py + 13.5,
            "text-anchor": "middle",
            fill: p.ink2,
            "font-family": tk.mono,
            "font-size": "9",
            text: `+ ${hid.length} 次要算子 (${fmtDurAdaptive(sumMs)}) · 点击展开`,
          }));
          bindTip(gFold, () => `<b>已折叠 ${hid.length} 个次要算子（合计 ${fmtDurAdaptive(sumMs)}）</b><br>` +
            hid.map((x) => `· ${esc(x.label || x.id)} (${fmtDurAdaptive(x.per_rank_ms)})`).join("<br>"));
          gFold.addEventListener("click", (ev) => {
            if (ev && ev.stopPropagation) ev.stopPropagation();
            graphShowMinor = true;
            showMinorChk.checked = true;
            renderGraphView();
          });
          gNodes.appendChild(gFold);
        }
      }

      // Clicking blank background clears selection
      svg.addEventListener("click", () => {
        if (graphSelected) {
          graphSelected = null;
          renderGraphView();
        }
      });

      svg.appendChild(gNodes);
      svg.appendChild(gEdgePills);

      // Persist focus highlight when a node/edge is selected
      restoreSelectionHighlight();
      return svg;
    }

    function renderCausalChainSvg(mg, p, tk) {
      const markerPrefix = `mgc${++MG_SVG_MARKER_SEQ}`;
      const cc = mg.causal_chain || {};
      const ccNodes = Array.isArray(cc.nodes) ? cc.nodes : [];
      const ccEdges = Array.isArray(cc.edges) ? cc.edges : [];

      if (!ccNodes.length) {
        return el("div", { class: "hint", style: "padding:20px 14px", text: "当前 trace 无可用关键路径或因果链节点。" });
      }

      const nodeById = new Map(ccNodes.map((n) => [n.id, n]));
      const edgeList = ccEdges.length ? ccEdges : ccNodes.slice(0, -1).map((n, i) => ({
        src: n.id,
        dst: ccNodes[i + 1].id,
        kind: ccNodes[i + 1].role === "straggler_barrier" ? "collective" : "stream_order",
        wait_ms: 0,
        label: ccNodes[i + 1].role === "straggler_barrier" ? "collective wait w_p" : "stream_order",
      }));

      // Split into independent connected causal stories (1 story = 1 horizontal row!)
      const adj = new Map(ccNodes.map((n) => [n.id, new Set()]));
      const outMap = new Map(ccNodes.map((n) => [n.id, []]));
      const inDeg = new Map(ccNodes.map((n) => [n.id, 0]));
      for (const e of edgeList) {
        if (!nodeById.has(e.src) || !nodeById.has(e.dst) || e.src === e.dst) continue;
        adj.get(e.src).add(e.dst);
        adj.get(e.dst).add(e.src);
        outMap.get(e.src).push(e);
        inDeg.set(e.dst, (inDeg.get(e.dst) || 0) + 1);
      }

      const visited = new Set();
      const stories = [];
      for (const n of ccNodes) {
        if (visited.has(n.id)) continue;
        const compIds = [];
        const q = [n.id];
        visited.add(n.id);
        while (q.length) {
          const cur = q.shift();
          compIds.push(cur);
          for (const nb of adj.get(cur) || []) {
            if (!visited.has(nb)) {
              visited.add(nb);
              q.push(nb);
            }
          }
        }
        const compSet = new Set(compIds);
        const compNodes = compIds.map((id) => nodeById.get(id));
        const compEdges = edgeList.filter((e) => compSet.has(e.src) && compSet.has(e.dst) && e.src !== e.dst);

        // Assign topological depth columns left -> right inside this story
        const depth = new Map();
        const roots = compNodes.filter((cn) => (inDeg.get(cn.id) || 0) === 0 || cn.role === "root_cause");
        const startIds = roots.length ? roots.map((r) => r.id) : [compNodes[0].id];
        const dq = [];
        for (const sid of startIds) {
          depth.set(sid, 0);
          dq.push(sid);
        }
        let guard = 0;
        while (dq.length && guard < 200) {
          guard++;
          const u = dq.shift();
          const du = depth.get(u) || 0;
          for (const e of outMap.get(u) || []) {
            if (!compSet.has(e.dst)) continue;
            const prev = depth.get(e.dst);
            if (prev == null || du + 1 > prev) {
              depth.set(e.dst, Math.min(du + 1, 6));
              dq.push(e.dst);
            }
          }
        }
        for (const cn of compNodes) {
          if (!depth.has(cn.id)) depth.set(cn.id, 0);
        }

        const cols = new Map();
        for (const cn of compNodes) {
          const d = depth.get(cn.id) || 0;
          if (!cols.has(d)) cols.set(d, []);
          cols.get(d).push(cn);
        }
        const sortedColKeys = Array.from(cols.keys()).sort((a, b) => a - b);
        const colList = sortedColKeys.map((k) => cols.get(k).sort((a, b) => finiteNum(a.rank, 0) - finiteNum(b.rank, 0)));
        const maxRows = Math.max(1, ...colList.map((c) => c.length));

        const maxWait = compEdges.reduce((m, e) => Math.max(m, finiteNum(e.wait_ms, 0)), 0);
        const maxEvid = compNodes.reduce((m, x) => Math.max(m, finiteNum(x.evidence_ms, 0)), 0);
        const impactMs = Math.max(maxWait, maxEvid);
        const minStart = compNodes.reduce((m, x) => (x.start_ms != null ? Math.min(m, Number(x.start_ms)) : m), Infinity);

        stories.push({
          nodes: compNodes,
          edges: compEdges,
          colList,
          maxRows,
          impactMs,
          maxWait,
          startMs: isFinite(minStart) ? minStart : null,
        });
      }

      // Biggest real stall story ALWAYS comes first (#1)!
      stories.sort((a, b) => (b.impactMs - a.impactMs) || (b.nodes.length - a.nodes.length));

      const PAD_X = 16;
      const PAD_Y = 12;
      const STORY_HDR_H = 26;
      const STORY_PAD_Y = 10;
      const STORY_GAP = 14;
      const CARD_W = 204;
      const CARD_H = 74;
      const COL_GAP = 72;
      const ROW_GAP = 10;

      const maxCols = Math.max(1, ...stories.map((s) => s.colList.length));
      const svgW = Math.max(820, PAD_X * 2 + 24 + maxCols * CARD_W + Math.max(0, maxCols - 1) * COL_GAP);

      const posMap = {};
      const storyLayouts = [];
      let curY = PAD_Y;
      for (let si = 0; si < stories.length; si++) {
        const st = stories[si];
        const bodyH = STORY_PAD_Y * 2 + st.maxRows * CARD_H + Math.max(0, st.maxRows - 1) * ROW_GAP;
        const totalStoryH = STORY_HDR_H + bodyH;
        const bodyY = curY + STORY_HDR_H;

        for (let ci = 0; ci < st.colList.length; ci++) {
          const list = st.colList[ci];
          const colBlockH = list.length * CARD_H + Math.max(0, list.length - 1) * ROW_GAP;
          const startY = bodyY + (bodyH - colBlockH) / 2; // vertically centered so converging branches look sleek!
          const cx = PAD_X + 12 + ci * (CARD_W + COL_GAP);
          for (let ri = 0; ri < list.length; ri++) {
            const cn = list[ri];
            const cy = startY + ri * (CARD_H + ROW_GAP);
            posMap[cn.id] = {
              node: cn,
              x: cx, y: cy, w: CARD_W, h: CARD_H,
              cx: cx + CARD_W / 2, cy: cy + CARD_H / 2,
            };
          }
        }
        storyLayouts.push({ story: st, idx: si, y: curY, h: totalStoryH });
        curY += totalStoryH + STORY_GAP;
      }
      const svgH = Math.max(170, curY - STORY_GAP + PAD_Y);

      const svg = svgEl("svg", {
        class: "mg-dag-svg",
        viewBox: `0 0 ${svgW} ${svgH}`,
        width: svgW,
        height: svgH,
        role: "img",
        "aria-label": "Execution Graph Causal Stories",
      });

      const defs = svgEl("defs");
      function addMarker(id, fill) {
        defs.appendChild(svgEl("marker", {
          id,
          viewBox: "0 0 10 10",
          refX: "8.5",
          refY: "5",
          markerWidth: "5.5",
          markerHeight: "5.5",
          orient: "auto-start-reverse",
        }, [svgEl("path", { d: "M 0 1.2 L 9 5 L 0 8.8 z", fill })]));
      }
      addMarker(`${markerPrefix}-cp`, p.nvGreen);
      addMarker(`${markerPrefix}-coll`, p.commWait);
      addMarker(`${markerPrefix}-sync`, p.commBody);
      svg.appendChild(defs);
      svg.appendChild(svgEl("rect", { x: 0, y: 0, width: svgW, height: svgH, fill: p.bg }));

      // Story Band Frames
      const gStories = svgEl("g");
      for (const sl of storyLayouts) {
        const st = sl.story;
        gStories.appendChild(svgEl("rect", {
          x: PAD_X,
          y: sl.y,
          width: svgW - PAD_X * 2,
          height: sl.h,
          rx: 4,
          fill: sl.idx % 2 === 0 ? p.laneBgA : p.laneBgB,
          stroke: sl.idx === 0 && st.impactMs >= 20 ? hexToRgba(p.commBody, 0.45) : p.border,
          "stroke-width": 1,
        }));
        gStories.appendChild(svgEl("rect", {
          x: PAD_X,
          y: sl.y,
          width: svgW - PAD_X * 2,
          height: STORY_HDR_H,
          rx: 4,
          fill: p.gutterBg,
        }));
        gStories.appendChild(svgEl("line", {
          x1: PAD_X,
          y1: sl.y + STORY_HDR_H,
          x2: svgW - PAD_X,
          y2: sl.y + STORY_HDR_H,
          stroke: p.grid,
          "stroke-width": 1,
        }));

        const tStr = st.startMs != null ? `t = ${(st.startMs / 1000).toFixed(2)}s` : "";
        const impStr = st.maxWait > 0
          ? `Barrier 阻塞 ${fmtDurAdaptive(st.maxWait)}`
          : (st.impactMs > 0 ? `根因延迟 +${fmtDurAdaptive(st.impactMs)}` : "关键路径主干");
        const hdrTxt = `因果链 #${sl.idx + 1}${tStr ? ` · ${tStr}` : ""} · ${impStr} · ${st.nodes.length} IR 节点`;
        gStories.appendChild(svgEl("text", {
          x: PAD_X + 12,
          y: sl.y + 16.5,
          fill: sl.idx === 0 && st.impactMs >= 20 ? p.commBody : p.ink,
          "font-family": tk.mono,
          "font-size": "10.5",
          "font-weight": "700",
          text: hdrTxt,
        }));
      }
      svg.appendChild(gStories);

      // Render smooth left->right story arrows
      const gArrows = svgEl("g");
      for (const e of edgeList) {
        const sp = posMap[e.src], dp = posMap[e.dst];
        if (!sp || !dp || e.src === e.dst) continue;
        const isColl = e.kind === "collective";
        const isSync = e.kind === "sync";
        const stroke = isColl ? p.commWait : (isSync ? p.commBody : p.nvGreen);
        const mk = `url(#${markerPrefix}-${isColl ? "coll" : (isSync ? "sync" : "cp")})`;
        const dash = isSync ? "5,3" : null;

        const x1 = sp.x + sp.w, y1 = sp.cy;
        const x2 = dp.x, y2 = dp.cy;
        const mx = (x1 + x2) / 2;
        const dPath = Math.abs(y1 - y2) < 2
          ? `M ${x1} ${y1} L ${x2} ${y2}`
          : `M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}`;

        gArrows.appendChild(svgEl("path", {
          d: dPath,
          fill: "none",
          stroke,
          "stroke-width": isColl ? 2 : 1.6,
          "stroke-dasharray": dash,
          "marker-end": mk,
        }));

        const rawLbl = String(e.label || "").trim();
        const showLbl = isColl ? (finiteNum(e.wait_ms, 0) > 0 ? `w ${fmtDurAdaptive(e.wait_ms)}` : rawLbl) : rawLbl;
        if (showLbl) {
          const lbl = truncateSvgText(showLbl, 14);
          const pw = Math.max(46, Math.round(lbl.length * 5.4 + 10));
          const ly = Math.abs(y1 - y2) < 2 ? y1 - 11 : (y1 + y2) / 2;
          gArrows.appendChild(svgEl("rect", {
            x: mx - pw / 2,
            y: ly - 7.5,
            width: pw,
            height: 15,
            rx: 2,
            fill: nsDark ? "#13161d" : "#ffffff",
            stroke,
            "stroke-width": 0.9,
          }));
          gArrows.appendChild(svgEl("text", {
            x: mx,
            y: ly + 3,
            "text-anchor": "middle",
            fill: stroke,
            "font-family": tk.mono,
            "font-size": "8.5",
            "font-weight": "700",
            text: lbl,
          }));
        }
      }
      svg.appendChild(gArrows);

      // Render story cards
      const gCards = svgEl("g");
      for (const cn of ccNodes) {
        const pos = posMap[cn.id];
        if (!pos) continue;
        const isRc = cn.role === "root_cause";
        const isBar = cn.role === "straggler_barrier";
        const isSelected = Boolean(graphSelected && graphSelected.kind === "cc_node" && graphSelected.data && graphSelected.data.id === cn.id);

        const roleCol = isRc ? p.commBody : (isBar ? p.barrierCol : p.nvGreen);
        const roleTag = isRc ? "ROOT CAUSE" : (isBar ? "BARRIER" : "CP");
        const l1Col = isRc ? p.commBody : (isBar ? p.barrierCol : l1Color(cn.l1 || cn.kind, nsDark));

        const gC = svgEl("g", { class: "mg-dag-node", "data-cc-id": String(cn.id) });
        if (isSelected) {
          gC.appendChild(svgEl("rect", {
            x: pos.x - 2.5,
            y: pos.y - 2.5,
            width: pos.w + 5,
            height: pos.h + 5,
            rx: 4,
            fill: "none",
            stroke: p.nvGreen,
            "stroke-width": 1.6,
            opacity: "0.85",
          }));
        }
        gC.appendChild(svgEl("rect", {
          x: pos.x,
          y: pos.y,
          width: pos.w,
          height: pos.h,
          rx: 3,
          fill: isRc ? (nsDark ? "#1e1416" : "#fff7f7") : (nsDark ? "#131519" : "#ffffff"),
          stroke: isSelected ? p.nvGreen : roleCol,
          "stroke-width": isSelected ? 2 : (isRc ? 1.6 : 1.2),
        }));
        gC.appendChild(svgEl("rect", {
          x: pos.x,
          y: pos.y,
          width: 4,
          height: pos.h,
          rx: 1.5,
          fill: l1Col,
        }));

        const badgeW = isRc ? 66 : (isBar ? 52 : 28);
        gC.appendChild(svgEl("rect", {
          x: pos.x + 10,
          y: pos.y + 6,
          width: badgeW,
          height: 14,
          rx: 2,
          fill: hexToRgba(roleCol, nsDark ? 0.22 : 0.13),
          stroke: roleCol,
          "stroke-width": 0.8,
        }));
        gC.appendChild(svgEl("text", {
          x: pos.x + 10 + badgeW / 2,
          y: pos.y + 15.8,
          "text-anchor": "middle",
          fill: roleCol,
          "font-family": tk.mono,
          "font-size": "8",
          "font-weight": "700",
          text: roleTag,
        }));

        if (cn.rank != null) {
          gC.appendChild(svgEl("text", {
            x: pos.x + pos.w - 8,
            y: pos.y + 16,
            "text-anchor": "end",
            fill: p.ink2,
            "font-family": tk.mono,
            "font-size": "9.5",
            "font-weight": "700",
            text: `Rank ${cn.rank}`,
          }));
        }

        gC.appendChild(svgEl("text", {
          x: pos.x + 10,
          y: pos.y + 37,
          fill: p.ink,
          "font-family": tk.sans,
          "font-size": "11.5",
          "font-weight": "700",
          text: truncateSvgText(cn.label || cn.op || cn.id, 23),
        }));

        const tLine = `dur ${fmtDurAdaptive(cn.dur_ms)}`;
        let botRight = "";
        if (isRc) {
          const dd = finiteNum(cn.delta_d_ms, 0), dg = finiteNum(cn.delta_g_ms, 0);
          botRight = Math.abs(dg) >= Math.abs(dd) ? `Δg ${fmtSigned(dg, "ms", 1)}` : `Δd ${fmtSigned(dd, "ms", 1)}`;
        } else if (finiteNum(cn.evidence_ms, 0) > 0) {
          botRight = `w_p ${fmtDurAdaptive(cn.evidence_ms)}`;
        } else {
          botRight = String(cn.l1 || cn.kind || "");
        }

        gC.appendChild(svgEl("text", {
          x: pos.x + 10,
          y: pos.y + 58,
          fill: p.ink2,
          "font-family": tk.mono,
          "font-size": "9.5",
          text: tLine,
        }));
        gC.appendChild(svgEl("text", {
          x: pos.x + pos.w - 8,
          y: pos.y + 58,
          "text-anchor": "end",
          fill: roleCol,
          "font-family": tk.mono,
          "font-size": "9.5",
          "font-weight": "700",
          text: botRight,
        }));

        bindTip(gC, () => {
          let html = `<b>${esc(roleTag)} · ${esc(cn.label || cn.op || cn.id)}</b>`;
          if (cn.rank != null) html += `<br>Rank ${esc(cn.rank)} @ ${fmtNum(cn.start_ms, 2)} ms · dur ${fmtDurAdaptive(cn.dur_ms)}`;
          if (isRc) html += `<br>+Δd = <b>${fmtSigned(cn.delta_d_ms, " ms", 2)}</b> · +Δg = <b>${fmtSigned(cn.delta_g_ms, " ms", 2)}</b> · evidence = <b>${fmtDurAdaptive(cn.evidence_ms)}</b>`;
          else if (finiteNum(cn.evidence_ms, 0) > 0) html += `<br>Evidence / Wait: <b>${fmtDurAdaptive(cn.evidence_ms)}</b>`;
          if (cn.op && cn.op !== cn.label) html += `<br>Op: <code>${esc(String(cn.op).slice(0, 80))}</code>`;
          html += `<br><span style="opacity:.75">点击卡片检视 · What-If 推演 · 跳转泳道</span>`;
          return html;
        });

        gC.addEventListener("click", (ev) => {
          if (ev && ev.stopPropagation) ev.stopPropagation();
          graphSelected = { kind: "cc_node", data: cn };
          renderGraphView();
        });
        gCards.appendChild(gC);
      }
      svg.appendChild(gCards);
      return svg;
    }

    function renderGraphView() {
      if (disposed || mode !== "graph") return;
      const mg = getMgView();
      const p = nsightPalette(nsDark);
      const tk = readCssTokens();
      const st = mg.stats || {};

      graphSurface.className = "mg-graph-wrap" + (nsDark ? "" : " mg-nsight-light");
      btnSubDag.classList.toggle("active", graphSubView === "dag");
      btnSubCausal.classList.toggle("active", graphSubView === "causal");
      const isDagView = graphSubView === "dag";
      allEdgesLbl.style.display = isDagView ? "" : "none";
      showMinorLbl.style.display = isDagView ? "" : "none";
      cpOnlyLbl.style.display = isDagView ? "" : "none";

      const rawOps = finiteNum(st.raw_op_nodes, 0);
      const rawKernels = finiteNum(st.raw_kernels, finiteNum(obs.summary && obs.summary.kernel_events, 0));
      const foldedN = finiteNum(st.folded_nodes, (mg.nodes || []).length);
      const foldedE = finiteNum(st.folded_edges, (mg.edges || []).length);
      const cpMs = finiteNum(st.critical_path_ms, 0);
      const fbTag = mg._synthesized ? " (fallback)" : "";
      graphSummarySpan.innerHTML = "";
      graphSummarySpan.appendChild(document.createTextNode("OperationIR: "));
      if (rawOps > 0) graphSummarySpan.appendChild(document.createTextNode(`${Math.round(rawOps).toLocaleString()} OpNodes → `));
      graphSummarySpan.appendChild(el("b", { text: `${foldedN} 节点 / ${foldedE} 边` }));
      if (rawKernels > 0) {
        graphSummarySpan.appendChild(document.createTextNode(` ← KernelIR: ${Math.round(rawKernels).toLocaleString()}`));
      }
      graphSummarySpan.appendChild(document.createTextNode(" · |P| = "));
      graphSummarySpan.appendChild(el("b", { text: fmtDurAdaptive(cpMs) }));
      if (fbTag) graphSummarySpan.appendChild(document.createTextNode(fbTag));

      const cc = mg.causal_chain || {};
      if (graphSubView === "causal" && cc.note) {
        graphNoteBar.hidden = false;
        graphNoteBar.textContent = `${cc.mode === "root_cause_propagation" ? "[Root-Cause Chain] " : "[Critical Path Backbone] "}${cc.note}`;
      } else if (mg._synthesized && graphSubView === "dag") {
        graphNoteBar.hidden = false;
        graphNoteBar.textContent = "提示：当前缓存尚未包含 execution_graph_view.v1 精确图数据，已基于 module/comm/hotspot 自动合成客户端折叠 DAG；重新 ingest 后自动升级为真实 IR 依赖边。";
      } else {
        graphNoteBar.hidden = true;
      }

      graphSvgHost.innerHTML = "";
      const content = graphSubView === "dag" ? renderDagSvg(mg, p, tk) : renderCausalChainSvg(mg, p, tk);
      graphSvgHost.appendChild(content);

      // Architectural legend strip
      graphLegend.innerHTML = "";
      const legItems = graphSubView === "dag"
        ? [
            { col: p.nvGreen, label: "主热点 (CP ≥ 10%)", kind: "box" },
            { col: p.commBody, label: "Collective 传输 / 根因", kind: "line" },
            { col: p.commWait, label: "Barrier 等待主导 (w_p)", kind: "line" },
            { col: p.barrierCol, label: "Sync / DMA 阻断", kind: "dashed" },
            { col: p.treeLine, label: "Stream Order (悬停展开)", kind: "line" },
          ]
        : [
            { col: p.commBody, label: "ROOT CAUSE (+Δd/+Δg)", kind: "box" },
            { col: p.barrierCol, label: "BARRIER (w_p)", kind: "box" },
            { col: p.nvGreen, label: "PROPAGATED CP", kind: "box" },
          ];
      for (const it of legItems) {
        const mark = it.kind === "box"
          ? el("i", { class: "mg-l1-sw", style: `background:transparent;border:1.5px solid ${it.col}` })
          : el("i", { class: "mg-graph-leg-ln" + (it.kind === "dashed" ? " dashed" : ""), style: it.kind === "dashed" ? `color:${it.col}` : `background:${it.col}` });
        graphLegend.appendChild(el("span", { class: "mg-graph-leg-it" }, [mark, it.label]));
      }

      renderGraphInspector();
    }

    btnSubDag.addEventListener("click", () => {
      graphSubView = "dag";
      if (graphSelected && graphSelected.kind === "cc_node") graphSelected = null;
      renderGraphView();
    });
    btnSubCausal.addEventListener("click", () => {
      graphSubView = "causal";
      if (graphSelected && graphSelected.kind !== "cc_node") graphSelected = null;
      renderGraphView();
    });
    allEdgesChk.addEventListener("change", () => {
      graphShowAllEdges = Boolean(allEdgesChk.checked);
      renderGraphView();
    });
    showMinorChk.addEventListener("change", () => {
      graphShowMinor = Boolean(showMinorChk.checked);
      renderGraphView();
    });
    cpOnlyChk.addEventListener("change", () => {
      graphOnlyCp = Boolean(cpOnlyChk.checked);
      renderGraphView();
    });

    function syncModeVisibility() {
      const isGraph = mode === "graph";
      btnSingle.classList.toggle("active", mode === "single");
      btnMulti.classList.toggle("active", mode === "multi");
      btnGraph.classList.toggle("active", isGraph);
      rankWrap.style.display = (mode === "single" && ranks.length > 1) ? "" : "none";
      barLbl.style.display = isGraph ? "none" : "";
      livePill.style.display = isGraph ? "none" : "";
      winReadout.style.display = isGraph ? "none" : "";
      btnZIn.style.display = isGraph ? "none" : "";
      btnZOut.style.display = isGraph ? "none" : "";
      btnReset.style.display = isGraph ? "none" : "";
      pBar.hidden = isGraph;
      canvasWrap.hidden = isGraph;
      l1Bar.hidden = isGraph;
      caliperBar.hidden = isGraph ? true : (!caliper && !(dragStart != null && dragCur != null && dragMode === "caliper"));
      inspectorStrip.hidden = isGraph;
      graphWrap.hidden = !isGraph;
      headHint.innerHTML = isGraph
        ? "<kbd>悬停</kbd>高亮上下游依赖 · <kbd>点击节点/边</kbd>检视指标与 What-If 推演 · <kbd>跳转泳道</kbd>定位精确窗口"
        : "<kbd>拖拽</kbd>标尺测距 · <kbd>Alt+拖</kbd>直接放大 · <kbd>Shift+拖</kbd>/<kbd>←→</kbd>平移 · <kbd>点击块</kbd>检视明细 · <kbd>滚轮</kbd>/<kbd>±</kbd>缩放 · <kbd>Esc</kbd>清除";
      hideTip();
      if (isGraph) {
        renderGraphView();
      } else {
        renderCaliperBar();
        renderInspector();
        draw();
      }
    }

    function setLivePill(cls, text) {
      liveStateClass = cls;
      liveStateText = text;
      livePill.className = "mg-live-pill" + (cls ? " " + cls : "");
      livePill.textContent = text;
    }

    function updateZoomBar() {
      winReadout.textContent = `${viewLo.toFixed(1)} – ${viewHi.toFixed(1)} ms · Δ ${fmtDurAdaptive(viewHi - viewLo)}`;
      const exportBtn = typeof document !== "undefined" && document.getElementById ? document.getElementById("wb-export-trace") : null;
      if (exportBtn && options.exportTraceUrl) {
        const loS = (viewLo / 1000).toFixed(3);
        const hiS = (viewHi / 1000).toFixed(3);
        const sep = options.exportTraceUrl.includes("?") ? "&" : "?";
        exportBtn.href = `${options.exportTraceUrl}${sep}window=${loS},${hiS}`;
      }
    }

    function sliceCovers(sl, lo, hi) {
      if (!sl || !sl.per_rank) return false;
      const eps = Math.max(0.5, (hi - lo) * 0.01);
      return sl.lo_ms <= lo + eps && sl.hi_ms >= hi - eps;
    }

    function sliceOverlapRatio(sl, lo, hi) {
      if (!sl || !sl.per_rank) return 0;
      const span = Math.max(1e-6, hi - lo);
      const ov = Math.min(sl.hi_ms, hi) - Math.max(sl.lo_ms, lo);
      return ov > 0 ? ov / span : 0;
    }

    function getActiveSlice() {
      const curSpan = viewHi - viewLo;
      if (liveSlice && sliceCovers(liveSlice, viewLo, viewHi)) {
        const liveSpan = Math.max(1, liveSlice.hi_ms - liveSlice.lo_ms);
        if (liveSpan <= curSpan * 4.5 || liveSlice.lod_ms <= curSpan / 240) {
          return { slice: liveSlice, source: "live" };
        }
      }
      if (sliceCovers(sw.focus, viewLo, viewHi)) {
        return { slice: sw.focus, source: "focus" };
      }
      // Stale-while-fetch: keep rendering the previous high-res slice when it still overlaps
      // >=30% of the viewport within 6x resolution, avoiding coarse overview solid-block flashes.
      if (liveSlice && sliceOverlapRatio(liveSlice, viewLo, viewHi) >= 0.30) {
        const liveSpan = Math.max(1, liveSlice.hi_ms - liveSlice.lo_ms);
        if (liveSpan <= curSpan * 6.0 || liveSlice.lod_ms <= curSpan / 180) {
          return { slice: liveSlice, source: "live-stale" };
        }
      }
      if (sw.focus && sliceOverlapRatio(sw.focus, viewLo, viewHi) >= 0.30) {
        const focSpan = Math.max(1, sw.focus.hi_ms - sw.focus.lo_ms);
        if (focSpan <= curSpan * 6.0) {
          return { slice: sw.focus, source: "focus-stale" };
        }
      }
      return { slice: sw.overview, source: "overview" };
    }

    function resolveSymbol(slice, nameIdx, fallback) {
      if (slice && Array.isArray(slice.names) && nameIdx != null && nameIdx >= 0 && nameIdx < slice.names.length) {
        const nm = slice.names[nameIdx];
        if (nm) return String(nm);
      }
      return String(fallback || "");
    }

    function getNvtxList(rl) {
      if (rl && Array.isArray(rl.nvtx) && rl.nvtx.length) return rl.nvtx;
      if (rl && Array.isArray(rl.modules) && rl.modules.length) return rl.modules;
      if (bookmarks.length) {
        return bookmarks.map((b) => [b.start_ms, b.end_ms, b.phase, b.phase, 0]);
      }
      return [];
    }

    function findNvtxContext(rl, s, e) {
      const list = getNvtxList(rl);
      if (!list.length) return "";
      const mid = (s + e) * 0.5;
      let best = null;
      let bestDur = Infinity;
      for (let i = 0; i < list.length; i++) {
        const it = list[i];
        const ns = Number(it[0]), ne = Number(it[1]);
        if (ns <= mid && mid <= ne) {
          const d = ne - ns;
          if (d < bestDur) { bestDur = d; best = it; }
        }
      }
      if (!best) return "";
      const lbl = String(best[2] || "");
      const ph = String(best[3] || "");
      if (ph && lbl && ph.toLowerCase() !== lbl.toLowerCase()) return `${ph} / ${lbl}`;
      return lbl || ph;
    }

    function scheduleLiveFetch(delayMs) {
      if (!canLiveFetch || disposed) return;
      const curSpan = viewHi - viewLo;
      if (sliceCovers(sw.focus, viewLo, viewHi) && (sw.focus.hi_ms - sw.focus.lo_ms) <= curSpan * 3.5) {
        setLivePill("live", "● 热点高清 (内嵌)");
        return;
      }
      if (liveSlice && sliceCovers(liveSlice, viewLo, viewHi) && (liveSlice.hi_ms - liveSlice.lo_ms) <= curSpan * 3.0) {
        setLivePill("live", `● 实时索引 (${liveSlice.total_matched || 0} 块)`);
        return;
      }
      if (liveTimer) clearTimeout(liveTimer);
      const waitMs = delayMs == null ? 180 : Math.max(0, Number(delayMs));
      liveTimer = setTimeout(async () => {
        liveTimer = null;
        if (disposed || !canvas.isConnected) return;
        if (liveAbort) { try { liveAbort.abort(); } catch (_) {} }
        liveAbort = typeof AbortController === "function" ? new AbortController() : null;
        const signal = liveAbort ? liveAbort.signal : undefined;
        const liveSpanNow = viewHi - viewLo;
        const margin = liveSpanNow * 0.25;
        const reqLo = Math.max(0, viewLo - margin);
        const reqHi = Math.min(spanMs, viewHi + margin);
        const pw = Math.max(400, Math.round(lastCssW - lastPadL - PAD_R));
        const qs = new URLSearchParams({
          target: liveTarget,
          lo_ms: reqLo.toFixed(3),
          hi_ms: reqHi.toFixed(3),
          px_width: String(pw),
        });
        if (mode === "single" && ranks.length > 16) {
          qs.set("ranks", curRank);
        }
        setLivePill("loading", "◌ 拉取高清窗口…");
        const t0 = Date.now();
        try {
          const resp = await fetch(`${liveEndpoint}?${qs.toString()}`, { signal });
          if (!resp.ok) throw new Error("HTTP " + resp.status);
          const data = await resp.json();
          if (disposed || !canvas.isConnected) return;
          if (data && data.per_rank) {
            liveSlice = {
              lo_ms: Number(data.lo_ms != null ? data.lo_ms : reqLo),
              hi_ms: Number(data.hi_ms != null ? data.hi_ms : reqHi),
              lod_ms: Number(data.lod_ms || 0),
              total_matched: Number(data.total_matched || 0),
              names: Array.isArray(data.names) ? data.names : [],
              per_rank: data.per_rank,
              barriers: Array.isArray(data.barriers) ? data.barriers : [],
              syncs: Array.isArray(data.syncs) ? data.syncs : [],
            };
            const dt = Date.now() - t0;
            setLivePill("live", `● 实时索引 (${dt}ms · ${liveSlice.total_matched} 块)`);
            renderCaliperBar();
            renderInspector();
            draw();
          }
        } catch (err) {
          if (err && err.name === "AbortError") return;
          setLivePill("", "○ 概览回退");
        }
      }, waitMs);
    }

    const PAD_R = 14;
    const RULER_H = 26;
    const PAD_B = 8;
    const MM_H = 48;

    function layoutMetrics(slice) {
      const perRank = (slice && slice.per_rank) || {};
      const activeSyncs = (slice && slice.syncs && slice.syncs.length) ? slice.syncs : (sw.overview.syncs || []);
      if (mode === "single") {
        const rl = perRank[curRank] || {};
        const hasNvtx = getNvtxList(rl).length > 0;
        const hasRankSync = activeSyncs.some((sy) => String(sy.rank) === curRank);
        let y = RULER_H;
        const lanes = [];
        if (hasNvtx) {
          lanes.push({ id: "nvtx", title: "NVTX · Module", sub: "Phase / Scope", y, h: 22 });
          y += 23;
        }
        lanes.push({ id: "compute", title: "CUDA · Compute", sub: "Kernel", y, h: 42 });
        y += 43;
        lanes.push({ id: "comm", title: "NCCL · Comm", sub: "Wait w_p | Body c_p", y, h: 36 });
        y += 37;
        lanes.push({ id: "h2d", title: "DMA · HtoD", sub: "Host -> Dev", y, h: 22 });
        y += 23;
        lanes.push({ id: "d2h", title: "DMA · DtoH", sub: "Dev -> Host", y, h: 22 });
        y += 23;
        if (hasRankSync) {
          lanes.push({ id: "sync", title: "SYNC · Stall", sub: "Stream / DevSync", y, h: 20 });
          y += 21;
        }
        y += 5; // subtle dashed separator gap before overlap summary
        lanes.push({ id: "overlap", title: "OVERLAP · Wall", sub: "Compute n Comm", y, h: 26, isLast: true });
        y += 26;
        return { lanes, totalH: y + PAD_B };
      }

      // Multi-rank synchronized view
      const r0 = perRank[ranks[0]] || {};
      const hasNvtx = getNvtxList(r0).length > 0;
      let y = RULER_H;
      const lanes = [];
      if (hasNvtx) {
        lanes.push({ id: "nvtx", rank: ranks[0], title: "NVTX · Phase", sub: "Step Scope", y, h: 20 });
        y += 21;
      }
      const rowH = ranks.length <= 4 ? 44 : (ranks.length <= 8 ? 34 : 26);
      for (let i = 0; i < ranks.length; i++) {
        const r = ranks[i];
        lanes.push({
          id: "rank",
          rank: r,
          title: `GPU · Rank ${r}`,
          sub: rowH >= 32 ? "CUDA | NCCL" : "",
          y,
          h: rowH,
          isLast: i === ranks.length - 1,
        });
        y += rowH + 1;
      }
      return { lanes, totalH: y + PAD_B };
    }

    function clampView(lo, hi) {
      const minSpan = Math.max(0.2, spanMs * 0.0001);
      let s = Math.max(minSpan, Math.min(spanMs, hi - lo));
      let a = Math.max(0, Math.min(spanMs - s, lo));
      viewLo = a;
      viewHi = a + s;
    }

    const OV_STATE_NAMES = [
      "Idle",
      "Pure Compute",
      "Compute n Comm",
      "Exposed Comm",
      "Compute n DMA",
      "Exposed DMA",
    ];

    function overlapColor(state, p) {
      if (state === 1) return p.ovPureComp;
      if (state === 2) return p.ovCompComm;
      if (state === 3) return p.ovExpComm;
      if (state === 4) return p.ovCompDma;
      if (state === 5) return p.ovExpDma;
      return "transparent";
    }

    function nvtxBandColor(name, p) {
      const s = String(name || "").toLowerCase();
      if (s.includes("fwd") || s.includes("forward")) return p.dark ? "#19293e" : "#e3edf8";
      if (s.includes("bwd") || s.includes("backward") || s.includes("recomp")) return p.dark ? "#1b2e16" : "#eaf3dc";
      if (s.includes("opt") || s.includes("adam")) return p.dark ? "#352613" : "#f7ecd9";
      if (s.includes("attn") || s.includes("qsa")) return p.dark ? "#19293e" : "#e3edf8";
      if (s.includes("moe") || s.includes("mlp") || s.includes("ffn")) return p.dark ? "#22263e" : "#e9ebf7";
      if (s.includes("comm") || s.includes("nccl")) return p.dark ? "#381c1c" : "#fae4e4";
      return p.dark ? "#191c22" : "#eae9e2";
    }

    function nvtxAccentColor(name, p) {
      const s = String(name || "").toLowerCase();
      if (s.includes("fwd") || s.includes("forward")) return p.dark ? "#4c89d1" : "#1d5fa7";
      if (s.includes("bwd") || s.includes("backward")) return p.nvGreen;
      if (s.includes("opt") || s.includes("adam")) return p.commWait;
      if (s.includes("moe") || s.includes("mlp")) return p.dark ? "#6b77c7" : "#4e5a9e";
      return p.ovCompComm;
    }

    function clientToCoords(targetCanvas, ev) {
      const rect = targetCanvas.getBoundingClientRect ? targetCanvas.getBoundingClientRect() : { left: 0, top: 0, width: lastCssW, height: 200 };
      const rw = Math.max(1, rect.width || lastCssW);
      const scaleX = lastCssW / rw;
      return {
        x: (ev.clientX - rect.left) * scaleX,
        y: ev.clientY - rect.top,
        pw: Math.max(1, lastCssW - lastPadL - PAD_R),
        padL: lastPadL,
      };
    }

    function computeLaneUtilText(rl, laneId, lo, hi) {
      const st = rl && rl.stats;
      const vSpan = Math.max(1e-6, hi - lo);
      if (laneId === "compute") {
        if (st && st.compute && st.compute.util_pct != null && Math.abs(lo - viewLo) < 1e-3 && sliceCovers(sw.focus, viewLo, viewHi) && (viewHi - viewLo) >= (sw.focus.hi_ms - sw.focus.lo_ms) * 0.85) {
          return `${Number(st.compute.util_pct).toFixed(1)}%`;
        }
        const ms = sumIntervals(mergeIntervalsClamped(rl && rl.compute, lo, hi));
        return `${Math.min(100, (100 * ms) / vSpan).toFixed(1)}%`;
      }
      if (laneId === "comm") {
        const ms = sumIntervals(mergeIntervalsClamped(rl && rl.comm, lo, hi));
        return `${Math.min(100, (100 * ms) / vSpan).toFixed(1)}%`;
      }
      if (laneId === "h2d") {
        const ms = sumIntervals(mergeIntervalsClamped(rl && rl.h2d, lo, hi));
        return `${Math.min(100, (100 * ms) / vSpan).toFixed(1)}%`;
      }
      if (laneId === "d2h") {
        const ms = sumIntervals(mergeIntervalsClamped(rl && rl.d2h, lo, hi));
        return `${Math.min(100, (100 * ms) / vSpan).toFixed(1)}%`;
      }
      if (laneId === "overlap") {
        const bd = computeRangeBreakdown(rl, lo, hi);
        return `${bd.ovPct.toFixed(1)}%`;
      }
      if (laneId === "rank") {
        const bd = computeRangeBreakdown(rl, lo, hi);
        return `${bd.busyPct.toFixed(1)}%`;
      }
      return "";
    }

    function formatStreamsSub(stLane, fallback) {
      if (stLane && Array.isArray(stLane.streams) && stLane.streams.length) {
        const shown = stLane.streams.slice(0, 3).join(",");
        return `Stream ${shown}${stLane.streams.length > 3 ? "+" + (stLane.streams.length - 3) : ""}`;
      }
      return fallback;
    }

    function drawMinimap(p, tk, cssW, padL, pw, dpr) {
      const mctx = minimapCanvas.getContext && minimapCanvas.getContext("2d");
      if (!mctx) return;
      const targetW = Math.round(cssW * dpr);
      const targetH = Math.round(MM_H * dpr);
      if (minimapCanvas.width !== targetW || minimapCanvas.height !== targetH) {
        minimapCanvas.width = targetW;
        minimapCanvas.height = targetH;
      }
      minimapCanvas.style.height = MM_H + "px";
      mctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      mctx.clearRect(0, 0, cssW, MM_H);

      mctx.fillStyle = p.mmBg;
      mctx.fillRect(0, 0, cssW, MM_H);

      // Left gutter header (pixel-aligned with main canvas gutter)
      mctx.fillStyle = p.gutterBg;
      mctx.fillRect(0, 0, padL, MM_H);
      mctx.fillStyle = p.nvGreen;
      mctx.fillRect(0, 0, 3, MM_H);
      mctx.strokeStyle = p.gutterDiv;
      mctx.lineWidth = 1;
      mctx.beginPath();
      mctx.moveTo(padL - 0.5, 0);
      mctx.lineTo(padL - 0.5, MM_H);
      mctx.stroke();

      mctx.fillStyle = p.ink;
      mctx.font = `700 9.5px ${tk.mono}`;
      mctx.textAlign = "left";
      mctx.textBaseline = "middle";
      mctx.fillText("STEP OVERVIEW", 10, 15);
      mctx.fillStyle = p.ink3;
      mctx.font = `10px ${tk.mono}`;
      const spanLbl = spanMs >= 1000 ? `${(spanMs / 1000).toFixed(2)} s` : `${spanMs.toFixed(1)} ms`;
      mctx.fillText(`SPAN ${spanLbl}`, 10, 32);

      const mx = (ms) => padL + (Math.max(0, Math.min(spanMs, ms)) / spanMs) * pw;
      const phaseH = 14;
      const densY = phaseH + 2;
      const densH = MM_H - densY - 3;

      // Minimap plot surface
      mctx.fillStyle = p.mmPlotBg;
      mctx.fillRect(padL, 1, pw, MM_H - 2);

      // 1. Phase bands (top 14px)
      const mmPhases = (minimapData && Array.isArray(minimapData.phases) && minimapData.phases.length)
        ? minimapData.phases
        : bookmarks;
      mctx.font = `600 9px ${tk.mono}`;
      mctx.textBaseline = "middle";
      mctx.textAlign = "left";
      for (const ph of mmPhases) {
        const x1 = mx(ph.start_ms), x2 = mx(ph.end_ms);
        if (x2 - x1 < 2) continue;
        mctx.fillStyle = nvtxBandColor(ph.phase, p);
        mctx.fillRect(x1, 1, x2 - x1, phaseH);
        mctx.fillStyle = nvtxAccentColor(ph.phase, p);
        mctx.fillRect(x1, phaseH, x2 - x1, 1.5);
        if (x2 - x1 >= 34) {
          mctx.save();
          mctx.beginPath();
          mctx.rect(x1 + 2, 1, x2 - x1 - 4, phaseH);
          mctx.clip();
          mctx.fillStyle = p.ink;
          mctx.fillText(String(ph.phase || ""), x1 + 4, 1 + phaseH / 2);
          mctx.restore();
        }
      }

      // 2. Stacked Compute (NVIDIA Green!) / Comm (Crimson) / DMA (Sky) density histogram
      if (minimapData && minimapData.n_bins > 0) {
        const nb = minimapData.n_bins;
        const bw = pw / nb;
        const cArr = minimapData.compute_ratio || [];
        const cmArr = minimapData.comm_ratio || [];
        const dArr = minimapData.dma_ratio || [];
        for (let i = 0; i < nb; i++) {
          const c = Math.min(1, Math.max(0, Number(cArr[i] || 0)));
          const cm = Math.min(Math.max(0, 1 - c), Math.max(0, Number(cmArr[i] || 0)));
          const dm = Math.min(Math.max(0, 1 - c - cm), Math.max(0, Number(dArr[i] || 0)));
          const bx = padL + i * bw;
          const w = Math.max(1.0, bw + 0.3);
          const ch = c > 0.0005 ? Math.max(2.0, c * densH) : 0;
          const cmh = cm > 0.0005 ? Math.max(1.5, Math.min(densH - ch, cm * densH)) : 0;
          const dmh = dm > 0.0005 ? Math.max(1.5, Math.min(densH - ch - cmh, dm * densH)) : 0;
          if (ch > 0) {
            mctx.fillStyle = hexToRgba(p.nvGreen, p.dark ? 0.85 : 0.78);
            mctx.fillRect(bx, densY + densH - ch, w, ch);
          }
          if (cmh > 0) {
            mctx.fillStyle = hexToRgba(p.commBody, p.dark ? 0.88 : 0.80);
            mctx.fillRect(bx, densY + densH - ch - cmh, w, cmh);
          }
          if (dmh > 0) {
            mctx.fillStyle = hexToRgba(p.dmaH2d, 0.85);
            mctx.fillRect(bx, densY + densH - ch - cmh - dmh, w, dmh);
          }
        }
      }

      // 3. Top rendezvous ticks along bottom edge of minimap
      const topB = (minimapData && minimapData.top_barriers) || [];
      if (showBarriers && topB.length) {
        mctx.fillStyle = p.barrierCol;
        for (const b of topB) {
          const bx = mx(b.t_ms);
          mctx.fillRect(bx - 0.75, MM_H - 6, 1.5, 5);
        }
      }

      // 4. Dimmed outside scrim + crisp NVIDIA Green resizable viewport bracket
      const vx1 = mx(viewLo);
      const vx2 = Math.max(vx1 + 6, mx(viewHi));
      mctx.fillStyle = p.scrim;
      if (vx1 > padL) mctx.fillRect(padL, 1, vx1 - padL, MM_H - 2);
      if (vx2 < padL + pw) mctx.fillRect(vx2, 1, padL + pw - vx2, MM_H - 2);

      mctx.fillStyle = p.nvGreenWash;
      mctx.fillRect(vx1, 1, vx2 - vx1, MM_H - 2);
      mctx.strokeStyle = p.nvGreen;
      mctx.lineWidth = 1.6;
      mctx.strokeRect(vx1 + 0.5, 1.5, Math.max(4, vx2 - vx1 - 1), MM_H - 3);

      // Left / right crisp resize handles
      mctx.fillStyle = p.nvGreen;
      mctx.fillRect(vx1 - 1.5, Math.floor(MM_H / 2) - 8, 3, 16);
      mctx.fillRect(vx2 - 1.5, Math.floor(MM_H / 2) - 8, 3, 16);
    }

    function isSamePinned(kind, rank, s, e) {
      if (!pinnedEvent || pinnedEvent.kind !== kind || String(pinnedEvent.rank) !== String(rank)) return false;
      return Math.abs(pinnedEvent.s - s) < 1e-4 && Math.abs(pinnedEvent.e - e) < 1e-4;
    }

    function drawNsightBlock(ctx, x1, y, w, h, fill, label, textCol, borderCol, p, tk, optsB) {
      const gap = w >= 3 ? 0.5 : 0;
      const bx = x1 + gap;
      const bw = Math.max(1.0, w - 2 * gap);
      const dimmed = optsB && optsB.dimmed;
      const selected = optsB && optsB.selected;
      const textPill = optsB && optsB.textPill;
      const topBar = optsB && optsB.topBar;

      ctx.save();
      if (dimmed) ctx.globalAlpha = 0.15;

      // Razor-sharp 0px flat Nsight bar
      ctx.fillStyle = fill;
      ctx.fillRect(bx, y, bw, h);

      // Crisp 1px top highlight sheen + 1px darker right/bottom machined edge
      if (bw >= 3 && h >= 9) {
        ctx.fillStyle = p.edgeTop;
        ctx.fillRect(bx, y, bw, 1);
      }
      if (bw >= 3 && h >= 5) {
        ctx.fillStyle = p.edgeDark;
        ctx.fillRect(bx + bw - 1, y, 1, h);
        ctx.fillRect(bx, y + h - 1, bw, 1);
      }
      if (topBar && bw >= 2) {
        ctx.fillStyle = topBar;
        ctx.fillRect(bx, y, bw, 2);
      }
      if (borderCol && bw >= 2) {
        ctx.strokeStyle = borderCol;
        ctx.lineWidth = 0.9;
        ctx.strokeRect(bx + 0.45, y + 0.45, Math.max(0.5, bw - 0.9), Math.max(0.5, h - 0.9));
      }

      // Crisp inline monospace label (threshold lowered to 28px for Nsight legibility)
      if (label && bw >= 28 && h >= 11 && !dimmed) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(bx + 2, y, bw - 4, h);
        ctx.clip();
        const fz = h >= 22 ? 10 : 9;
        ctx.font = `600 ${fz}px ${tk.mono}`;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        const charW = fz * 0.61;
        const maxChars = Math.max(3, Math.floor((bw - 6) / charW));
        const txt = label.length > maxChars ? label.slice(0, maxChars - 1) + "…" : label;
        if (textPill) {
          const tw = Math.min(bw - 4, txt.length * charW + 6);
          ctx.fillStyle = p.waitTextBg;
          ctx.fillRect(bx + 2, y + Math.max(1, (h - (fz + 4)) / 2), tw, Math.min(h - 2, fz + 4));
        }
        ctx.fillStyle = textCol || "#ffffff";
        ctx.fillText(txt, bx + 4, y + h / 2 + 0.5);
        ctx.restore();
      }
      ctx.restore();

      // Pinned selection outline in signature NVIDIA Green (#76B900)
      if (selected) {
        ctx.save();
        ctx.strokeStyle = p.nvGreenHi;
        ctx.lineWidth = 2;
        ctx.strokeRect(bx - 0.5, y - 0.5, bw + 1, h + 1);
        ctx.restore();
      }
    }

    function drawDiamond(ctx, cx, cy, r, fill, stroke) {
      ctx.beginPath();
      ctx.moveTo(cx, cy - r);
      ctx.lineTo(cx + r, cy);
      ctx.lineTo(cx, cy + r);
      ctx.lineTo(cx - r, cy);
      ctx.closePath();
      if (fill) { ctx.fillStyle = fill; ctx.fill(); }
      if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1; ctx.stroke(); }
    }

    function selectViewportBarriers(list, tx, padL, pw) {
      if (!list || !list.length) return [];
      const vis = list.filter((b) => b.t_ms >= viewLo && b.t_ms <= viewHi);
      if (!vis.length) return [];
      vis.sort((a, b) => (Number(b.wait_ms || 0) * 1.5 + Number(b.dur_ms || 0)) - (Number(a.wait_ms || 0) * 1.5 + Number(a.dur_ms || 0)));
      const picked = [];
      const xs = [];
      for (const b of vis) {
        const bx = tx(b.t_ms);
        if (bx < padL || bx > padL + pw) continue;
        if (xs.some((px) => Math.abs(px - bx) < 12)) continue;
        picked.push(b);
        xs.push(bx);
        if (picked.length >= 24) break;
      }
      return picked;
    }

    let lastDrawnBarriers = [];

    function renderCaliperBar() {
      caliperBar.className = "mg-caliper-bar" + (nsDark ? "" : " light");
      let lo, hi;
      if (dragStart != null && dragCur != null && dragMode === "caliper") {
        const pw = Math.max(1, lastCssW - lastPadL - PAD_R);
        const x1 = Math.max(lastPadL, Math.min(dragStart, dragCur));
        const x2 = Math.min(lastPadL + pw, Math.max(dragStart, dragCur));
        if (x2 - x1 >= 5) {
          lo = viewLo + ((x1 - lastPadL) / pw) * (viewHi - viewLo);
          hi = viewLo + ((x2 - lastPadL) / pw) * (viewHi - viewLo);
        }
      } else if (caliper) {
        lo = caliper.lo;
        hi = caliper.hi;
      }
      if (lo == null || hi == null || hi <= lo) {
        caliperBar.hidden = true;
        return;
      }
      const { slice } = getActiveSlice();
      const perRank = (slice && slice.per_rank) || {};
      const rk = mode === "single" ? curRank : ranks[0];
      const bd = computeRangeBreakdown(perRank[rk] || {}, lo, hi);
      const p = nsightPalette(nsDark);

      caliperBar.hidden = false;
      caliperBar.innerHTML = "";
      caliperBar.append(
        el("span", { class: "mg-caliper-dt", text: `Δt = ${fmtDurAdaptive(hi - lo)}` }),
        el("span", { style: "opacity:.8", text: `[${lo.toFixed(2)} → ${hi.toFixed(2)} ms] · Rank ${rk}` }),
        el("div", { class: "mg-caliper-stats" }, [
          el("span", { class: "mg-caliper-stat" }, [el("i", { style: `background:${p.nvGreen}` }), `Compute ${bd.compPct.toFixed(1)}%`]),
          el("span", { class: "mg-caliper-stat" }, [el("i", { style: `background:${p.commBody}` }), `Comm ${bd.commPct.toFixed(1)}%`]),
          el("span", { class: "mg-caliper-stat" }, [el("i", { style: `background:${p.ovCompComm}` }), `Overlap ${bd.ovPct.toFixed(1)}%`]),
          el("span", { class: "mg-caliper-stat" }, [el("i", { style: `background:${p.dmaH2d}` }), `DMA ${bd.dmaPct.toFixed(1)}%`]),
          el("span", { class: "mg-caliper-stat" }, [el("i", { style: `background:${p.ink3}` }), `Idle ${bd.idlePct.toFixed(1)}%`]),
        ]),
        el("span", { class: "grow" })
      );
      const btnZoomCal = el("button", { class: "mg-caliper-btn", text: "放大到此区间" });
      btnZoomCal.addEventListener("click", () => {
        activePresetKey = "";
        clampView(lo, hi);
        caliper = null;
        syncPhaseHighlight();
        renderCaliperBar();
        draw();
        scheduleLiveFetch();
      });
      const btnCalLink = el("button", { class: "mg-copy-btn", text: "复制链接", title: "复制标尺区间深链接" });
      btnCalLink.addEventListener("click", () => {
        const url = buildDeepLinkUrl(expId, liveTarget, { lo, hi, rank: rk, mode, spot: lockedCat || undefined });
        copyToClipboard(url, btnCalLink, onToast, "已复制区间深链接");
      });
      const btnCalProbe = el("button", { class: "mg-copy-btn", text: "复制 RSI Probe", title: "复制标尺区间的 Agent-RSI CLI 探针命令" });
      btnCalProbe.addEventListener("click", () => {
        const cmd = buildRsiProbeCmd(probeTarget, { lo, hi, rank: rk, lane: spotToLane(lockedCat) });
        copyToClipboard(cmd, btnCalProbe, onToast, "已复制区间 RSI Probe 命令");
      });
      const btnClrCal = el("button", { class: "mg-caliper-clr", text: "清除标尺" });
      btnClrCal.addEventListener("click", () => {
        caliper = null;
        renderCaliperBar();
        draw();
      });
      caliperBar.append(btnZoomCal, btnCalLink, btnCalProbe, btnClrCal);
    }

    function renderInspector() {
      const p = nsightPalette(nsDark);
      if (!pinnedEvent) {
        inspectorStrip.className = "mg-inspector empty" + (nsDark ? "" : " light");
        inspectorStrip.textContent = "Nsight Event Inspector — 点击泳道中任意 Kernel / Comm / DMA / NVTX / Sync / Barrier 块可固定查看完整符号、Stream ID、Wait vs Body 比例与并发重叠活动。";
        return;
      }
      const ev = pinnedEvent;
      inspectorStrip.className = "mg-inspector" + (nsDark ? "" : " light");
      inspectorStrip.innerHTML = "";

      const badgeBg = ev.badgeBg || p.nvGreen;
      const badgeFg = ev.badgeFg || (nsDark ? "#080c10" : "#ffffff");
      const btnFocusEv = el("button", { class: "mg-caliper-btn", style: "padding:1px 7px;font-size:10.5px", text: "放大定位" });
      btnFocusEv.addEventListener("click", () => {
        const dur = Math.max(0.2, ev.e - ev.s);
        const pad = Math.max(dur * 2.5, 2.0);
        activePresetKey = "";
        clampView(ev.s - pad, ev.e + pad);
        syncPhaseHighlight();
        draw();
        scheduleLiveFetch();
      });
      const evLane = ev.kind === "compute" ? "compute"
        : (ev.kind === "comm" || ev.kind === "barrier" ? "comm"
          : (ev.kind === "h2d" || ev.kind === "d2h" ? "dma" : ""));
      const btnEvLink = el("button", { class: "mg-copy-btn", style: "padding:1px 7px;font-size:10.5px", text: "复制链接", title: "复制此事件窗口深链接" });
      btnEvLink.addEventListener("click", () => {
        const pad = Math.max((ev.e - ev.s) * 2.5, 2.0);
        const url = buildDeepLinkUrl(expId, liveTarget, {
          lo: Math.max(0, ev.s - pad),
          hi: Math.min(spanMs, ev.e + pad),
          rank: ev.rank,
          mode: ev.kind === "barrier" ? "multi" : mode,
        });
        copyToClipboard(url, btnEvLink, onToast, "已复制事件深链接");
      });
      const btnEvProbe = el("button", { class: "mg-copy-btn", style: "padding:1px 7px;font-size:10.5px", text: "复制 RSI Probe", title: "复制此事件的 Agent-RSI CLI 探针命令" });
      btnEvProbe.addEventListener("click", () => {
        const pad = Math.max(1.0, (ev.e - ev.s) * 0.5);
        const cmd = buildRsiProbeCmd(probeTarget, {
          lo: Math.max(0, ev.s - pad),
          hi: Math.min(spanMs, ev.e + pad),
          rank: ev.rank,
          lane: evLane,
          op: (ev.kind === "compute" || ev.kind === "comm") ? ev.symbol : "",
        });
        copyToClipboard(cmd, btnEvProbe, onToast, "已复制事件 RSI Probe 命令");
      });
      const btnUnpin = el("button", { class: "mg-caliper-clr", style: "padding:1px 6px;font-size:10.5px", text: "✕" });
      btnUnpin.addEventListener("click", () => {
        pinnedEvent = null;
        renderInspector();
        draw();
      });

      const head = el("div", { class: "mg-insp-head" }, [
        el("span", { class: "mg-insp-badge", style: `background:${badgeBg};color:${badgeFg}`, text: ev.badge || ev.kind.toUpperCase() }),
        el("span", { class: "mg-insp-sym", title: ev.symbol, text: ev.symbol }),
        ev.rank != null ? el("span", { class: "mg-insp-chip", text: `Rank ${ev.rank}` }) : null,
        ev.stream != null && ev.stream !== "" ? el("span", { class: "mg-insp-chip", text: `Stream ${ev.stream}` }) : null,
        ev.mergedCnt && ev.mergedCnt > 1 ? el("span", { class: "mg-insp-chip", text: `Merged ×${ev.mergedCnt}` }) : null,
        btnFocusEv,
        btnEvLink,
        btnEvProbe,
        btnUnpin,
      ]);
      inspectorStrip.appendChild(head);

      const dur = Math.max(0, ev.e - ev.s);
      const grid = el("div", { class: "mg-insp-grid" }, [
        el("span", { html: `Range: <b>${ev.s.toFixed(3)} → ${ev.e.toFixed(3)} ms</b>` }),
        el("span", { html: `Duration: <b>${fmtDurAdaptive(dur)}</b>` }),
        ev.nvtx ? el("span", { html: `NVTX / Module: <b>${esc(ev.nvtx)}</b>` }) : null,
        ev.pg ? el("span", { html: `PG: <b>${esc(ev.pg)}</b>` }) : null,
        ev.straggler != null ? el("span", { html: `Straggler: <b style="color:${p.commBody}">Rank ${esc(ev.straggler)}</b>` }) : null,
      ]);

      if (ev.kind === "comm" && ev.waitMs != null && ev.bodyMs != null) {
        const tot = Math.max(1e-6, ev.waitMs + ev.bodyMs);
        const wPct = (100 * ev.waitMs) / tot;
        const bPct = 100 - wPct;
        grid.appendChild(
          el("span", { class: "mg-insp-wb" }, [
            el("span", { html: `Wait w_p <b>${fmtDurAdaptive(ev.waitMs)}</b> (${wPct.toFixed(0)}%)` }),
            el("span", { class: "mg-insp-wb-bar" }, [
              wPct > 0 ? el("span", { style: `width:${wPct.toFixed(1)}%;background:${p.commWait}` }) : null,
              bPct > 0 ? el("span", { style: `width:${bPct.toFixed(1)}%;background:${p.commBody}` }) : null,
            ]),
            el("span", { html: `Body c_p <b>${fmtDurAdaptive(ev.bodyMs)}</b> (${bPct.toFixed(0)}%)` }),
          ])
        );
      }
      inspectorStrip.appendChild(grid);

      // Concurrent overlapping activity scan on same rank
      const { slice } = getActiveSlice();
      const rl = slice && slice.per_rank && ev.rank != null ? slice.per_rank[String(ev.rank)] : null;
      if (rl && dur > 1e-6) {
        const ovItems = [];
        if (ev.kind !== "compute" && rl.compute) {
          const mC = mergeIntervalsClamped(rl.compute, ev.s, ev.e);
          const ms = sumIntervals(mC);
          if (ms > 1e-4) ovItems.push(`Compute ${fmtDurAdaptive(ms)} (${Math.min(100, (100 * ms) / dur).toFixed(0)}%)`);
        }
        if (ev.kind !== "comm" && rl.comm) {
          const mCm = mergeIntervalsClamped(rl.comm, ev.s, ev.e);
          const ms = sumIntervals(mCm);
          if (ms > 1e-4) ovItems.push(`NCCL Comm ${fmtDurAdaptive(ms)} (${Math.min(100, (100 * ms) / dur).toFixed(0)}%)`);
        }
        if (ev.kind !== "h2d" && ev.kind !== "d2h") {
          const mD = unionMerged([mergeIntervalsClamped(rl.h2d, ev.s, ev.e), mergeIntervalsClamped(rl.d2h, ev.s, ev.e)]);
          const ms = sumIntervals(mD);
          if (ms > 1e-4) ovItems.push(`DMA ${fmtDurAdaptive(ms)} (${Math.min(100, (100 * ms) / dur).toFixed(0)}%)`);
        }
        inspectorStrip.appendChild(
          el("div", { class: "mg-insp-ov" }, [
            el("span", { html: ovItems.length ? `Concurrent Overlap: <b>${esc(ovItems.join(" · "))}</b>` : "Concurrent Overlap: <span>None (100% Exposed / Serial)</span>" }),
          ])
        );
      }
    }

    function draw() {
      if (disposed || mode === "graph") return;
      const ctx = canvas.getContext && canvas.getContext("2d");
      if (!ctx) return;
      const tk = readCssTokens();
      const p = nsightPalette(nsDark);
      const { slice, source } = getActiveSlice();
      const { lanes, totalH } = layoutMetrics(slice);

      const measuredW = canvasWrap.clientWidth || (canvasWrap.getBoundingClientRect ? canvasWrap.getBoundingClientRect().width : 0) || 0;
      const cssW = measuredW > 0 ? Math.max(360, Math.floor(measuredW)) : 1040;
      const padL = cssW < 560 ? 136 : 190;
      lastCssW = cssW;
      lastPadL = padL;

      const dpr = (typeof window !== "undefined" && window.devicePixelRatio) ? Math.min(3, Math.max(1, window.devicePixelRatio)) : 1;
      const pw = Math.max(1, cssW - padL - PAD_R);

      // 1. Top 48px Nsight Minimap
      drawMinimap(p, tk, cssW, padL, pw, dpr);

      // 2. Main Canvas setup (only resize backing store when pixel dims actually change)
      const targetW = Math.round(cssW * dpr);
      const targetH = Math.round(totalH * dpr);
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }
      canvas.style.height = totalH + "px";
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, cssW, totalH);

      const vSpan = Math.max(1e-6, viewHi - viewLo);
      const tx = (ms) => padL + ((ms - viewLo) / vSpan) * pw;

      // Full background
      ctx.fillStyle = p.bg;
      ctx.fillRect(0, 0, cssW, totalH);

      // Left Gutter base
      ctx.fillStyle = p.gutterBg;
      ctx.fillRect(0, 0, padL, totalH);

      // Top Precision Time Ruler surface
      ctx.fillStyle = p.rulerBg;
      ctx.fillRect(0, 0, cssW, RULER_H);
      ctx.strokeStyle = p.border;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, RULER_H - 0.5);
      ctx.lineTo(cssW, RULER_H - 0.5);
      ctx.stroke();

      // Gutter vertical divider
      ctx.strokeStyle = p.gutterDiv;
      ctx.beginPath();
      ctx.moveTo(padL - 0.5, 0);
      ctx.lineTo(padL - 0.5, totalH);
      ctx.stroke();

      // Hatch pattern for Comm Wait w_p
      const hatchKey = `${p.commWait}|${nsDark ? 1 : 0}`;
      if (cachedHatchKey !== hatchKey) {
        cachedHatchPat = makeHatchPattern(ctx, p.commWaitBg, hexToRgba(p.commWait, nsDark ? 0.85 : 0.72));
        cachedHatchKey = hatchKey;
      }
      const hatchWait = cachedHatchPat || p.commWait;

      const perRank = (slice && slice.per_rank) || {};
      const activeBarriers = (slice && slice.barriers && slice.barriers.length) ? slice.barriers : (sw.overview.barriers || []);
      const activeSyncs = (slice && slice.syncs && slice.syncs.length) ? slice.syncs : (sw.overview.syncs || []);

      if (source === "overview" && !liveTimer && sw.schema === "swimlane.v2" && !canLiveFetch) {
        setLivePill("", "○ 全步概览 (离线)");
      } else if (source === "focus" && !liveTimer && sw.schema === "swimlane.v2") {
        setLivePill("live", canLiveFetch ? "● 热点高清 · 实时索引就绪" : "● 热点高清 (内嵌)");
      }

      // 3. Left Gutter Header inside top ruler strip: ▼ GPU · Rank N + busy %
      ctx.fillStyle = p.nvGreen;
      ctx.beginPath();
      ctx.arc(11, RULER_H / 2, 3.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = p.ink;
      ctx.font = `700 10.5px ${tk.mono}`;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      const treeHead = mode === "single" ? `v GPU · Rank ${curRank}` : `v GPU · ${ranks.length} Ranks`;
      ctx.fillText(treeHead, 20, RULER_H / 2 + 0.5);

      const headerRl = perRank[mode === "single" ? curRank : ranks[0]] || {};
      const headerBusy = computeRangeBreakdown(headerRl, viewLo, viewHi).busyPct;
      if (padL >= 165) {
        const bTxt = `${headerBusy.toFixed(0)}%`;
        ctx.fillStyle = p.pillBg;
        ctx.fillRect(padL - 42, 5, 34, RULER_H - 10);
        ctx.strokeStyle = p.nvGreen;
        ctx.lineWidth = 0.8;
        ctx.strokeRect(padL - 41.5, 5.5, 33, RULER_H - 11);
        ctx.fillStyle = p.nvGreen;
        ctx.font = `700 9.5px ${tk.mono}`;
        ctx.textAlign = "center";
        ctx.fillText(bTxt, padL - 25, RULER_H / 2 + 0.5);
      }

      // 4. Precision Top Time Ruler ticks + vertical hairline gridlines
      const ticks = computeNiceTicks(viewLo, viewHi, Math.max(4, Math.min(11, Math.floor(pw / 105))));
      ctx.strokeStyle = p.border;
      ctx.lineWidth = 1;
      for (const mv of ticks.minors) {
        const x = tx(mv);
        if (x < padL || x > padL + pw) continue;
        ctx.beginPath();
        ctx.moveTo(x, RULER_H - 4);
        ctx.lineTo(x, RULER_H - 1);
        ctx.stroke();
      }
      ctx.font = `500 9.5px ${tk.mono}`;
      ctx.textBaseline = "top";
      for (const tv of ticks.majors) {
        const x = tx(tv);
        if (x < padL || x > padL + pw) continue;
        // Major tick in ruler
        ctx.strokeStyle = p.ink3;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(x, RULER_H - 8);
        ctx.lineTo(x, RULER_H - 1);
        ctx.stroke();

        // Hairline gridline through plot
        ctx.strokeStyle = p.grid;
        ctx.beginPath();
        ctx.moveTo(x + 0.5, RULER_H);
        ctx.lineTo(x + 0.5, totalH - PAD_B);
        ctx.stroke();

        ctx.fillStyle = p.ink2;
        const lbl = fmtRulerTick(tv, vSpan);
        const nearL = x - padL < 28;
        const nearR = (padL + pw) - x < 28;
        ctx.textAlign = nearL ? "left" : (nearR ? "right" : "center");
        ctx.fillText(lbl, nearL ? x + 2 : (nearR ? x - 2 : x), 4);
      }

      const spot = activeSpotlight();

      function drawLaneChrome(ln, idx, utilTxt, subTxt, accentCol) {
        // Plot track background (alternating subtle Nsight slate rows)
        ctx.fillStyle = (idx % 2 === 0) ? p.laneBgA : p.laneBgB;
        ctx.fillRect(padL, ln.y, pw, ln.h);
        // Subtle vertical gridlines re-drawn lightly inside lane so tracks feel crisp
        ctx.strokeStyle = p.gridSub;
        ctx.lineWidth = 1;
        for (const tv of ticks.majors) {
          const x = tx(tv);
          if (x <= padL + 1 || x >= padL + pw - 1) continue;
          ctx.beginPath();
          ctx.moveTo(x + 0.5, ln.y);
          ctx.lineTo(x + 0.5, ln.y + ln.h);
          ctx.stroke();
        }
        // Row bottom hairline separator
        ctx.strokeStyle = p.grid;
        ctx.beginPath();
        ctx.moveTo(0, ln.y + ln.h + 0.5);
        ctx.lineTo(cssW, ln.y + ln.h + 0.5);
        ctx.stroke();

        // Gutter background + tree branch lines
        ctx.fillStyle = (idx % 2 === 0) ? p.gutterBg : p.gutterAlt;
        ctx.fillRect(0, ln.y, padL - 1, ln.h);

        // Tree stem + branch
        const stemX = 11;
        const midY = ln.y + ln.h / 2;
        ctx.strokeStyle = p.treeLine;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(stemX + 0.5, ln.y);
        ctx.lineTo(stemX + 0.5, ln.isLast ? midY : ln.y + ln.h + 1);
        ctx.moveTo(stemX + 0.5, midY + 0.5);
        ctx.lineTo(stemX + 7, midY + 0.5);
        ctx.stroke();

        // Small colored lane indicator bar
        if (accentCol) {
          ctx.fillStyle = accentCol;
          ctx.fillRect(20, ln.y + 4, 2.5, Math.max(8, ln.h - 8));
        }

        // Title & optional stream subtitle
        const txLeft = accentCol ? 27 : 22;
        const hasSub = Boolean(subTxt && ln.h >= 28);
        ctx.fillStyle = ln.id === "overlap" ? p.ink : p.ink;
        ctx.font = `600 ${ln.h >= 26 ? 10.5 : 9.5}px ${tk.mono}`;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        const maxTitlePx = padL - txLeft - (utilTxt ? 48 : 8);
        const titleChars = Math.max(6, Math.floor(maxTitlePx / 6.3));
        const tStr = ln.title.length > titleChars ? ln.title.slice(0, titleChars - 1) + "…" : ln.title;
        ctx.fillText(tStr, txLeft, hasSub ? ln.y + ln.h * 0.35 : midY + 0.5);

        if (hasSub) {
          ctx.fillStyle = p.ink3;
          ctx.font = `500 9px ${tk.mono}`;
          const subChars = Math.max(6, Math.floor(maxTitlePx / 5.4));
          const sStr = subTxt.length > subChars ? subTxt.slice(0, subChars - 1) + "…" : subTxt;
          ctx.fillText(sStr, txLeft, ln.y + ln.h * 0.72);
        }

        // Right-aligned tabular util % pill
        if (utilTxt && padL >= 145) {
          const pillW = 40;
          const pillH = 14;
          const px = padL - pillW - 6;
          const py = midY - pillH / 2;
          ctx.fillStyle = p.pillBg;
          ctx.fillRect(px, py, pillW, pillH);
          ctx.strokeStyle = p.pillBd;
          ctx.lineWidth = 0.8;
          ctx.strokeRect(px + 0.4, py + 0.4, pillW - 0.8, pillH - 0.8);
          ctx.fillStyle = p.ink2;
          ctx.font = `600 9px ${tk.mono}`;
          ctx.textAlign = "right";
          ctx.fillText(utilTxt, px + pillW - 4, midY + 0.5);
        }
      }

      function drawNvtxBlocks(list, rankKey, y, h) {
        if (!list || !list.length) return;
        for (let i = 0; i < list.length; i++) {
          const it = list[i];
          const s = Number(it[0]), e = Number(it[1]);
          if (e < viewLo || s > viewHi) continue;
          const x1 = Math.max(padL, tx(s));
          const x2 = Math.min(padL + pw, tx(e));
          const w = Math.max(1.5, x2 - x1);
          const lbl = String(it[2] || it[3] || "NVTX");
          const ph = String(it[3] || lbl);
          const fill = nvtxBandColor(ph + " " + lbl, p);
          const topCol = nvtxAccentColor(ph + " " + lbl, p);
          drawNsightBlock(ctx, x1, y, w, h, fill, lbl, p.ink, p.border, p, tk, {
            topBar: topCol,
            selected: isSamePinned("nvtx", rankKey, s, e),
          });
        }
      }

      function drawComputeBlocks(list, rankKey, y, h, showLabels) {
        if (!list) return;
        for (let i = 0; i < list.length; i++) {
          const it = list[i];
          const s = Number(it[0]), e = Number(it[1]);
          if (e < viewLo || s > viewHi) continue;
          const x1 = Math.max(padL, tx(s));
          const x2 = Math.min(padL + pw, tx(e));
          const w = Math.max(1.0, x2 - x1);
          const catKey = l1KeyFromLegacy(it[2]);
          const col = l1Color(catKey, nsDark);
          const lbl = showLabels ? String(it[3] || catKey) : "";
          const dimmed = spot != null && spot !== catKey;
          drawNsightBlock(ctx, x1, y, w, h, col, lbl, l1LabelInk(catKey, nsDark), null, p, tk, {
            dimmed,
            selected: isSamePinned("compute", rankKey, s, e),
          });
        }
      }

      function drawCommBlocks(list, rankKey, y, h, showLabels) {
        if (!list) return;
        const isPgSpot = spot != null && String(spot).startsWith("comm_pg:");
        for (let i = 0; i < list.length; i++) {
          const it = list[i];
          const s = Number(it[0]), e = Number(it[1]);
          if (e < viewLo || s > viewHi) continue;
          const rv = it[2] != null ? Math.max(s, Math.min(e, Number(it[2]))) : s;
          const op = String(it[3] || "Comm");
          const pg = String(it[4] || "");
          const isStrag = Boolean(it[5]);
          const isSel = isSamePinned("comm", rankKey, s, e);
          const pgMatch = isPgSpot && matchesSpotlightPg(spot, pg);

          // 1. Barrier Wait (w_p): [s, rv] crisp diagonal amber hatch
          if (rv > s + 0.002) {
            const wx1 = Math.max(padL, tx(s));
            const wx2 = Math.min(padL + pw, tx(rv));
            const ww = Math.max(1.0, wx2 - wx1);
            const wMs = rv - s;
            const wLbl = showLabels ? `WAIT ${fmtDurAdaptive(wMs)}` : "";
            const dimmed = spot != null && (isPgSpot ? !pgMatch : (spot !== "comm_wait" && spot !== "comm"));
            drawNsightBlock(ctx, wx1, y, ww, h, hatchWait, wLbl, p.commWait, p.commWait, p, tk, {
              dimmed,
              selected: isSel,
              textPill: true,
            });
          }
          // 2. Comm Body (c_p): [rv, e] solid crisp crimson
          if (e > rv + 0.002) {
            const bx1 = Math.max(padL, tx(rv));
            const bx2 = Math.min(padL + pw, tx(e));
            const bw = Math.max(1.0, bx2 - bx1);
            const pgShort = pg ? shortPgLabel(pg) : "";
            const bLbl = showLabels ? (pgShort ? `${pgShort} ${op}` : op) : "";
            const dimmed = spot != null && (isPgSpot ? !pgMatch : (spot !== "comm_body" && spot !== "comm"));
            drawNsightBlock(ctx, bx1, y, bw, h, p.commBody, bLbl, "#ffffff", null, p, tk, {
              dimmed,
              selected: isSel,
              topBar: isStrag ? "#fde047" : null,
            });
          }
        }
      }

      function drawDmaBlocks(list, rankKey, kind, y, h, fillCol, defaultLbl, showLabels) {
        if (!list) return;
        const dimmed = spot != null && spot !== "dma";
        for (let i = 0; i < list.length; i++) {
          const it = list[i];
          const s = Number(it[0]), e = Number(it[1]);
          if (e < viewLo || s > viewHi) continue;
          const x1 = Math.max(padL, tx(s));
          const x2 = Math.min(padL + pw, tx(e));
          const w = Math.max(1.0, x2 - x1);
          drawNsightBlock(ctx, x1, y, w, h, fillCol, showLabels ? (it[2] || defaultLbl) : "", nsDark ? "#080c10" : "#ffffff", null, p, tk, {
            dimmed,
            selected: isSamePinned(kind, rankKey, s, e),
          });
        }
      }

      function drawSyncBlocks(list, rankKey, y, h) {
        if (!list || !list.length) return;
        for (let i = 0; i < list.length; i++) {
          const sy = list[i];
          if (String(sy.rank) !== String(rankKey)) continue;
          const s = Number(sy.t_ms);
          const e = s + Math.max(0.05, Number(sy.dur_ms || 0));
          if (e < viewLo || s > viewHi) continue;
          const x1 = Math.max(padL, tx(s));
          const x2 = Math.min(padL + pw, tx(e));
          const w = Math.max(2.5, x2 - x1);
          drawNsightBlock(ctx, x1, y, w, h, p.syncCol, String(sy.kind || "Sync"), "#ffffff", null, p, tk, {
            selected: isSamePinned("sync", rankKey, s, e),
          });
        }
      }

      function drawOverlapBlocks(list, rankKey, y, h) {
        if (!list) return;
        for (let i = 0; i < list.length; i++) {
          const it = list[i];
          const s = Number(it[0]), e = Number(it[1]), st = Number(it[2] || 0);
          if (st === 0 || e < viewLo || s > viewHi) continue;
          const x1 = Math.max(padL, tx(s));
          const x2 = Math.min(padL + pw, tx(e));
          const w = Math.max(1.0, x2 - x1);
          const col = overlapColor(st, p);
          const lbl = OV_STATE_NAMES[st] || "";
          const dimmed = spot != null && spot !== "overlap" && !(spot === "comm_body" && st === 3);
          const ink = (nsDark && (st === 2 || st === 4)) ? "#080c10" : "#ffffff";
          drawNsightBlock(ctx, x1, y, w, h, col, lbl, ink, null, p, tk, {
            dimmed,
            selected: isSamePinned("overlap", rankKey, s, e),
          });
        }
      }

      lastDrawnBarriers = showBarriers ? selectViewportBarriers(activeBarriers, tx, padL, pw) : [];

      if (mode === "single") {
        const rl = perRank[curRank] || {};
        const st = rl.stats || {};
        const laneAccent = {
          nvtx: p.ovCompComm,
          compute: p.nvGreen,
          comm: p.commBody,
          h2d: p.dmaH2d,
          d2h: p.dmaD2h,
          sync: p.syncCol,
          overlap: p.ovCompComm,
        };

        for (let i = 0; i < lanes.length; i++) {
          const ln = lanes[i];
          let sub = ln.sub;
          let util = "";
          if (ln.id === "compute") {
            sub = formatStreamsSub(st.compute, "CUDA Kernels");
            util = computeLaneUtilText(rl, "compute", viewLo, viewHi);
          } else if (ln.id === "comm") {
            sub = formatStreamsSub(st.comm, "Wait w_p | Body c_p");
            util = computeLaneUtilText(rl, "comm", viewLo, viewHi);
          } else if (ln.id === "h2d") {
            util = computeLaneUtilText(rl, "h2d", viewLo, viewHi);
          } else if (ln.id === "d2h") {
            util = computeLaneUtilText(rl, "d2h", viewLo, viewHi);
          } else if (ln.id === "sync") {
            const cnt = activeSyncs.filter((sy) => String(sy.rank) === curRank && sy.t_ms >= viewLo && sy.t_ms <= viewHi).length;
            util = `${cnt}x`;
          } else if (ln.id === "overlap") {
            util = computeLaneUtilText(rl, "overlap", viewLo, viewHi);
            // Dashed separator above Overlap summary row
            ctx.save();
            ctx.strokeStyle = p.gutterDiv;
            if (ctx.setLineDash) ctx.setLineDash([4, 3]);
            ctx.beginPath();
            ctx.moveTo(6, ln.y - 3);
            ctx.lineTo(cssW - PAD_R, ln.y - 3);
            ctx.stroke();
            ctx.restore();
          }
          drawLaneChrome(ln, i, util, sub, laneAccent[ln.id]);

          if (ln.id === "nvtx") drawNvtxBlocks(getNvtxList(rl), curRank, ln.y + 2, ln.h - 4);
          else if (ln.id === "compute") drawComputeBlocks(rl.compute, curRank, ln.y + 3, ln.h - 6, true);
          else if (ln.id === "comm") drawCommBlocks(rl.comm, curRank, ln.y + 3, ln.h - 6, true);
          else if (ln.id === "h2d") drawDmaBlocks(rl.h2d, curRank, "h2d", ln.y + 3, ln.h - 6, p.dmaH2d, "H2D", true);
          else if (ln.id === "d2h") drawDmaBlocks(rl.d2h, curRank, "d2h", ln.y + 3, ln.h - 6, p.dmaD2h, "D2H", true);
          else if (ln.id === "sync") drawSyncBlocks(activeSyncs, curRank, ln.y + 3, ln.h - 6);
          else if (ln.id === "overlap") drawOverlapBlocks(rl.overlap, curRank, ln.y + 3, ln.h - 6);
        }

        // Delicate Rendezvous / Sync vertical hairlines in single-rank mode
        if (showBarriers) {
          const commLn = lanes.find((l) => l.id === "comm");
          const compLn = lanes.find((l) => l.id === "compute");
          const d2hLn = lanes.find((l) => l.id === "d2h");
          ctx.save();
          if (commLn) {
            if (ctx.setLineDash) ctx.setLineDash([2, 3]);
            ctx.lineWidth = 1;
            for (const b of lastDrawnBarriers) {
              const bx = tx(b.t_ms);
              ctx.strokeStyle = hexToRgba(p.barrierCol, 0.72);
              ctx.beginPath();
              ctx.moveTo(bx + 0.5, commLn.y - 2);
              ctx.lineTo(bx + 0.5, commLn.y + commLn.h + 2);
              ctx.stroke();
              drawDiamond(ctx, bx + 0.5, commLn.y + 2, 3, p.barrierCol, p.bg);
            }
          }
          if (compLn && d2hLn) {
            if (ctx.setLineDash) ctx.setLineDash([]);
            ctx.lineWidth = 1.2;
            for (const sy of activeSyncs) {
              if (String(sy.rank) !== curRank) continue;
              if (sy.t_ms < viewLo || sy.t_ms > viewHi) continue;
              const sx = tx(sy.t_ms);
              ctx.strokeStyle = hexToRgba(p.syncCol, 0.75);
              ctx.beginPath();
              ctx.moveTo(sx + 0.5, compLn.y);
              ctx.lineTo(sx + 0.5, d2hLn.y + d2hLn.h);
              ctx.stroke();
            }
          }
          ctx.restore();
        }
      } else {
        // Multi-rank synchronized view: top 60% Compute (L1) + bottom 40% Comm (w_p hatch | c_p crimson)
        const laneByRank = {};
        let firstRankY = null;
        let lastRankBot = null;

        for (let i = 0; i < lanes.length; i++) {
          const ln = lanes[i];
          if (ln.id === "nvtx") {
            drawLaneChrome(ln, i, "", "", p.ovCompComm);
            drawNvtxBlocks(getNvtxList(perRank[ln.rank] || {}), ln.rank, ln.y + 2, ln.h - 4);
            continue;
          }
          laneByRank[ln.rank] = ln;
          if (firstRankY == null) firstRankY = ln.y;
          lastRankBot = ln.y + ln.h;

          const rl = perRank[ln.rank] || {};
          const util = computeLaneUtilText(rl, "rank", viewLo, viewHi);
          drawLaneChrome(ln, i, util, ln.sub, p.nvGreen);

          const innerH = ln.h - 4;
          const hComp = Math.max(6, Math.floor(innerH * 0.58));
          const hComm = Math.max(4, innerH - hComp - 1);
          const yComp = ln.y + 2;
          const yComm = yComp + hComp + 1;

          // Subtle horizontal micro-divider between Compute and Comm inside rank row
          ctx.fillStyle = p.grid;
          ctx.fillRect(padL, yComp + hComp, pw, 1);

          drawComputeBlocks(rl.compute, ln.rank, yComp, hComp, hComp >= 13);
          // Micro DMA ticks on top/bottom edges of Compute strip
          drawDmaBlocks(rl.d2h, ln.rank, "d2h", yComp, Math.max(2, Math.floor(hComp * 0.28)), p.dmaD2h, "", false);
          drawDmaBlocks(rl.h2d, ln.rank, "h2d", yComp + hComp - Math.max(2, Math.floor(hComp * 0.28)), Math.max(2, Math.floor(hComp * 0.28)), p.dmaH2d, "", false);
          drawCommBlocks(rl.comm, ln.rank, yComm, hComm, hComm >= 12);
        }

        // Delicate Nsight Collective Rendezvous Connectors (thin thread + tiny diamond markers + crisp straggler dot)
        if (showBarriers && firstRankY != null && lastRankBot != null) {
          ctx.save();
          for (const b of lastDrawnBarriers) {
            const bx = tx(b.t_ms);
            const isSelB = isSamePinned("barrier", b.straggler_rank, b.t_ms, b.t_ms + (b.dur_ms || 0));
            if (ctx.setLineDash) ctx.setLineDash(isSelB ? [] : [2, 3]);
            ctx.lineWidth = isSelB ? 1.6 : 1;
            ctx.strokeStyle = isSelB ? p.nvGreenHi : hexToRgba(p.barrierCol, nsDark ? 0.58 : 0.65);
            ctx.beginPath();
            ctx.moveTo(bx + 0.5, firstRankY);
            ctx.lineTo(bx + 0.5, lastRankBot);
            ctx.stroke();

            // Crisp small diamond marker at top of rendezvous thread
            drawDiamond(ctx, bx + 0.5, firstRankY + 3, 3.2, isSelB ? p.nvGreenHi : p.barrierCol, p.bg);

            // Straggler indicator on the straggler rank's Comm strip
            const sln = laneByRank[String(b.straggler_rank)];
            if (sln) {
              const innerH = sln.h - 4;
              const hComp = Math.max(6, Math.floor(innerH * 0.58));
              const cy = sln.y + 2 + hComp + 1 + Math.max(2, (innerH - hComp - 1) / 2);
              ctx.fillStyle = isSelB ? p.nvGreenHi : p.commBody;
              ctx.strokeStyle = p.bg;
              ctx.lineWidth = 1.2;
              ctx.beginPath();
              ctx.arc(bx + 0.5, cy, 3.0, 0, Math.PI * 2);
              ctx.fill();
              ctx.stroke();
            }
          }
          // Per-rank sync ticks
          if (ctx.setLineDash) ctx.setLineDash([]);
          ctx.lineWidth = 1.4;
          for (const sy of activeSyncs) {
            if (sy.t_ms < viewLo || sy.t_ms > viewHi) continue;
            const sln = laneByRank[String(sy.rank)];
            if (!sln) continue;
            const sx = tx(sy.t_ms);
            ctx.strokeStyle = hexToRgba(p.syncCol, 0.85);
            ctx.beginPath();
            ctx.moveTo(sx + 0.5, sln.y + 1);
            ctx.lineTo(sx + 0.5, sln.y + sln.h - 1);
            ctx.stroke();
          }
          ctx.restore();
        }
      }

      // 5. Active Range Measurement Caliper / Drag Overlay (NVIDIA Green #76B900)
      let calX1 = null, calX2 = null, calDtMs = 0;
      if (dragStart != null && dragCur != null && Math.abs(dragCur - dragStart) >= 4) {
        calX1 = Math.max(padL, Math.min(dragStart, dragCur));
        calX2 = Math.min(padL + pw, Math.max(dragStart, dragCur));
        calDtMs = ((calX2 - calX1) / pw) * vSpan;
      } else if (caliper && caliper.hi > viewLo && caliper.lo < viewHi) {
        calX1 = Math.max(padL, tx(caliper.lo));
        calX2 = Math.min(padL + pw, tx(caliper.hi));
        calDtMs = caliper.hi - caliper.lo;
      }
      if (calX1 != null && calX2 != null && calX2 - calX1 >= 2) {
        ctx.save();
        ctx.fillStyle = p.nvGreenWash;
        ctx.fillRect(calX1, RULER_H, calX2 - calX1, totalH - RULER_H - PAD_B);
        ctx.strokeStyle = p.nvGreen;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(calX1 + 0.5, RULER_H);
        ctx.lineTo(calX1 + 0.5, totalH - PAD_B);
        ctx.moveTo(calX2 - 0.5, RULER_H);
        ctx.lineTo(calX2 - 0.5, totalH - PAD_B);
        ctx.stroke();

        // Floating Δt caliper pill centered in ruler
        const dtTxt = `Δ ${fmtDurAdaptive(calDtMs)}`;
        ctx.font = `700 9.5px ${tk.mono}`;
        const pillW = Math.max(54, dtTxt.length * 6.2 + 12);
        const cx = Math.max(padL + pillW / 2 + 2, Math.min(padL + pw - pillW / 2 - 2, (calX1 + calX2) / 2));
        ctx.fillStyle = p.nvGreen;
        ctx.fillRect(cx - pillW / 2, 3, pillW, RULER_H - 6);
        ctx.fillStyle = "#080c10";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(dtTxt, cx, RULER_H / 2);
        ctx.restore();
      }

      // 6. Synchronized Vertical Crosshair + Floating Ruler Timestamp Pill
      if (hoverX != null && hoverX >= padL && hoverX <= padL + pw) {
        const hoverT = viewLo + ((hoverX - padL) / pw) * vSpan;
        ctx.save();
        ctx.strokeStyle = hexToRgba(p.nvGreen, 0.8);
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(hoverX + 0.5, RULER_H);
        ctx.lineTo(hoverX + 0.5, totalH - PAD_B);
        ctx.stroke();

        // Floating monospace timestamp pill pinned to top ruler
        const tTxt = fmtCrosshairTime(hoverT, vSpan);
        ctx.font = `700 9.5px ${tk.mono}`;
        const pillW = Math.max(58, tTxt.length * 6.2 + 12);
        const px = Math.max(padL + 2, Math.min(padL + pw - pillW - 2, hoverX - pillW / 2));
        ctx.fillStyle = p.nvGreen;
        ctx.fillRect(px, 3, pillW, RULER_H - 7);
        // Tiny pointer triangle
        ctx.beginPath();
        ctx.moveTo(hoverX - 3.5, RULER_H - 4);
        ctx.lineTo(hoverX + 3.5, RULER_H - 4);
        ctx.lineTo(hoverX, RULER_H);
        ctx.closePath();
        ctx.fill();
        ctx.fillStyle = "#080c10";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(tTxt, px + pillW / 2, (RULER_H - 4) / 2 + 1.5);
        ctx.restore();
      }

      updateZoomBar();
    }

    function findSpan(list, tMs) {
      if (!list) return null;
      for (let i = 0; i < list.length; i++) {
        if (Number(list[i][0]) <= tMs && tMs <= Number(list[i][1])) return list[i];
      }
      return null;
    }

    function findNearestBarrier(tMs, tolMs) {
      let best = null, bestD = tolMs;
      for (let i = 0; i < lastDrawnBarriers.length; i++) {
        const d = Math.abs(lastDrawnBarriers[i].t_ms - tMs);
        if (d <= bestD) { bestD = d; best = lastDrawnBarriers[i]; }
      }
      return best;
    }

    function findNearestSync(list, tMs, tolMs, rankFilter) {
      if (!list) return null;
      let best = null, bestD = tolMs;
      for (let i = 0; i < list.length; i++) {
        const sy = list[i];
        if (rankFilter != null && String(sy.rank) !== String(rankFilter)) continue;
        const st = Number(sy.t_ms), dur = Math.max(0, Number(sy.dur_ms || 0));
        const d = (tMs >= st && tMs <= st + dur) ? 0 : Math.min(Math.abs(st - tMs), Math.abs(st + dur - tMs));
        if (d <= bestD) { bestD = d; best = sy; }
      }
      return best;
    }

    function hitTestEvent(x, y, pw, padL) {
      if (x < padL || x > padL + pw) return null;
      const tMs = viewLo + ((x - padL) / pw) * (viewHi - viewLo);
      const { slice } = getActiveSlice();
      const { lanes } = layoutMetrics(slice);
      const ln = lanes.find((l) => y >= l.y && y <= l.y + l.h);
      if (!ln) return null;
      const perRank = (slice && slice.per_rank) || {};
      const activeSyncs = (slice && slice.syncs && slice.syncs.length) ? slice.syncs : (sw.overview.syncs || []);
      const rk = mode === "single" ? curRank : ln.rank;
      const rl = perRank[rk] || {};
      const p = nsightPalette(nsDark);
      const tolMs = (6 / Math.max(1, pw)) * (viewHi - viewLo);

      // Sync track click
      if (ln.id === "sync") {
        const sy = findNearestSync(activeSyncs, tMs, tolMs, rk);
        if (sy) {
          const s = Number(sy.t_ms), e = s + Math.max(0.05, Number(sy.dur_ms || 0));
          return {
            kind: "sync", rank: rk, s, e,
            badge: "SYNC", badgeBg: p.syncCol, badgeFg: "#ffffff",
            symbol: String(sy.kind || "cudaStreamSynchronize"),
            nvtx: findNvtxContext(rl, s, e),
          };
        }
      }

      // NVTX track click
      if (ln.id === "nvtx") {
        const hit = findSpan(getNvtxList(rl), tMs);
        if (hit) {
          return {
            kind: "nvtx", rank: rk, s: Number(hit[0]), e: Number(hit[1]),
            badge: "NVTX", badgeBg: p.ovCompComm, badgeFg: "#0c0d0f",
            symbol: String(hit[2] || hit[3] || "NVTX"),
            nvtx: String(hit[3] || ""),
          };
        }
      }

      // Determine sub-lane in multi-rank mode
      let targetKind = ln.id;
      if (ln.id === "rank") {
        const hComp = Math.max(6, Math.floor((ln.h - 4) * 0.58));
        targetKind = (y <= ln.y + 2 + hComp) ? "compute" : "comm";
      }

      if (targetKind === "compute") {
        const hit = findSpan(rl.compute, tMs);
        if (hit) {
          const s = Number(hit[0]), e = Number(hit[1]);
          const catKey = l1KeyFromLegacy(hit[2]);
          const sym = resolveSymbol(slice, hit[4], hit[3] || catKey);
          return {
            kind: "compute", rank: rk, s, e,
            badge: (L1_PALETTE[catKey] && L1_PALETTE[catKey].en) || catKey,
            badgeBg: l1Color(catKey, nsDark),
            badgeFg: l1LabelInk(catKey, nsDark),
            symbol: sym,
            stream: hit[5] != null ? hit[5] : "",
            mergedCnt: hit[6] != null ? Number(hit[6]) : 1,
            nvtx: findNvtxContext(rl, s, e),
          };
        }
      }
      if (targetKind === "comm") {
        const hit = findSpan(rl.comm, tMs);
        if (hit) {
          const s = Number(hit[0]), e = Number(hit[1]);
          const rv = hit[2] != null ? Math.max(s, Math.min(e, Number(hit[2]))) : s;
          const pgStr = String(hit[4] || "");
          const pgTag = pgStr ? shortPgLabel(pgStr) : "";
          const badge = pgTag
            ? (hit[5] ? `NCCL · ${pgTag} · STRAGGLER` : `NCCL · ${pgTag}`)
            : (hit[5] ? "NCCL · STRAGGLER" : "NCCL");
          const sym = resolveSymbol(slice, hit[6], `${pgStr || "NCCL"} ${hit[3] || "Comm"}`);
          return {
            kind: "comm", rank: rk, s, e,
            badge,
            badgeBg: p.commBody, badgeFg: "#ffffff",
            symbol: sym,
            pg: pgStr,
            waitMs: Math.max(0, rv - s),
            bodyMs: Math.max(0, e - rv),
            straggler: hit[5] ? rk : null,
            stream: hit[7] != null ? hit[7] : "",
            nvtx: findNvtxContext(rl, s, e),
          };
        }
      }
      if (targetKind === "h2d") {
        const hit = findSpan(rl.h2d, tMs);
        if (hit) {
          const s = Number(hit[0]), e = Number(hit[1]);
          return {
            kind: "h2d", rank: rk, s, e,
            badge: "DMA HtoD", badgeBg: p.dmaH2d, badgeFg: "#080c10",
            symbol: resolveSymbol(slice, hit[3], hit[2] || "Memcpy HtoD"),
            stream: hit[4] != null ? hit[4] : "",
            nvtx: findNvtxContext(rl, s, e),
          };
        }
      }
      if (targetKind === "d2h") {
        const hit = findSpan(rl.d2h, tMs);
        if (hit) {
          const s = Number(hit[0]), e = Number(hit[1]);
          return {
            kind: "d2h", rank: rk, s, e,
            badge: "DMA DtoH", badgeBg: p.dmaD2h, badgeFg: "#080c10",
            symbol: resolveSymbol(slice, hit[3], hit[2] || "Memcpy DtoH"),
            stream: hit[4] != null ? hit[4] : "",
            nvtx: findNvtxContext(rl, s, e),
          };
        }
      }
      if (targetKind === "overlap") {
        const hit = findSpan(rl.overlap, tMs);
        if (hit && Number(hit[2]) > 0) {
          const s = Number(hit[0]), e = Number(hit[1]), st = Number(hit[2]);
          return {
            kind: "overlap", rank: rk, s, e,
            badge: "OVERLAP", badgeBg: overlapColor(st, p), badgeFg: (nsDark && st === 2) ? "#080c10" : "#ffffff",
            symbol: OV_STATE_NAMES[st] || "Overlap",
            nvtx: findNvtxContext(rl, s, e),
          };
        }
      }
      if (showBarriers) {
        const nearB = findNearestBarrier(tMs, tolMs);
        if (nearB) {
          return {
            kind: "barrier", rank: nearB.straggler_rank,
            s: Number(nearB.t_ms), e: Number(nearB.t_ms) + Math.max(0.05, Number(nearB.dur_ms || 0)),
            badge: "RENDEZVOUS", badgeBg: p.barrierCol, badgeFg: "#080c10",
            symbol: `${nearB.pg || "NCCL"} ${nearB.op || "Collective"} Rendezvous`,
            pg: String(nearB.pg || ""),
            waitMs: Number(nearB.wait_ms || 0),
            bodyMs: Number(nearB.dur_ms || 0),
            straggler: nearB.straggler_rank,
          };
        }
      }
      return null;
    }

    function handleHover(ev) {
      const { x, y, pw, padL } = clientToCoords(canvas, ev);
      hoverX = x;
      hoverY = y;
      if (x < padL || x > padL + pw || y < RULER_H) {
        hideTip();
        draw();
        return;
      }
      const tMs = viewLo + ((x - padL) / pw) * (viewHi - viewLo);
      const { slice } = getActiveSlice();
      const { lanes } = layoutMetrics(slice);
      const ln = lanes.find((l) => y >= l.y && y <= l.y + l.h);
      const perRank = (slice && slice.per_rank) || {};
      const activeSyncs = (slice && slice.syncs && slice.syncs.length) ? slice.syncs : (sw.overview.syncs || []);

      let html = `<b>t = ${fmtCrosshairTime(tMs, viewHi - viewLo)}</b>`;
      const hoveredRank = ln ? (mode === "single" ? curRank : ln.rank) : (mode === "single" ? curRank : null);
      if (ln && hoveredRank != null) {
        const rl = perRank[hoveredRank] || {};
        html += ` · <b>${esc(ln.title)}</b>`;
        const nvHit = findNvtxContext(rl, tMs, tMs);
        if (nvHit) html += `<br>NVTX: <b>${esc(nvHit)}</b>`;
        const cHit = findSpan(rl.compute, tMs);
        const cmHit = findSpan(rl.comm, tMs);
        const hHit = findSpan(rl.h2d, tMs);
        const dHit = findSpan(rl.d2h, tMs);
        const oHit = findSpan(rl.overlap, tMs);
        if (cHit) {
          const dur = Number(cHit[1]) - Number(cHit[0]);
          const sym = resolveSymbol(slice, cHit[4], cHit[3] || cHit[2] || "Compute");
          const sTxt = cHit[5] != null ? ` · s${cHit[5]}` : "";
          const mTxt = cHit[6] && cHit[6] > 1 ? ` (×${cHit[6]})` : "";
          html += `<br>Compute [${esc(cHit[2] || "")}]: <b>${esc(sym.slice(0, 72))}</b>${esc(mTxt)}<br>${fmtNum(cHit[0], 2)}–${fmtNum(cHit[1], 2)} ms (Δ${fmtDurAdaptive(dur)})${esc(sTxt)}`;
        }
        if (cmHit) {
          const s = Number(cmHit[0]), e = Number(cmHit[1]);
          const rv = cmHit[2] != null ? Math.max(s, Math.min(e, Number(cmHit[2]))) : s;
          const wMs = Math.max(0, rv - s), bMs = Math.max(0, e - rv);
          const part = tMs < rv ? "WAIT (w_p)" : "BODY (c_p)";
          const pgStr = String(cmHit[4] || "");
          const pgTag = pgStr ? shortPgLabel(pgStr) : "";
          const badge = pgTag ? `NCCL · ${pgTag}` : "NCCL";
          html += `<br><b>${esc(badge)}</b> ${part}: <b>${esc(cmHit[3] || "Comm")}</b>${pgStr ? ` · ${esc(pgStr)}` : ""}<br>wait=${fmtDurAdaptive(wMs)} · body=${fmtDurAdaptive(bMs)}${cmHit[5] ? " · <b>straggler</b>" : ""}`;
        }
        if (hHit) html += `<br>DMA HtoD: <b>${esc(resolveSymbol(slice, hHit[3], hHit[2] || "H2D").slice(0, 56))}</b> (Δ${fmtDurAdaptive(Number(hHit[1]) - Number(hHit[0]))})`;
        if (dHit) html += `<br>DMA DtoH: <b>${esc(resolveSymbol(slice, dHit[3], dHit[2] || "D2H").slice(0, 56))}</b> (Δ${fmtDurAdaptive(Number(dHit[1]) - Number(dHit[0]))})`;
        if (oHit && oHit[2] > 0) html += `<br>Overlap: <b>${esc(OV_STATE_NAMES[oHit[2]] || "")}</b>`;
      }
      const tolMs = (6 / Math.max(1, pw)) * (viewHi - viewLo);
      if (showBarriers) {
        const nearB = findNearestBarrier(tMs, tolMs);
        if (nearB) {
          html += `<br><b>Rendezvous @ ${fmtNum(nearB.t_ms, 2)} ms</b> · ${esc(nearB.pg || "")} ${esc(nearB.op || "")}<br>wait=${fmtDurAdaptive(nearB.wait_ms)} · body=${fmtDurAdaptive(nearB.dur_ms)} · straggler=<b>Rank ${esc(nearB.straggler_rank)}</b>`;
        }
        const nearS = findNearestSync(activeSyncs, tMs, tolMs, hoveredRank);
        if (nearS) {
          html += `<br><b>Sync @ ${fmtNum(nearS.t_ms, 2)} ms</b> · ${esc(nearS.kind || "Sync")} (Δ${fmtDurAdaptive(nearS.dur_ms)}, Rank ${esc(nearS.rank)})`;
        }
      }
      showTip(ev, html);
      draw();
    }

    function zoomAround(factor, pivotFrac) {
      const frac = Math.max(0, Math.min(1, pivotFrac == null ? 0.5 : pivotFrac));
      const pivot = viewLo + frac * (viewHi - viewLo);
      const newSpan = (viewHi - viewLo) * factor;
      activePresetKey = "";
      clampView(pivot - frac * newSpan, pivot + (1 - frac) * newSpan);
      syncPhaseHighlight();
      draw();
      scheduleLiveFetch();
    }

    // Minimap pointer interaction
    minimapCanvas.addEventListener("mousemove", (ev) => {
      if (mmDrag) return;
      const { x, pw, padL } = clientToCoords(minimapCanvas, ev);
      const vx1 = padL + (viewLo / spanMs) * pw;
      const vx2 = padL + (viewHi / spanMs) * pw;
      if (Math.abs(x - vx1) <= 6 || Math.abs(x - vx2) <= 6) minimapCanvas.style.cursor = "ew-resize";
      else if (x > vx1 + 6 && x < vx2 - 6) minimapCanvas.style.cursor = "grab";
      else minimapCanvas.style.cursor = "crosshair";
    });
    minimapCanvas.addEventListener("mousedown", (ev) => {
      if (ev.button !== 0) return;
      ev.preventDefault();
      hideTip();
      const { x, pw, padL } = clientToCoords(minimapCanvas, ev);
      if (x < padL || x > padL + pw) return;
      const vx1 = padL + (viewLo / spanMs) * pw;
      const vx2 = padL + (viewHi / spanMs) * pw;
      if (Math.abs(x - vx1) <= 6) {
        mmDrag = { kind: "left", startX: x, lo: viewLo, hi: viewHi };
      } else if (Math.abs(x - vx2) <= 6) {
        mmDrag = { kind: "right", startX: x, lo: viewLo, hi: viewHi };
      } else if (x > vx1 && x < vx2) {
        mmDrag = { kind: "move", startX: x, lo: viewLo, hi: viewHi };
        minimapCanvas.style.cursor = "grabbing";
      } else {
        const clickMs = ((x - padL) / pw) * spanMs;
        const curW = viewHi - viewLo;
        activePresetKey = "";
        clampView(clickMs - curW / 2, clickMs + curW / 2);
        syncPhaseHighlight();
        draw();
        mmDrag = { kind: "move", startX: x, lo: viewLo, hi: viewHi };
      }
    });

    const onWindowMouseMove = (ev) => {
      if (disposed || !canvas.isConnected) { dispose(); return; }
      if (mmDrag != null) {
        const { x, pw } = clientToCoords(minimapCanvas, ev);
        const dt = ((x - mmDrag.startX) / Math.max(1, pw)) * spanMs;
        const minSpan = Math.max(1.0, spanMs * 0.0005);
        activePresetKey = "";
        if (mmDrag.kind === "move") {
          clampView(mmDrag.lo + dt, mmDrag.hi + dt);
        } else if (mmDrag.kind === "left") {
          const newLo = Math.max(0, Math.min(mmDrag.hi - minSpan, mmDrag.lo + dt));
          clampView(newLo, mmDrag.hi);
        } else if (mmDrag.kind === "right") {
          const newHi = Math.min(spanMs, Math.max(mmDrag.lo + minSpan, mmDrag.hi + dt));
          clampView(mmDrag.lo, newHi);
        }
        syncPhaseHighlight();
        draw();
        return;
      }
      if (panAnchor == null && dragStart == null) return;
      const { x, pw, padL } = clientToCoords(canvas, ev);
      if (panAnchor != null) {
        const dt = -((x - panAnchor.x) / Math.max(1, pw)) * (panAnchor.hi - panAnchor.lo);
        activePresetKey = "";
        clampView(panAnchor.lo + dt, panAnchor.hi + dt);
        syncPhaseHighlight();
        draw();
      } else if (dragStart != null) {
        dragCur = Math.max(padL, Math.min(padL + pw, x));
        if (dragMode === "caliper") renderCaliperBar();
        draw();
      }
    };

    const finishDrag = (ev) => {
      if (mmDrag != null) {
        mmDrag = null;
        minimapCanvas.style.cursor = "crosshair";
        scheduleLiveFetch();
        return;
      }
      if (panAnchor == null && dragStart == null) return;
      if (panAnchor != null) {
        panAnchor = null;
        scheduleLiveFetch();
        return;
      }
      if (dragStart != null && dragCur != null) {
        const pw = Math.max(1, lastCssW - lastPadL - PAD_R);
        const x1 = Math.max(lastPadL, Math.min(dragStart, dragCur));
        const x2 = Math.min(lastPadL + pw, Math.max(dragStart, dragCur));
        if (x2 - x1 >= 6) {
          const nLo = viewLo + ((x1 - lastPadL) / pw) * (viewHi - viewLo);
          const nHi = viewLo + ((x2 - lastPadL) / pw) * (viewHi - viewLo);
          if (dragMode === "zoom") {
            activePresetKey = "";
            caliper = null;
            clampView(nLo, nHi);
            syncPhaseHighlight();
            scheduleLiveFetch();
          } else {
            // Pin Nsight Range Measurement Caliper!
            caliper = { lo: nLo, hi: nHi };
          }
        } else if (ev && typeof ev.clientX === "number") {
          // Single click (< 6px): pin clicked event in Nsight Event Inspector!
          const coords = clientToCoords(canvas, ev);
          const hit = hitTestEvent(coords.x, coords.y, coords.pw, coords.padL);
          pinnedEvent = hit;
          renderInspector();
        }
      }
      dragStart = null;
      dragCur = null;
      dragMode = null;
      renderCaliperBar();
      draw();
    };

    const onWindowKeyDown = (ev) => {
      if (disposed || !canvas.isConnected) { dispose(); return; }
      if (mode === "graph") {
        if (ev.key === "Escape" && graphSelected) {
          graphSelected = null;
          renderGraphView();
        }
        return;
      }
      if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
      const ae = document.activeElement;
      if (ae && (ae.tagName === "INPUT" || ae.tagName === "TEXTAREA" || ae.tagName === "SELECT" || ae.isContentEditable)) return;
      if (ae !== canvas && !isHovered) return;

      const curSpan = viewHi - viewLo;
      if (ev.key === "ArrowLeft") {
        ev.preventDefault();
        activePresetKey = "";
        clampView(viewLo - curSpan * 0.15, viewHi - curSpan * 0.15);
        syncPhaseHighlight();
        draw();
        scheduleLiveFetch();
      } else if (ev.key === "ArrowRight") {
        ev.preventDefault();
        activePresetKey = "";
        clampView(viewLo + curSpan * 0.15, viewHi + curSpan * 0.15);
        syncPhaseHighlight();
        draw();
        scheduleLiveFetch();
      } else if (ev.key === "+" || ev.key === "=") {
        ev.preventDefault();
        const pw = Math.max(1, lastCssW - lastPadL - PAD_R);
        const frac = (isHovered && hoverX != null && hoverX >= lastPadL) ? (hoverX - lastPadL) / pw : 0.5;
        zoomAround(1 / 1.45, frac);
      } else if (ev.key === "-" || ev.key === "_") {
        ev.preventDefault();
        const pw = Math.max(1, lastCssW - lastPadL - PAD_R);
        const frac = (isHovered && hoverX != null && hoverX >= lastPadL) ? (hoverX - lastPadL) / pw : 0.5;
        zoomAround(1.45, frac);
      } else if (ev.key === "Escape") {
        ev.preventDefault();
        if (caliper || pinnedEvent || lockedCat) {
          caliper = null;
          pinnedEvent = null;
          lockedCat = null;
          syncL1Chips();
          renderCaliperBar();
          renderInspector();
          draw();
        } else {
          activePresetKey = "all";
          clampView(0, spanMs);
          syncPhaseHighlight();
          draw();
          scheduleLiveFetch();
        }
      } else if (ev.key === "0") {
        ev.preventDefault();
        activePresetKey = "all";
        caliper = null;
        clampView(0, spanMs);
        syncPhaseHighlight();
        renderCaliperBar();
        draw();
        scheduleLiveFetch();
      }
    };

    canvas.addEventListener("mouseenter", () => { isHovered = true; });
    canvas.addEventListener("mousemove", (ev) => {
      if (panAnchor != null || dragStart != null || mmDrag != null) return;
      handleHover(ev);
    });
    canvas.addEventListener("mousedown", (ev) => {
      if (ev.button !== 0 && ev.button !== 1) return;
      ev.preventDefault();
      if (typeof canvas.focus === "function") {
        try { canvas.focus({ preventScroll: true }); } catch (_) { canvas.focus(); }
      }
      const { x, pw, padL } = clientToCoords(canvas, ev);
      if (ev.shiftKey || ev.button === 1) {
        hideTip();
        panAnchor = { x, lo: viewLo, hi: viewHi };
      } else if (x >= padL && x <= padL + pw) {
        hideTip();
        dragStart = x;
        dragCur = x;
        dragMode = ev.altKey ? "zoom" : "caliper";
      }
    });
    canvas.addEventListener("mouseleave", () => {
      isHovered = false;
      if (dragStart == null && panAnchor == null && mmDrag == null) {
        hoverX = null;
        hoverY = null;
        hideTip();
        draw();
      }
    });
    canvas.addEventListener("dblclick", (ev) => {
      // Double-clicking inside an active caliper zooms straight to it; otherwise resets to hotspot focus
      if (caliper) {
        const { x, pw, padL } = clientToCoords(canvas, ev);
        const tMs = viewLo + ((x - padL) / pw) * (viewHi - viewLo);
        if (tMs >= caliper.lo && tMs <= caliper.hi) {
          activePresetKey = "";
          clampView(caliper.lo, caliper.hi);
          caliper = null;
          syncPhaseHighlight();
          renderCaliperBar();
          draw();
          scheduleLiveFetch();
          return;
        }
      }
      caliper = null;
      activePresetKey = hasDistinctFocus ? "focus" : "all";
      clampView(hasDistinctFocus ? fw.lo_ms : 0, hasDistinctFocus ? fw.hi_ms : spanMs);
      syncPhaseHighlight();
      renderCaliperBar();
      draw();
      scheduleLiveFetch();
    });
    canvas.addEventListener("wheel", (ev) => {
      ev.preventDefault();
      const { x, pw, padL } = clientToCoords(canvas, ev);
      const frac = Math.max(0, Math.min(1, (x - padL) / pw));
      const factor = ev.deltaY > 0 ? 1.35 : 1 / 1.35;
      zoomAround(factor, frac);
    }, { passive: false });

    btnSingle.addEventListener("click", () => {
      mode = "single";
      syncModeVisibility();
    });
    btnMulti.addEventListener("click", () => {
      mode = "multi";
      syncModeVisibility();
    });
    btnGraph.addEventListener("click", () => {
      mode = "graph";
      syncModeVisibility();
    });
    function applySurfaceTheme(nextDark) {
      nsDark = Boolean(nextDark);
      btnNsDark.classList.toggle("active", nsDark);
      btnNsLight.classList.toggle("active", !nsDark);
      canvasWrap.classList.toggle("mg-nsight-light", !nsDark);
      graphSurface.classList.toggle("mg-nsight-light", !nsDark);
      caliperBar.classList.toggle("light", !nsDark);
      inspectorStrip.classList.toggle("light", !nsDark);
      graphInspector.classList.toggle("light", !nsDark);
      syncL1Chips();
      if (mode === "graph") {
        renderGraphView();
      } else {
        renderCaliperBar();
        renderInspector();
        draw();
      }
    }
    btnNsDark.addEventListener("click", () => {
      nsDarkManual = true;
      applySurfaceTheme(true);
    });
    btnNsLight.addEventListener("click", () => {
      nsDarkManual = true;
      applySurfaceTheme(false);
    });
    rankSel.addEventListener("change", () => { curRank = rankSel.value; renderCaliperBar(); draw(); scheduleLiveFetch(0); });
    barChk.addEventListener("change", () => { showBarriers = barChk.checked; draw(); });
    btnZIn.addEventListener("click", () => zoomAround(0.6, 0.5));
    btnZOut.addEventListener("click", () => zoomAround(1.7, 0.5));
    btnReset.addEventListener("click", () => {
      activePresetKey = "all";
      caliper = null;
      clampView(0, spanMs);
      syncPhaseHighlight();
      renderCaliperBar();
      draw();
      scheduleLiveFetch(0);
    });

    // Global listeners & observers with guaranteed cleanup
    let ro = null;
    let mo = null;
    let mq = null;
    const onMqChange = () => {
      if (disposed || !canvas.isConnected) { dispose(); return; }
      if (!nsDarkManual) {
        applySurfaceTheme(isDarkSurface(readCssTokens()));
        return;
      }
      if (mode === "graph") renderGraphView();
      else draw();
    };
    const onWindowBlur = () => {
      finishDrag();
      hideTip();
    };

    function dispose() {
      if (disposed) return;
      disposed = true;
      if (liveTimer) { clearTimeout(liveTimer); liveTimer = null; }
      if (liveAbort) { try { liveAbort.abort(); } catch (_) {} liveAbort = null; }
      if (rafId != null && typeof cancelAnimationFrame === "function") {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
      if (ro) { try { ro.disconnect(); } catch (_) {} ro = null; }
      if (mo) { try { mo.disconnect(); } catch (_) {} mo = null; }
      if (mq) {
        try {
          if (mq.removeEventListener) mq.removeEventListener("change", onMqChange);
          else if (mq.removeListener) mq.removeListener(onMqChange);
        } catch (_) {}
        mq = null;
      }
      if (typeof window !== "undefined" && window.removeEventListener) {
        window.removeEventListener("mousemove", onWindowMouseMove);
        window.removeEventListener("mouseup", finishDrag);
        window.removeEventListener("keydown", onWindowKeyDown);
        window.removeEventListener("blur", onWindowBlur);
      }
    }

    if (typeof window !== "undefined" && window.addEventListener) {
      window.addEventListener("mousemove", onWindowMouseMove);
      window.addEventListener("mouseup", finishDrag);
      window.addEventListener("keydown", onWindowKeyDown);
      window.addEventListener("blur", onWindowBlur);
    }
    if (typeof ResizeObserver === "function") {
      ro = new ResizeObserver((entries) => {
        if (disposed || !canvas.isConnected) { dispose(); return; }
        const w = (entries && entries[0] && entries[0].contentRect && entries[0].contentRect.width) || canvasWrap.clientWidth || 0;
        if (w > 0 && Math.abs(w - lastObservedW) >= 1) {
          lastObservedW = w;
          draw();
        }
      });
      ro.observe(canvasWrap);
    }
    if (typeof MutationObserver === "function" && document.documentElement) {
      mo = new MutationObserver(() => {
        if (disposed || !canvas.isConnected) { dispose(); return; }
        if (!nsDarkManual) {
          applySurfaceTheme(isDarkSurface(readCssTokens()));
          return;
        }
        if (mode === "graph") renderGraphView();
        else draw();
      });
      mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    }
    if (typeof window !== "undefined" && typeof window.matchMedia === "function") {
      mq = window.matchMedia("(prefers-color-scheme: dark)");
      if (mq) {
        if (mq.addEventListener) mq.addEventListener("change", onMqChange);
        else if (mq.addListener) mq.addListener(onMqChange);
      }
    }
    if (typeof registerCleanup === "function") registerCleanup(dispose);

    card._swimApi = {
      jumpTo(loMs, hiMs, jumpOpts) {
        const jo = jumpOpts || {};
        if (jo.mode && (jo.mode === "single" || jo.mode === "graph" || (jo.mode === "multi" && ranks.length > 1))) {
          mode = jo.mode;
        } else if (mode === "graph") {
          mode = "single";
        }
        if (jo.rank != null && ranks.includes(String(jo.rank))) {
          curRank = String(jo.rank);
          rankSel.value = curRank;
        }
        if (jo.spotlight !== undefined) {
          lockedCat = jo.spotlight || null;
          hoverCat = null;
          syncL1Chips();
        }
        if (isFinite(Number(loMs)) && isFinite(Number(hiMs)) && Number(hiMs) > Number(loMs)) {
          activePresetKey = "";
          clampView(Number(loMs), Number(hiMs));
          syncPhaseHighlight();
          if (jo.caliperLo != null && jo.caliperHi != null && jo.caliperHi > jo.caliperLo) {
            caliper = { lo: Number(jo.caliperLo), hi: Number(jo.caliperHi) };
          } else {
            caliper = null;
          }
        }
        syncModeVisibility();
        if (mode !== "graph") scheduleLiveFetch(0);
        if (typeof card.scrollIntoView === "function") {
          try { card.scrollIntoView({ behavior: "smooth", block: "nearest" }); } catch (_) {}
        }
      },
      spotlight(catKey) {
        lockedCat = (catKey && lockedCat === catKey) ? null : (catKey || null);
        hoverCat = null;
        syncL1Chips();
        if (mode === "graph") {
          mode = "single";
          syncModeVisibility();
        } else {
          draw();
        }
        if (typeof card.scrollIntoView === "function") {
          try { card.scrollIntoView({ behavior: "smooth", block: "nearest" }); } catch (_) {}
        }
      },
      getSpotlight() {
        return lockedCat;
      },
      spanMs,
      focusWindow: fw,
      bookmarks,
      probeTarget,
      expId,
      onToast,
    };

    syncPhaseHighlight();
    syncModeVisibility();
    if (typeof requestAnimationFrame === "function") {
      rafId = requestAnimationFrame(() => {
        rafId = null;
        if (mode !== "graph") {
          draw();
          if (hasInitialWindow) scheduleLiveFetch(0);
        }
      });
    } else if (mode !== "graph") {
      draw();
      if (hasInitialWindow) scheduleLiveFetch(0);
    }

    return card;
  }

  // ---------- 2. View 1: Step Anatomy + Idle Causal Attribution + Per-Rank Strip ----------
  function renderStepAnatomy(obs) {
    const card = el("section", { class: "card" });
    const cp = obs.critical_path || {};
    const s = obs.summary || {};
    const hs = obs.host_submission_stalls || {};
    const sb = obs.sync_bubbles || {};
    const ds = obs.device_sync_serialization || {};
    const spanMs = Number(s.step_span_ms || cp.step_span_ms || 0);
    const kindShares = cp.kind_shares || {};

    card.appendChild(
      el("div", { class: "head" }, [
        el("h2", { text: "1. Step Wall-Clock Anatomy & Idle Causal Attribution" }),
        el("span", { class: "grow" }),
        el("span", {
          class: "meta",
          text: `Tukey Outlier Impact Ω_P = ${fmtMs(cp.outlier_impact_ms, 1)} (${fmtNum(cp.outlier_impact_pct, 1)}%)`,
        }),
      ])
    );

    // Critical path composition stacked bar
    const entries = Object.entries(kindShares).sort((a, b) => (b[1].total_ms || 0) - (a[1].total_ms || 0));
    const gapMs = Math.max(0, Number(cp.gap_and_skew_ms || 0));
    const barTotal = Math.max(spanMs, entries.reduce((acc, [, v]) => acc + (v.total_ms || 0), 0) + gapMs, 1e-6);

    const barWrap = el("div", { class: "catwrap" });
    const cpBar = el("div", { class: "catbar", style: "height:28px" });
    const legend = el("div", { class: "mg-legend" });

    for (const [kind, row] of entries) {
      const ms = Number(row.total_ms || 0);
      if (ms <= 0) continue;
      const pct = (100 * ms) / barTotal;
      const col = catColor(kind);
      const seg = el("div", {
        class: "seg",
        style: `width:${pct.toFixed(3)}%;background:${col}`,
      });
      bindTip(seg, `<b>${esc(kind)}</b><br>Critical path: ${fmtMs(ms, 2)} (${fmtNum(row.share_pct, 2)}% of |P|)<br>Share of span: ${pct.toFixed(2)}% · ops: ${Number(row.count || 0)}`);
      cpBar.appendChild(seg);
      if (pct >= 1.2) {
        legend.appendChild(
          el("span", { class: "mg-leg-item" }, [
            el("i", { class: "kdot", style: `background:${col}` }),
            `${kind} ${fmtMs(ms, 0)}`,
          ])
        );
      }
    }
    if (gapMs > 0) {
      const pct = (100 * gapMs) / barTotal;
      const seg = el("div", {
        class: "seg",
        style: `width:${pct.toFixed(3)}%;background:repeating-linear-gradient(-45deg,var(--pad-span),var(--pad-span) 4px,var(--plane) 4px,var(--plane) 8px)`,
      });
      bindTip(seg, `<b>Gap + Cross-Rank Skew</b><br>${fmtMs(gapMs, 2)} (${pct.toFixed(2)}% of step span)<br>Includes host launch gaps, sync drains, and cross-rank arrival skew.`);
      cpBar.appendChild(seg);
      legend.appendChild(
        el("span", { class: "mg-leg-item" }, [
          el("i", { class: "kdot", style: "background:var(--pad-span)" }),
          `Gap+Skew ${fmtMs(gapMs, 0)}`,
        ])
      );
    }

    barWrap.appendChild(
      el("div", { class: "catrow" }, [
        el("div", { class: "nm", text: `Step Span (${fmtMs(spanMs, 0)})` }),
        cpBar,
      ])
    );
    card.appendChild(barWrap);
    card.appendChild(legend);

    // Two-column idle causal breakdown: Host Submission Stalls vs Sync Bubbles
    const cols = el("div", { class: "mg-grid-2", style: "margin-top:14px" });

    // Left: Host-Submission Stalls by CPU Op
    const hostBox = el("div", { class: "mg-subpanel" });
    hostBox.appendChild(
      el("div", { class: "mg-subhead" }, [
        el("b", { text: "Host-Submission Stall Causes (CPU-Op)" }),
        el("span", {
          class: "meta",
          text: hs.applicable
            ? `stall=${fmtMs(hs.host_submission_stall_ms, 1)} (${fmtNum(hs.host_submission_stall_pct, 1)}%)`
            : "n/a",
        }),
      ])
    );
    const cpuCauses = (hs.top_cpu_op_causes || []).slice(0, 8);
    if (cpuCauses.length) {
      const maxStall = Math.max(...cpuCauses.map((c) => Number(c.stall_ms || 0)), 1e-6);
      const list = el("div", { class: "mg-bars" });
      for (const c of cpuCauses) {
        const w = (100 * Number(c.stall_ms || 0)) / maxStall;
        const row = el("div", { class: "mg-brow" }, [
          el("div", { class: "mg-blab trunc", title: c.cpu_op, text: c.cpu_op }),
          el("div", { class: "mg-btrack" }, [
            el("i", { style: `width:${w.toFixed(1)}%;background:var(--s2)` }),
          ]),
          el("div", { class: "mg-bval", text: fmtMs(c.stall_ms, 1) }),
        ]);
        bindTip(
          row,
          `<b>${esc(c.cpu_op)}</b><br>Stall: ${fmtMs(c.stall_ms, 2)} · count: ${Number(c.count || 0)}<br>Max single stall: ${fmtMs(c.max_stall_ms, 2)} · ranks: ${esc(Array.isArray(c.ranks) ? c.ranks.join(",") : c.ranks)}`
        );
        list.appendChild(row);
      }
      hostBox.appendChild(list);
    } else {
      hostBox.appendChild(el("div", { class: "hint", text: "No attributed host-submission stalls." }));
    }
    cols.appendChild(hostBox);

    // Right: Stream-Sync Bubbles & Device-Sync Serialization
    const syncBox = el("div", { class: "mg-subpanel" });
    syncBox.appendChild(
      el("div", { class: "mg-subhead" }, [
        el("b", { text: "Stream-Sync & Device-Sync Bubbles" }),
        el("span", {
          class: "meta",
          text: sb.applicable
            ? `drain=${fmtMs(sb.sync_drain_bubble_ms, 1)} · direct=${fmtMs(sb.sync_bubble_ms, 1)}`
            : "n/a",
        }),
      ])
    );
    const syncCauses = (sb.by_cpu_op || []).slice(0, 8);
    if (syncCauses.length) {
      const maxD = Math.max(...syncCauses.map((c) => Number(c.drain_bubble_ms || c.bubble_ms || 0)), 1e-6);
      const list = el("div", { class: "mg-bars" });
      for (const c of syncCauses) {
        const drain = Number(c.drain_bubble_ms || 0);
        const direct = Number(c.bubble_ms || 0);
        const w = (100 * Math.max(drain, direct)) / maxD;
        const row = el("div", { class: "mg-brow" }, [
          el("div", { class: "mg-blab trunc", title: c.cpu_op, text: c.cpu_op }),
          el("div", { class: "mg-btrack" }, [
            el("i", { style: `width:${w.toFixed(1)}%;background:var(--s4)` }),
          ]),
          el("div", { class: "mg-bval", text: fmtMs(drain, 1) }),
        ]);
        bindTip(
          row,
          `<b>${esc(c.cpu_op)}</b><br>Drain+Refill bubble: ${fmtMs(drain, 2)}<br>Direct sync idle: ${fmtMs(direct, 2)}<br>Calls: ${Number(c.count || 0)} · max: ${fmtMs(c.max_drain_ms || c.max_bubble_ms, 2)}`
        );
        list.appendChild(row);
      }
      syncBox.appendChild(list);
    } else {
      syncBox.appendChild(el("div", { class: "hint", text: "No stream-sync idle bubbles detected." }));
    }
    if (ds.applicable && Number(ds.total_sync_count || 0) > 0) {
      syncBox.appendChild(
        el("div", {
          class: "meta",
          style: "margin-top:8px;padding-top:6px;border-top:1px solid var(--grid)",
          text: `cudaDeviceSynchronize: ${ds.blocking_sync_count}/${ds.total_sync_count} blocking (${fmtMs(ds.total_device_sync_ms, 1)}), serialized async side-streams = ${fmtMs(ds.serialized_async_ms, 1)}`,
        })
      );
    }
    cols.appendChild(syncBox);
    card.appendChild(cols);

    // Per-Rank Utilization Strip (when multi-rank)
    const perRank = obs.per_rank_summary || [];
    if (perRank.length > 1) {
      const rBox = el("div", { style: "margin-top:14px;padding-top:12px;border-top:1px solid var(--grid)" });
      rBox.appendChild(
        el("div", { class: "mg-subhead", style: "margin-bottom:8px" }, [
          el("b", { text: `Per-Rank Balance Strip (${perRank.length} Ranks)` }),
          el("span", { class: "hint", text: "Compute | Comm Body | Barrier Wait | DMA | Idle" }),
        ])
      );
      const wrap = el("div", { class: "catwrap", style: "gap:5px" });
      for (const r of perRank) {
        const tot = Math.max(Number(r.busy_ms || 0) + Number(r.idle_ms || 0), 1e-6);
        const waitMs = Number(r.barrier_wait_ms || 0);
        const bodyMs = Number(r.comm_body_ms || 0);
        const dmaMs = Math.min(Number(r.h2d_ms || 0) + Number(r.d2h_ms || 0), Math.max(0, Number(r.busy_ms || 0) - waitMs - bodyMs));
        const compMs = Math.max(0, Number(r.busy_ms || 0) - waitMs - bodyMs - dmaMs);
        const idleMs = Number(r.idle_ms || 0);
        const parts = [
          { k: "Compute", v: compMs, c: "var(--s1)" },
          { k: "Comm Body", v: bodyMs, c: "var(--s8)" },
          { k: "Barrier Wait", v: waitMs, c: "var(--s4)" },
          { k: "DMA", v: dmaMs, c: "var(--s2)" },
          { k: "Idle", v: idleMs, c: "var(--grid)" },
        ];
        const bar = el("div", { class: "catbar", style: "height:16px" });
        for (const p of parts) {
          if (p.v <= 0) continue;
          const seg = el("div", {
            class: "seg",
            style: `width:${((100 * p.v) / tot).toFixed(2)}%;background:${p.c}`,
          });
          bindTip(
            seg,
            `<b>Rank ${esc(r.rank)} — ${esc(p.k)}</b><br>${fmtMs(p.v, 1)} (${((100 * p.v) / tot).toFixed(1)}%)<br>Busy: ${fmtNum(r.busy_pct, 1)}% · Wait: ${fmtMs(waitMs, 1)} · Body: ${fmtMs(bodyMs, 1)}`
          );
          bar.appendChild(seg);
        }
        wrap.appendChild(
          el("div", { class: "catrow", style: "grid-template-columns:120px 1fr" }, [
            el("div", { class: "nm", text: `rank-${r.rank} (${fmtNum(r.busy_pct, 1)}%)` }),
            bar,
          ])
        );
      }
      rBox.appendChild(wrap);
      card.appendChild(rBox);
    }

    return card;
  }

  // ---------- 3. View 2: Collective Comm & PG Breakdown (Wait | Exposed | Covered) ----------
  function renderCommBreakdown(obs) {
    const co = obs.comm_overlap || {};
    const card = el("section", { class: "card" });

    const tabs = [];
    const byPg = co.comm_by_pg || {};
    const byOp = co.comm_by_op || {};
    const byKind = co.comm_by_kind || {};
    const byMemcpy = co.memcpy_by_kind || {};

    if (Object.keys(byPg).length) tabs.push({ id: "pg", label: "By Process Group", data: byPg, kind: "comm" });
    if (Object.keys(byOp).length) tabs.push({ id: "op", label: "By NCCL Op", data: byOp, kind: "comm" });
    if (Object.keys(byKind).length && !Object.keys(byPg).length && !Object.keys(byOp).length) {
      tabs.push({ id: "kind", label: "By Comm Kind", data: byKind, kind: "comm" });
    }
    if (Object.keys(byMemcpy).length) tabs.push({ id: "memcpy", label: "Memcpy (H2D/D2H/DtoD)", data: byMemcpy, kind: "memcpy" });

    const btnBar = el("div", { class: "btns" });
    const body = el("div");

    card.appendChild(
      el("div", { class: "head" }, [
        el("h2", { text: "2. Collective Comm (Wait vs Body) & DMA Overlap" }),
        el("span", { class: "grow" }),
        btnBar,
      ])
    );

    if (!tabs.length) {
      card.appendChild(el("div", { class: "empty", text: "No collective communication or memcpy events recorded." }));
      return card;
    }

    card.appendChild(
      el("div", { class: "mg-legend", style: "margin-bottom:10px" }, [
        el("span", { class: "mg-leg-item" }, [el("i", { class: "kdot", style: "background:var(--s4)" }), "Barrier Wait w_p (straggler wait)"]),
        el("span", { class: "mg-leg-item" }, [el("i", { class: "kdot", style: "background:var(--s8)" }), "Exposed Transfer (unhidden bottleneck)"]),
        el("span", { class: "mg-leg-item" }, [el("i", { class: "kdot", style: "background:var(--s3)" }), "Covered Transfer (hidden behind compute)"]),
      ])
    );
    card.appendChild(body);

    function drawTab(tab) {
      body.innerHTML = "";
      const rows = Object.entries(tab.data).map(([name, d]) => {
        if (tab.kind === "memcpy") {
          const total = Number(d.total_per_rank_ms || 0);
          const cov = Number(d.covered_per_rank_ms || 0);
          const exp = Number(d.exposed_per_rank_ms || 0);
          return { name, total, wait: 0, exposed: exp, covered: cov, covPct: Number(d.coverage_pct || 0), cnt: d.count || 0 };
        }
        const total = Number(d.raw_per_rank_ms || 0);
        const wait = Number(d.barrier_wait_per_rank_ms || 0);
        const exp = Number(d.exposed_per_rank_ms || 0);
        const cov = Number(d.covered_per_rank_ms || 0);
        return { name, total, wait, exposed: exp, covered: cov, covPct: Number(d.coverage_pct || 0), cnt: d.count || 0 };
      });
      rows.sort((a, b) => b.total - a.total);
      const maxTot = Math.max(...rows.map((r) => r.total), 1e-6);

      const tbl = el("table");
      tbl.appendChild(
        el("thead", null, [
          el("tr", null, [
            el("th", { text: tab.kind === "memcpy" ? "Memcpy Kind" : "Group / Op" }),
            el("th", { style: "width:42%", text: "Wait | Exposed | Covered (per-rank ms)" }),
            el("th", { class: "num", text: "Raw" }),
            el("th", { class: "num", text: "Wait w_p" }),
            el("th", { class: "num", text: "Exposed" }),
            el("th", { class: "num", text: "Cov%" }),
            el("th", { class: "num", text: "Cnt" }),
          ]),
        ])
      );
      const tb = el("tbody");
      for (const r of rows) {
        const wWait = (100 * r.wait) / maxTot;
        const wExp = (100 * r.exposed) / maxTot;
        const wCov = (100 * r.covered) / maxTot;
        const bar = el("div", { class: "mg-stackbar" }, [
          r.wait > 0 ? el("span", { style: `width:${wWait.toFixed(2)}%;background:var(--s4)` }) : null,
          r.exposed > 0 ? el("span", { style: `width:${wExp.toFixed(2)}%;background:var(--s8)` }) : null,
          r.covered > 0 ? el("span", { style: `width:${wCov.toFixed(2)}%;background:var(--s3)` }) : null,
        ]);
        const tr = el("tr", null, [
          el("td", { class: "knm", title: r.name, text: r.name }),
          el("td", null, [bar]),
          el("td", { class: "num", text: fmtNum(r.total, 1) }),
          el("td", { class: "num", text: tab.kind === "memcpy" ? "—" : fmtNum(r.wait, 1) }),
          el("td", { class: "num", style: r.exposed > 50 ? "color:var(--s8);font-weight:600" : "", text: fmtNum(r.exposed, 1) }),
          el("td", { class: "num", text: fmtNum(r.covPct, 1) + "%" }),
          el("td", { class: "num", text: String(r.cnt) }),
        ]);
        bindTip(
          tr,
          `<b>${esc(r.name)}</b><br>Raw: ${fmtMs(r.total, 2)} · Wait: ${fmtMs(r.wait, 2)}<br>Exposed: ${fmtMs(r.exposed, 2)} · Covered: ${fmtMs(r.covered, 2)} (${fmtNum(r.covPct, 1)}%)`
        );
        tb.appendChild(tr);
      }
      tbl.appendChild(tb);
      body.appendChild(el("div", { class: "scroll" }, [tbl]));

      if (co.single_rank_no_rendezvous) {
        body.appendChild(
          el("div", {
            class: "hint",
            style: "margin-top:8px",
            text: "Note: Single-rank trace — collective barrier wait (w_p) requires multi-rank traces (e.g. 8-rank directory).",
          })
        );
      }
    }

    tabs.forEach((tab, idx) => {
      const b = el("button", { class: idx === 0 ? "primary" : "", text: tab.label });
      b.addEventListener("click", () => {
        for (const child of btnBar.children) child.classList.remove("primary");
        b.classList.add("primary");
        drawTab(tab);
      });
      btnBar.appendChild(b);
    });
    drawTab(tabs[0]);
    return card;
  }

  // ---------- 4. View 3: Kernel Quadrant Scatter + Linked Table ----------
  function renderKernelQuadrant(obs) {
    const kh = obs.kernel_hotspots || {};
    const hotspots = kh.hotspots || [];
    const card = el("section", { class: "card" });

    const multiRank = Number(kh.rank_count || 1) > 1;
    let yMode = multiRank ? "skew" : "cv"; // "skew" | "cv"
    let logX = false;
    let selectedName = null;
    let filterText = "";

    const ctrl = el("div", { class: "btns" });
    const btnSkew = el("button", { class: yMode === "skew" ? "primary" : "", text: "Y: Rank Skew" });
    const btnCv = el("button", { class: yMode === "cv" ? "primary" : "", text: "Y: Jitter (CV)" });
    const btnLog = el("button", { text: "X: Linear" });
    const searchIn = el("input", { type: "search", placeholder: "Filter kernel / category...", style: "width:190px;margin-left:6px" });

    ctrl.append(btnSkew, btnCv, btnLog, searchIn);

    card.appendChild(
      el("div", { class: "head" }, [
        el("h2", { text: `3. Kernel Hotspots × Critical Path × Skew/CV (${hotspots.length}/${kh.unique_kernels || 0} unique)` }),
        el("span", { class: "grow" }),
        ctrl,
      ])
    );

    if (!hotspots.length) {
      card.appendChild(el("div", { class: "empty", text: "No KernelIR hotspots available for this trace." }));
      return card;
    }

    const svgHost = el("div", { class: "mg-svg-host" });
    const detailHost = el("div", { class: "mg-kdetail", hidden: "" });
    const tblHost = el("div", { class: "scroll", style: "margin-top:10px;max-height:340px" });
    card.append(svgHost, detailHost, tblHost);

    function renderDetail(k) {
      if (!k) {
        detailHost.hidden = true;
        return;
      }
      detailHost.hidden = false;
      detailHost.innerHTML = "";
      const p50 = Number(k.p50_us || 0);
      const p95 = Number(k.p95_us || 0);
      const mx = Math.max(Number(k.max_us || 0), p95, p50, 1e-6);
      const mean = Number(k.mean_us || 0);

      // Mini SVG latency whisker bar (p50 -> p95 -> max)
      const W = 280, H = 26;
      const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, class: "mg-whisker" });
      const sx = (v) => 10 + ((W - 20) * Math.max(0, v)) / mx;
      svg.appendChild(svgEl("line", { x1: 10, y1: 13, x2: W - 10, y2: 13, stroke: "var(--rule)", "stroke-width": 2 }));
      svg.appendChild(svgEl("rect", { x: sx(p50), y: 7, width: Math.max(3, sx(p95) - sx(p50)), height: 12, rx: 2, fill: catColor(k.category), opacity: "0.75" }));
      svg.appendChild(svgEl("circle", { cx: sx(mean), cy: 13, r: 3.5, fill: "var(--ink)" }));
      svg.appendChild(svgEl("line", { x1: sx(mx), y1: 5, x2: sx(mx), y2: 21, stroke: "var(--s8)", "stroke-width": 2 }));

      detailHost.append(
        el("div", { class: "mg-kd-top" }, [
          el("span", { class: "kdot", style: `background:${catColor(k.category)}` }),
          el("b", { class: "trunc", title: k.name, text: k.name }),
          el("span", { class: "meta", text: k.category }),
          el("button", {
            class: "ghost",
            style: "margin-left:auto;padding:1px 6px",
            text: "×",
            onclick: () => { selectedName = null; redraw(); },
          }),
        ]),
        el("div", { class: "mg-kd-bot" }, [
          el("span", { class: "meta", text: `ms/rk=${fmtNum(k.per_rank_ms, 2)} · cp=${fmtNum(k.on_critical_path_ms, 2)}ms · cnt=${k.count} · cv=${fmtNum(k.cv, 2)} · skew=${fmtNum(k.rank_skew_ratio, 2)}x` }),
          el("div", { style: "display:inline-flex;align-items:center;gap:8px" }, [
            svg,
            el("span", { class: "meta", text: `p50=${fmtNum(p50, 0)}us | p95=${fmtNum(p95, 0)}us | max=${fmtNum(mx, 0)}us` }),
          ]),
        ])
      );
    }

    function redraw() {
      const q = filterText.trim().toLowerCase();
      const rows = q
        ? hotspots.filter((k) => String(k.name).toLowerCase().includes(q) || String(k.category).toLowerCase().includes(q))
        : hotspots;

      // Draw SVG Quadrant Scatter
      svgHost.innerHTML = "";
      if (!rows.length) {
        svgHost.appendChild(el("div", { class: "empty", text: `No kernels match "${filterText.trim()}".` }));
        renderDetail(null);
        tblHost.innerHTML = "";
        return;
      }
      const W = 920, H = 310;
      const pad = { l: 58, r: 24, t: 22, b: 40 };
      const pw = W - pad.l - pad.r;
      const ph = H - pad.t - pad.b;

      const xs = rows.map((k) => Math.max(0.01, Number(k.per_rank_ms || 0)));
      const ys = rows.map((k) => Math.max(0, Number(yMode === "skew" ? (k.rank_skew_ratio || 1) : (k.cv || 0))));
      const rs = rows.map((k) => Math.max(0, Number(k.on_critical_path_ms || k.per_rank_ms || 0)));

      const maxX = Math.max(...xs, 1);
      const minX = logX ? Math.max(0.1, Math.min(...xs)) : 0;
      const maxY = Math.max(...ys, yMode === "skew" ? 1.5 : 1.0) * 1.12;
      const minY = yMode === "skew" ? 0.95 : 0;
      const maxR = Math.max(...rs, 1);

      const xPos = (v) => {
        if (logX) {
          const lv = Math.log10(Math.max(minX, v));
          const lo = Math.log10(minX), hi = Math.log10(Math.max(maxX * 1.1, minX * 10));
          return pad.l + (pw * (lv - lo)) / Math.max(1e-6, hi - lo);
        }
        return pad.l + (pw * v) / (maxX * 1.06);
      };
      const yPos = (v) => pad.t + ph - (ph * (v - minY)) / Math.max(1e-6, maxY - minY);
      const rSize = (v) => 4.5 + 15.5 * Math.sqrt(Math.max(0, v) / maxR);

      const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "mg-svg" });

      // Grid lines
      for (let i = 0; i <= 4; i++) {
        const yv = minY + ((maxY - minY) * i) / 4;
        const yy = yPos(yv);
        svg.appendChild(svgEl("line", { x1: pad.l, y1: yy, x2: W - pad.r, y2: yy, stroke: "var(--grid)", "stroke-width": 1 }));
        svg.appendChild(svgEl("text", { x: pad.l - 8, y: yy + 3.5, "text-anchor": "end", fill: "var(--ink-3)", "font-size": 10, "font-family": "var(--mono)", text: yv.toFixed(yMode === "skew" ? 2 : 1) }));
      }
      for (let i = 0; i <= 5; i++) {
        const xv = logX
          ? Math.pow(10, Math.log10(minX) + ((Math.log10(Math.max(maxX * 1.1, minX * 10)) - Math.log10(minX)) * i) / 5)
          : (maxX * 1.06 * i) / 5;
        const xx = xPos(xv);
        svg.appendChild(svgEl("line", { x1: xx, y1: pad.t, x2: xx, y2: pad.t + ph, stroke: "var(--grid)", "stroke-width": 1 }));
        svg.appendChild(svgEl("text", { x: xx, y: H - 18, "text-anchor": "middle", fill: "var(--ink-3)", "font-size": 10, "font-family": "var(--mono)", text: xv >= 100 ? xv.toFixed(0) : xv.toFixed(1) }));
      }

      // Quadrant reference guides
      const refY = yMode === "skew" ? 1.15 : 0.5;
      if (refY > minY && refY < maxY) {
        const ry = yPos(refY);
        svg.appendChild(svgEl("line", { x1: pad.l, y1: ry, x2: W - pad.r, y2: ry, stroke: "var(--warn)", "stroke-dasharray": "4 4", "stroke-width": 1, opacity: "0.7" }));
        svg.appendChild(svgEl("text", { x: W - pad.r - 4, y: ry - 5, "text-anchor": "end", fill: "var(--warn)", "font-size": 9.5, "font-family": "var(--mono)", text: yMode === "skew" ? "skew > 1.15x (imbalance/straggler)" : "CV > 0.50 (high jitter)" }));
      }

      // Axis labels
      svg.appendChild(svgEl("text", { x: pad.l + pw / 2, y: H - 3, "text-anchor": "middle", fill: "var(--ink-3)", "font-size": 10.5, text: `Per-Rank Kernel Time (ms, ${logX ? "log10" : "linear"}) · Bubble area ∝ Critical-Path ms` }));
      svg.appendChild(svgEl("text", { x: 14, y: pad.t + ph / 2, transform: `rotate(-90 14 ${pad.t + ph / 2})`, "text-anchor": "middle", fill: "var(--ink-3)", "font-size": 10.5, text: yMode === "skew" ? "Rank Skew (max / mean)" : "Duration CV (std / mean)" }));

      // Bubbles (draw larger ones behind smaller ones for easy hovering)
      const ordered = [...rows].sort((a, b) => Number(b.on_critical_path_ms || 0) - Number(a.on_critical_path_ms || 0));
      for (const k of ordered) {
        const cx = xPos(Math.max(0.01, Number(k.per_rank_ms || 0)));
        const cy = yPos(Math.max(minY, Number(yMode === "skew" ? (k.rank_skew_ratio || 1) : (k.cv || 0))));
        const rad = rSize(Number(k.on_critical_path_ms || k.per_rank_ms || 0));
        const isSel = selectedName === k.name;
        const c = svgEl("circle", {
          cx: cx.toFixed(1),
          cy: cy.toFixed(1),
          r: rad.toFixed(1),
          fill: catColor(k.category),
          "fill-opacity": isSel ? "0.92" : "0.68",
          stroke: isSel ? "var(--ink)" : "var(--surface)",
          "stroke-width": isSel ? 2.2 : 1.2,
          style: "cursor:pointer",
        });
        bindTip(
          c,
          `<b>${esc(k.name)}</b><br>Category: ${esc(k.category)}<br>Per-rank: ${fmtMs(k.per_rank_ms, 2)} (${fmtNum(k.pct_of_total, 2)}%)<br>On Critical Path: ${fmtMs(k.on_critical_path_ms, 2)}<br>Skew: ${fmtNum(k.rank_skew_ratio, 2)}x · CV: ${fmtNum(k.cv, 2)} · Cnt: ${Number(k.count || 0)}<br>p50=${fmtNum(k.p50_us, 0)}us · p95=${fmtNum(k.p95_us, 0)}us · max=${fmtNum(k.max_us, 0)}us`
        );
        c.addEventListener("click", () => {
          selectedName = selectedName === k.name ? null : k.name;
          redraw();
        });
        svg.appendChild(c);
      }

      // Label top-4 largest critical-path kernels directly on plot
      const topLabels = [...rows].sort((a, b) => Number(b.per_rank_ms || 0) - Number(a.per_rank_ms || 0)).slice(0, 4);
      for (const k of topLabels) {
        const cx = xPos(Math.max(0.01, Number(k.per_rank_ms || 0)));
        const cy = yPos(Math.max(minY, Number(yMode === "skew" ? (k.rank_skew_ratio || 1) : (k.cv || 0))));
        const nmStr = String(k.name || "");
        const short = nmStr.length > 26 ? nmStr.slice(0, 24) + "…" : nmStr;
        const anchor = cx > W - 180 ? "end" : "start";
        const dx = anchor === "end" ? -10 : 10;
        svg.appendChild(svgEl("text", { x: cx + dx, y: cy - 6, "text-anchor": anchor, fill: "var(--ink-2)", "font-size": 9.5, "font-family": "var(--mono)", style: "pointer-events:none", text: short }));
      }
      svgHost.appendChild(svg);

      const selObj = rows.find((r) => r.name === selectedName) || null;
      renderDetail(selObj);

      // Linked Table
      tblHost.innerHTML = "";
      const tbl = el("table", { class: "pick" });
      tbl.appendChild(
        el("thead", null, [
          el("tr", null, [
            el("th", { text: "Kernel" }),
            el("th", { text: "Cat" }),
            el("th", { class: "num", text: "ms/rk" }),
            el("th", { class: "num", text: "pct%" }),
            el("th", { class: "num", text: "CP ms" }),
            el("th", { class: "num", text: "Cnt" }),
            el("th", { class: "num", text: "p50 us" }),
            el("th", { class: "num", text: "p95 us" }),
            el("th", { class: "num", text: "CV" }),
            el("th", { class: "num", text: "Skew" }),
          ]),
        ])
      );
      const tb = el("tbody");
      for (const k of rows) {
        const tr = el("tr", { class: selectedName === k.name ? "on" : "" }, [
          el("td", { class: "knm", title: k.name }, [
            el("i", { class: "kdot", style: `background:${catColor(k.category)}` }),
            k.name,
          ]),
          el("td", { class: "kcat", text: k.category }),
          el("td", { class: "num", text: fmtNum(k.per_rank_ms, 2) }),
          el("td", { class: "num", text: fmtNum(k.pct_of_total, 2) }),
          el("td", { class: "num", text: fmtNum(k.on_critical_path_ms, 2) }),
          el("td", { class: "num", text: String(k.count) }),
          el("td", { class: "num", text: fmtNum(k.p50_us, 1) }),
          el("td", { class: "num", text: fmtNum(k.p95_us, 1) }),
          el("td", { class: "num", text: fmtNum(k.cv, 2) }),
          el("td", { class: "num", style: Number(k.rank_skew_ratio || 1) > 1.15 ? "color:var(--warn);font-weight:600" : "", text: fmtNum(k.rank_skew_ratio, 2) + "x" }),
        ]);
        tr.addEventListener("click", () => {
          selectedName = selectedName === k.name ? null : k.name;
          redraw();
        });
        tb.appendChild(tr);
      }
      tbl.appendChild(tb);
      tblHost.appendChild(tbl);
    }

    btnSkew.addEventListener("click", () => {
      yMode = "skew";
      btnSkew.classList.add("primary");
      btnCv.classList.remove("primary");
      redraw();
    });
    btnCv.addEventListener("click", () => {
      yMode = "cv";
      btnCv.classList.add("primary");
      btnSkew.classList.remove("primary");
      redraw();
    });
    btnLog.addEventListener("click", () => {
      logX = !logX;
      btnLog.textContent = logX ? "X: Log10" : "X: Linear";
      btnLog.classList.toggle("primary", logX);
      redraw();
    });
    searchIn.addEventListener("input", () => {
      filterText = searchIn.value;
      redraw();
    });

    redraw();
    return card;
  }

  // ---------- 5. View 4: 250-Bin Macro Temporal Strip & Anomaly Pins ----------
  function renderTemporalStrip(obs, diag, sourceInfo) {
    const tb = obs.timeline_buckets || {};
    const card = el("section", { class: "card" });
    const ranks = tb.ranks || [];
    let selectedRank = "global";

    const rankSel = el("select");
    rankSel.appendChild(el("option", { value: "global", text: `All Ranks Mean (${ranks.length})` }));
    for (const r of ranks) {
      rankSel.appendChild(el("option", { value: String(r), text: `rank-${r}` }));
    }

    card.appendChild(
      el("div", { class: "head" }, [
        el("h2", { text: "4. Macro Temporal Activity Strip (250-Bin) & Anomaly Pins" }),
        el("span", { class: "grow" }),
        el("label", null, ["Scope", rankSel]),
      ])
    );

    if (!tb.applicable || !(tb.global || []).length) {
      card.appendChild(el("div", { class: "empty", text: "No KernelIR timeline buckets available." }));
      return card;
    }

    const svgHost = el("div", { class: "mg-svg-host" });
    const zoomHint = el("div", { class: "mg-zoombar" });

    // Collect anomaly pins from existing observe/diagnose events
    const spanMs = Math.max(Number(tb.span_ms || 0), 1e-6);
    const dma = obs.dma_window_analysis || {};
    const sb = obs.sync_bubbles || {};
    const ds = obs.device_sync_serialization || {};

    const freeWindows = (dma.top_d2h_free_windows || []).slice(0, 12);
    const pins = [];
    for (const rc of (diag && diag.root_causes) ? diag.root_causes.slice(0, 20) : []) {
      if (rc.start_ms != null) {
        pins.push({ type: "Root Cause", color: "var(--s8)", ms: Number(rc.start_ms), rank: rc.rank, label: `${rc.op} (ev=${fmtMs(rc.evidence_ms, 1)}, ${rc.dominant_signal})` });
      }
    }
    for (const b of (sb.top_bubbles || []).slice(0, 15)) {
      if (b.start_ms != null) {
        pins.push({ type: "Sync Bubble", color: "var(--s4)", ms: Number(b.start_ms), rank: b.rank, label: `${b.cpu_op || b.api} (drain=${fmtMs(b.drain_bubble_ms, 1)})` });
      }
    }
    for (const ev of (ds.top_sync_events || []).slice(0, 10)) {
      if (ev.start_ms != null && Number(ev.serialized_async_ms || 0) > 0) {
        pins.push({ type: "DevSync Block", color: "var(--s7)", ms: Number(ev.start_ms), rank: ev.rank, label: `cudaDeviceSynchronize (blocked=${fmtMs(ev.serialized_async_ms, 1)})` });
      }
    }
    for (const h of (dma.top_hol_events || []).slice(0, 10)) {
      if (h.start_ms != null) {
        pins.push({ type: "DMA HoL", color: "var(--s5)", ms: Number(h.start_ms), rank: h.rank, label: `D2H HoL blocked=${fmtMs(h.blocked_ms, 1)}` });
      }
    }

    function updateZoomCmd(centerMs, rnk) {
      const winHalf = Math.max(0.25, Math.min(1.5, (spanMs / 1000) * 0.08));
      const cSec = Math.max(0, centerMs / 1000);
      const lo = Math.max(0, cSec - winHalf).toFixed(2);
      const hi = Math.min(spanMs / 1000, cSec + winHalf).toFixed(2);
      const srcPath = (sourceInfo && sourceInfo.path) || "<trace_dir>";
      const rankFlag = rnk != null ? ` --merge-rank ${esc(rnk)}` : " --merge-rank 0";
      zoomHint.innerHTML = `<span class="meta">Perfetto microsecond zoom command:</span> <code>profiler_rsi execution-graph export-trace "${esc(srcPath)}" --window ${lo} ${hi}${rankFlag} -o zoom_${lo}_${hi}s.json.gz</code>`;
    }

    function drawStrip() {
      svgHost.innerHTML = "";
      const bins = selectedRank === "global" ? tb.global : ((tb.per_rank && tb.per_rank[selectedRank]) || tb.global);
      if (!bins || !bins.length) return;
      const n = bins.length;
      const W = 940, H = 228;
      const pad = { l: 64, r: 16, t: 14, b: 24 };
      const pw = W - pad.l - pad.r;
      const bw = pw / n;

      // Band geometry
      const yCompTop = pad.t, hComp = 82;
      const yDmaTop = yCompTop + hComp + 18, hDma = 54;
      const yPinTop = yDmaTop + hDma + 16, hPin = 24;

      const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "mg-svg" });

      // Band backgrounds & labels
      svg.appendChild(svgEl("rect", { x: pad.l, y: yCompTop, width: pw, height: hComp, fill: "var(--plane)", stroke: "var(--grid)" }));
      svg.appendChild(svgEl("rect", { x: pad.l, y: yDmaTop, width: pw, height: hDma, fill: "var(--plane)", stroke: "var(--grid)" }));
      svg.appendChild(svgEl("rect", { x: pad.l, y: yPinTop, width: pw, height: hPin, fill: "var(--plane)", stroke: "var(--grid)" }));

      svg.appendChild(svgEl("text", { x: pad.l - 6, y: yCompTop + 20, "text-anchor": "end", fill: "var(--ink-2)", "font-size": 10, text: "GPU Busy" }));
      svg.appendChild(svgEl("text", { x: pad.l - 6, y: yCompTop + 34, "text-anchor": "end", fill: "var(--ink-3)", "font-size": 9, text: "Comp/Comm" }));
      svg.appendChild(svgEl("text", { x: pad.l - 6, y: yDmaTop + 18, "text-anchor": "end", fill: "var(--ink-2)", "font-size": 10, text: "PCIe DMA" }));
      svg.appendChild(svgEl("text", { x: pad.l - 6, y: yDmaTop + 32, "text-anchor": "end", fill: "var(--ink-3)", "font-size": 9, text: "H2D↑ / D2H↓" }));
      svg.appendChild(svgEl("text", { x: pad.l - 6, y: yPinTop + 16, "text-anchor": "end", fill: "var(--ink-2)", "font-size": 10, text: "Anomalies" }));

      // Safe DMA-Free compute windows backdrop in DMA band
      for (const w of freeWindows) {
        if (selectedRank !== "global" && String(w.rank) !== selectedRank) continue;
        const x1 = pad.l + (pw * Math.max(0, Number(w.start_ms || 0))) / spanMs;
        const x2 = pad.l + (pw * Math.min(spanMs, Number(w.end_ms || 0))) / spanMs;
        if (x2 > x1 + 0.5) {
          svg.appendChild(svgEl("rect", { x: x1.toFixed(1), y: yDmaTop + 1, width: (x2 - x1).toFixed(1), height: hDma - 2, fill: "var(--loss-1)", opacity: "0.28" }));
        }
      }

      // DMA center line
      const yDmaMid = yDmaTop + hDma / 2;
      svg.appendChild(svgEl("line", { x1: pad.l, y1: yDmaMid, x2: pad.l + pw, y2: yDmaMid, stroke: "var(--rule)", "stroke-dasharray": "2 3" }));

      // Draw 250 bins
      for (let i = 0; i < n; i++) {
        const [comp, comm, h2d, d2h, idle] = bins[i];
        const x = pad.l + i * bw;
        const w = Math.max(0.8, bw + 0.25);

        // Compute + Comm stacked from bottom of Band A (clipped to 1.0)
        const cH = Math.min(1, comp) * hComp;
        const cmH = Math.min(Math.max(0, 1 - comp), comm) * hComp;
        if (cH > 0.3) {
          svg.appendChild(svgEl("rect", { x: x.toFixed(2), y: (yCompTop + hComp - cH).toFixed(2), width: w.toFixed(2), height: cH.toFixed(2), fill: "var(--s1)", opacity: "0.82" }));
        }
        if (cmH > 0.3) {
          svg.appendChild(svgEl("rect", { x: x.toFixed(2), y: (yCompTop + hComp - cH - cmH).toFixed(2), width: w.toFixed(2), height: cmH.toFixed(2), fill: "var(--s8)", opacity: "0.88" }));
        }
        if (idle > 0.25) {
          const iH = idle * hComp;
          svg.appendChild(svgEl("rect", { x: x.toFixed(2), y: yCompTop.toFixed(2), width: w.toFixed(2), height: iH.toFixed(2), fill: "var(--warn)", opacity: "0.18" }));
        }

        // DMA Band B: H2D upwards, D2H downwards
        const h2dH = h2d * (hDma / 2 - 2);
        const d2hH = d2h * (hDma / 2 - 2);
        if (h2dH > 0.3) {
          svg.appendChild(svgEl("rect", { x: x.toFixed(2), y: (yDmaMid - h2dH).toFixed(2), width: w.toFixed(2), height: h2dH.toFixed(2), fill: "var(--s6)", opacity: "0.9" }));
        }
        if (d2hH > 0.3) {
          svg.appendChild(svgEl("rect", { x: x.toFixed(2), y: yDmaMid.toFixed(2), width: w.toFixed(2), height: d2hH.toFixed(2), fill: "var(--s2)", opacity: "0.9" }));
        }
      }

      // Draw anomaly pins in Band C
      const visPins = selectedRank === "global" ? pins : pins.filter((p) => String(p.rank) === selectedRank);
      for (const p of visPins) {
        const px = pad.l + (pw * Math.max(0, Math.min(spanMs, p.ms))) / spanMs;
        const mark = svgEl("circle", { cx: px.toFixed(1), cy: (yPinTop + hPin / 2).toFixed(1), r: 4.2, fill: p.color, stroke: "var(--surface)", "stroke-width": 1, style: "cursor:pointer" });
        bindTip(mark, `<b>${esc(p.type)}</b> (rank-${esc(p.rank)} @ ${fmtMs(p.ms, 1)})<br>${esc(p.label)}<br><span class="dim">Click to generate Perfetto zoom CLI</span>`);
        mark.addEventListener("click", () => updateZoomCmd(p.ms, p.rank));
        svg.appendChild(mark);
      }

      // Time axis ticks
      for (let i = 0; i <= 5; i++) {
        const tMs = (spanMs * i) / 5;
        const tx = pad.l + (pw * i) / 5;
        svg.appendChild(svgEl("text", { x: tx, y: H - 6, "text-anchor": "middle", fill: "var(--ink-3)", "font-size": 10, "font-family": "var(--mono)", text: `${(tMs / 1000).toFixed(2)}s` }));
      }

      // Interactive crosshair overlay over Band A + Band B
      const cross = svgEl("line", { x1: pad.l, y1: yCompTop, x2: pad.l, y2: yDmaTop + hDma, stroke: "var(--ink)", "stroke-width": 1, "stroke-dasharray": "3 2", visibility: "hidden", style: "pointer-events:none" });
      svg.appendChild(cross);
      const hit = svgEl("rect", { x: pad.l, y: yCompTop, width: pw, height: yDmaTop + hDma - yCompTop, fill: "transparent", style: "cursor:crosshair" });
      hit.addEventListener("mousemove", (ev) => {
        const rect = svg.getBoundingClientRect();
        if (!rect.width) return;
        const relX = ((ev.clientX - rect.left) / rect.width) * W;
        const bi = Math.max(0, Math.min(n - 1, Math.floor((relX - pad.l) / bw)));
        const cx = pad.l + (bi + 0.5) * bw;
        cross.setAttribute("x1", cx.toFixed(1));
        cross.setAttribute("x2", cx.toFixed(1));
        cross.setAttribute("visibility", "visible");
        const [comp, comm, h2d, d2h, idle] = bins[bi];
        const t0 = bi * Number(tb.bin_ms || 0);
        const t1 = t0 + Number(tb.bin_ms || 0);
        showTip(
          ev,
          `<b>Bin ${bi} [${(t0 / 1000).toFixed(3)}s – ${(t1 / 1000).toFixed(3)}s]</b> (${selectedRank === "global" ? "All Ranks Mean" : "rank-" + esc(selectedRank)})<br>` +
          `Compute: ${(comp * 100).toFixed(1)}% · Comm: ${(comm * 100).toFixed(1)}% · Idle: ${(idle * 100).toFixed(1)}%<br>` +
          `PCIe H2D: ${(h2d * 100).toFixed(1)}% · D2H: ${(d2h * 100).toFixed(1)}%<br><span class="dim">Click to copy Perfetto zoom window</span>`
        );
      });
      hit.addEventListener("mouseleave", () => {
        cross.setAttribute("visibility", "hidden");
        hideTip();
      });
      hit.addEventListener("click", (ev) => {
        const rect = svg.getBoundingClientRect();
        if (!rect.width) return;
        const relX = ((ev.clientX - rect.left) / rect.width) * W;
        const bi = Math.max(0, Math.min(n - 1, Math.floor((relX - pad.l) / bw)));
        const centerMs = (bi + 0.5) * Number(tb.bin_ms || 0);
        updateZoomCmd(centerMs, selectedRank === "global" ? (ranks[0] || 0) : Number(selectedRank));
      });
      svg.appendChild(hit);
      svgHost.appendChild(svg);
    }

    card.appendChild(
      el("div", { class: "mg-legend", style: "margin-bottom:8px" }, [
        el("span", { class: "mg-leg-item" }, [el("i", { class: "kdot", style: "background:var(--s1)" }), "Compute"]),
        el("span", { class: "mg-leg-item" }, [el("i", { class: "kdot", style: "background:var(--s8)" }), "Comm"]),
        el("span", { class: "mg-leg-item" }, [el("i", { class: "kdot", style: "background:var(--s6)" }), "H2D ↑"]),
        el("span", { class: "mg-leg-item" }, [el("i", { class: "kdot", style: "background:var(--s2)" }), "D2H ↓"]),
        el("span", { class: "mg-leg-item" }, [el("i", { class: "kdot", style: "background:var(--loss-2)" }), "DMA-Free Window"]),
        el("span", { class: "mg-leg-item" }, [el("i", { class: "kdot", style: "background:var(--s4)" }), "Sync Bubble"]),
      ])
    );
    card.append(svgHost, zoomHint);
    rankSel.addEventListener("change", () => {
      selectedRank = rankSel.value;
      drawStrip();
    });
    updateZoomCmd(spanMs * 0.5, ranks[0] || 0);
    drawStrip();
    return card;
  }

  // ---------- 6. View 5A: Diagnose Root-Cause Panel ----------
  function renderDiagnosePanel(diag) {
    if (!diag) return null;
    const card = el("section", { class: "card" });
    card.appendChild(
      el("div", { class: "head" }, [
        el("h2", { text: "5. Root-Cause Straggler & 2×2 Fault Localization" }),
        el("span", { class: "grow" }),
        el("span", {
          class: "meta",
          text: `blocking=${diag.blocking_count || 0} · anomalous=${diag.anomalous_count || 0} · root_causes=${diag.root_cause_count || 0}`,
        }),
      ])
    );

    const machines = diag.machines || [];
    if (machines.length) {
      const mGrid = el("div", { class: "stats", style: "margin-bottom:12px" });
      for (const m of machines) {
        mGrid.appendChild(
          el("div", { class: "stat flag" }, [
            el("div", { class: "k", text: `${m.host} · ${m.fault_class}` }),
            el("div", { class: "v", text: fmtMs(m.total_root_delay_ms, 1) }),
            el("div", { class: "sub", text: `roots=${m.root_cause_count} · dominant=${m.dominant_signal} · ranks=[${(m.affected_ranks || []).join(",")}]` }),
          ])
        );
      }
      card.appendChild(mGrid);
    }

    const roots = (diag.root_causes || []).slice(0, 20);
    if (!roots.length) {
      card.appendChild(el("div", { class: "empty", text: "No root-cause straggler nodes exceeded threshold." }));
      return card;
    }

    const tbl = el("table");
    tbl.appendChild(
      el("thead", null, [
        el("tr", null, [
          el("th", { text: "Op / Node" }),
          el("th", { text: "Kind" }),
          el("th", { class: "num", text: "Rank" }),
          el("th", { class: "num", text: "Start ms" }),
          el("th", { class: "num", text: "Evidence" }),
          el("th", { class: "num", text: "Δdur" }),
          el("th", { class: "num", text: "Δgap" }),
          el("th", { text: "Signal" }),
        ]),
      ])
    );
    const tb = el("tbody");
    for (const rc of roots) {
      tb.appendChild(
        el("tr", null, [
          el("td", { class: "knm", title: rc.node_id, text: rc.op || rc.node_id }),
          el("td", { class: "kcat", text: rc.kind }),
          el("td", { class: "num", text: String(rc.rank) }),
          el("td", { class: "num", text: rc.start_ms != null ? fmtNum(rc.start_ms, 1) : "n/a" }),
          el("td", { class: "num", style: "color:var(--s8);font-weight:600", text: fmtMs(rc.evidence_ms, 2) }),
          el("td", { class: "num", text: fmtSigned(rc.delta_d_ms, "ms", 2) }),
          el("td", { class: "num", text: fmtSigned(rc.delta_g_ms, "ms", 2) }),
          el("td", { text: rc.dominant_signal }),
        ])
      );
    }
    tbl.appendChild(tb);
    card.appendChild(el("div", { class: "scroll", style: "max-height:280px" }, [tbl]));
    return card;
  }

  // ---------- 7. View 5B: Compare Waterfall & Diff Tables ----------
  function renderCompareSection(cmp) {
    if (!cmp) return null;
    const card = el("section", { class: "card" });
    const metrics = cmp.metrics || {};
    const stepRow = metrics.step_span_ms || {};
    const baseSpan = Number(stepRow.base || 0);
    const candSpan = Number(stepRow.cand || 0);
    const dSpan = Number(stepRow.delta || 0);

    card.appendChild(
      el("div", { class: "head" }, [
        el("h2", { text: "Compare: Baseline vs Candidate Waterfall & Delta Breakdown" }),
        el("span", { class: "grow" }),
        el("span", {
          class: "meta",
          text: `Step Span: ${fmtMs(baseSpan, 1)} → ${fmtMs(candSpan, 1)} (${fmtSigned(dSpan, " ms", 1)} / ${fmtSigned(stepRow.delta_pct, "%", 2)})`,
        }),
      ])
    );

    // SVG Waterfall: Base -> Top Op-Kind Deltas + Gap/Skew -> Cand
    const kd = (cmp.kind_deltas || []).filter((r) => Math.abs(Number(r.delta_ms || 0)) >= 0.5).slice(0, 7);
    const gapDelta = Number((metrics.gap_and_skew_ms || {}).delta || 0);
    const steps = [{ label: "Baseline", type: "total", value: baseSpan }];
    let acc = baseSpan;
    for (const row of kd) {
      const d = Number(row.delta_ms || 0);
      steps.push({ label: row.kind, type: "delta", start: acc, end: acc + d, delta: d });
      acc += d;
    }
    if (Math.abs(gapDelta) >= 0.5) {
      steps.push({ label: "Gap+Skew", type: "delta", start: acc, end: acc + gapDelta, delta: gapDelta });
      acc += gapDelta;
    }
    const residual = candSpan - acc;
    if (Math.abs(residual) >= 1.0) {
      steps.push({ label: "Other Δ", type: "delta", start: acc, end: candSpan, delta: residual });
    }
    steps.push({ label: "Candidate", type: "total", value: candSpan });

    const W = 920, H = 240;
    const pad = { l: 58, r: 20, t: 24, b: 44 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;
    const allVals = steps.flatMap((st) => st.type === "total" ? [0, st.value] : [st.start, st.end]);
    const yMax = Math.max(...allVals, 1) * 1.1;
    const yS = (v) => pad.t + ph - (ph * Math.max(0, v)) / yMax;
    const slotW = pw / steps.length;
    const barW = Math.min(62, slotW * 0.62);

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "mg-svg" });
    for (let i = 0; i <= 4; i++) {
      const yv = (yMax * i) / 4;
      const yy = yS(yv);
      svg.appendChild(svgEl("line", { x1: pad.l, y1: yy, x2: W - pad.r, y2: yy, stroke: "var(--grid)" }));
      svg.appendChild(svgEl("text", { x: pad.l - 8, y: yy + 3.5, "text-anchor": "end", fill: "var(--ink-3)", "font-size": 10, "font-family": "var(--mono)", text: yv.toFixed(0) }));
    }

    steps.forEach((st, i) => {
      const cx = pad.l + (i + 0.5) * slotW;
      const x = cx - barW / 2;
      let yTop, h, fill, labelTxt;
      if (st.type === "total") {
        yTop = yS(st.value);
        h = Math.max(2, yS(0) - yTop);
        fill = i === 0 ? "var(--s-other)" : "var(--accent)";
        labelTxt = fmtNum(st.value, 0);
      } else {
        const hi = Math.max(st.start, st.end);
        const lo = Math.min(st.start, st.end);
        yTop = yS(hi);
        h = Math.max(2, yS(lo) - yTop);
        fill = st.delta <= 0 ? "var(--s3)" : "var(--s8)";
        labelTxt = fmtSigned(st.delta, "", 0);
      }
      const rect = svgEl("rect", { x: x.toFixed(1), y: yTop.toFixed(1), width: barW.toFixed(1), height: h.toFixed(1), rx: 3, fill });
      bindTip(rect, st.type === "total" ? `<b>${esc(st.label)}</b><br>${fmtMs(st.value, 2)}` : `<b>Δ ${esc(st.label)}</b><br>${fmtSigned(st.delta, " ms", 2)}`);
      svg.appendChild(rect);
      svg.appendChild(svgEl("text", { x: cx, y: Math.max(12, yTop - 5), "text-anchor": "middle", fill: "var(--ink-2)", "font-size": 10, "font-family": "var(--mono)", text: labelTxt }));
      svg.appendChild(svgEl("text", { x: cx, y: H - 16, "text-anchor": "middle", fill: "var(--ink-2)", "font-size": 10, text: st.label.length > 13 ? st.label.slice(0, 12) + "…" : st.label }));
    });
    card.appendChild(el("div", { class: "mg-svg-host" }, [svg]));

    // Headline metrics diff table
    const tbl = el("table", { style: "margin-top:12px" });
    tbl.appendChild(
      el("thead", null, [
        el("tr", null, [
          el("th", { text: "Metric (ms)" }),
          el("th", { class: "num", text: "Baseline" }),
          el("th", { class: "num", text: "Candidate" }),
          el("th", { class: "num", text: "Delta" }),
          el("th", { class: "num", text: "Delta%" }),
        ]),
      ])
    );
    const tb = el("tbody");
    for (const [mName, row] of Object.entries(metrics)) {
      if (!row || (row.base == null && row.cand == null)) continue;
      const good = mName === "bidir_dma_overlap_ms" ? Number(row.delta || 0) > 0 : Number(row.delta || 0) < 0;
      const cls = row.delta == null || Math.abs(row.delta) < 1e-3 ? "zero" : (good ? "up" : "down");
      tb.appendChild(
        el("tr", null, [
          el("td", { text: mName }),
          el("td", { class: "num", text: fmtNum(row.base, 2) }),
          el("td", { class: "num", text: fmtNum(row.cand, 2) }),
          el("td", { class: "num" }, [el("span", { class: `d ${cls}`, text: fmtSigned(row.delta, "", 2) })]),
          el("td", { class: "num" }, [el("span", { class: `d ${cls}`, text: fmtSigned(row.delta_pct, "%", 2) })]),
        ])
      );
    }
    tbl.appendChild(tb);
    card.appendChild(el("div", { class: "scroll", style: "max-height:280px" }, [tbl]));
    return card;
  }

  // ---------- 8. View 5C: What-If Simulation Ranking ----------
  function renderWhatIfPanel(whatIfRows, whatIfMeta, sourceInfo) {
    const card = el("section", { class: "card" });
    card.appendChild(
      el("div", { class: "head" }, [
        el("h2", { text: "6. What-If Simulation Ranking (Gap-Preserving Replay)" }),
        el("span", { class: "grow" }),
        el("span", { class: "meta", text: whatIfRows && whatIfRows.length ? `${whatIfRows.length} presets evaluated` : "not run" }),
      ])
    );

    if (!whatIfRows || !whatIfRows.length) {
      const reason = (whatIfMeta && whatIfMeta.skipped_reason) || "No what-if presets were evaluated.";
      const src = (sourceInfo && sourceInfo.path) || "<trace_dir>";
      card.appendChild(
        el("div", { class: "empty", style: "max-width:none;text-align:left;padding:10px 4px" }, [
          el("div", { text: reason }),
          el("div", {
            class: "meta",
            style: "margin-top:6px",
            html: `Run with presets: <code>profiler_rsi execution-graph report "${esc(src)}" --what-if-presets -o report.html</code>`,
          }),
        ])
      );
      return card;
    }

    const maxSaved = Math.max(...whatIfRows.map((r) => Math.abs(Number(r.saved_ms || 0))), 1e-6);
    const list = el("div", { class: "mg-bars" });
    for (const r of whatIfRows) {
      const saved = Number(r.saved_ms || 0);
      const w = (100 * Math.max(0, saved)) / maxSaved;
      const drift = r.self_consistency_drift_pct;
      const driftOk = drift != null && drift <= 0.1;
      const badge = r.ok
        ? el("span", {
            class: "srctag " + (driftOk ? "meas" : "decl"),
            style: driftOk ? "color:var(--s3)" : "color:var(--warn)",
            text: `drift ${fmtNum(drift, 4)}%`,
          })
        : el("span", { class: "srctag decl", style: "color:var(--s8)", text: "err" });

      const mfuCls = saved > 0 ? "up" : (saved < 0 ? "down" : "zero");
      const valChildren = r.ok
        ? [
            el("b", { text: `${fmtSigned(-saved, " ms", 1)} ` }),
            el("span", { class: `d ${mfuCls}`, text: `(${fmtSigned(r.estimated_mfu_relative_gain_pct, "% MFU", 2)})` }),
            badge,
          ]
        : [badge];
      const row = el("div", { class: "mg-brow mg-brow-whatif" }, [
        el("div", { class: "mg-blab trunc", title: r.label + " — " + r.transform, text: r.label }),
        el("div", { class: "mg-btrack", style: "height:12px" }, [
          el("i", { style: `width:${w.toFixed(1)}%;background:${saved > 0 ? "var(--s3)" : "var(--s-other)"}` }),
        ]),
        el("div", { class: "mg-bval", style: "white-space:nowrap" }, valChildren),
      ]);
      bindTip(
        row,
        `<b>${esc(r.label)}</b><br>Transform: <code>${esc(r.transform)}</code><br>` +
        (r.ok
          ? `Baseline: ${fmtMs(r.baseline_ms, 2)} → Candidate: ${fmtMs(r.candidate_ms, 2)}<br>Saved: ${fmtMs(saved, 2)} (${fmtSigned(r.delta_pct, "%", 2)}) · Est. MFU rel gain: ${fmtSigned(r.estimated_mfu_relative_gain_pct, "%", 2)}<br>Replay self-consistency drift: ${fmtNum(drift, 4)}%`
          : `Error: ${esc(r.error)}`)
      );
      list.appendChild(row);
    }
    card.appendChild(list);
    return card;
  }

  // Helper: wrap deep diagnostic card in Cauldron/EDF <details class="card fold">
  function wrapFold(title, digest, innerCard, defaultOpen) {
    if (!innerCard) return null;
    const det = el("details", { class: "card fold" });
    if (defaultOpen) det.setAttribute("open", "");
    const sum = el("summary", { class: "head" }, [
      el("h2", { text: title }),
      el("span", { class: "grow" }),
      el("span", { class: "meta dim f-sum", text: digest || "" }),
    ]);
    det.appendChild(sum);
    // Strip outer card wrapper chrome so fold isn't double-bordered
    const body = el("div", { class: "fold-body" });
    while (innerCard.firstChild) body.appendChild(innerCard.firstChild);
    // Remove duplicate first .head's <h2> while preserving interactive controls / metadata
    const first = body.firstElementChild || body.firstChild;
    if (first && ((first.classList && first.classList.contains("head")) || first.className === "head")) {
      const h2 = first.querySelector && first.querySelector("h2");
      if (h2 && h2.parentNode) h2.parentNode.removeChild(h2);
      const nonGrow = Array.from(first.children || []).filter(
        (c) => !(c.classList ? c.classList.contains("grow") : c.className === "grow")
      );
      const hasContent = nonGrow.some(
        (c) => (c.children && c.children.length > 0) || (c.textContent && c.textContent.trim().length > 0)
      );
      if (!hasContent) {
        body.removeChild(first);
      } else {
        // Remove leading .grow so toolbar controls align cleanly on the left under the fold title
        for (const c of Array.from(first.children || [])) {
          if (c.classList ? c.classList.contains("grow") : c.className === "grow") {
            first.removeChild(c);
          }
        }
        first.className = "mg-fold-head";
      }
    }
    det.appendChild(body);
    return det;
  }

  // ---------- 7B. Contract C Causal Delta Waterfall (for unified #/compare) ----------
  function renderCausalWaterfall(wf, baseLabel, candLabel) {
    if (!wf || typeof wf !== "object") return null;
    const baseMs = Number(wf.base_step_ms != null ? wf.base_step_ms : (wf.base_ms != null ? wf.base_ms : 0));
    const candMs = Number(wf.cand_step_ms != null ? wf.cand_step_ms : (wf.cand_ms != null ? wf.cand_ms : (baseMs + Number(wf.delta_step_ms || 0))));
    const dStep = Number(wf.delta_step_ms != null ? wf.delta_step_ms : (candMs - baseMs));
    if (!isFinite(baseMs) && !isFinite(candMs)) return null;

    const hasConserved = wf.delta_exposed_comm_ms != null || wf.delta_overlap_ms != null;
    const dWait = wf.delta_comm_wait_ms != null ? Number(wf.delta_comm_wait_ms) : null;
    const dBody = wf.delta_comm_body_ms != null ? Number(wf.delta_comm_body_ms) : null;
    const commSubTip = (dWait != null || dBody != null)
      ? `<br><span class="dim">Sub-attribution: ΔWait w_p ${fmtSigned(dWait || 0, " ms", 1)} · ΔBody c_p ${fmtSigned(dBody || 0, " ms", 1)}</span>`
      : "";

    const deltas = hasConserved ? [
      { label: "ΔCompute", v: Number(wf.delta_compute_ms || 0), extraTip: "<br><span class=\"dim\">纯计算 (Compute Only)</span>" },
      { label: "ΔOverlap", v: Number(wf.delta_overlap_ms || 0), extraTip: "<br><span class=\"dim\">计算∩通信 + 计算∩DMA 重叠</span>" },
      { label: "ΔExp Comm", v: Number(wf.delta_exposed_comm_ms || 0), extraTip: commSubTip },
      { label: "ΔExp DMA", v: Number(wf.delta_dma_ms || 0), extraTip: "<br><span class=\"dim\">暴露 DMA (Exposed DMA)</span>" },
      { label: "ΔIdle", v: Number(wf.delta_idle_ms || 0), extraTip: "<br><span class=\"dim\">GPU 空闲 (Idle)</span>" },
    ] : [
      { label: "ΔCompute", v: Number(wf.delta_compute_ms || 0), extraTip: "" },
      { label: "ΔComm Wait", v: Number(wf.delta_comm_wait_ms || 0), extraTip: "" },
      { label: "ΔComm Body", v: Number(wf.delta_comm_body_ms || 0), extraTip: "" },
      { label: "ΔDMA", v: Number(wf.delta_dma_ms || 0), extraTip: "" },
      { label: "ΔIdle", v: Number(wf.delta_idle_ms || 0), extraTip: "" },
    ];
    const steps = [{ label: baseLabel || "Baseline", type: "total", value: baseMs }];
    let acc = baseMs;
    for (const d of deltas) {
      if (Math.abs(d.v) >= 0.05) {
        steps.push({ label: d.label, type: "delta", start: acc, end: acc + d.v, delta: d.v, extraTip: d.extraTip });
        acc += d.v;
      }
    }
    const residual = candMs - acc;
    if (Math.abs(residual) >= 0.5) {
      steps.push({ label: "Other Δ", type: "delta", start: acc, end: candMs, delta: residual, extraTip: "" });
    }
    steps.push({ label: candLabel || "Candidate", type: "total", value: candMs });

    const W = 920, H = 228;
    const pad = { l: 58, r: 20, t: 24, b: 42 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;
    const allVals = steps.flatMap((st) => st.type === "total" ? [0, st.value] : [st.start, st.end]);
    const yMax = Math.max(...allVals, 1) * 1.12;
    const yS = (v) => pad.t + ph - (ph * Math.max(0, v)) / yMax;
    const slotW = pw / steps.length;
    const barW = Math.min(68, slotW * 0.58);

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "mg-svg" });
    for (let i = 0; i <= 4; i++) {
      const yv = (yMax * i) / 4;
      const yy = yS(yv);
      svg.appendChild(svgEl("line", { x1: pad.l, y1: yy, x2: W - pad.r, y2: yy, stroke: "var(--grid)" }));
      svg.appendChild(svgEl("text", { x: pad.l - 8, y: yy + 3.5, "text-anchor": "end", fill: "var(--ink-3)", "font-size": 10, "font-family": "var(--mono)", text: yv.toFixed(0) }));
    }

    steps.forEach((st, i) => {
      const cx = pad.l + (i + 0.5) * slotW;
      const x = cx - barW / 2;
      let yTop, h, fill, labelTxt;
      if (st.type === "total") {
        yTop = yS(st.value);
        h = Math.max(2, yS(0) - yTop);
        fill = i === 0 ? "var(--s-other)" : "var(--accent)";
        labelTxt = fmtNum(st.value, 1);
      } else {
        const hi = Math.max(st.start, st.end);
        const lo = Math.min(st.start, st.end);
        yTop = yS(hi);
        h = Math.max(2, yS(lo) - yTop);
        fill = st.delta <= 0 ? "var(--s3)" : "var(--s8)";
        labelTxt = fmtSigned(st.delta, "", 1);
      }
      const rect = svgEl("rect", { x: x.toFixed(1), y: yTop.toFixed(1), width: barW.toFixed(1), height: h.toFixed(1), rx: 3, fill });
      bindTip(rect, st.type === "total" ? `<b>${esc(st.label)}</b><br>${fmtMs(st.value, 2)}` : `<b>${esc(st.label)}</b><br>${fmtSigned(st.delta, " ms", 2)}${st.extraTip || ""}`);
      svg.appendChild(rect);
      svg.appendChild(svgEl("text", { x: cx, y: Math.max(12, yTop - 5), "text-anchor": "middle", fill: "var(--ink-2)", "font-size": 10, "font-family": "var(--mono)", text: labelTxt }));
      svg.appendChild(svgEl("text", { x: cx, y: H - 15, "text-anchor": "middle", fill: "var(--ink-2)", "font-size": 10, text: st.label.length > 14 ? st.label.slice(0, 13) + "…" : st.label }));
    });

    const subMeta = (hasConserved && (dWait != null || dBody != null))
      ? `  |  Comm sub: ΔWait ${fmtSigned(dWait || 0, " ms", 1)} · ΔBody ${fmtSigned(dBody || 0, " ms", 1)}`
      : "";
    const wrap = el("div", null, [
      el("div", { class: "meta", style: "margin-bottom:8px", text: `${baseLabel || "Base"} (${fmtMs(baseMs, 1)}) → ${candLabel || "Cand"} (${fmtMs(candMs, 1)}) · Δ Step = ${fmtSigned(dStep, " ms", 1)}${subMeta}` }),
      el("div", { class: "mg-svg-host" }, [svg]),
    ]);
    return wrap;
  }

  // ---------- 8B. Top Actionable Bottleneck Insights Strip ----------
  function computeRegimeInfo(obs) {
    const wo = (obs.module_overlap && obs.module_overlap.wall_overlap) || {};
    const hs = obs.host_submission_stalls || {};
    const idlePct = wo.gpu_idle_pct != null ? Number(wo.gpu_idle_pct) : Number(hs.gpu_idle_pct || 0);
    const pureCompPct = Number(wo.compute_only_pct || 0);
    const ovPct = Number(wo.compute_comm_overlap_pct || 0) + Number(wo.compute_dma_overlap_pct || 0);
    const compCovPct = pureCompPct + ovPct;
    const expCommPct = Number(wo.comm_only_exposed_pct || 0);
    const expDmaPct = Number(wo.dma_only_exposed_pct || 0);
    if (idlePct >= 50) {
      return {
        cls: "warn",
        isIdleInit: true,
        text: `Idle / Init Margin · ${idlePct.toFixed(1)}% (建议切换至 Fwd/Bwd 稳态窗口)`,
      };
    }
    const parts = [];
    let cls = "";
    if (compCovPct >= 50) {
      parts.push(`Compute-Bound · ${pureCompPct.toFixed(1)}%`);
    } else if (expCommPct >= 20) {
      parts.push(`Comm-Bound · ${expCommPct.toFixed(1)}%`);
      cls = "crit";
    } else if (expDmaPct >= 15) {
      parts.push(`DMA-Bound · ${expDmaPct.toFixed(1)}%`);
      cls = "warn";
    } else if (idlePct >= 20) {
      parts.push(`Idle / Host-Bound · ${idlePct.toFixed(1)}%`);
      cls = "warn";
    } else {
      parts.push(`GPU Busy · ${(100 - idlePct).toFixed(1)}%`);
    }
    if (expCommPct >= 5 && !parts[0].startsWith("Comm-Bound")) {
      parts.push(`Exposed Comm · ${expCommPct.toFixed(1)}%`);
      if (expCommPct >= 12) cls = cls || "warn";
    }
    if (expDmaPct >= 4 && !parts[0].startsWith("DMA-Bound")) {
      parts.push(`Exposed DMA · ${expDmaPct.toFixed(1)}%`);
    }
    return { cls, isIdleInit: false, text: parts.join(" | ") };
  }

  function renderInsightsStrip(obs, diag, whatIf, swimApi) {
    const s = obs.summary || {};
    const mo = obs.module_overlap || {};
    const wo = mo.wall_overlap || {};
    const spanMs = Math.max(Number(wo.span_ms || s.step_span_ms || (obs.critical_path && obs.critical_path.step_span_ms) || 0), 1e-6);
    const nRanks = obsRankCount(obs);
    const co = obs.comm_overlap || {};
    const kh = obs.kernel_hotspots || {};
    const hs = obs.host_submission_stalls || {};
    const sb = obs.sync_bubbles || {};
    const ds = obs.device_sync_serialization || {};
    const dma = obs.dma_window_analysis || {};
    const swRaw = obs.overlap_swimlane || {};
    const hasCp = Number((obs.critical_path && obs.critical_path.path_length_ms) || 0) > 0;
    const idlePct = wo.gpu_idle_pct != null ? Number(wo.gpu_idle_pct) : Number(hs.gpu_idle_pct || 0);

    const findings = [];

    // 1. Exposed Comm (single source of truth = wo.comm_only_exposed_ms) + Steady-State Worst Barrier
    const commExp = Number(wo.comm_only_exposed_ms != null ? wo.comm_only_exposed_ms : (co.total_exposed_comm_ms || 0));
    const pgRows = Object.values(co.comm_by_pg || {});
    const kindRows = Object.values(co.comm_by_kind || {});
    const commList = pgRows.length ? pgRows : kindRows;
    const totalWait = commList.reduce((acc, r) => acc + Number(r.barrier_wait_per_rank_ms || 0), 0);
    const totalRawComm = commList.reduce((acc, r) => acc + Number(r.raw_per_rank_ms || 0), 0);
    const waitShare = totalRawComm > 0 ? (100 * totalWait / totalRawComm) : 0;

    // Locate worst STEADY-STATE barrier (deprioritize step-end/start boundary artifacts)
    const allBarriers = [
      ...((swRaw.focus && Array.isArray(swRaw.focus.barriers)) ? swRaw.focus.barriers : []),
      ...((swRaw.minimap && Array.isArray(swRaw.minimap.top_barriers)) ? swRaw.minimap.top_barriers : []),
    ];
    for (const r of pgRows) {
      if (r && r.worst_barrier && r.worst_barrier.t_ms != null) allBarriers.push(r.worst_barrier);
    }
    const worstB = pickWorstBarrier(allBarriers, spanMs);

    if (commExp > 1.0 || totalWait > 1.0) {
      const pctSpan = wo.comm_only_exposed_pct != null ? Number(wo.comm_only_exposed_pct) : (100 * commExp) / spanMs;
      const sev = pctSpan >= 10 || commExp >= 500 ? "crit" : (pctSpan >= 3 ? "high" : "info");
      let txt = `暴露通信 <b>${fmtMs(commExp, 1)}</b> (${pctSpan.toFixed(1)}% 步长)`;
      if (totalWait > 0.5) {
        txt += `，其中集合等待 w_p <b>${fmtMs(totalWait, 1)}</b> (${waitShare.toFixed(0)}% of Comm)`;
      }
      if (worstB) {
        txt += ` · 稳态最大 Barrier 慢卡 <b>Rank ${esc(worstB.straggler_rank)}</b> @ ${fmtNum(worstB.t_ms, 1)} ms`;
      }
      findings.push({
        scoreMs: Math.max(commExp, totalWait),
        sev,
        html: txt,
        onJump: swimApi ? () => {
          if (worstB) {
            const bStart = worstB.start_ms != null ? Number(worstB.start_ms) : Math.max(0, Number(worstB.t_ms) - Number(worstB.wait_ms || 0));
            const bEnd = worstB.end_ms != null ? Number(worstB.end_ms) : (Number(worstB.t_ms) + Number(worstB.dur_ms || 1));
            const dur = Math.max(2, bEnd - bStart);
            const pad = Math.max(25, dur * 1.8);
            swimApi.jumpTo(bStart - pad, bEnd + pad, {
              mode: "multi",
              spotlight: worstB.pg ? ("comm_pg:" + worstB.pg) : (Number(worstB.wait_ms || 0) > 0.5 ? "comm_wait" : "comm_body"),
              caliperLo: bStart,
              caliperHi: bEnd,
            });
          } else {
            swimApi.spotlight("comm_body");
          }
        } : null,
      });
    }

    // 2. Top Compute Kernel (exclude BOTH comm AND dma; strictly bounded by on_critical_path_ms when CP available)
    const hotspots = kh.hotspots || [];
    const computeHotspots = hotspots.filter((k) => {
      const lk = l1KeyFromLegacy(k.category);
      return lk !== "comm" && lk !== "dma";
    });
    const topK = (hasCp ? computeHotspots.find((k) => Number(k.on_critical_path_ms || 0) > 0) : null) || computeHotspots[0] || null;
    if (topK && Number(topK.per_rank_ms || 0) >= 0.5) {
      const pctGpu = Number(topK.pct_of_total_kernel_ms != null ? topK.pct_of_total_kernel_ms : (topK.pct_of_total || 0));
      const perRk = Number(topK.per_rank_ms || 0);
      const onCp = Number(topK.on_critical_path_ms || 0);
      const estSave = hasCp ? (0.5 * Math.min(perRk, onCp)) : (0.5 * perRk);
      const shortNm = String(topK.name || "").replace(/\(.*/, "").slice(0, 44);
      const catKey = l1KeyFromLegacy(topK.category);
      const sev = pctGpu >= 18 || perRk >= 1000 ? "high" : "info";
      let txt = `热点计算算子 <b>${esc(shortNm)}</b> [${esc((L1_PALETTE[catKey] && L1_PALETTE[catKey].en) || topK.category)}] 占 GPU <b>${pctGpu.toFixed(1)}%</b> (${fmtMs(perRk, 1)}/rk`;
      if (hasCp) txt += ` · CP ${fmtMs(onCp, 1)}`;
      txt += `)，2× 提速预计省 <b>${estSave > 0 ? "~" + fmtMs(estSave, 1) : "0.0 ms (非关键路径)"}</b>/步`;
      findings.push({
        scoreMs: Math.max(perRk * 0.7, estSave),
        sev,
        html: txt,
        onJump: swimApi ? () => {
          if (topK.peak_start_ms != null && topK.peak_end_ms != null && Number(topK.peak_end_ms) > Number(topK.peak_start_ms)) {
            const ps = Number(topK.peak_start_ms), pe = Number(topK.peak_end_ms);
            const pad = Math.max(20, (pe - ps) * 3.0);
            swimApi.jumpTo(ps - pad, pe + pad, {
              mode: "single",
              rank: topK.peak_rank,
              spotlight: catKey,
              caliperLo: ps,
              caliperHi: pe,
            });
          } else {
            swimApi.spotlight(catKey);
          }
        } : null,
      });
    }

    // 3. Biggest Sync / DeviceSync / DMA / Host Stall / Root Cause (ALL normalized to per-rank ms/rk!)
    const stallCands = [];
    const devSerialPerRk = perRankMetric(ds, "serialized_async_per_rank_ms", "serialized_async_ms", nRanks);
    const devBlocking = Number(ds.blocking_sync_count || 0);
    const dmaExp = Number(wo.dma_only_exposed_ms != null ? wo.dma_only_exposed_ms : (co.total_exposed_memcpy_ms || 0));
    const holPerRk = perRankMetric(dma, "hol_blocked_per_rank_ms", "hol_blocked_ms", nRanks);
    const syncDrainPerRk = perRankMetric(sb, "sync_drain_bubble_per_rank_ms", "sync_drain_bubble_ms", nRanks);
    const hostStallPerRk = perRankMetric(hs, "host_submission_stall_per_rank_ms", "host_submission_stall_ms", nRanks);

    // Strictly gate cudaDeviceSynchronize finding on real per-rank serialized async ms >= 0.5 (never fire for 0.0ms!)
    if (devBlocking > 0 && devSerialPerRk >= 0.5) {
      const topEv = (ds.top_sync_events || []).find((e) => Number(e.serialized_async_ms || 0) > 0) || (ds.top_sync_events || [])[0];
      stallCands.push({
        scoreMs: devSerialPerRk + dmaExp * 0.25,
        sev: devSerialPerRk > 20 ? "crit" : "high",
        html: `检测到 <b>${devBlocking}</b> 次 <b>cudaDeviceSynchronize</b> 阻塞异步流（串行化 <b>${fmtMs(devSerialPerRk, 1)}/rk</b> · 暴露 DMA <b>${fmtMs(dmaExp, 1)}</b>）`,
        onJump: swimApi ? () => {
          if (topEv && topEv.start_ms != null) {
            const t = Number(topEv.start_ms);
            swimApi.jumpTo(t - 80, t + 120, { mode: "single", rank: topEv.rank });
          } else {
            swimApi.spotlight("dma");
          }
        } : null,
      });
    }
    if (syncDrainPerRk > 5.0) {
      const topB = (sb.top_bubbles || [])[0];
      const topCause = (sb.by_cpu_op || [])[0];
      const causeName = topCause ? (topCause.op || topCause.cpu_op || "") : "";
      stallCands.push({
        scoreMs: syncDrainPerRk,
        sev: syncDrainPerRk > 200 ? "crit" : "high",
        html: `Stream-Sync Drain 气泡 <b>${fmtMs(syncDrainPerRk, 1)}/rk</b> (${(100 * syncDrainPerRk / spanMs).toFixed(1)}% 步长)${causeName ? ` · 主因 <b>${esc(causeName)}</b>` : ""}`,
        onJump: swimApi && topB && topB.start_ms != null ? () => {
          const t = Number(topB.start_ms);
          swimApi.jumpTo(t - 60, t + 120, { mode: "single", rank: topB.rank });
        } : null,
      });
    }
    if (holPerRk >= 2.0 || dmaExp >= 20.0) {
      const topH = (dma.top_hol_events || [])[0];
      const dmaPctSpan = wo.dma_only_exposed_pct != null ? Number(wo.dma_only_exposed_pct) : (100 * dmaExp / spanMs);
      stallCands.push({
        scoreMs: Math.max(holPerRk, dmaExp),
        sev: holPerRk > 20 || dmaExp > 200 ? "high" : "info",
        html: holPerRk >= 2.0
          ? `DMA 队头阻塞 (HoL) <b>${fmtMs(holPerRk, 1)}/rk</b> · 暴露 DMA 总计 <b>${fmtMs(dmaExp, 1)}</b> (${dmaPctSpan.toFixed(1)}% 步长)`
          : `暴露 PCIe DMA <b>${fmtMs(dmaExp, 1)}</b> (${dmaPctSpan.toFixed(1)}% 步长 · 双向重叠 ${fmtNum(dma.bidir_dma_overlap_pct_of_min || 0, 0)}%)`,
        onJump: swimApi ? () => {
          if (topH && topH.start_ms != null) {
            const t = Number(topH.start_ms);
            swimApi.jumpTo(t - 80, t + 120, { mode: "single", rank: topH.rank, spotlight: "dma" });
          } else {
            swimApi.spotlight("dma");
          }
        } : null,
      });
    }
    const hostStallPct = Number(
      hs.host_submission_stall_pct_of_span != null ? hs.host_submission_stall_pct_of_span
        : (hs.host_submission_stall_pct != null ? hs.host_submission_stall_pct : (100 * hostStallPerRk / spanMs))
    );
    if (hostStallPerRk > 10.0) {
      const cpuList = hs.top_cpu_stall_causes || hs.top_cpu_op_causes || [];
      const topCpu = cpuList[0];
      const topCpuName = topCpu ? (topCpu.op || topCpu.cpu_op || "") : "";
      const topCpuMs = topCpu ? perRankMetric(topCpu, "stall_per_rank_ms", "stall_ms", nRanks) : 0;
      const isInitMargin = idlePct >= 50 || isInitTeardownOp(topCpuName);
      stallCands.push({
        scoreMs: isInitMargin ? Math.min(hostStallPerRk * 0.05, 40) : hostStallPerRk,
        sev: isInitMargin ? "info" : (hostStallPct >= 8 || hostStallPerRk > 500 ? "crit" : "high"),
        html: (isInitMargin ? `Init/Teardown 空闲余量 ` : `Host 发射空闲 (Launch Stall) `) +
          `<b>${fmtMs(hostStallPerRk, 1)}/rk</b> (${hostStallPct.toFixed(1)}% 步长)` +
          `${topCpuName ? ` · 主因 <b>${esc(topCpuName)}</b> (${fmtMs(topCpuMs, 1)}/rk)` : ""}` +
          (isInitMargin ? ` <span class="dim">[low confidence · 非稳态]</span>` : ""),
        onJump: null,
      });
    }
    if (diag && Array.isArray(diag.root_causes) && diag.root_causes.length) {
      const rc = diag.root_causes[0];
      stallCands.push({
        scoreMs: Number(rc.evidence_ms || 0) * 1.1,
        sev: "crit",
        html: `慢卡根因 <b>${esc(rc.op || rc.node_id)}</b> (Rank ${esc(rc.rank)}) · 证据 <b>${fmtMs(rc.evidence_ms, 1)}</b> (${esc(rc.dominant_signal)})`,
        onJump: swimApi && rc.start_ms != null ? () => {
          const t = Number(rc.start_ms);
          swimApi.jumpTo(t - 60, t + 120, { mode: "multi", rank: rc.rank });
        } : null,
      });
    }

    stallCands.sort((a, b) => b.scoreMs - a.scoreMs);
    if (stallCands.length) findings.push(stallCands[0]);
    if (findings.length < 3 && stallCands.length > 1) findings.push(stallCands[1]);

    findings.sort((a, b) => b.scoreMs - a.scoreMs);
    const top3 = findings.slice(0, 3);
    if (!top3.length) return null;

    const regime = computeRegimeInfo(obs);
    const regimePill = el("span", {
      class: "mg-regime-pill" + (regime.cls ? " " + regime.cls : ""),
      text: regime.text,
      title: "5秒瓶颈定性分类（基于 100% 墙钟守恒 wall_overlap）",
    });
    if (regime.isIdleInit && swimApi && Array.isArray(swimApi.bookmarks) && swimApi.bookmarks.length) {
      const activeBms = swimApi.bookmarks.filter((b) => /fwd|forward|bwd|backward|opt/i.test(b.phase));
      if (activeBms.length) {
        const loB = Math.min(...activeBms.map((b) => b.start_ms));
        const hiB = Math.max(...activeBms.map((b) => b.end_ms));
        regimePill.style.cursor = "pointer";
        regimePill.title = `点击跳转至稳态阶段窗口 [${loB.toFixed(1)} – ${hiB.toFixed(1)} ms]`;
        regimePill.addEventListener("click", () => {
          const pad = Math.max(5, (hiB - loB) * 0.05);
          swimApi.jumpTo(loB - pad, hiB + pad);
        });
      }
    }

    const card = el("section", { class: "card mg-insights" });
    card.appendChild(
      el("div", { class: "head" }, [
        el("h2", { text: "Top 瓶颈洞察 · Actionable Findings" }),
        regimePill,
        el("span", { class: "grow" }),
        el("span", { class: "meta", text: `基于 ${fmtMs(spanMs, 1)} 步长自动归因，点击右侧按钮直接定位泳道` }),
      ])
    );
    const list = el("div", { class: "mg-ins-list" });
    top3.forEach((f, idx) => {
      const sevLabel = f.sev === "crit" ? "CRIT" : (f.sev === "high" ? "HIGH" : "OPT");
      const rowChildren = [
        el("span", { class: "mg-ins-rank", text: `#${idx + 1}` }),
        el("span", { class: `mg-sev ${f.sev}`, text: sevLabel }),
        el("span", { class: "mg-ins-txt", html: f.html }),
      ];
      if (f.onJump) {
        const jBtn = el("button", { class: "mg-ins-jump", text: "定位泳道 ↗" });
        jBtn.addEventListener("click", f.onJump);
        rowChildren.push(jBtn);
      }
      list.appendChild(el("div", { class: "mg-ins-row" }, rowChildren));
    });
    card.appendChild(list);
    return card;
  }

  // ---------- 8C. Unified 2-Column Analytical Workspace Card ----------
  function renderAnalyticalWorkspace(obs, payload, whatIf, swimApi) {
    const mo = obs.module_overlap || {};
    const wo = mo.wall_overlap || {};
    const co = obs.comm_overlap || {};
    const kh = obs.kernel_hotspots || {};
    const prs = obs.per_rank_summary || [];
    const ac = (payload && payload.analysis_compat) || {};
    const spanMs = Math.max(Number(wo.span_ms || (obs.summary && obs.summary.step_span_ms) || ac.total_ms || 0), 1e-6);

    const card = el("section", { class: "card" });
    const grid = el("div", { class: "mg-workspace" });

    // ==================== LEFT COLUMN: Budget Ribbon + 4-Tab Table ====================
    const leftCol = el("div", { class: "mg-ws-col" });
    leftCol.appendChild(
      el("div", { class: "mg-ws-head" }, [
        el("h3", { text: "时间预算与多维拆解" }),
        el("span", { class: "grow" }),
        el("span", {
          class: "meta",
          text: wo.span_ms
            ? `GPU Busy ${fmtNum(wo.gpu_busy_pct, 1)}% · 并发 ${fmtNum(wo.stream_concurrency_x, 2)}× · 算通重叠 ${fmtNum(wo.comm_overlap_ratio_pct, 1)}%`
            : `Span ${fmtMs(spanMs, 1)}`,
        }),
      ])
    );

    // Single crisp 14px 100% Wall-Clock Budget Ribbon (unified NVIDIA × Cauldron tokens)
    const segs = wo.span_ms ? [
      { k: "纯计算", ms: Number(wo.compute_only_ms || 0), pct: Number(wo.compute_only_pct || 0), c: "var(--nv-budget-comp, #5b9400)" },
      { k: "算∩通重叠", ms: Number(wo.compute_comm_overlap_ms || 0), pct: Number(wo.compute_comm_overlap_pct || 0), c: "var(--accent, #0d7a5f)" },
      { k: "算∩DMA重叠", ms: Number(wo.compute_dma_overlap_ms || 0), pct: Number(wo.compute_dma_overlap_pct || 0), c: "var(--blue, #1d5fa7)" },
      { k: "暴露通信", ms: Number(wo.comm_only_exposed_ms || 0), pct: Number(wo.comm_only_exposed_pct || 0), c: "var(--crimson, #c23333)" },
      { k: "暴露DMA", ms: Number(wo.dma_only_exposed_ms || 0), pct: Number(wo.dma_only_exposed_pct || 0), c: "var(--amber, #b45309)" },
      { k: "GPU 空闲", ms: Number(wo.gpu_idle_ms || 0), pct: Number(wo.gpu_idle_pct || 0), c: "var(--pad-span, #d4d4d8)" },
    ] : [
      { k: "计算", ms: Number(ac.compute_only_ms || 0), pct: (100 * Number(ac.compute_only_ms || 0)) / spanMs, c: "var(--nv-budget-comp, #5b9400)" },
      { k: "暴露通信", ms: Number(ac.comm_exposed_ms || 0), pct: (100 * Number(ac.comm_exposed_ms || 0)) / spanMs, c: "var(--crimson, #c23333)" },
      { k: "暴露DMA", ms: Number(ac.dma_exposed_ms || 0), pct: (100 * Number(ac.dma_exposed_ms || 0)) / spanMs, c: "var(--amber, #b45309)" },
      { k: "空闲", ms: Number(ac.idle_ms || 0), pct: (100 * Number(ac.idle_ms || 0)) / spanMs, c: "var(--pad-span, #d4d4d8)" },
    ];

    const ribbon = el("div", { class: "mg-ribbon" });
    const ribLeg = el("div", { class: "mg-ribbon-leg" });
    for (const seg of segs) {
      if (seg.pct > 0.08) {
        const sEl = el("span", { style: `width:${seg.pct.toFixed(2)}%;background:${seg.c}` });
        bindTip(sEl, `<b>${esc(seg.k)}</b><br>${fmtMs(seg.ms, 2)} (${seg.pct.toFixed(2)}% of step span)`);
        ribbon.appendChild(sEl);
      }
      if (seg.ms > 0.05 || seg.pct >= 0.5) {
        ribLeg.appendChild(
          el("span", { class: "mg-leg-item" }, [
            el("i", { class: "kdot", style: `background:${seg.c};width:7px;height:7px;margin-right:4px` }),
            `${seg.k}`,
            el("b", { text: `${fmtMs(seg.ms, 0)} (${seg.pct.toFixed(1)}%)` }),
          ])
        );
      }
    }
    leftCol.append(ribbon, ribLeg);

    // Micro inline % bar helper (subtle 3px bar inside % cell)
    function pctMicroCell(pctVal, barColor) {
      const p = Math.max(0, Math.min(100, Number(pctVal || 0)));
      return el("td", { class: "num" }, [
        el("div", { class: "mg-micro" }, [
          el("span", { text: `${p.toFixed(1)}%` }),
          el("span", { class: "mg-micro-track" }, [
            el("i", { style: `width:${p.toFixed(1)}%;background:${barColor || "var(--nv-green, #76b900)"}` }),
          ]),
        ]),
      ]);
    }

    // 4-Tab switcher
    const tabDefs = [
      { id: "l1", label: "算子类别 (L1)" },
      { id: "mod", label: "模块与阶段" },
      { id: "comm", label: "通信 PG (Wait/Body)" },
    ];
    if (prs.length > 1) tabDefs.push({ id: "rank", label: `多卡偏斜 (${prs.length}R)` });

    let activeLeftTab = "l1";
    let modScopeMode = "module"; // "module" | "scope"
    const leftTabBar = el("div", { class: "mg-seg-tabs" });
    const leftTabBtns = {};
    const leftTabBody = el("div");

    function renderLeftTab() {
      leftTabBody.innerHTML = "";
      for (const td of tabDefs) {
        leftTabBtns[td.id].classList.toggle("active", td.id === activeLeftTab);
      }

      if (activeLeftTab === "l1") {
        let rows = [];
        if (Array.isArray(ac.categories) && ac.categories.length) {
          rows = ac.categories.map((c) => ({
            key: l1KeyFromLegacy(c.key),
            label: c.label_en ? `${c.label_en} · ${c.label_zh || ""}`.replace(/ · $/, "") : c.key,
            ms: Number(c.total_ms || 0),
            pctGpu: Number(c.pct_of_gpu || 0),
            pctSpan: Number(c.pct_of_span || 0),
            count: Number(c.count || 0),
          }));
        } else {
          const map = {};
          let tot = 0;
          for (const k of (kh.hotspots || [])) {
            const lk = l1KeyFromLegacy(k.category);
            if (!map[lk]) map[lk] = { key: lk, ms: 0, count: 0 };
            map[lk].ms += Number(k.per_rank_ms || 0);
            map[lk].count += Number(k.count || 0);
            tot += Number(k.per_rank_ms || 0);
          }
          rows = Object.values(map).map((r) => ({
            key: r.key,
            label: L1_PALETTE[r.key] ? `${L1_PALETTE[r.key].en} · ${L1_PALETTE[r.key].zh}` : r.key,
            ms: r.ms,
            pctGpu: tot > 0 ? (100 * r.ms / tot) : 0,
            pctSpan: (100 * r.ms) / spanMs,
            count: r.count,
          }));
        }
        rows.sort((a, b) => b.ms - a.ms);
        const tbl = el("table", { class: swimApi ? "pick" : "" });
        tbl.appendChild(
          el("thead", null, [
            el("tr", null, [
              el("th", { text: "L1 类别 (点击高亮泳道)" }),
              el("th", { class: "num", text: "耗时 ms/rk" }),
              el("th", { class: "num", text: "GPU 占比" }),
              el("th", { class: "num", text: "步长占比" }),
              el("th", { class: "num", text: "Calls" }),
            ]),
          ])
        );
        const tb = el("tbody");
        for (const r of rows) {
          const col = l1Color(r.key, false);
          const tr = el("tr", { title: swimApi ? `点击在泳道中高亮 ${r.label}` : r.label }, [
            el("td", { class: "txt" }, [el("i", { class: "kdot", style: `background:${col}` }), r.label]),
            el("td", { class: "num", style: "font-weight:600", text: fmtNum(r.ms, 1) }),
            pctMicroCell(r.pctGpu, col),
            el("td", { class: "num", text: `${r.pctSpan.toFixed(1)}%` }),
            el("td", { class: "num", text: r.count.toLocaleString() }),
          ]);
          if (swimApi) {
            tr.addEventListener("click", () => swimApi.spotlight(r.key === "comm" ? "comm_body" : r.key));
          }
          tb.appendChild(tr);
        }
        tbl.appendChild(tb);
        leftTabBody.appendChild(el("div", { class: "mg-ws-tbl" }, [tbl]));
      } else if (activeLeftTab === "mod") {
        const phases = mo.phase_breakdown || [];
        const mods = mo.module_breakdown || [];
        const scopes = mo.cpu_scope_breakdown || [];
        const bmList = (swimApi && Array.isArray(swimApi.bookmarks)) ? swimApi.bookmarks : [];
        if (phases.length) {
          const strip = el("div", { class: "mg-phase-strip", style: "margin-bottom:7px" });
          for (const ph of phases) {
            const pctStep = ph.pct_of_step != null ? Number(ph.pct_of_step) : (100 * Number(ph.per_rank_ms || 0) / spanMs);
            const phLow = String(ph.phase || "").toLowerCase();
            const matchedBm = bmList.find((b) => {
              const bl = String(b.phase || "").toLowerCase();
              return bl === phLow || bl.includes(phLow) || phLow.includes(bl);
            });
            const tipTxt = `${ph.phase}: ${fmtMs(ph.per_rank_ms, 1)}/rk · ${pctStep.toFixed(1)}% of step · ${fmtNum(ph.pct_of_gpu, 1)}% of GPU` +
              (matchedBm ? ` (点击跳转泳道 ${matchedBm.start_ms.toFixed(0)}–${matchedBm.end_ms.toFixed(0)}ms)` : "");
            if (swimApi && matchedBm) {
              const pBtn = el("button", { class: "mg-phase-pill clickable", title: tipTxt }, [
                `${ph.phase}:`,
                el("b", { text: `${fmtMs(ph.per_rank_ms, 0)} (${pctStep.toFixed(1)}% 步长)` }),
              ]);
              pBtn.addEventListener("click", () => {
                const dur = Math.max(1, matchedBm.end_ms - matchedBm.start_ms);
                const pad = Math.max(4, dur * 0.04);
                swimApi.jumpTo(matchedBm.start_ms - pad, matchedBm.end_ms + pad);
              });
              strip.appendChild(pBtn);
            } else {
              strip.appendChild(
                el("span", { class: "mg-phase-pill", title: tipTxt }, [
                  `${ph.phase}:`,
                  el("b", { text: `${fmtMs(ph.per_rank_ms, 0)} (${pctStep.toFixed(1)}% 步长)` }),
                ])
              );
            }
          }
          leftTabBody.appendChild(strip);
        }
        if (mods.length && scopes.length) {
          const swWrap = el("div", { class: "btns", style: "margin-bottom:6px" });
          const bM = el("button", { class: modScopeMode === "module" ? "primary" : "", style: "font-size:11px;padding:1px 7px", text: "按功能模块" });
          const bS = el("button", { class: modScopeMode === "scope" ? "primary" : "", style: "font-size:11px;padding:1px 7px", text: "按 Autograd Scope" });
          bM.addEventListener("click", () => { modScopeMode = "module"; renderLeftTab(); });
          bS.addEventListener("click", () => { modScopeMode = "scope"; renderLeftTab(); });
          swWrap.append(bM, bS);
          leftTabBody.appendChild(swWrap);
        }
        const rows = (modScopeMode === "module" && mods.length) ? mods : scopes;
        const kField = (modScopeMode === "module" && mods.length) ? "module" : "scope";
        if (!rows.length) {
          leftTabBody.appendChild(el("div", { class: "empty", text: "当前 trace 无模块/阶段归因数据。" }));
        } else {
          const tbl = el("table");
          tbl.appendChild(
            el("thead", null, [
              el("tr", null, [
                el("th", { text: kField === "module" ? "功能模块" : "PyTorch Scope" }),
                el("th", { class: "num", text: "总耗时" }),
                el("th", { class: "num", text: "占比%" }),
                el("th", { class: "num", text: "计算" }),
                el("th", { class: "num", text: "通信" }),
                el("th", { class: "num", text: "DMA" }),
              ]),
            ])
          );
          const tb = el("tbody");
          for (const r of rows.slice(0, 30)) {
            tb.appendChild(
              el("tr", null, [
                el("td", { class: "knm", title: r[kField], text: r[kField] }),
                el("td", { class: "num", style: "font-weight:600", text: fmtNum(r.per_rank_ms, 1) }),
                pctMicroCell(r.pct_of_gpu, "var(--blue)"),
                el("td", { class: "num", text: fmtNum(r.compute_ms, 1) }),
                el("td", { class: "num", style: Number(r.comm_ms || 0) > 50 ? "color:var(--crimson)" : "", text: fmtNum(r.comm_ms, 1) }),
                el("td", { class: "num", style: Number(r.dma_ms || 0) > 50 ? "color:var(--warn)" : "", text: fmtNum(r.dma_ms, 1) }),
              ])
            );
          }
          tbl.appendChild(tb);
          leftTabBody.appendChild(el("div", { class: "mg-ws-tbl" }, [tbl]));
        }
      } else if (activeLeftTab === "comm") {
        const swRawC = obs.overlap_swimlane || {};
        const allBarriersC = [
          ...((swRawC.focus && Array.isArray(swRawC.focus.barriers)) ? swRawC.focus.barriers : []),
          ...((swRawC.minimap && Array.isArray(swRawC.minimap.top_barriers)) ? swRawC.minimap.top_barriers : []),
        ];
        const srcMap = Object.keys(co.comm_by_pg || {}).length ? co.comm_by_pg : (Object.keys(co.comm_by_op || {}).length ? co.comm_by_op : (co.comm_by_kind || {}));
        const commRows = Object.entries(srcMap).map(([nm, d]) => {
          const raw = Number(d.raw_per_rank_ms || 0);
          const wait = Number(d.barrier_wait_per_rank_ms || 0);
          const body = Number(d.comm_body_per_rank_ms != null ? d.comm_body_per_rank_ms : Math.max(0, raw - wait));
          const exp = Number(d.exposed_per_rank_ms || 0);
          const wb = (d.worst_barrier && d.worst_barrier.t_ms != null)
            ? d.worst_barrier
            : (pickWorstBarrier(allBarriersC, spanMs, nm) || pickWorstBarrier(allBarriersC, spanMs));
          return {
            name: nm,
            calls: Number(d.count || 0),
            wait,
            body,
            waitPct: raw > 0 ? (100 * wait / raw) : 0,
            exp,
            covPct: Number(d.coverage_pct || 0),
            worstBarrier: wb,
          };
        }).sort((a, b) => (b.exp + b.wait) - (a.exp + a.wait));

        const topHol = ((obs.dma_window_analysis && obs.dma_window_analysis.top_hol_events) || [])[0] || null;
        const dmaRows = Object.entries(co.memcpy_by_kind || {}).map(([nm, d]) => ({
          name: nm,
          calls: Number(d.count || 0),
          wait: 0,
          body: Number(d.total_per_rank_ms || 0),
          waitPct: 0,
          exp: Number(d.exposed_per_rank_ms || 0),
          covPct: Number(d.coverage_pct || 0),
          isDma: true,
        }));
        const allC = [...commRows, ...dmaRows];
        if (!allC.length) {
          leftTabBody.appendChild(el("div", { class: "empty", text: "无集合通信 / Memcpy 事件。" }));
        } else {
          const tbl = el("table", { class: swimApi ? "pick" : "" });
          tbl.appendChild(
            el("thead", null, [
              el("tr", null, [
                el("th", { text: swimApi ? "Process Group / Memcpy (点击定位泳道)" : "Process Group / Memcpy" }),
                el("th", { class: "num", text: "Calls" }),
                el("th", { class: "num", text: "Wait w_p" }),
                el("th", { class: "num", text: "Body c_p" }),
                el("th", { class: "num", text: "Wait%" }),
                el("th", { class: "num", text: "Exposed" }),
                el("th", { class: "num", text: "Cov%" }),
              ]),
            ])
          );
          const tb = el("tbody");
          for (const r of allC) {
            const tr = el("tr", {
              title: swimApi
                ? (r.isDma ? `点击在泳道高亮 DMA (${r.name})` : (r.worstBarrier ? `点击跳转至 ${r.name} 最慢稳态 Barrier @ ${fmtNum(r.worstBarrier.t_ms, 1)}ms (Rank ${r.worstBarrier.straggler_rank})` : `点击在泳道高亮通信`))
                : r.name,
            }, [
              el("td", { class: "knm", title: r.name, text: r.name }),
              el("td", { class: "num", text: r.calls.toLocaleString() }),
              el("td", { class: "num", style: r.wait > 50 ? "color:var(--warn);font-weight:600" : "", text: r.isDma ? "—" : fmtNum(r.wait, 1) }),
              el("td", { class: "num", text: fmtNum(r.body, 1) }),
              r.isDma ? el("td", { class: "num", text: "—" }) : pctMicroCell(r.waitPct, "#f59e0b"),
              el("td", { class: "num", style: r.exp > 50 ? "color:var(--crimson);font-weight:600" : "", text: fmtNum(r.exp, 1) }),
              el("td", { class: "num", text: `${r.covPct.toFixed(1)}%` }),
            ]);
            if (swimApi) {
              tr.addEventListener("click", () => {
                if (r.isDma) {
                  if (topHol && topHol.start_ms != null) {
                    const t = Number(topHol.start_ms);
                    swimApi.jumpTo(t - 80, t + 120, { mode: "single", rank: topHol.rank, spotlight: "dma" });
                  } else {
                    swimApi.spotlight("dma");
                  }
                } else {
                  const pgSpot = "comm_pg:" + r.name;
                  if (swimApi.getSpotlight && swimApi.getSpotlight() === pgSpot) {
                    swimApi.spotlight(null);
                  } else if (r.worstBarrier) {
                    const b = r.worstBarrier;
                    const bStart = b.start_ms != null ? Number(b.start_ms) : Math.max(0, Number(b.t_ms) - Number(b.wait_ms || 0));
                    const bEnd = b.end_ms != null ? Number(b.end_ms) : (Number(b.t_ms) + Number(b.dur_ms || 1));
                    const dur = Math.max(2, bEnd - bStart);
                    const pad = Math.max(25, dur * 1.8);
                    swimApi.jumpTo(bStart - pad, bEnd + pad, {
                      mode: "multi",
                      spotlight: pgSpot,
                      caliperLo: bStart,
                      caliperHi: bEnd,
                    });
                  } else {
                    swimApi.spotlight(pgSpot);
                  }
                }
              });
            }
            tb.appendChild(tr);
          }
          tbl.appendChild(tb);
          leftTabBody.appendChild(el("div", { class: "mg-ws-tbl" }, [tbl]));
        }
      } else if (activeLeftTab === "rank") {
        const busys = prs.map((r) => Number(r.busy_ms || 0)).sort((a, b) => a - b);
        const medBusy = busys.length ? busys[Math.floor(busys.length / 2)] : 0;
        const tbl = el("table", { class: swimApi ? "pick" : "" });
        tbl.appendChild(
          el("thead", null, [
            el("tr", null, [
              el("th", { text: swimApi ? "Rank (点击切单卡泳道)" : "Rank" }),
              el("th", { class: "num", text: "Active ms" }),
              el("th", { class: "num", text: "Busy%" }),
              el("th", { class: "num", text: "Wait w_p" }),
              el("th", { class: "num", text: "Comm Body" }),
              el("th", { class: "num", text: "Δ vs Med" }),
            ]),
          ])
        );
        const tb = el("tbody");
        for (const r of prs) {
          const delta = Number(r.busy_ms || 0) - medBusy;
          const isHot = Math.abs(delta) > Math.max(5, medBusy * 0.03);
          const tr = el("tr", { title: swimApi ? `点击切换泳道至 Rank ${r.rank} 单卡多流视角` : `Rank ${r.rank}` }, [
            el("td", { style: "font-weight:600", text: `Rank ${r.rank}` }),
            el("td", { class: "num", text: fmtNum(r.busy_ms, 1) }),
            pctMicroCell(r.busy_pct, "#76b900"),
            el("td", { class: "num", style: Number(r.barrier_wait_ms || 0) > 50 ? "color:var(--warn)" : "", text: fmtNum(r.barrier_wait_ms, 1) }),
            el("td", { class: "num", text: fmtNum(r.comm_body_ms, 1) }),
            el("td", { class: "num", style: isHot ? (delta > 0 ? "color:var(--crimson);font-weight:600" : "color:var(--accent)") : "color:var(--ink-3)", text: fmtSigned(delta, " ms", 1) }),
          ]);
          if (swimApi) {
            tr.addEventListener("click", () => {
              swimApi.jumpTo(null, null, { mode: "single", rank: String(r.rank) });
            });
          }
          tb.appendChild(tr);
        }
        tbl.appendChild(tb);
        leftTabBody.appendChild(el("div", { class: "mg-ws-tbl" }, [tbl]));
      }
    }

    for (const td of tabDefs) {
      const b = el("button", { class: td.id === activeLeftTab ? "active" : "", text: td.label });
      b.addEventListener("click", () => { activeLeftTab = td.id; renderLeftTab(); });
      leftTabBar.appendChild(b);
      leftTabBtns[td.id] = b;
    }
    leftCol.append(leftTabBar, leftTabBody);
    renderLeftTab();

    // ==================== RIGHT COLUMN: Unified Sortable Bottleneck Kernel Table ====================
    const rightCol = el("div", { class: "mg-ws-col" });
    const nRanksWs = obsRankCount(obs);
    const hasCpWs = Number((obs.critical_path && obs.critical_path.path_length_ms) || 0) > 0;
    const hotspots = (kh.hotspots || []).map((k) => {
      const pctGpu = Number(k.pct_of_total_kernel_ms != null ? k.pct_of_total_kernel_ms : (k.pct_of_total || 0));
      const perRk = Number(k.per_rank_ms || 0);
      const onCp = Number(k.on_critical_path_ms || 0);
      // Accurate CP-bounded speedup physics: when CP pass ran and on_critical_path_ms == 0, 2x speedup saves 0.0 ms!
      const est2x = hasCpWs ? (0.5 * Math.min(perRk, onCp)) : (0.5 * perRk);
      const l1 = l1KeyFromLegacy(k.category);
      const scope = l1 === "comm" ? "comm" : (l1 === "dma" ? "dma" : "compute");
      const actRanks = Math.max(1, Number(k.active_ranks || nRanksWs || 1));
      const callsPerRk = k.calls_per_rank != null ? Number(k.calls_per_rank) : (Number(k.count || 0) / actRanks);
      const avgUs = k.mean_us != null ? Number(k.mean_us) : (callsPerRk > 0 ? ((perRk * 1000) / callsPerRk) : Number(k.p50_us || 0));
      return {
        ...k,
        _pctGpu: pctGpu,
        _est2x: est2x,
        _l1: l1,
        _scope: scope,
        _callsPerRk: callsPerRk,
        _avgUs: avgUs,
      };
    });

    const scopeCounts = {
      all: hotspots.length,
      compute: hotspots.filter((k) => k._scope === "compute").length,
      comm: hotspots.filter((k) => k._scope === "comm").length,
      dma: hotspots.filter((k) => k._scope === "dma").length,
    };

    let sortKey = "per_rank_ms";
    let sortDir = -1;
    let scopeFilter = "all"; // "all" | "compute" | "comm" | "dma"
    let searchTxt = "";
    let showQuad = false;
    let selectedKernel = null;

    const scopeTabs = el("div", { class: "mg-scope-tabs" });
    const scopeBtns = {};
    for (const [sk, lab] of [["all", "All"], ["compute", "Compute"], ["comm", "Comm"], ["dma", "DMA"]]) {
      const b = el("button", { class: sk === scopeFilter ? "active" : "", text: `${lab} ${scopeCounts[sk]}` });
      b.addEventListener("click", () => {
        scopeFilter = sk;
        for (const [k2, b2] of Object.entries(scopeBtns)) b2.classList.toggle("active", k2 === scopeFilter);
        renderKernelTable();
      });
      scopeTabs.appendChild(b);
      scopeBtns[sk] = b;
    }

    const searchIn = el("input", { type: "search", class: "mg-ws-search", placeholder: "筛选 Kernel / 类别..." });
    const btnQuad = el("button", { style: "font-size:11px;padding:2px 8px", text: "四象限图", title: "可选展开 Kernel 耗时×偏斜散点图" });
    rightCol.appendChild(
      el("div", { class: "mg-ws-head" }, [
        el("h3", { text: `Top 瓶颈算子与收益评估 (${hotspots.length}/${kh.unique_kernels || hotspots.length})` }),
        el("span", { class: "grow" }),
        searchIn,
        btnQuad,
      ])
    );
    rightCol.appendChild(el("div", { class: "mg-ws-head", style: "margin-top:-3px" }, [
      scopeTabs,
      el("span", { class: "grow" }),
      el("span", { class: "hint", text: "Avg µs 橙色 = 高频微内核 (≥500 calls/rk, <20µs)" }),
    ]));

    const quadWrap = el("div", { hidden: "" });
    const kDetailStrip = el("div", { class: "mg-kdetail", style: "margin-top:0;padding:7px 10px", hidden: "" });
    const kTblHost = el("div", { class: "mg-ws-tbl" });
    rightCol.append(quadWrap, kDetailStrip, kTblHost);

    function renderSelectedKernelDetail() {
      if (!selectedKernel) {
        kDetailStrip.hidden = true;
        return;
      }
      const k = selectedKernel;
      kDetailStrip.hidden = false;
      kDetailStrip.innerHTML = "";
      const col = l1Color(k._l1, false);
      const hasPeak = k.peak_start_ms != null && k.peak_end_ms != null && Number(k.peak_end_ms) > Number(k.peak_start_ms);
      const btnPeak = (swimApi && hasPeak) ? el("button", {
        class: "mg-ins-jump",
        text: "跳转最热实例 ↗",
        title: `跳转至最慢实例 Rank ${k.peak_rank != null ? k.peak_rank : 0} [${fmtNum(k.peak_start_ms, 2)}–${fmtNum(k.peak_end_ms, 2)} ms]`,
      }) : null;
      if (btnPeak) {
        btnPeak.addEventListener("click", () => {
          const ps = Number(k.peak_start_ms), pe = Number(k.peak_end_ms);
          const pad = Math.max(15, (pe - ps) * 3.0);
          swimApi.jumpTo(ps - pad, pe + pad, {
            mode: "single",
            rank: k.peak_rank,
            spotlight: k._l1 === "comm" ? "comm_body" : k._l1,
            caliperLo: ps,
            caliperHi: pe,
          });
        });
      }
      const btnSp = swimApi ? el("button", { class: "mg-ins-jump", text: "泳道高亮同类 ↗" }) : null;
      if (btnSp) btnSp.addEventListener("click", () => swimApi.spotlight(k._l1 === "comm" ? "comm_body" : k._l1));
      const btnProbe = el("button", { class: "mg-copy-btn", text: "复制 RSI Probe", title: "复制查询此算子的 Agent-RSI CLI 探针命令" });
      btnProbe.addEventListener("click", () => {
        const tgt = (swimApi && swimApi.probeTarget) || (payload && payload.source && payload.source.path) || "<trace_path>";
        const pad = hasPeak ? Math.max(10, (Number(k.peak_end_ms) - Number(k.peak_start_ms)) * 2) : 0;
        const cmd = buildRsiProbeCmd(tgt, {
          lo: hasPeak ? Math.max(0, Number(k.peak_start_ms) - pad) : undefined,
          hi: hasPeak ? Math.min(spanMs, Number(k.peak_end_ms) + pad) : undefined,
          rank: hasPeak && k.peak_rank != null ? k.peak_rank : undefined,
          lane: k._scope,
          op: k.name,
        });
        copyToClipboard(cmd, btnProbe, swimApi && swimApi.onToast, "已复制算子 RSI Probe 命令");
      });
      const btnX = el("button", { class: "ghost", style: "padding:0 5px", text: "×" });
      btnX.addEventListener("click", () => { selectedKernel = null; renderKernelTable(); });
      const callsRkTxt = k._callsPerRk >= 10 ? Math.round(k._callsPerRk).toLocaleString() : fmtNum(k._callsPerRk, 1);
      kDetailStrip.append(
        el("div", { class: "mg-kd-top" }, [
          el("i", { class: "kdot", style: `background:${col}` }),
          el("b", { class: "trunc", style: "font-family:var(--mono);font-size:11.5px;user-select:all", title: k.name, text: k.name }),
          btnPeak,
          btnSp,
          btnProbe,
          btnX,
        ]),
        el("div", { class: "mg-kd-bot" }, [
          el("span", {
            class: "meta",
            text: `Calls/rk=${callsRkTxt} (total ${Number(k.count || 0).toLocaleString()}) · avg=${fmtNum(k._avgUs, 1)}us · p50=${fmtNum(k.p50_us, 0)}us · p95=${fmtNum(k.p95_us, 0)}us · max=${fmtNum(k.max_us, 0)}us · CV=${fmtNum(k.cv, 2)} · Skew=${fmtNum(k.rank_skew_ratio, 2)}×`,
          }),
        ])
      );
    }

    function renderKernelTable() {
      renderSelectedKernelDetail();
      kTblHost.innerHTML = "";
      if (!hotspots.length) {
        kTblHost.appendChild(el("div", { class: "empty", text: "无 Kernel 热点数据。" }));
        return;
      }
      const q = searchTxt.trim().toLowerCase();
      const filtered = hotspots.filter((k) => {
        if (scopeFilter !== "all" && k._scope !== scopeFilter) return false;
        if (q && !(String(k.name || "").toLowerCase().includes(q) || String(k.category || "").toLowerCase().includes(q) || k._l1.includes(q))) {
          return false;
        }
        return true;
      });
      filtered.sort((a, b) => sortDir * (Number(a[sortKey] || 0) - Number(b[sortKey] || 0)));

      if (!filtered.length) {
        kTblHost.appendChild(el("div", { class: "empty", text: "当前筛选条件下无匹配算子。" }));
        return;
      }

      const arrow = (key) => sortKey === key ? (sortDir < 0 ? " ▼" : " ▲") : "";
      const mkTh = (label, key, cls, title) => {
        const th = el("th", { class: cls || "", "data-sort": key, title: title || "", text: label + arrow(key) });
        th.addEventListener("click", () => {
          if (sortKey === key) sortDir = -sortDir;
          else { sortKey = key; sortDir = -1; }
          renderKernelTable();
        });
        return th;
      };

      const tbl = el("table", { class: "pick" });
      tbl.appendChild(
        el("thead", null, [
          el("tr", null, [
            el("th", { text: "Kernel" }),
            el("th", { text: "L1" }),
            mkTh("ms/rk", "per_rank_ms", "num", "每卡累计耗时 (ms)"),
            mkTh("GPU%", "_pctGpu", "num", "占全卡总 Kernel 耗时比例"),
            mkTh("Calls/rk", "_callsPerRk", "num", "每卡调用次数 (count / active_ranks)"),
            mkTh("Avg µs", "_avgUs", "num", "单次平均耗时 (µs)，识别高频微内核发射开销"),
            mkTh("CP ms", "on_critical_path_ms", "num", "位于全局关键路径 |P| 上的耗时"),
            mkTh("Skew", "rank_skew_ratio", "num", "跨 Rank 偏斜比 (max / median)"),
            mkTh("2×省ms", "_est2x", "num", "按关键路径受限估计：2× 提速预计缩短步长 (CP=0 则省 0)"),
          ]),
        ])
      );
      const tb = el("tbody");
      for (const k of filtered.slice(0, 40)) {
        const col = l1Color(k._l1, false);
        const l1Short = (L1_PALETTE[k._l1] && L1_PALETTE[k._l1].en) || k._l1;
        const callsTxt = k._callsPerRk >= 10 ? Math.round(k._callsPerRk).toLocaleString() : fmtNum(k._callsPerRk, 1);
        const isLaunchHeavy = k._callsPerRk >= 500 && k._avgUs > 0 && k._avgUs < 20;
        const offCp = hasCpWs && Number(k.on_critical_path_ms || 0) <= 0;
        const tr = el("tr", { class: selectedKernel && selectedKernel.name === k.name ? "on" : "" }, [
          el("td", { class: "knm", title: k.name }, [
            el("i", { class: "kdot", style: `background:${col}` }),
            k.name,
          ]),
          el("td", { class: "kcat", text: l1Short }),
          el("td", { class: "num", style: "font-weight:600", text: fmtNum(k.per_rank_ms, 1) }),
          pctMicroCell(k._pctGpu, col),
          el("td", { class: "num", text: callsTxt }),
          el("td", {
            class: "num" + (isLaunchHeavy ? " mg-micro-hot" : ""),
            title: isLaunchHeavy ? `高频微内核 (${callsTxt} calls/rk × ${fmtNum(k._avgUs, 1)}µs) — 关注 CPU launch 发射开销` : "",
            text: k._avgUs >= 1000 ? `${(k._avgUs / 1000).toFixed(1)}ms` : fmtNum(k._avgUs, k._avgUs < 10 ? 1 : 0),
          }),
          el("td", { class: "num", text: fmtNum(k.on_critical_path_ms, 1) }),
          el("td", { class: "num", style: Number(k.rank_skew_ratio || 1) > 1.15 ? "color:var(--warn);font-weight:600" : "", text: `${fmtNum(k.rank_skew_ratio || 1, 2)}×` }),
          el("td", {
            class: "num",
            style: offCp ? "color:var(--ink-3)" : "color:var(--nv-green-dark, #5b9400);font-weight:600",
            title: offCp ? "不在关键路径上 (CP = 0.0 ms)，单独加速无法缩短步长" : "",
            text: offCp ? "0.0" : `-${fmtNum(k._est2x, 1)}`,
          }),
        ]);
        tr.addEventListener("click", () => {
          selectedKernel = (selectedKernel && selectedKernel.name === k.name) ? null : k;
          renderKernelTable();
        });
        tb.appendChild(tr);
      }
      tbl.appendChild(tb);
      kTblHost.appendChild(tbl);
    }

    btnQuad.addEventListener("click", () => {
      showQuad = !showQuad;
      btnQuad.classList.toggle("primary", showQuad);
      quadWrap.hidden = !showQuad;
      if (showQuad && !quadWrap.children.length) {
        const qCard = renderKernelQuadrant(obs);
        // Extract only the SVG scatter from renderKernelQuadrant so there's no duplicate table
        const svgHost = qCard && qCard.querySelector && qCard.querySelector(".mg-svg-host");
        if (svgHost) quadWrap.appendChild(svgHost);
      }
    });
    searchIn.addEventListener("input", () => { searchTxt = searchIn.value; renderKernelTable(); });
    renderKernelTable();

    grid.append(leftCol, rightCol);
    card.appendChild(grid);
    return card;
  }

  // ---------- 8D. Collapsed Drawer 1: Causal Critical Path, Root Causes & Sync/DMA Serialization ----------
  function renderDeepDiagnosticsDrawer(obs, diag, swimApi) {
    const cp = obs.critical_path || {};
    const hs = obs.host_submission_stalls || {};
    const sb = obs.sync_bubbles || {};
    const ds = obs.device_sync_serialization || {};
    const dma = obs.dma_window_analysis || {};
    const s = obs.summary || {};
    const spanMs = Math.max(Number(s.step_span_ms || cp.step_span_ms || 0), 1e-6);
    const nRanksDiag = obsRankCount(obs);

    const wrap = el("div", { class: "mg-diag-grid" });

    // Box 1: Critical Path Op-Kind Share Table
    const cpBox = el("div", { class: "mg-diag-box" });
    cpBox.appendChild(
      el("h4", null, [
        el("span", { text: "Critical Path |P| 构成" }),
        el("span", { class: "meta", text: `|P|=${fmtMs(cp.path_length_ms, 1)} · Gap+Skew=${fmtMs(cp.gap_and_skew_ms, 1)}` }),
      ])
    );
    const kindEntries = Object.entries(cp.kind_shares || {}).sort((a, b) => Number(b[1].total_ms || 0) - Number(a[1].total_ms || 0));
    const cpTbl = el("table");
    cpTbl.appendChild(el("thead", null, [el("tr", null, [el("th", { text: "Kind" }), el("th", { class: "num", text: "CP ms" }), el("th", { class: "num", text: "Share%" }), el("th", { class: "num", text: "Ops" })])]));
    const cpTb = el("tbody");
    for (const [k, v] of kindEntries.slice(0, 12)) {
      cpTb.appendChild(el("tr", null, [
        el("td", { text: k }),
        el("td", { class: "num", style: "font-weight:600", text: fmtNum(v.total_ms, 1) }),
        el("td", { class: "num", text: `${fmtNum(v.share_pct, 1)}%` }),
        el("td", { class: "num", text: String(v.count || 0) }),
      ]));
    }
    if (Number(cp.gap_and_skew_ms || 0) > 0) {
      cpTb.appendChild(el("tr", { class: "pale" }, [
        el("td", { text: "Gap + Cross-Rank Skew" }),
        el("td", { class: "num", text: fmtNum(cp.gap_and_skew_ms, 1) }),
        el("td", { class: "num", text: `${((100 * Number(cp.gap_and_skew_ms || 0)) / spanMs).toFixed(1)}%` }),
        el("td", { class: "num", text: "—" }),
      ]));
    }
    cpTbl.appendChild(cpTb);
    cpBox.appendChild(el("div", { class: "scroll", style: "max-height:220px" }, [cpTbl]));
    wrap.appendChild(cpBox);

    // Box 2: Straggler Root Causes (clickable -> Swimlane)
    const rcBox = el("div", { class: "mg-diag-box" });
    const roots = (diag && Array.isArray(diag.root_causes)) ? diag.root_causes.slice(0, 15) : [];
    rcBox.appendChild(
      el("h4", null, [
        el("span", { text: "慢卡因果回溯" }),
        el("span", { class: "meta", text: diag ? `roots=${diag.root_cause_count || 0} · blocking=${diag.blocking_count || 0}` : "未运行" }),
      ])
    );
    if (roots.length) {
      const rcTbl = el("table", { class: swimApi ? "pick" : "" });
      rcTbl.appendChild(el("thead", null, [el("tr", null, [el("th", { text: swimApi ? "Op (点击定位泳道)" : "Op" }), el("th", { class: "num", text: "Rk" }), el("th", { class: "num", text: "Start" }), el("th", { class: "num", text: "Evid ms" }), el("th", { text: "Signal" })])]));
      const rcTb = el("tbody");
      for (const rc of roots) {
        const tr = el("tr", { title: (swimApi && rc.start_ms != null) ? `点击跳转至 Rank ${rc.rank} @ ${fmtNum(rc.start_ms, 1)} ms` : (rc.node_id || "") }, [
          el("td", { class: "knm", title: rc.node_id, text: rc.op || rc.node_id }),
          el("td", { class: "num", text: String(rc.rank) }),
          el("td", { class: "num", text: rc.start_ms != null ? fmtNum(rc.start_ms, 1) : "—" }),
          el("td", { class: "num", style: "color:var(--crimson);font-weight:600", text: fmtNum(rc.evidence_ms, 1) }),
          el("td", { text: rc.dominant_signal || "" }),
        ]);
        if (swimApi && rc.start_ms != null) {
          tr.addEventListener("click", () => {
            const t = Number(rc.start_ms);
            swimApi.jumpTo(t - 60, t + 120, { mode: "multi", rank: rc.rank });
          });
        }
        rcTb.appendChild(tr);
      }
      rcTbl.appendChild(rcTb);
      rcBox.appendChild(el("div", { class: "scroll", style: "max-height:220px" }, [rcTbl]));
    } else {
      rcBox.appendChild(el("div", { class: "hint", text: "未检测到超过阈值的跨卡阻塞根因节点。" }));
    }
    wrap.appendChild(rcBox);

    // Box 3: Host Submission Stalls (CPU-Op, per-rank)
    const hsBox = el("div", { class: "mg-diag-box" });
    const hsPerRk = perRankMetric(hs, "host_submission_stall_per_rank_ms", "host_submission_stall_ms", nRanksDiag);
    const hsPct = hs.host_submission_stall_pct_of_span != null ? hs.host_submission_stall_pct_of_span : hs.host_submission_stall_pct;
    const cpuCauses = (hs.top_cpu_stall_causes || hs.top_cpu_op_causes || []).slice(0, 10);
    hsBox.appendChild(
      el("h4", null, [
        el("span", { text: "Host Launch Stall (CPU-Op)" }),
        el("span", { class: "meta", text: hs.applicable ? `stall=${fmtMs(hsPerRk, 1)}/rk (${fmtNum(hsPct, 1)}%)` : "n/a" }),
      ])
    );
    if (cpuCauses.length) {
      const hTbl = el("table");
      hTbl.appendChild(el("thead", null, [el("tr", null, [el("th", { text: "CPU Op" }), el("th", { class: "num", text: "Stall ms/rk" }), el("th", { class: "num", text: "Max ms" }), el("th", { class: "num", text: "Cnt/rk" })])]));
      const hTb = el("tbody");
      for (const c of cpuCauses) {
        const cName = c.op || c.cpu_op || "";
        const cMs = perRankMetric(c, "stall_per_rank_ms", "stall_ms", nRanksDiag);
        const cMax = c.max_ms != null ? c.max_ms : c.max_stall_ms;
        const cCntRk = Math.round(Number(c.count || 0) / nRanksDiag);
        hTb.appendChild(el("tr", null, [
          el("td", { class: "knm", title: cName, text: cName }),
          el("td", { class: "num", style: "font-weight:600", text: fmtNum(cMs, 1) }),
          el("td", { class: "num", text: fmtNum(cMax, 1) }),
          el("td", { class: "num", text: cCntRk.toLocaleString() }),
        ]));
      }
      hTbl.appendChild(hTb);
      hsBox.appendChild(el("div", { class: "scroll", style: "max-height:200px" }, [hTbl]));
    } else {
      hsBox.appendChild(el("div", { class: "hint", text: "无显著 Host 发射停顿。" }));
    }
    wrap.appendChild(hsBox);

    // Box 4: Stream-Sync, cudaDeviceSynchronize & DMA HoL Serialization (per-rank + clickable -> Swimlane)
    const syBox = el("div", { class: "mg-diag-box" });
    const syCauses = (sb.by_cpu_op || []).slice(0, 8);
    const topBubbles = Array.isArray(sb.top_bubbles) ? sb.top_bubbles : [];
    const syncDrainPerRk = perRankMetric(sb, "sync_drain_bubble_per_rank_ms", "sync_drain_bubble_ms", nRanksDiag);
    const holPerRk = perRankMetric(dma, "hol_blocked_per_rank_ms", "hol_blocked_ms", nRanksDiag);
    const devTotalPerRk = perRankMetric(ds, "total_device_sync_per_rank_ms", "total_device_sync_ms", nRanksDiag);
    const devSerialPerRk = perRankMetric(ds, "serialized_async_per_rank_ms", "serialized_async_ms", nRanksDiag);
    syBox.appendChild(
      el("h4", null, [
        el("span", { text: "Sync 序列化与 DMA HoL 阻塞 (每卡)" }),
        el("span", { class: "meta", text: `drain=${fmtMs(syncDrainPerRk, 1)}/rk · HoL=${fmtMs(holPerRk, 1)}/rk` }),
      ])
    );
    const kvItems = [];
    if (ds.applicable) {
      kvItems.push(`cudaDeviceSynchronize: ${ds.blocking_sync_count || 0}/${ds.total_sync_count || 0} blocking (${fmtMs(devTotalPerRk, 1)}/rk), serialized async=${fmtMs(devSerialPerRk, 1)}/rk`);
    }
    if (dma.applicable) {
      kvItems.push(`DMA HoL=${fmtMs(holPerRk, 1)}/rk · bidir overlap=${fmtNum(dma.bidir_dma_overlap_pct_of_min || 0, 1)}%`);
    }
    if (kvItems.length) {
      syBox.appendChild(el("div", { class: "meta", style: "margin-bottom:6px;line-height:1.55", text: kvItems.join("  |  ") }));
    }
    if (syCauses.length) {
      const sTbl = el("table", { class: swimApi ? "pick" : "" });
      sTbl.appendChild(el("thead", null, [el("tr", null, [el("th", { text: swimApi ? "Sync CPU Op (点击定位泳道)" : "Sync CPU Op" }), el("th", { class: "num", text: "Drain ms/rk" }), el("th", { class: "num", text: "Direct ms/rk" }), el("th", { class: "num", text: "Cnt/rk" })])]));
      const sTb = el("tbody");
      for (const c of syCauses) {
        const opName = c.op || c.cpu_op || "—";
        const drainRk = perRankMetric(c, "drain_bubble_per_rank_ms", "drain_bubble_ms", nRanksDiag);
        const directRk = perRankMetric(c, "bubble_per_rank_ms", "bubble_ms", nRanksDiag);
        const cntRk = Math.round(Number(c.count || 0) / nRanksDiag);
        const matchB = topBubbles.find((b) => (b.cpu_op || b.op) === opName && b.start_ms != null) || topBubbles[0];
        const tr = el("tr", { title: (swimApi && matchB && matchB.start_ms != null) ? `点击跳转至 ${opName} 同步气泡 Rank ${matchB.rank} @ ${fmtNum(matchB.start_ms, 1)} ms` : opName }, [
          el("td", { class: "knm", title: opName, text: opName }),
          el("td", { class: "num", style: "font-weight:600", text: fmtNum(drainRk, 1) }),
          el("td", { class: "num", text: fmtNum(directRk, 1) }),
          el("td", { class: "num", text: cntRk.toLocaleString() }),
        ]);
        if (swimApi && matchB && matchB.start_ms != null) {
          tr.addEventListener("click", () => {
            const t = Number(matchB.start_ms);
            swimApi.jumpTo(t - 60, t + 120, { mode: "single", rank: matchB.rank });
          });
        }
        sTb.appendChild(tr);
      }
      sTbl.appendChild(sTb);
      syBox.appendChild(el("div", { class: "scroll", style: "max-height:180px" }, [sTbl]));
    } else if (!kvItems.length) {
      syBox.appendChild(el("div", { class: "hint", text: "未检测到显著 Sync / DMA HoL 阻塞。" }));
    }
    wrap.appendChild(syBox);

    const card = el("section", { class: "card" }, [wrap]);
    return wrapFold(
      "因果关键路径、慢卡回溯 与 Sync / DMA 阻塞明细",
      `|P|=${fmtMs(cp.path_length_ms, 1)} · roots=${diag ? (diag.root_cause_count || 0) : 0} · drain=${fmtMs(syncDrainPerRk, 1)}/rk · devSync=${fmtMs(devSerialPerRk, 1)}/rk`,
      card,
      false
    );
  }

  // ---------- 8E. Collapsed Drawer 2: Compact What-If Simulation Table (Zero Bar Walls) ----------
  function renderWhatIfTableDrawer(whatIfRows, whatIfMeta, sourceInfo) {
    const inner = el("section", { class: "card" });
    if (!whatIfRows || !whatIfRows.length) {
      const reason = (whatIfMeta && whatIfMeta.skipped_reason) || "未运行 What-If 预设仿真。";
      const src = (sourceInfo && sourceInfo.path) || "<trace_dir>";
      inner.appendChild(
        el("div", { class: "meta", html: `${esc(reason)} · CLI: <code>profiler_rsi execution-graph report "${esc(src)}" --what-if-presets -o report.html</code>` })
      );
    } else {
      const tbl = el("table");
      tbl.appendChild(el("thead", null, [el("tr", null, [
        el("th", { text: "Preset" }),
        el("th", { text: "Transform" }),
        el("th", { class: "num", text: "Saved ms" }),
        el("th", { class: "num", text: "Δ%" }),
        el("th", { class: "num", text: "Est. MFU" }),
        el("th", { class: "num", text: "Drift%" }),
      ])]));
      const tb = el("tbody");
      for (const r of whatIfRows) {
        const saved = Number(r.saved_ms || 0);
        tb.appendChild(el("tr", null, [
          el("td", { class: "txt", style: "font-weight:600", text: r.label }),
          el("td", { class: "knm", text: r.transform || "" }),
          el("td", { class: "num", style: saved > 0 ? "color:var(--nv-green-dark, #5b9400);font-weight:600" : "", text: r.ok ? fmtSigned(-saved, " ms", 1) : "err" }),
          el("td", { class: "num", text: r.ok ? fmtSigned(r.delta_pct, "%", 2) : "—" }),
          el("td", { class: "num", text: r.ok ? fmtSigned(r.estimated_mfu_relative_gain_pct, "%", 2) : "—" }),
          el("td", { class: "num", text: r.ok && r.self_consistency_drift_pct != null ? `${fmtNum(r.self_consistency_drift_pct, 4)}%` : "—" }),
        ]));
      }
      tbl.appendChild(tb);
      inner.appendChild(el("div", { class: "scroll", style: "max-height:260px" }, [tbl]));
    }
    return wrapFold(
      "What-If 仿真收益排行 (保间隙重放)",
      whatIfRows && whatIfRows.length ? `${whatIfRows.length} presets · top=${fmtSigned(-(whatIfRows[0].saved_ms || 0), "ms", 1)}` : "按需运行",
      inner,
      false
    );
  }

  // ---------- Main Entrypoint ----------
  function renderReport(container, payload, opts) {
    cleanup(container);
    const cleanups = [];
    CLEANUPS.set(container, cleanups);
    const registerCleanup = (fn) => { if (typeof fn === "function") cleanups.push(fn); };
    const options = opts || {};

    if (typeof window !== "undefined" && window.addEventListener) {
      const onScrollHide = () => {
        const tip = document.getElementById("tip");
        if (tip && tip.dataset && tip.dataset.owner === "execution_graph") hideTip();
      };
      window.addEventListener("scroll", onScrollHide, true);
      registerCleanup(() => window.removeEventListener("scroll", onScrollHide, true));
    }

    container.innerHTML = "";
    const obs = payload.observe || {};
    const diag = payload.diagnose || null;
    const cmp = payload.compare || null;
    const whatIf = payload.what_if || [];
    const whatIfMeta = payload.what_if_meta || {};
    const src = payload.source || {};

    if (!options.skipSummaryTiles) {
      container.appendChild(renderSummaryTiles(obs, diag));
    }
    if (cmp) {
      container.appendChild(renderCompareSection(cmp));
    }

    // Build Nsight Swimlane first so Insights Strip & Workspace can bind jump/spotlight controls
    const swimCard = renderOverlapSwimlaneCard(obs, src, registerCleanup, Object.assign({}, options, { diag }));
    const swimApi = (swimCard && swimCard._swimApi) || null;

    // 1. Top Actionable Bottleneck Insights Strip (above Swimlane)
    const insightsCard = renderInsightsStrip(obs, diag, whatIf, swimApi);
    if (insightsCard) container.appendChild(insightsCard);

    // 2. NVIDIA Nsight Systems Interactive Swimlane
    if (swimCard) container.appendChild(swimCard);

    // 3. ONE Unified 2-Column Analytical Workspace Card (zero redundant histograms!)
    const wsCard = renderAnalyticalWorkspace(obs, payload, whatIf, swimApi);
    if (wsCard) container.appendChild(wsCard);

    // 4. Collapsed Bottom Diagnostic Drawer(s) — pure compact tables
    const diagDrawer = renderDeepDiagnosticsDrawer(obs, diag, swimApi);
    if (diagDrawer) container.appendChild(diagDrawer);

    if (whatIf.length > 0 || options.standalone) {
      const wiDrawer = renderWhatIfTableDrawer(whatIf, whatIfMeta, src);
      if (wiDrawer) container.appendChild(wiDrawer);
    }
  }

  global.ExecutionGraphCharts = {
    renderReport,
    renderCausalWaterfall,
    cleanup,
    catColor,
    l1Color,
    L1_PALETTE,
  };
})(window);
