/* MGraph interactive SVG charts & report renderer (pure vanilla JS, zero CDN/build).
   Shared by standalone offline HTML reports (mgraph/report_html.py) and profiler_rsi view.
   Uses base.css design tokens so light/dark themes and CVD-safe palette come for free. */
(function (global) {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";

  const CAT_COLORS = {
    "GEMM/FP8": "var(--s1)",
    "QSA/Attn": "var(--s7)",
    "GDN/FLA": "var(--s3)",
    "MoE": "var(--s4)",
    "Comm": "var(--s8)",
    "Norm": "var(--s5)",
    "Elementwise/Mem": "var(--s6)",
    "Memcpy_DtoH": "var(--s2)",
    "Memcpy_HtoD": "var(--s6)",
    "Memcpy_DtoD": "var(--s-other)",
    "Memset": "var(--pad-tail)",
    "CrossEntropy": "var(--s5)",
    "Other": "var(--s-other)",
  };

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

  function makeHatchPattern(ctx, bg, stripe) {
    const p = document.createElement("canvas");
    p.width = 8;
    p.height = 8;
    const pc = p.getContext("2d");
    if (!pc) return bg;
    pc.fillStyle = bg;
    pc.fillRect(0, 0, 8, 8);
    pc.strokeStyle = stripe;
    pc.lineWidth = 1.6;
    pc.beginPath();
    pc.moveTo(-2, 6); pc.lineTo(6, -2);
    pc.moveTo(2, 10); pc.lineTo(10, 2);
    pc.stroke();
    return ctx.createPattern(p, "repeat") || bg;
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
      .replace(/"/g, "&quot;");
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
    }
    return tip;
  }

  function showTip(ev, html) {
    const tip = getTip();
    tip.dataset.owner = "mgraph";
    tip.innerHTML = html;
    tip.hidden = false;
    tip.style.display = "block";
    const pad = 14;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    let x = ev.clientX + pad;
    let y = ev.clientY + pad;
    const rect = tip.getBoundingClientRect();
    if (x + rect.width + 8 > vw) x = Math.max(8, ev.clientX - rect.width - pad);
    if (y + rect.height + 8 > vh) y = Math.max(8, ev.clientY - rect.height - pad);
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

  // ---------- 1. KPI Stat Tiles ----------
  function renderSummaryTiles(obs, diag) {
    const s = obs.summary || {};
    const cp = obs.critical_path || {};
    const co = obs.comm_overlap || {};
    const hs = obs.host_submission_stalls || {};
    const ds = obs.device_sync_serialization || {};
    const dma = obs.dma_window_analysis || {};
    const sb = obs.sync_bubbles || {};
    const ranks = s.ranks || [];

    const spanMs = Number(s.step_span_ms || 0);
    const cpMs = Number(cp.path_length_ms || 0);
    const cpPct = spanMs > 0 ? (100 * cpMs / spanMs) : 0;
    const busyPct = Number(hs.gpu_busy_pct || 0);
    const commRec = (co.comm_by_kind && Object.values(co.comm_by_kind)[0]) || null;
    const commExp = Number(co.total_exposed_comm_ms || 0);
    const commWait = commRec ? Number(commRec.barrier_wait_per_rank_ms || 0) : 0;
    const commCov = commRec ? Number(commRec.coverage_pct || 0) : 0;
    const dmaExp = Number(co.total_exposed_memcpy_ms || 0);
    const holMs = Number(dma.hol_blocked_ms || 0);
    const syncDrain = Number(sb.sync_drain_bubble_ms || 0);
    const hostStall = Number(hs.host_submission_stall_ms || 0);
    const serialAsync = Number(ds.serialized_async_ms || 0);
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
        v: hs.applicable ? `${busyPct.toFixed(1)}%` : "n/a",
        sub: hs.applicable ? `idle ${fmtMs(hs.gpu_idle_ms, 1)} · host stall ${fmtMs(hostStall, 1)}` : "no KernelIR",
        meter: hs.applicable ? Math.min(100, busyPct) : null,
        flag: hs.applicable && busyPct < 88,
      },
      {
        k: "Exposed Comm",
        v: fmtMs(commExp, 1),
        sub: `wait ${fmtMs(commWait, 1)} · cov ${commCov.toFixed(1)}%`,
        flag: spanMs > 0 && commExp / spanMs > 0.08,
      },
      {
        k: "Exposed DMA",
        v: fmtMs(dmaExp, 1),
        sub: holMs > 0 ? `HoL blocked ${fmtMs(holMs, 1)}` : `bidir overlap ${fmtNum(dma.bidir_dma_overlap_pct_of_min || 0, 1)}%`,
        flag: holMs > 5 || (spanMs > 0 && dmaExp / spanMs > 0.05),
      },
      {
        k: "Sync & Serialization",
        v: fmtMs(syncDrain + serialAsync, 1),
        sub: `drain ${fmtMs(syncDrain, 1)} · devSync ${fmtMs(serialAsync, 1)}` + (diag ? ` · ${nRoots} roots` : ""),
        flag: syncDrain > 200 || serialAsync > 20,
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
        const row = el("div", { class: "mg-brow", style: "grid-template-columns:210px 1fr 170px" }, [
          el("div", { class: "mg-blab trunc", title: r.phase, text: r.phase }),
          sb,
          el("div", { class: "mg-bval", text: `${fmtMs(tot, 1)} (${fmtNum(r.pct_of_gpu, 1)}%)` }),
        ]);
        bindTip(
          row,
          `<b>${esc(r.phase)}</b><br>Total: ${fmtMs(tot, 2)} (${fmtNum(r.pct_of_gpu, 2)}% of GPU time)<br>` +
          `Compute: ${fmtMs(r.compute_ms, 2)} · Comm: ${fmtMs(r.comm_ms, 2)} · DMA: ${fmtMs(r.dma_ms, 2)}<br>` +
          `On Critical Path: ${fmtMs(r.on_cp_ms, 2)} · Kernels: ${r.count}`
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
          `On Critical Path: ${fmtMs(r.on_cp_ms, 2)} · Kernels: ${r.count}`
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

  // ---------- 1.7 NVIDIA-Style Interactive Compute / Comm / Barrier Overlap Swimlane ----------
  function renderOverlapSwimlaneCard(obs, sourceInfo) {
    const sw = obs.overlap_swimlane || {};
    if (!sw.applicable || !sw.span_ms || !sw.lanes) return null;

    const ranks = sw.ranks || [];
    const spanMs = Math.max(Number(sw.span_ms || 0), 1e-3);
    const cats = sw.categories || [];
    const pgs = sw.pg_names || [];
    const barriers = sw.barriers || [];
    const syncs = sw.syncs || [];

    let mode = ranks.length > 1 ? "multi" : "single"; // "single" | "multi"
    let curRank = String(ranks[0] != null ? ranks[0] : 0);
    let showBarriers = true;
    let viewLo = 0.0;
    let viewHi = spanMs;
    let hoverX = null;
    let hoverY = null;
    let dragStart = null;
    let dragCur = null;
    let panAnchor = null;

    const card = el("section", { class: "card" });

    // Mode switch (Cauldron segmented pill)
    const btnSingle = el("button", { class: mode === "single" ? "active" : "", text: "单卡多流泳道 (Compute/Comm/DMA)" });
    const btnMulti = el("button", { class: mode === "multi" ? "active" : "", text: `多卡同步泳道 (${ranks.length} Ranks + Barrier)` });
    const modeTabs = el("div", { class: "mg-seg-tabs" }, ranks.length > 1 ? [btnSingle, btnMulti] : [btnSingle]);

    const rankSel = el("select");
    for (const r of ranks) {
      rankSel.appendChild(el("option", { value: String(r), text: `rank-${r}` }));
    }
    const rankWrap = el("label", { style: mode === "single" ? "" : "display:none" }, ["Rank", rankSel]);

    const barChk = el("input", { type: "checkbox", checked: "" });
    const barLbl = el("label", null, [barChk, "Barrier 竖线"]);

    const btnZIn = el("button", { text: "＋", title: "放大 (+)" });
    const btnZOut = el("button", { text: "－", title: "缩小 (-)" });
    const btnReset = el("button", { text: "重置", title: "重置全步 (0)" });
    const winReadout = el("span", { class: "meta", text: `0.0 – ${spanMs.toFixed(1)} ms` });

    card.appendChild(
      el("div", { class: "head" }, [
        el("h2", { text: "计算流 · 通信流 · Barrier Overlap 并发泳道（NVIDIA 风格）" }),
        el("span", { class: "grow" }),
        el("span", { class: "hint", html: "<kbd>框选</kbd>放大 · <kbd>滚轮</kbd>缩放 · <kbd>Shift+拖</kbd>平移 · <kbd>双击</kbd>重置" }),
      ])
    );

    const ctrl = el("div", { class: "mg-swim-ctrl" }, [
      modeTabs,
      rankWrap,
      barLbl,
      el("span", { class: "grow" }),
      winReadout,
      el("div", { class: "btns" }, [btnZIn, btnZOut, btnReset]),
    ]);
    card.appendChild(ctrl);

    const canvas = el("canvas");
    const canvasWrap = el("div", { class: "mg-canvas-wrap" }, [canvas]);
    card.appendChild(canvasWrap);

    const legend = el("div", { class: "mg-legend" }, [
      el("span", { class: "mg-leg-item" }, [el("i", { class: "kdot", style: "background:var(--blue)" }), "计算流 Compute"]),
      el("span", { class: "mg-leg-item" }, [el("i", { class: "kdot", style: "background:repeating-linear-gradient(-45deg,var(--amber),var(--amber) 2px,transparent 2px,transparent 5px);border:1px solid var(--amber)" }), "Comm Barrier Wait (w_p)"]),
      el("span", { class: "mg-leg-item" }, [el("i", { class: "kdot", style: "background:var(--crimson)" }), "Comm 真实传输 Body (c_p)"]),
      el("span", { class: "mg-leg-item" }, [el("i", { class: "kdot", style: "background:var(--accent)" }), "真重叠 (Compute ∩ Comm)"]),
      el("span", { class: "mg-leg-item" }, [el("i", { class: "kdot", style: "background:var(--s6)" }), "DMA H2D"]),
      el("span", { class: "mg-leg-item" }, [el("i", { class: "kdot", style: "background:var(--s2)" }), "DMA D2H"]),
      el("span", { class: "mg-leg-item" }, [el("i", { class: "kdot", style: "background:var(--amber);width:2px;height:10px" }), "Rendezvous Barrier / Sync"]),
    ]);
    card.appendChild(legend);

    const zoomBar = el("div", { class: "mg-zoombar" });
    card.appendChild(zoomBar);

    function updateZoomBar() {
      const loS = (viewLo / 1000).toFixed(3);
      const hiS = (viewHi / 1000).toFixed(3);
      const srcPath = (sourceInfo && sourceInfo.path) || "<trace_dir>";
      const rArg = mode === "single" ? curRank : String(ranks[0] || 0);
      winReadout.textContent = `${viewLo.toFixed(1)} – ${viewHi.toFixed(1)} ms (Δ ${(viewHi - viewLo).toFixed(1)} ms)`;
      zoomBar.innerHTML = `<span class="meta">当前窗口微秒级 Perfetto 导出:</span> <code>profiler_rsi mgraph export-trace "${esc(srcPath)}" --diagnose --window ${loS} ${hiS} --merge-rank ${rArg} -o zoom_${loS}_${hiS}s.json.gz</code>`;
    }

    const PAD_L = 114;
    const PAD_R = 16;
    const PAD_T = 22;
    const PAD_B = 26;

    function layoutMetrics() {
      if (mode === "single") {
        const lanes = [
          { id: "compute", label: "Compute 流", y: PAD_T, h: 36 },
          { id: "comm", label: "Comm 流 (NCCL)", y: PAD_T + 44, h: 32 },
          { id: "h2d", label: "DMA H2D 流", y: PAD_T + 84, h: 20 },
          { id: "d2h", label: "DMA D2H 流", y: PAD_T + 110, h: 20 },
          { id: "overlap", label: "Overlap 投影", y: PAD_T + 144, h: 24 },
        ];
        return { lanes, totalH: PAD_T + 174 + PAD_B };
      }
      const rowH = ranks.length <= 4 ? 38 : 28;
      const lanes = ranks.map((r, i) => ({
        id: "rank",
        rank: String(r),
        label: `rank-${r}`,
        y: PAD_T + i * (rowH + 5),
        h: rowH,
      }));
      return { lanes, totalH: PAD_T + ranks.length * (rowH + 5) + PAD_B + 4 };
    }

    function clampView(lo, hi) {
      const minSpan = Math.max(2.0, spanMs * 0.001);
      let s = Math.max(minSpan, Math.min(spanMs, hi - lo));
      let a = Math.max(0, Math.min(spanMs - s, lo));
      viewLo = a;
      viewHi = a + s;
    }

    function catPalette(tk) {
      return [tk.s7, tk.s1, tk.s3, tk.s4, tk.s5, tk.s6, tk.s5, tk.other];
    }

    function overlapPalette(tk) {
      return [tk.blue, tk.accent, tk.s6, tk.crimson, tk.amber, tk.s2];
    }

    function draw() {
      const ctx = canvas.getContext && canvas.getContext("2d");
      if (!ctx) return;
      const tk = readCssTokens();
      const { lanes, totalH } = layoutMetrics();
      const cssW = Math.max(480, canvasWrap.clientWidth || 920);
      const dpr = (typeof window !== "undefined" && window.devicePixelRatio) ? Math.min(2, window.devicePixelRatio) : 1;
      canvas.width = Math.round(cssW * dpr);
      canvas.height = Math.round(totalH * dpr);
      canvas.style.height = totalH + "px";
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const pw = cssW - PAD_L - PAD_R;
      const vSpan = Math.max(1e-6, viewHi - viewLo);
      const tx = (ms) => PAD_L + ((ms - viewLo) / vSpan) * pw;

      // Clear background
      ctx.fillStyle = tk.plane;
      ctx.fillRect(0, 0, cssW, totalH);

      const hatchWait = makeHatchPattern(ctx, tk.panel2, tk.amber);
      const catCols = catPalette(tk);
      const ovCols = overlapPalette(tk);

      // Time axis gridlines + header ticks
      ctx.font = `10px ${tk.mono}`;
      ctx.textBaseline = "middle";
      const nTicks = Math.max(4, Math.min(10, Math.floor(pw / 95)));
      for (let i = 0; i <= nTicks; i++) {
        const ms = viewLo + (vSpan * i) / nTicks;
        const x = tx(ms);
        ctx.strokeStyle = tk.grid;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(x, PAD_T - 4);
        ctx.lineTo(x, totalH - PAD_B);
        ctx.stroke();

        ctx.fillStyle = tk.ink3;
        ctx.textAlign = i === 0 ? "left" : (i === nTicks ? "right" : "center");
        const lbl = vSpan >= 2000 ? `${(ms / 1000).toFixed(2)}s` : `${ms.toFixed(1)}ms`;
        ctx.fillText(lbl, x, totalH - PAD_B + 13);
      }

      function drawSpans(list, y, h, fillFn) {
        if (!list) return;
        for (let i = 0; i < list.length; i++) {
          const item = list[i];
          const s = item[0], e = item[1];
          if (e < viewLo || s > viewHi) continue;
          const x1 = Math.max(PAD_L, tx(s));
          const x2 = Math.min(PAD_L + pw, tx(e));
          const w = Math.max(1.0, x2 - x1);
          ctx.fillStyle = fillFn(item);
          ctx.fillRect(x1, y, w, h);
        }
      }

      if (mode === "single") {
        const rl = sw.lanes[curRank] || {};
        // Lane boxes & labels
        for (const ln of lanes) {
          ctx.fillStyle = tk.surface;
          ctx.fillRect(PAD_L, ln.y, pw, ln.h);
          ctx.strokeStyle = tk.grid;
          ctx.strokeRect(PAD_L + 0.5, ln.y + 0.5, pw - 1, ln.h - 1);

          ctx.fillStyle = ln.id === "overlap" ? tk.ink : tk.ink2;
          ctx.font = `${ln.id === "overlap" ? "600 " : ""}11px ${tk.sans}`;
          ctx.textAlign = "right";
          ctx.fillText(ln.label, PAD_L - 10, ln.y + ln.h / 2);
        }

        // Dashed divider above Overlap strip
        const ovLane = lanes[4];
        ctx.save();
        ctx.strokeStyle = tk.rule;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(8, ovLane.y - 7);
        ctx.lineTo(cssW - PAD_R, ovLane.y - 7);
        ctx.stroke();
        ctx.restore();

        // Draw stream contents
        drawSpans(rl.compute, lanes[0].y + 2, lanes[0].h - 4, (it) => catCols[it[2] % catCols.length]);
        drawSpans(rl.comm_wait, lanes[1].y + 2, lanes[1].h - 4, () => hatchWait);
        drawSpans(rl.comm_body, lanes[1].y + 2, lanes[1].h - 4, () => tk.crimson);
        drawSpans(rl.h2d, lanes[2].y + 2, lanes[2].h - 4, () => tk.s6);
        drawSpans(rl.d2h, lanes[3].y + 2, lanes[3].h - 4, () => tk.s2);
        drawSpans(rl.overlap, ovLane.y + 2, ovLane.h - 4, (it) => {
          if (it[2] === 4) return hatchWait;
          return ovCols[it[2]] || tk.other;
        });

        // Draw vertical barrier & sync lines
        if (showBarriers) {
          const yTop = lanes[0].y;
          const yBot = lanes[3].y + lanes[3].h;
          ctx.save();
          ctx.setLineDash([2, 3]);
          ctx.lineWidth = 1;
          for (const b of barriers) {
            const rv = b[0];
            if (rv < viewLo || rv > viewHi) continue;
            const bx = tx(rv);
            ctx.strokeStyle = tk.amber;
            ctx.globalAlpha = 0.55;
            ctx.beginPath();
            ctx.moveTo(bx, lanes[1].y - 2);
            ctx.lineTo(bx, lanes[1].y + lanes[1].h + 2);
            ctx.stroke();
          }
          for (const sy of syncs) {
            if (String(sy[2]) !== curRank) continue;
            const st = sy[0];
            if (st < viewLo || st > viewHi) continue;
            const sx = tx(st);
            ctx.strokeStyle = tk.crimson;
            ctx.globalAlpha = 0.72;
            ctx.beginPath();
            ctx.moveTo(sx, yTop);
            ctx.lineTo(sx, yBot);
            ctx.stroke();
          }
          ctx.restore();
        }
      } else {
        // Multi-rank synchronized swimlanes: each rank shows Compute/DMA (top) + Comm Wait/Body (bottom)
        for (const ln of lanes) {
          const rl = sw.lanes[ln.rank] || {};
          ctx.fillStyle = tk.surface;
          ctx.fillRect(PAD_L, ln.y, pw, ln.h);
          ctx.strokeStyle = tk.grid;
          ctx.strokeRect(PAD_L + 0.5, ln.y + 0.5, pw - 1, ln.h - 1);

          ctx.fillStyle = tk.ink2;
          ctx.font = `11px ${tk.mono}`;
          ctx.textAlign = "right";
          ctx.fillText(ln.label, PAD_L - 10, ln.y + ln.h / 2);

          const hComp = Math.floor((ln.h - 4) * 0.56);
          const hComm = (ln.h - 4) - hComp - 1;
          const yComp = ln.y + 2;
          const yComm = yComp + hComp + 1;

          // Compute + DMA on top sub-strip
          drawSpans(rl.compute, yComp, hComp, () => tk.blue);
          drawSpans(rl.d2h, yComp, Math.max(3, Math.floor(hComp * 0.45)), () => tk.s2);
          drawSpans(rl.h2d, yComp + Math.floor(hComp * 0.55), Math.max(3, Math.floor(hComp * 0.45)), () => tk.s6);
          // Comm Wait (hatched) + Comm Body (solid crimson) on bottom sub-strip
          drawSpans(rl.comm_wait, yComm, hComm, () => hatchWait);
          drawSpans(rl.comm_body, yComm, hComm, () => tk.crimson);
        }

        // Cross-rank vertical rendezvous barrier lines + straggler dots!
        if (showBarriers && lanes.length) {
          const yTop = lanes[0].y;
          const yBot = lanes[lanes.length - 1].y + lanes[lanes.length - 1].h;
          const rankY = Object.fromEntries(lanes.map((l) => [l.rank, l.y + l.h / 2]));
          ctx.save();
          ctx.setLineDash([3, 3]);
          ctx.lineWidth = 1;
          for (const b of barriers) {
            const rv = b[0], strag = String(b[5]);
            if (rv < viewLo || rv > viewHi) continue;
            const bx = tx(rv);
            ctx.strokeStyle = tk.amber;
            ctx.globalAlpha = 0.52;
            ctx.beginPath();
            ctx.moveTo(bx, yTop);
            ctx.lineTo(bx, yBot);
            ctx.stroke();
            if (rankY[strag] != null) {
              ctx.globalAlpha = 0.95;
              ctx.fillStyle = tk.crimson;
              ctx.beginPath();
              ctx.arc(bx, rankY[strag], 3.0, 0, Math.PI * 2);
              ctx.fill();
            }
          }
          ctx.restore();
        }
      }

      // Active drag-to-zoom selection brush
      if (dragStart != null && dragCur != null) {
        const x1 = Math.max(PAD_L, Math.min(dragStart, dragCur));
        const x2 = Math.min(PAD_L + pw, Math.max(dragStart, dragCur));
        ctx.fillStyle = tk.accentWash;
        ctx.fillRect(x1, PAD_T, x2 - x1, totalH - PAD_T - PAD_B);
        ctx.strokeStyle = tk.accent;
        ctx.lineWidth = 1.2;
        ctx.strokeRect(x1, PAD_T, x2 - x1, totalH - PAD_T - PAD_B);
      }

      // Hover crosshair
      if (hoverX != null && hoverX >= PAD_L && hoverX <= PAD_L + pw) {
        ctx.save();
        ctx.strokeStyle = tk.ink;
        ctx.globalAlpha = 0.55;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(hoverX, PAD_T);
        ctx.lineTo(hoverX, totalH - PAD_B);
        ctx.stroke();
        ctx.restore();
      }
      updateZoomBar();
    }

    function findSpan(list, tMs) {
      if (!list) return null;
      for (let i = 0; i < list.length; i++) {
        if (list[i][0] <= tMs && tMs <= list[i][1]) return list[i];
      }
      return null;
    }

    function handleHover(ev) {
      const rect = canvas.getBoundingClientRect();
      const x = ev.clientX - rect.left;
      const y = ev.clientY - rect.top;
      hoverX = x;
      hoverY = y;
      const pw = rect.width - PAD_L - PAD_R;
      if (x < PAD_L || x > PAD_L + pw) {
        hideTip();
        draw();
        return;
      }
      const tMs = viewLo + ((x - PAD_L) / pw) * (viewHi - viewLo);
      const { lanes } = layoutMetrics();
      const ln = lanes.find((l) => y >= l.y && y <= l.y + l.h);

      let html = `<b>t = ${tMs.toFixed(2)} ms</b> (${(tMs / 1000).toFixed(4)} s)`;
      if (ln) {
        const rk = mode === "single" ? curRank : ln.rank;
        const rl = sw.lanes[rk] || {};
        html += ` · <b>${esc(ln.label)}</b>`;
        const cHit = findSpan(rl.compute, tMs);
        const wHit = findSpan(rl.comm_wait, tMs);
        const bHit = findSpan(rl.comm_body, tMs);
        const hHit = findSpan(rl.h2d, tMs);
        const dHit = findSpan(rl.d2h, tMs);
        const oHit = findSpan(rl.overlap, tMs);
        if (cHit) html += `<br>Compute: <b>${esc(cats[cHit[2]] || "Compute")}</b> [${cHit[0]}–${cHit[1]} ms]`;
        if (wHit) html += `<br>Comm WAIT (w_p): <b>${esc(pgs[wHit[2]] || "Comm")}</b> [${wHit[0]}–${wHit[1]} ms]`;
        if (bHit) html += `<br>Comm BODY (c_p): <b>${esc(pgs[bHit[2]] || "Comm")}</b> [${bHit[0]}–${bHit[1]} ms]`;
        if (hHit) html += `<br>DMA H2D: [${hHit[0]}–${hHit[1]} ms]`;
        if (dHit) html += `<br>DMA D2H: [${dHit[0]}–${dHit[1]} ms]`;
        if (oHit && sw.overlap_states) html += `<br>Overlap 状态: <b>${esc(sw.overlap_states[oHit[2]] || "")}</b>`;
      }
      // Check nearest barrier within 6px
      const tolMs = (6 / Math.max(1, pw)) * (viewHi - viewLo);
      const nearB = showBarriers ? barriers.find((b) => Math.abs(b[0] - tMs) <= tolMs) : null;
      if (nearB) {
        html += `<br><b>Barrier @ ${nearB[0]} ms</b> · ${esc(pgs[nearB[1]] || "")} ${esc(nearB[2])}<br>max wait=${nearB[3]}ms · body=${nearB[4]}ms · straggler=<b>rank-${nearB[5]}</b>`;
      }
      showTip(ev, html);
      draw();
    }

    canvas.addEventListener("mousemove", (ev) => {
      const rect = canvas.getBoundingClientRect();
      const x = ev.clientX - rect.left;
      const pw = rect.width - PAD_L - PAD_R;
      if (panAnchor != null) {
        const dt = -((x - panAnchor.x) / Math.max(1, pw)) * (panAnchor.hi - panAnchor.lo);
        clampView(panAnchor.lo + dt, panAnchor.hi + dt);
        draw();
        return;
      }
      if (dragStart != null) {
        dragCur = x;
        draw();
        return;
      }
      handleHover(ev);
    });
    canvas.addEventListener("mousedown", (ev) => {
      const rect = canvas.getBoundingClientRect();
      const x = ev.clientX - rect.left;
      if (ev.shiftKey) {
        panAnchor = { x, lo: viewLo, hi: viewHi };
      } else if (x >= PAD_L && x <= rect.width - PAD_R) {
        dragStart = x;
        dragCur = x;
      }
    });
    const finishDrag = () => {
      if (panAnchor != null) { panAnchor = null; return; }
      if (dragStart != null && dragCur != null) {
        const rect = canvas.getBoundingClientRect();
        const pw = Math.max(1, rect.width - PAD_L - PAD_R);
        const x1 = Math.max(PAD_L, Math.min(dragStart, dragCur));
        const x2 = Math.min(PAD_L + pw, Math.max(dragStart, dragCur));
        if (x2 - x1 >= 8) {
          const nLo = viewLo + ((x1 - PAD_L) / pw) * (viewHi - viewLo);
          const nHi = viewLo + ((x2 - PAD_L) / pw) * (viewHi - viewLo);
          clampView(nLo, nHi);
        }
      }
      dragStart = null;
      dragCur = null;
      draw();
    };
    canvas.addEventListener("mouseup", finishDrag);
    canvas.addEventListener("mouseleave", () => {
      if (dragStart == null && panAnchor == null) {
        hoverX = null;
        hideTip();
        draw();
      } else {
        finishDrag();
      }
    });
    canvas.addEventListener("dblclick", () => { clampView(0, spanMs); draw(); });
    canvas.addEventListener("wheel", (ev) => {
      ev.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const pw = Math.max(1, rect.width - PAD_L - PAD_R);
      const frac = Math.max(0, Math.min(1, (ev.clientX - rect.left - PAD_L) / pw));
      const pivot = viewLo + frac * (viewHi - viewLo);
      const factor = ev.deltaY > 0 ? 1.35 : 1 / 1.35;
      const newSpan = (viewHi - viewLo) * factor;
      clampView(pivot - frac * newSpan, pivot + (1 - frac) * newSpan);
      draw();
    }, { passive: false });

    btnSingle.addEventListener("click", () => {
      mode = "single";
      btnSingle.classList.add("active");
      btnMulti.classList.remove("active");
      rankWrap.style.display = "";
      draw();
    });
    btnMulti.addEventListener("click", () => {
      mode = "multi";
      btnMulti.classList.add("active");
      btnSingle.classList.remove("active");
      rankWrap.style.display = "none";
      draw();
    });
    rankSel.addEventListener("change", () => { curRank = rankSel.value; draw(); });
    barChk.addEventListener("change", () => { showBarriers = barChk.checked; draw(); });
    btnZIn.addEventListener("click", () => {
      const mid = (viewLo + viewHi) / 2, half = (viewHi - viewLo) * 0.3;
      clampView(mid - half, mid + half);
      draw();
    });
    btnZOut.addEventListener("click", () => {
      const mid = (viewLo + viewHi) / 2, half = (viewHi - viewLo) * 0.85;
      clampView(mid - half, mid + half);
      draw();
    });
    btnReset.addEventListener("click", () => { clampView(0, spanMs); draw(); });

    // Re-draw on resize & light/dark theme toggle
    if (typeof ResizeObserver === "function") {
      new ResizeObserver(() => draw()).observe(canvasWrap);
    }
    if (typeof MutationObserver === "function" && document.documentElement) {
      new MutationObserver(() => draw()).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    }
    if (typeof requestAnimationFrame === "function") requestAnimationFrame(draw);
    else draw();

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
      bindTip(seg, `<b>${esc(kind)}</b><br>Critical path: ${fmtMs(ms, 2)} (${fmtNum(row.share_pct, 2)}% of |P|)<br>Share of span: ${pct.toFixed(2)}% · ops: ${row.count}`);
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
          `<b>${esc(c.cpu_op)}</b><br>Stall: ${fmtMs(c.stall_ms, 2)} · count: ${c.count}<br>Max single stall: ${fmtMs(c.max_stall_ms, 2)} · ranks: ${c.ranks}`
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
          `<b>${esc(c.cpu_op)}</b><br>Drain+Refill bubble: ${fmtMs(drain, 2)}<br>Direct sync idle: ${fmtMs(direct, 2)}<br>Calls: ${c.count} · max: ${fmtMs(c.max_drain_ms || c.max_bubble_ms, 2)}`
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
            `<b>Rank ${r.rank} — ${p.k}</b><br>${fmtMs(p.v, 1)} (${((100 * p.v) / tot).toFixed(1)}%)<br>Busy: ${fmtNum(r.busy_pct, 1)}% · Wait: ${fmtMs(waitMs, 1)} · Body: ${fmtMs(bodyMs, 1)}`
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
          `<b>${esc(k.name)}</b><br>Category: ${esc(k.category)}<br>Per-rank: ${fmtMs(k.per_rank_ms, 2)} (${fmtNum(k.pct_of_total, 2)}%)<br>On Critical Path: ${fmtMs(k.on_critical_path_ms, 2)}<br>Skew: ${fmtNum(k.rank_skew_ratio, 2)}x · CV: ${fmtNum(k.cv, 2)} · Cnt: ${k.count}<br>p50=${fmtNum(k.p50_us, 0)}us · p95=${fmtNum(k.p95_us, 0)}us · max=${fmtNum(k.max_us, 0)}us`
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
        const short = k.name.length > 26 ? k.name.slice(0, 24) + "…" : k.name;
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
      const rankFlag = rnk != null ? ` --merge-rank ${rnk}` : " --merge-rank 0";
      zoomHint.innerHTML = `<span class="meta">Perfetto microsecond zoom command:</span> <code>profiler_rsi mgraph export-trace "${esc(srcPath)}" --window ${lo} ${hi}${rankFlag} -o zoom_${lo}_${hi}s.json.gz</code>`;
    }

    function drawStrip() {
      svgHost.innerHTML = "";
      const bins = selectedRank === "global" ? tb.global : (tb.per_rank[selectedRank] || tb.global);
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
        bindTip(mark, `<b>${esc(p.type)}</b> (rank-${p.rank} @ ${fmtMs(p.ms, 1)})<br>${esc(p.label)}<br><span class="dim">Click to generate Perfetto zoom CLI</span>`);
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
          `<b>Bin ${bi} [${(t0 / 1000).toFixed(3)}s – ${(t1 / 1000).toFixed(3)}s]</b> (${selectedRank === "global" ? "All Ranks Mean" : "rank-" + selectedRank})<br>` +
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
        el("h2", { text: "5. Root-Cause Straggler & 2×2 Fault Localization (Alg. 3)" }),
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
        el("h2", { text: "6. What-If Simulation Ranking (Alg. 4 Gap-Preserving Replay)" }),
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
            html: `Run with presets: <code>profiler_rsi mgraph report "${esc(src)}" --what-if-presets -o report.html</code>`,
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

      const row = el("div", { class: "mg-brow", style: "grid-template-columns:270px 1fr 220px" }, [
        el("div", { class: "mg-blab trunc", title: r.label + " — " + r.transform, text: r.label }),
        el("div", { class: "mg-btrack", style: "height:12px" }, [
          el("i", { style: `width:${w.toFixed(1)}%;background:${saved > 0 ? "var(--s3)" : "var(--s-other)"}` }),
        ]),
        el("div", { class: "mg-bval", style: "text-align:right;white-space:nowrap" }, [
          el("b", { text: `${fmtSigned(-saved, " ms", 1)} ` }),
          el("span", { class: "d up", text: `(${fmtSigned(r.estimated_mfu_relative_gain_pct, "% MFU", 2)})` }),
          badge,
        ]),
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
      el("span", { class: "meta dim", id: "f-sum", text: digest || "" }),
    ]);
    det.appendChild(sum);
    // Strip outer card wrapper chrome so fold isn't double-bordered
    const body = el("div", { class: "fold-body" });
    while (innerCard.firstChild) body.appendChild(innerCard.firstChild);
    // Remove duplicate first .head if it repeats title
    if (body.firstChild && body.firstChild.className === "head") {
      const h = body.firstChild;
      const h2 = h.querySelector && h.querySelector("h2");
      if (h2) h2.textContent = "";
    }
    det.appendChild(body);
    return det;
  }

  // ---------- Main Entrypoint ----------
  function renderReport(container, payload) {
    container.innerHTML = "";
    const obs = payload.observe || {};
    const diag = payload.diagnose || null;
    const cmp = payload.compare || null;
    const whatIf = payload.what_if || [];
    const whatIfMeta = payload.what_if_meta || {};
    const src = payload.source || {};

    container.appendChild(renderSummaryTiles(obs, diag));
    if (cmp) {
      container.appendChild(renderCompareSection(cmp));
    }
    const swimCard = renderOverlapSwimlaneCard(obs, src);
    if (swimCard) container.appendChild(swimCard);
    const ovCard = renderWallOverlapCard(obs);
    if (ovCard) container.appendChild(ovCard);
    const modCard = renderModulePhaseCard(obs);
    if (modCard) container.appendChild(modCard);

    // Compact EDF-style collapsible panels for deeper passes
    const co = obs.comm_overlap || {};
    const kh = obs.kernel_hotspots || {};
    const cp = obs.critical_path || {};
    const hs = obs.host_submission_stalls || {};

    const commFold = wrapFold(
      "多卡集合通信 (Wait vs Body) & DMA 重叠明细",
      `exposed_comm=${fmtMs(co.total_exposed_comm_ms, 1)} · exposed_dma=${fmtMs(co.total_exposed_memcpy_ms, 1)}`,
      renderCommBreakdown(obs),
      true
    );
    if (commFold) container.appendChild(commFold);

    const kernFold = wrapFold(
      `Kernel 热点 × 关键路径 × 偏斜四象限 (${(kh.hotspots || []).length}/${kh.unique_kernels || 0})`,
      `on_cp=${fmtMs(kh.total_on_critical_path_ms, 1)}`,
      renderKernelQuadrant(obs),
      true
    );
    if (kernFold) container.appendChild(kernFold);

    const anatFold = wrapFold(
      "关键路径构成 & Host/Sync Idle 因果归因",
      `|P|=${fmtMs(cp.path_length_ms, 1)} · host_stall=${fmtMs(hs.host_submission_stall_ms, 1)}`,
      renderStepAnatomy(obs),
      false
    );
    if (anatFold) container.appendChild(anatFold);

    const tempFold = wrapFold(
      "250-Bin 宏观时间密度带 & 异常锚点",
      `span=${fmtMs((obs.timeline_buckets || {}).span_ms, 1)}`,
      renderTemporalStrip(obs, diag, src),
      false
    );
    if (tempFold) container.appendChild(tempFold);

    const diagCard = renderDiagnosePanel(diag);
    if (diagCard) {
      container.appendChild(
        wrapFold(
          "慢节点根因回溯 & 2×2 故障定位 (Alg. 3)",
          `blocking=${diag.blocking_count || 0} · root_causes=${diag.root_cause_count || 0}`,
          diagCard,
          (diag.root_cause_count || 0) > 0
        )
      );
    }

    container.appendChild(
      wrapFold(
        "What-If 仿真收益排行 (Alg. 4 保间隙重放)",
        whatIf.length ? `${whatIf.length} presets · top=${fmtSigned(-(whatIf[0].saved_ms || 0), "ms", 1)}` : "按需运行",
        renderWhatIfPanel(whatIf, whatIfMeta, src),
        whatIf.length > 0
      )
    );
  }

  global.MGraphCharts = {
    renderReport,
    catColor,
  };
})(window);
