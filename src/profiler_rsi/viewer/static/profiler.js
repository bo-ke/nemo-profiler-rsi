"use strict";
// profiler_rsi unified workbench SPA (Layer 4 — Cauldron / EDF design language).
// Pure vanilla JS, zero npm/CDN/external URLs. Hash-routed over view.py JSON API:
//   #/               -> Unified Experiment Library (manifest + auto-discovered)
//   #/exp/{id}       -> Unified Single-Experiment Workbench (Nsight Swimlane + Execution Graph)
//   #/exp?target=... -> Direct-target Single-Experiment Workbench
//   #/compare?...    -> Unified Cross-Experiment Comparison + Causal Waterfall
//   #/execution-graph?...     -> Legacy route auto-redirect

const $ = s => document.querySelector(s);
const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const view = () => $('#view');

let META = {};
let SEL = new Set();
let SORT = { key: 'order', dir: 1 };
let LIB_FILTER = 'all'; // 'all' | 'manifest' | 'discovered' | 'indexed'
let LIB_SEARCH = '';
let CMP_TAB = 'l1';     // 'l1' | 'ops' | 'cfg'
let ROUTE_SEQ = 0, ROUTE_ABORT = null;
let BUSY_COUNT = 0;
const ACTIVE_POLLS = new Set(); // active setTimeout handles cleared on route change
const ACTIVE_JOBS = new Map();  // target -> { job_id, status, stage, progress_pct, message }

function hideGlobalTip() {
  const tip = $('#tip');
  if (tip) { delete tip.dataset.owner; tip.hidden = true; tip.style.display = 'none'; }
}
function clearAllPolls() {
  for (const id of ACTIVE_POLLS) clearTimeout(id);
  ACTIVE_POLLS.clear();
}
function isDarkTheme() {
  const cur = document.documentElement.dataset.theme;
  if (cur === 'dark' || cur === 'light') return cur === 'dark';
  return !!(window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches);
}
function applyTheme(next) {
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem('profiler_rsi_theme', next); } catch (_) {}
  const m = document.querySelector('meta[name="theme-color"]');
  if (m) m.content = next === 'dark' ? '#0c0d0f' : '#0d7a5f';
}

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let e;
    try { const j = await r.json(); e = j.error || j.detail; } catch (_) {}
    const err = new Error(e || ('HTTP ' + r.status));
    err.status = r.status;
    throw err;
  }
  return r.json();
}
function toast(msg) {
  const t = $('#toast');
  if (!t) return;
  t.textContent = msg;
  t.style.display = 'block';
  clearTimeout(toast._t);
  toast._t = setTimeout(() => { t.style.display = 'none'; }, 2600);
}
function go(h) { location.hash = h; }
function setBusy(delta) {
  if (typeof delta === 'boolean') BUSY_COUNT = Math.max(0, BUSY_COUNT + (delta ? 1 : -1));
  else BUSY_COUNT = Math.max(0, BUSY_COUNT + delta);
  const b = $('#busy');
  if (b) b.classList.toggle('on', BUSY_COUNT > 0);
}

function num(v, f) {
  if (v == null || isNaN(v)) return '—';
  const n = Number(v);
  if (f === '{:.1%}') return (n * 100).toFixed(1) + '%';
  if (f === '{:,.0f}') return Math.round(n).toLocaleString();
  if (f === '{:.1f}%') return n.toFixed(1) + '%';
  if (f === '{:.2f}') return n.toFixed(2);
  if (f === '{:.1f}') return n.toFixed(1);
  if (f === '{:.1f}ms') return n.toFixed(1) + ' ms';
  return String(v);
}

function delta(cur, base, dir) {
  if (cur == null || base == null || isNaN(cur) || isNaN(base) || base === 0) return { t: '', c: 'zero' };
  const pct = (cur / base - 1) * 100;
  if (Math.abs(pct) < 0.5) return { t: '±0%', c: 'zero' };
  if (!dir) return { t: (pct > 0 ? '+' : '') + pct.toFixed(0) + '%', c: 'zero' };
  const better = (dir > 0) === (pct > 0);
  return { t: (pct > 0 ? '▲+' : '▼') + pct.toFixed(0) + '%', c: better ? 'up' : 'down' };
}

function catHue(c) {
  const dark = isDarkTheme();
  if (META.palette) {
    const map = dark ? (META.palette.hue_dark || META.palette.hue) : META.palette.hue;
    if (map && map[c]) return map[c];
  }
  if (window.ExecutionGraphCharts && typeof window.ExecutionGraphCharts.l1Color === 'function') {
    return window.ExecutionGraphCharts.l1Color(c, dark);
  }
  return '#8a8a93';
}

function kindShortLabel(kind) {
  const k = String(kind || '').toLowerCase();
  if (k === 'nsys' || k === 'nsys_sqlite' || k.includes('nsys')) return 'nsys';
  if (k === 'execution_graph_tracker' || k === 'tracker' || k.includes('tracker')) return 'tracker';
  if (k === 'torch_chrome' || k === 'execution_graph' || k === 'chrome_trace' || k.includes('torch') || k.includes('chrome')) return 'torch';
  return '';
}

function srcBadge(kind) {
  const short = kindShortLabel(kind);
  if (short === 'nsys') return '<span class="src-badge src-nsys">nsys</span>';
  if (short === 'torch') return '<span class="src-badge src-torch">torch</span>';
  if (short === 'tracker') return '<span class="src-badge src-tracker">tracker</span>';
  return '';
}

function expHref(item) {
  if (item.id) return '#/exp/' + encodeURIComponent(item.id);
  if (item.target) return '#/exp?target=' + encodeURIComponent(item.target);
  return '#/';
}

// Normalize Contract C library entry OR legacy strategy entry into one clean shape
function normalizeLibItem(raw, idx) {
  const declared = raw.declared || raw.perf || {};
  const measured = raw.measured || {};
  const an = raw.analysis || {};
  const cfg = raw.config || {};
  const rm = raw.run_meta || {};
  const traceKind = raw.trace_kind || (raw.trace && /\.nsys-rep$/i.test(raw.trace) ? 'nsys' : (raw.trace ? 'torch_chrome' : 'none'));
  const target = raw.target != null ? raw.target : (raw.trace || '');
  const indexed = raw.indexed != null
    ? Boolean(raw.indexed)
    : Boolean(raw.has_execution_graph || (raw.has_trace && an && !an.execution_graph_uncached && !an.error));
  const stepMs = measured.total_ms != null ? measured.total_ms
    : (measured.step_span_ms != null ? measured.step_span_ms
      : (an.span_s != null ? Number(an.span_s) * 1000 : null));
  const gpuBusyPct = measured.gpu_busy_pct != null ? measured.gpu_busy_pct
    : (an.idle_pct != null ? Math.max(0, 100 - Number(an.idle_pct)) : null);
  const idlePct = measured.idle_pct != null ? measured.idle_pct
    : (gpuBusyPct != null ? Math.max(0, 100 - Number(gpuBusyPct))
      : (an.idle_pct != null ? Number(an.idle_pct) : null));
  const exposedCommPct = measured.comm_exposed_pct != null ? measured.comm_exposed_pct
    : ((measured.comm_exposed_ms != null && stepMs) ? (100 * Number(measured.comm_exposed_ms) / stepMs)
      : (an.exposed_of_span_pct != null ? Number(an.exposed_of_span_pct) : null));
  const rankCount = raw.rank_count != null ? Number(raw.rank_count)
    : (measured.rank_count != null ? Number(measured.rank_count)
      : (rm.world_size != null ? Number(rm.world_size) : 0));

  return {
    id: raw.id || target || ('item_' + idx),
    name: raw.name || raw.label || raw.id || target,
    sub: raw.sub || rm.note || '',
    order: raw.order != null ? raw.order : idx,
    target,
    trace_kind: traceKind,
    rank_count: rankCount,
    source_origin: raw.source_origin || 'manifest',
    indexed,
    legacy_cache: Boolean(raw.legacy_cache),
    stale: Boolean(raw.stale),
    stale_reason: raw.stale_reason || null,
    cache_rev: Number(raw.cache_rev || 0),
    active_job: raw.active_job || null,
    has_timeline_index: Boolean(raw.has_timeline_index),
    flags: Array.isArray(raw.flags) ? raw.flags : [],
    config: Object.assign({}, rm.model_config || {}, rm.topology || {}, cfg),
    run_meta: rm,
    declared,
    measured: Object.assign({}, measured, {
      step_ms: stepMs,
      gpu_busy_pct: gpuBusyPct,
      idle_pct: idlePct,
      exposed_comm_pct: exposedCommPct,
    }),
  };
}

// Compact inline wall-clock budget strip used ONLY inside the Compare Core Metrics Matrix
const BUDGET_SEG = [
  ['compute', '纯计算', 'var(--nv-budget-comp, #5b9400)'],
  ['overlap_comm', '算通重叠', 'var(--accent)'],
  ['overlap_dma', '算DMA重叠', 'var(--blue)'],
  ['overlap', '计算重叠', 'var(--accent)'],
  ['exposed_comm', '暴露通信', 'var(--crimson)'],
  ['exposed_dma', '暴露DMA', 'var(--amber)'],
  ['idle', 'Idle', 'var(--pad-span)'],
];
function inlineBudgetStrip(an, label) {
  const b = an && an.budget;
  if (!b) return '<span class="meta dim">—</span>';
  const hasSplitOv = b.overlap_comm != null || b.overlap_dma != null;
  const segs = BUDGET_SEG.map(([k, lab, c]) => {
    if (k === 'overlap' && hasSplitOv) return '';
    const p = Number(b[k] || 0);
    return p > 0.2
      ? `<span class="seg" data-cat="${esc(lab)}" data-pct="${p.toFixed(1)}" data-unit="of step" data-s="${esc(label || '')}" style="width:${p}%;background:${c};height:100%;display:block"></span>`
      : '';
  }).join('');
  return `<div style="display:inline-flex;width:118px;height:9px;border-radius:3px;overflow:hidden;background:var(--plane);border:1px solid var(--grid);vertical-align:middle">${segs}</div>`;
}

/* ── Async Analyze Job Launcher & Poller (Contract C) ──────── */
async function startAnalyzeJob(target, opts, callbacks) {
  const cb = callbacks || {};
  const body = {
    target,
    force: Boolean(opts && opts.force),
    summary_only: Boolean(opts && opts.summary_only),
    what_if: Boolean(opts && opts.what_if),
  };
  try {
    const res = await api('/api/jobs/analyze', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (res && res.job_id) {
      ACTIVE_JOBS.set(target, {
        job_id: res.job_id,
        status: res.status || 'queued',
        stage: res.stage || 'queued',
        progress_pct: Number(res.progress_pct || 0),
        message: res.message || '已提交分析任务…',
      });
      if (cb.onUpdate) cb.onUpdate(ACTIVE_JOBS.get(target));
      pollAnalyzeJob(target, res.job_id, cb);
      return;
    }
    if (cb.onDone) cb.onDone(res);
  } catch (err) {
    // Graceful fallback if running against pre-JobManager backend
    if (err && err.status === 404) {
      if (cb.onUpdate) cb.onUpdate({ status: 'running', stage: 'compute', progress_pct: 50, message: '同步计算 Execution Graph 缓存中…' });
      try {
        const qs = new URLSearchParams({ path: target, compute: '1' });
        if (opts && opts.what_if) qs.set('what_if', '1');
        const res = await api('/api/execution-graph/data?' + qs.toString());
        ACTIVE_JOBS.delete(target);
        if (cb.onDone) cb.onDone(res);
      } catch (e2) {
        ACTIVE_JOBS.delete(target);
        if (cb.onError) cb.onError(e2);
      }
      return;
    }
    ACTIVE_JOBS.delete(target);
    if (cb.onError) cb.onError(err);
  }
}

function pollAnalyzeJob(target, jobId, cb) {
  const tick = async () => {
    try {
      const st = await api('/api/jobs/' + encodeURIComponent(jobId));
      ACTIVE_JOBS.set(target, st);
      if (cb.onUpdate) cb.onUpdate(st);
      if (st.result_ready || st.status === 'done' || st.status === 'completed') {
        ACTIVE_JOBS.delete(target);
        if (cb.onDone) cb.onDone(st);
        return;
      }
      if (st.status === 'failed' || st.status === 'error') {
        ACTIVE_JOBS.delete(target);
        if (cb.onError) cb.onError(new Error(st.error || st.message || '分析失败'));
        return;
      }
      const tid = setTimeout(() => { ACTIVE_POLLS.delete(tid); tick(); }, 800);
      ACTIVE_POLLS.add(tid);
    } catch (err) {
      ACTIVE_JOBS.delete(target);
      if (cb.onError) cb.onError(err);
    }
  };
  const tid = setTimeout(() => { ACTIVE_POLLS.delete(tid); tick(); }, 500);
  ACTIVE_POLLS.add(tid);
}

/* ── telemetry strip + header ──────────────────────────────── */
function telemetry(extra) {
  const parts = [
    `<span><b>${Number(META.count || 0)}</b> experiments</span>`,
    `<span>baseline <b>${esc(META.baseline || '—')}</b></span>`,
    `<span>root <b>${esc((META.trace_root || '').split('/').slice(-1)[0])}</b></span>`,
  ];
  if (META.manifest_name) parts.push(`<span>manifest <b>${esc(META.manifest_name)}</b></span>`);
  if (extra) parts.push(extra);
  $('#telemetry').innerHTML = parts.join('');
  $('#rootmeta').textContent = (META.title || 'profiler_rsi') + (META.subtitle ? ' · ' + META.subtitle : '');
}

/* ── router ────────────────────────────────────────────────── */
async function redirectLegacyExecutionGraph(q, seq, signal) {
  const base = q.get('base') || '';
  const cand = q.get('cand') || '';
  const path = q.get('path') || '';
  if (!base && !cand && !path) { go('#/'); return; }
  let items = [];
  try {
    const lib = await api('/api/library', { signal });
    if (seq !== ROUTE_SEQ) return;
    const rawList = Array.isArray(lib.items) ? lib.items : (lib.strategies || []);
    items = rawList.map(normalizeLibItem);
  } catch (_) {}
  const findId = (p) => {
    const m = items.find(it => it.target === p || it.id === p);
    return m ? m.id : p;
  };
  if (base && cand && base !== cand) {
    const bId = findId(base), cId = findId(cand);
    go(`#/compare?sel=${encodeURIComponent(bId)},${encodeURIComponent(cId)}&base=${encodeURIComponent(bId)}`);
  } else {
    const t = path || cand || base;
    const m = items.find(it => it.target === t || it.id === t);
    if (m && m.id) go('#/exp/' + encodeURIComponent(m.id));
    else go('#/exp?target=' + encodeURIComponent(t));
  }
}

async function route() {
  const seq = ++ROUTE_SEQ;
  if (ROUTE_ABORT) { try { ROUTE_ABORT.abort(); } catch (_) {} }
  clearAllPolls();
  ROUTE_ABORT = typeof AbortController === 'function' ? new AbortController() : null;
  const signal = ROUTE_ABORT ? ROUTE_ABORT.signal : undefined;

  const oldHost = $('#mg-host');
  if (oldHost && window.ExecutionGraphCharts && typeof window.ExecutionGraphCharts.cleanup === 'function') {
    window.ExecutionGraphCharts.cleanup(oldHost);
  }
  hideGlobalTip();

  const h = location.hash || '#/';
  const navLib = $('#nav-lib'), navCmp = $('#nav-cmp');
  if (navLib) navLib.classList.toggle('active', !h.startsWith('#/compare'));
  if (navCmp) navCmp.classList.toggle('active', h.startsWith('#/compare'));

  setBusy(+1);
  try {
    META = await api('/api/meta', { signal });
    if (seq !== ROUTE_SEQ) return;
    if (h.startsWith('#/execution-graph')) {
      await redirectLegacyExecutionGraph(new URLSearchParams(h.split('?')[1] || ''), seq, signal);
    } else if (h.startsWith('#/compare')) {
      document.title = '跨实验对比 · profiler_rsi';
      await renderCompare(new URLSearchParams(h.split('?')[1] || ''), seq, signal);
    } else if (h.startsWith('#/exp?')) {
      const qs = new URLSearchParams(h.slice(6));
      await renderProfile({ target: qs.get('target') || '', initialView: parseSwimViewParams(qs) }, seq, signal);
    } else if (h.startsWith('#/exp/')) {
      const parts = h.slice(6).split('?');
      const qs = new URLSearchParams(parts[1] || '');
      await renderProfile({ id: decodeURIComponent(parts[0]), initialView: parseSwimViewParams(qs) }, seq, signal);
    } else {
      document.title = '实验库 · profiler_rsi';
      await renderLibrary(seq, signal);
    }
  } catch (e) {
    if (e && e.name === 'AbortError') return;
    if (seq !== ROUTE_SEQ) return;
    view().innerHTML = `<div class=card><div class=empty>加载失败: ${esc(e.message)}</div></div>`;
  } finally {
    setBusy(-1);
  }
}

/* ── place 1: UNIFIED EXPERIMENT LIBRARY (#/) ──────────────── */
const LIB_COLS = [
  { key: 'name', lab: '实验 / Trace', sort: s => s.name || s.id, cls: '', title: '点击按名称排序' },
  { key: 'model', lab: '配置 / 拓扑', sort: s => (s.config && s.config.model) || '', cls: 'txt', title: '模型与并行拓扑' },
  { key: 'tok_s', lab: 'tok/s', sort: s => (s.declared && s.declared.tok_s) || 0, cls: 'num', src: 'decl', title: '声明吞吐 (manifest / run_meta)' },
  { key: 'mfu', lab: 'MFU', sort: s => (s.declared && s.declared.mfu) || 0, cls: 'num', src: 'decl', title: '声明 MFU (manifest / run_meta)' },
  { key: 'step_ms', lab: 'Step ms', sort: s => (s.measured && s.measured.step_ms) || 0, cls: 'num', src: 'meas', title: '实测单步墙钟跨度 (ms)' },
  { key: 'busy', lab: 'GPU Busy', sort: s => (s.measured && s.measured.gpu_busy_pct) || 0, cls: 'num', src: 'meas', title: '实测 GPU 有效活跃占比' },
  { key: 'exp_comm', lab: '暴露通信', sort: s => (s.measured && s.measured.exposed_comm_pct) || 0, cls: 'num', src: 'meas', title: '实测暴露通信占步长比例' },
  { key: 'indexed', lab: '状态', sort: s => (s.has_timeline_index ? 3 : (s.indexed ? 2 : (s.legacy_cache ? 1 : 0))), cls: 'num', title: '索引状态：已索引 / 旧缓存 / 未分析' },
];

const REDUNDANT_STATUS_FLAGS = new Set(['待索引分析', '待 Execution Graph 分析', '无 trace', '旧缓存']);

async function renderLibrary(seq, signal) {
  const d = await api('/api/library', { signal });
  if (seq != null && seq !== ROUTE_SEQ) return;

  const rawList = Array.isArray(d.items) ? d.items : (d.strategies || []);
  const allItems = rawList.map(normalizeLibItem);
  for (const it of allItems) {
    if (it.active_job && it.active_job.job_id && it.target && !ACTIVE_JOBS.has(it.target)) {
      ACTIVE_JOBS.set(it.target, it.active_job);
    }
  }
  const indexedCount = allItems.filter(x => x.indexed).length;
  const manifestCount = allItems.filter(x => x.source_origin === 'manifest').length;
  const discCount = allItems.filter(x => x.source_origin === 'discovered').length;
  telemetry(
    `<span>indexed <b>${indexedCount}/${allItems.length}</b></span>` +
    (discCount ? `<span>discovered <b>${discCount}</b></span>` : '')
  );
  SEL = new Set([...SEL].filter(id => allItems.some(s => s.id === id)));

  const cfgSummary = (s) => {
    const c = s.config || {};
    const parts = [];
    if (c.model) parts.push(c.model);
    if (c.attn) parts.push(c.attn);
    const topo = ['tp', 'pp', 'ep', 'cp', 'dp']
      .filter(k => c[k] != null && c[k] !== '')
      .map(k => `${k.toUpperCase()}${c[k]}`);
    if (topo.length) parts.push(topo.join('·'));
    else if (c.experts != null) parts.push(`${c.experts}E·top${c.topk ?? '?'}`);
    return parts.length ? parts.join(' · ') : '—';
  };

  const statusCell = (s) => {
    const job = ACTIVE_JOBS.get(s.target) || s.active_job;
    if (job && (job.status === 'queued' || job.status === 'running')) {
      const pct = Math.max(4, Math.min(100, Number(job.progress_pct || 10)));
      const lbl = (s.stale || s.legacy_cache) ? '升级中' : (job.stage || '索引中');
      return `<span class="job-inline" data-job-target="${esc(s.target)}" title="${esc(job.message || '后台自动索引中')}"><span class="mini-track"><i style="width:${pct}%"></i></span>${esc(lbl)} ${Math.round(pct)}%</span>`;
    }
    if (s.legacy_cache) {
      return `<span class="idx-badge idx-legacy" title="旧版缓存，打开实验或后台扫描将自动无感升级">待自动升级</span>`;
    }
    if (s.indexed && s.stale) {
      return `<span class="idx-badge idx-legacy" title="检测到新版分析引擎或 trace 更新，后台将自动升级 (${esc(s.stale_reason || 'stale')})">待自动升级</span>`;
    }
    if (s.indexed) {
      const tip = s.has_timeline_index
        ? '已建立统一缓存与 R-Tree 时间线索引，支持毫秒级泳道缩放'
        : '已完成统一摘要索引';
      return `<span class="idx-badge idx-ok" title="${esc(tip)}">已索引</span>`;
    }
    if (s.target) {
      return `<span class="idx-badge idx-none" title="点击实验将自动开始索引，后台扫描也会自动处理">待索引</span>`;
    }
    return '<span class="idx-badge idx-none">无 trace</span>';
  };

  const filterPill = (k, lab, cnt) =>
    `<button class="${LIB_FILTER === k ? 'active' : ''}" data-filter="${k}">${esc(lab)} <span class="dim">${cnt}</span></button>`;

  const baseTmpl = (d.strategies || []).find(s => s.id === d.baseline) || (d.strategies || [])[0] || null;
  view().innerHTML = `<div class="card lib">
     <div class=head><h2>实验库</h2><span class=grow></span>
       <span class="meta dim" id=selmeta></span>
       <button class=ghost id=addbtn title="录入新实验到 manifest">＋ 添加实验</button>
       <button class=primary id=cmpbtn disabled title="勾选 ≥2 个实验（支持 nsys / torch / tracker 跨格式对比）">对比选中</button></div>
     <div class=lib-tools>
       <div class=mg-seg-tabs id=lib-filters>
         ${filterPill('all', '全部', allItems.length)}
         ${manifestCount ? filterPill('manifest', 'Manifest', manifestCount) : ''}
         ${discCount ? filterPill('discovered', '自动发现', discCount) : ''}
         ${filterPill('indexed', '已索引', indexedCount)}
       </div>
       <input type=search id=lib-search placeholder="筛选实验名 / 路径 / 模型…" value="${esc(LIB_SEARCH)}">
       <span class=grow></span>
       <span class="meta dim" style="font-size:11px"><span class="srctag decl" style="margin-left:0">声明</span> tok/s·MFU &nbsp; <span class="srctag meas" style="margin-left:0">实测</span> Step·Busy·Comm</span>
     </div>
     <div id=lib-table-host></div>
     </div>${addForm(baseTmpl)}`;

  const updSel = () => {
    const cmpBtn = $('#cmpbtn'), selMeta = $('#selmeta');
    if (cmpBtn) {
      cmpBtn.disabled = SEL.size < 2;
      cmpBtn.textContent = SEL.size ? `对比选中 (${SEL.size})` : '对比选中';
    }
    if (selMeta) selMeta.textContent = SEL.size ? `已选 ${SEL.size}` : '';
  };

  const renderTable = () => {
    const q = LIB_SEARCH.trim().toLowerCase();
    const filtered = allItems.filter(s => {
      if (LIB_FILTER === 'manifest' && s.source_origin !== 'manifest') return false;
      if (LIB_FILTER === 'discovered' && s.source_origin !== 'discovered') return false;
      if (LIB_FILTER === 'indexed' && !s.indexed) return false;
      if (q) {
        const hay = `${s.name} ${s.id} ${s.sub} ${s.target} ${s.trace_kind} ${(s.config && s.config.model) || ''}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    const col = LIB_COLS.find(c => c.key === SORT.key);
    const sorted = [...filtered].sort((a, b) => {
      if (!col) return (a.order || 0) - (b.order || 0);
      const x = col.sort(a), y = col.sort(b);
      const c = (typeof x === 'string') ? x.localeCompare(y) : (x - y);
      return c * SORT.dir;
    });

    const arr = k => SORT.key === k ? `<span class=arr>${SORT.dir > 0 ? '▲' : '▼'}</span>` : '';
    const head = `<tr><th class="pickcell nosort"></th>` +
      LIB_COLS.map(c => `<th class="${c.cls === 'num' ? 'num' : ''}" data-sort="${esc(c.key)}" title="${esc(c.title || '点击按此列排序')}">${esc(c.lab)}${arr(c.key)}</th>`).join('') +
      `<th class="nosort"></th></tr>`;

    const rows = sorted.map(s => {
      const m = s.measured || {}, decl = s.declared || {};
      const rkTag = s.rank_count > 0 ? `<span class="src-origin">${s.rank_count}r</span>` : '';
      const origTag = s.source_origin === 'discovered' ? '<span class="src-origin">auto</span>' : '';
      const warnFlags = (s.flags || []).filter(f => !REDUNDANT_STATUS_FLAGS.has(f));
      return `<tr data-id="${esc(s.id)}" data-go="${esc(expHref(s))}" title="进入诊断工作台 → ${esc(s.name)}">
        <td class=pickcell><input type=checkbox class=pick data-id="${esc(s.id)}" title="勾选加入跨实验对比" ${SEL.has(s.id) ? 'checked' : ''}></td>
        <td class=name>
          <div><span class=nm>${esc(s.name)}</span><span class=goarrow>›</span>${srcBadge(s.trace_kind)}${rkTag}${origTag}${warnFlags.length ? ` <span class="pill pill-warn flag">${esc(warnFlags.join(' · '))}</span>` : ''}</div>
          <div class=sub>${esc(s.sub || s.target || '')}</div>
        </td>
        <td class=txt>${esc(cfgSummary(s))}</td>
        <td class=num>${esc(num(decl.tok_s, '{:,.0f}'))}</td>
        <td class=num>${esc(num(decl.mfu, '{:.1%}'))}</td>
        <td class=num>${esc(num(m.step_ms, '{:.1f}'))}</td>
        <td class=num>${m.gpu_busy_pct != null ? `${Number(m.gpu_busy_pct).toFixed(1)}%` : '—'}</td>
        <td class=num>${m.exposed_comm_pct != null ? `${Number(m.exposed_comm_pct).toFixed(1)}%` : '—'}</td>
        <td class=num>${statusCell(s)}</td>
        <td class=rm>${s.source_origin === 'manifest' ? `<span data-rm="${esc(s.id)}" title="从 manifest 移除">✕</span>` : ''}</td>
      </tr>`;
    }).join('');

    const host = $('#lib-table-host');
    if (!host) return;
    host.innerHTML = sorted.length
      ? `<div class=scroll style="max-height:none"><table class=lib><thead>${head}</thead><tbody>${rows}</tbody></table></div>`
      : `<div class=empty>${allItems.length ? '当前筛选条件下无匹配实验' : '还没有实验；将 <code>--dir</code> 指向含 trace 目录或点击「＋ 添加实验」录入'}</div>`;

    host.querySelectorAll('.pick').forEach(c => {
      c.onclick = e => {
        e.stopPropagation();
        c.checked ? SEL.add(c.dataset.id) : SEL.delete(c.dataset.id);
        updSel();
      };
    });
    host.querySelectorAll('th[data-sort]').forEach(th => {
      th.onclick = () => {
        const k = th.dataset.sort;
        if (SORT.key === k) SORT.dir *= -1;
        else { SORT.key = k; SORT.dir = (k === 'name' || k === 'model') ? 1 : -1; }
        renderTable();
      };
    });
    host.querySelectorAll('tr[data-go]').forEach(tr => {
      tr.onclick = e => {
        if (e.target.closest('.pick') || e.target.closest('[data-rm]') || e.target.closest('[data-analyze]')) return;
        go(tr.dataset.go);
      };
    });
    host.querySelectorAll('[data-analyze]').forEach(btn => {
      btn.onclick = e => {
        e.stopPropagation();
        const target = btn.dataset.analyze;
        const force = btn.dataset.force === '1';
        btn.disabled = true;
        btn.textContent = '提交中…';
        startAnalyzeJob(target, { force }, {
          onUpdate(st) {
            if (seq !== ROUTE_SEQ) return;
            const cell = btn.parentNode;
            if (cell) {
              const pct = Math.max(4, Math.min(100, Number(st.progress_pct || 10)));
              cell.innerHTML = `<span class="job-inline"><span class="mini-track"><i style="width:${pct}%"></i></span>${esc(st.stage || '分析中')} ${Math.round(pct)}%</span>`;
            }
          },
          onDone() {
            toast('分析与索引构建完成');
            if (seq === ROUTE_SEQ) route();
          },
          onError(err) {
            toast('分析失败: ' + err.message);
            if (seq === ROUTE_SEQ) renderTable();
          },
        });
      };
    });
    host.querySelectorAll('[data-rm]').forEach(n => {
      n.onclick = async e => {
        e.stopPropagation();
        if (!confirm('移除实验 ' + n.dataset.rm + ' ?')) return;
        try {
          await api('/api/exp/' + encodeURIComponent(n.dataset.rm), { method: 'DELETE' });
          toast('已移除');
          route();
        } catch (err) {
          toast('移除失败: ' + err.message);
        }
      };
    });
  };

  updSel();
  renderTable();

  // Auto-subscribe to any background/auto-queued indexing jobs hydrated from /api/library
  // so inline progress bars live-update and refresh the row on completion without clicking anything.
  const polledTargets = new Set();
  for (const it of allItems) {
    const job = ACTIVE_JOBS.get(it.target) || it.active_job;
    if (!it.target || !job || !job.job_id) continue;
    if (job.status !== 'queued' && job.status !== 'running') continue;
    if (polledTargets.has(it.target)) continue;
    polledTargets.add(it.target);
    pollAnalyzeJob(it.target, job.job_id, {
      onUpdate(st) {
        if (seq != null && seq !== ROUTE_SEQ) return;
        const pct = Math.max(4, Math.min(100, Number(st.progress_pct || 10)));
        const lbl = (it.stale || it.legacy_cache) ? '升级中' : (st.stage || '索引中');
        const nodes = view().querySelectorAll('[data-job-target]');
        for (const el of nodes) {
          if (el.getAttribute('data-job-target') === it.target) {
            el.title = st.message || '后台自动索引中';
            el.innerHTML = `<span class="mini-track"><i style="width:${pct}%"></i></span>${esc(lbl)} ${Math.round(pct)}%`;
          }
        }
      },
      onDone() {
        if (seq != null && seq !== ROUTE_SEQ) return;
        route();
      },
      onError() {
        if (seq != null && seq !== ROUTE_SEQ) return;
        renderTable();
      },
    });
  }

  view().querySelectorAll('#lib-filters [data-filter]').forEach(b => {
    b.onclick = () => {
      LIB_FILTER = b.dataset.filter;
      view().querySelectorAll('#lib-filters [data-filter]').forEach(x => x.classList.toggle('active', x === b));
      renderTable();
    };
  });
  const searchEl = $('#lib-search');
  if (searchEl) {
    searchEl.oninput = () => { LIB_SEARCH = searchEl.value; renderTable(); };
  }
  $('#cmpbtn').onclick = () => {
    if (SEL.size >= 2) {
      const ids = [...SEL];
      go(`#/compare?sel=${ids.map(encodeURIComponent).join(',')}&base=${encodeURIComponent(ids[0])}`);
    }
  };
  $('#addbtn').onclick = () => {
    const f = $('#addfold');
    f.open = !f.open;
    if (f.open) f.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  };
  wireAddForm();
}

function addForm(tmpl) {
  const cfg = (tmpl && tmpl.config) || {}, prf = (tmpl && tmpl.perf) || {};
  const cf = [['model', 'ernie_dev'], ['attn', '窗口flash'], ['experts', '512'],
    ['moe_ffn', '192'], ['topk', '8'], ['moe_layers', '6/12'], ['shared', '0'], ['mbs', '8']];
  const pf = [['tok_s', ''], ['tflops', ''], ['mfu', '0.19']];
  const val = (o, k) => o[k] != null ? ` value="${esc(o[k])}"` : '';
  const tl = tmpl ? `只需填 id + trace，其余已克隆基准「${esc(tmpl.label || tmpl.id)}」` : '录入一条实验（只需 id + trace）';
  return `<details class="card fold" id=addfold><summary class=head><h2>添加对比实验</h2>
     <span class=grow></span><span class="hint" id=f-sum>${tl}</span></summary>
   <div class=form style="margin-top:12px">
     <label>id *</label><input type=text id=a-id placeholder="唯一标识 e.g. myrun">
     <label>trace</label><input type=text id=a-trace placeholder="相对 trace root, e.g. myrun/rank0.nsys-rep 或 torch_profile/">
     <label></label><div class=btns><button class=primary id=a-save>添加</button>
       <span class=hint>只需 id + trace；其余已克隆基准，需微调再点下方展开</span><span class=hint id=a-msg></span></div>
     <details class=subfold style="grid-column:1/-1;margin-top:4px"><summary class=hint style="cursor:pointer">▸ 可选 · label / sub / config / perf（已按基准预填）</summary>
       <div class=form style="margin-top:10px">
         <label>label</label><input type=text id=a-label placeholder="显示名（留空用 id）">
         <label>sub</label><input type=text id=a-sub placeholder="副标题（可留空）">
         <label>config</label><div class=cfgrid>${cf.map(([k, ph]) => `<div class=cfgrp><span class=kv1>${k}</span><input type=text id="a-c-${k}" placeholder="${ph}"${val(cfg, k)}></div>`).join('')}</div>
         <label>perf</label><div class=cfgrid>${pf.map(([k, ph]) => `<div class=cfgrp><span class=kv1>${k}</span><input type=text id="a-p-${k}" placeholder="${ph}"${val(prf, k)}></div>`).join('')}</div>
       </div></details>
   </div></details>`;
}
function wireAddForm() {
  const sv = $('#a-save');
  if (!sv) return;
  sv.onclick = async () => {
    const g = id => $(id).value.trim();
    const intf = v => v === '' ? undefined : parseInt(v, 10);
    const fl = v => v === '' ? undefined : parseFloat(v);
    const entry = {
      id: g('#a-id'),
      label: g('#a-label') || g('#a-id'),
      sub: g('#a-sub'),
      trace: g('#a-trace') || undefined,
      config: {
        model: g('#a-c-model'), attn: g('#a-c-attn'), experts: intf(g('#a-c-experts')),
        moe_ffn: intf(g('#a-c-moe_ffn')), topk: intf(g('#a-c-topk')), moe_layers: g('#a-c-moe_layers'),
        shared: intf(g('#a-c-shared')), mbs: intf(g('#a-c-mbs')),
      },
      perf: { tok_s: fl(g('#a-p-tok_s')), tflops: fl(g('#a-p-tflops')), mfu: fl(g('#a-p-mfu')) },
    };
    if (!entry.id) { $('#a-msg').textContent = 'id 必填'; return; }
    try {
      await api('/api/exp', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(entry) });
      toast('已添加 ' + entry.label);
      route();
    } catch (e) {
      $('#a-msg').textContent = e.message;
    }
  };
}

function parseSwimViewParams(qs) {
  if (!qs) return null;
  const iv = {};
  const lo = qs.get('lo');
  const hi = qs.get('hi');
  if (lo != null && lo !== '' && isFinite(Number(lo))) iv.lo = Number(lo);
  if (hi != null && hi !== '' && isFinite(Number(hi))) iv.hi = Number(hi);
  const rank = qs.get('rank');
  if (rank != null && rank !== '') iv.rank = rank;
  const mode = qs.get('mode');
  if (mode === 'single' || mode === 'multi') iv.mode = mode;
  const spot = qs.get('spot');
  if (spot != null && spot !== '') iv.spot = spot;
  return Object.keys(iv).length ? iv : null;
}

function perRankVal(obj, perRankKey, rawKey, nRanks) {
  if (!obj) return 0;
  if (obj[perRankKey] != null && isFinite(Number(obj[perRankKey]))) return Number(obj[perRankKey]);
  if (obj[rawKey] != null && isFinite(Number(obj[rawKey]))) {
    const denom = Math.max(1, Number(obj.rank_count || nRanks || 1));
    return Number(obj[rawKey]) / denom;
  }
  return 0;
}

/* ── place 2: UNIFIED SINGLE-EXPERIMENT WORKBENCH (#/exp/...) ─ */
function buildUnifiedKpiTiles(meta, summary) {
  const decl = (meta && (meta.declared || meta.perf)) || {};
  const meter = (pct, bad) => `<div class=meter><i style="width:${Math.max(0, Math.min(100, Number(pct || 0))).toFixed(1)}%;${bad ? 'background:var(--warn)' : ''}"></i></div>`;
  const tile = (k, v, sub, m, flag) =>
    `<div class="stat ${flag ? 'flag' : ''}"><div class=k>${esc(k)}</div><div class=v style="font-family:var(--mono);font-variant-numeric:tabular-nums;font-size:19px">${esc(v)}</div>${m || ''}${sub ? `<div class=sub>${esc(sub)}</div>` : ''}</div>`;

  // Unindexed fallback: concise declared metrics + format tile
  if (!summary || !summary.observe) {
    const tiles = [];
    if (decl.tok_s != null) tiles.push(tile('tok/s/GPU (声明)', num(decl.tok_s, '{:,.0f}'), null, null, false));
    if (decl.mfu != null) tiles.push(tile('MFU (声明)', num(decl.mfu, '{:.1%}'), null, meter(Number(decl.mfu) * 100), false));
    if (decl.tflops != null) tiles.push(tile('TFLOP/s (声明)', num(decl.tflops, '{:.1f}'), null, null, false));
    const kindLab = kindShortLabel(meta && meta.trace_kind) || 'trace';
    const rkTxt = meta && meta.rank_count ? `${meta.rank_count} Rank${meta.rank_count === 1 ? '' : 's'} · ${kindLab}` : kindLab;
    tiles.push(tile('规模 / 源格式', rkTxt, '未完成索引分析', null, false));
    return `<div class=stats>${tiles.join('')}</div>`;
  }

  const obs = summary.observe || {};
  const s = obs.summary || {};
  const cp = obs.critical_path || {};
  const co = obs.comm_overlap || {};
  const hs = obs.host_submission_stalls || {};
  const ds = obs.device_sync_serialization || {};
  const dma = obs.dma_window_analysis || {};
  const sb = obs.sync_bubbles || {};
  const wo = (obs.module_overlap && obs.module_overlap.wall_overlap) || {};
  const ac = summary.analysis_compat || {};

  const ranks = Array.isArray(s.ranks) ? s.ranks : [];
  const nRanks = Math.max(1, ranks.length || (Array.isArray(obs.per_rank_summary) ? obs.per_rank_summary.length : 0) || (meta && meta.rank_count) || 1);

  // 1. 步长 (Step Span) + declared MFU / tok/s subtitle if present
  const spanMs = Number(wo.span_ms || s.step_span_ms || ac.total_ms || 0);
  const cpMs = Number(cp.path_length_ms || 0);
  const cpPct = spanMs > 0 ? (100 * cpMs / spanMs) : 0;
  const declParts = [];
  if (decl.mfu != null) declParts.push(`MFU ${num(decl.mfu, '{:.1%}')}`);
  if (decl.tok_s != null) declParts.push(`${num(decl.tok_s, '{:,.0f}')} tok/s`);
  else if (decl.tflops != null) declParts.push(`${num(decl.tflops, '{:.1f}')} TF/s`);
  const stepSub = declParts.length
    ? `声明 ${declParts.join(' · ')}`
    : (cpMs > 0 ? `关键路径 |P| ${num(cpMs, '{:.1f}ms')} (${cpPct.toFixed(0)}%)` : `${Number(s.kernel_events || 0).toLocaleString()} kernels`);

  // 2. GPU 活跃率 (Busy) — single source of truth: wall_overlap
  const busyPct = wo.gpu_busy_pct != null ? Number(wo.gpu_busy_pct)
    : (hs.applicable && hs.gpu_busy_pct != null ? Number(hs.gpu_busy_pct)
      : (ac.gpu_busy_pct != null ? Number(ac.gpu_busy_pct) : null));
  let gpuSub = '';
  if (wo.compute_only_pct != null) {
    const purePct = Number(wo.compute_only_pct || 0);
    const ovPct = Number(wo.compute_comm_overlap_pct || 0) + Number(wo.compute_dma_overlap_pct || 0);
    const compCovPct = purePct + ovPct;
    gpuSub = `计算覆盖 ${compCovPct.toFixed(1)}% (纯 ${purePct.toFixed(1)}% + 重叠 ${ovPct.toFixed(1)}%)`;
  } else if (ac.compute_only_ms != null && spanMs > 0) {
    const purePct = 100 * Number(ac.compute_only_ms) / spanMs;
    const ovMs = Math.max(0, Number(ac.comm_total_ms || 0) - Number(ac.comm_exposed_ms || 0));
    const ovPct = 100 * ovMs / spanMs;
    const compCovPct = purePct + ovPct;
    gpuSub = `计算覆盖 ${compCovPct.toFixed(1)}% (纯 ${purePct.toFixed(1)}% + 重叠 ${ovPct.toFixed(1)}%)`;
  } else if (hs.applicable) {
    const idlePerRk = perRankVal(hs, 'gpu_idle_per_rank_ms', 'gpu_idle_ms', nRanks);
    const hostPerRk = perRankVal(hs, 'host_submission_stall_per_rank_ms', 'host_submission_stall_ms', nRanks);
    gpuSub = `Idle ${num(idlePerRk, '{:.1f}ms')}/rk · Host ${num(hostPerRk, '{:.1f}ms')}/rk`;
  }

  // 3. 暴露通信 — single source of truth: wall_overlap.comm_only_exposed_ms
  const commExp = Number(
    wo.comm_only_exposed_ms != null ? wo.comm_only_exposed_ms
      : (ac.comm_exposed_ms != null ? ac.comm_exposed_ms : (co.total_exposed_comm_ms || 0))
  );
  const expSpanPct = wo.comm_only_exposed_pct != null ? Number(wo.comm_only_exposed_pct)
    : (spanMs > 0 ? (100 * commExp / spanMs) : Number(ac.comm_exposed_pct || 0));
  const cbkList = (co.comm_by_kind && typeof co.comm_by_kind === 'object') ? Object.values(co.comm_by_kind) : [];
  const commWaitMs = cbkList.reduce((acc, r) => acc + Number((r && r.barrier_wait_per_rank_ms) || 0), 0);
  const commBodyMs = cbkList.reduce((acc, r) => acc + Number((r && r.comm_body_per_rank_ms) || 0), 0);
  const waitDenom = commWaitMs + commBodyMs;
  const commCov = wo.comm_overlap_ratio_pct != null ? Number(wo.comm_overlap_ratio_pct) : Number(ac.comm_overlap_pct || 0);
  const commSub = `${expSpanPct.toFixed(1)}% 步长` + (
    waitDenom > 0.05
      ? ` · Wait w_p ${(100 * commWaitMs / waitDenom).toFixed(0)}%`
      : (commCov > 0 ? ` · 掩盖 ${commCov.toFixed(0)}%` : '')
  );

  // 4. 暴露 DMA — single source of truth: wall_overlap.dma_only_exposed_ms + per-rank sync/HoL
  const dmaExp = Number(
    wo.dma_only_exposed_ms != null ? wo.dma_only_exposed_ms
      : (ac.dma_exposed_ms != null ? ac.dma_exposed_ms : (co.total_exposed_memcpy_ms || 0))
  );
  const dmaSpanPct = wo.dma_only_exposed_pct != null ? Number(wo.dma_only_exposed_pct)
    : (spanMs > 0 ? (100 * dmaExp / spanMs) : 0);
  const devSyncCnt = Number(ds.total_sync_count || 0);
  const streamSyncCnt = Number(sb.total_stream_sync_count || 0);
  const totalSyncCnt = devSyncCnt + streamSyncCnt;
  const holPerRk = perRankVal(dma, 'hol_blocked_per_rank_ms', 'hol_blocked_ms', nRanks);
  const serialAsyncPerRk = perRankVal(ds, 'serialized_async_per_rank_ms', 'serialized_async_ms', nRanks);
  const syncDrainPerRk = perRankVal(sb, 'sync_drain_bubble_per_rank_ms', 'sync_drain_bubble_ms', nRanks);
  let dmaSub = `${dmaSpanPct.toFixed(1)}% 步长`;
  if (serialAsyncPerRk >= 0.5) dmaSub += ` · devSync串行 ${num(serialAsyncPerRk, '{:.1f}ms')}/rk`;
  else if (holPerRk >= 0.5) dmaSub += ` · HoL ${num(holPerRk, '{:.1f}ms')}/rk`;
  else if (syncDrainPerRk >= 0.5) dmaSub += ` · drain ${num(syncDrainPerRk, '{:.1f}ms')}/rk`;
  else if (dma.bidir_dma_overlap_pct_of_min != null && dmaExp > 0) {
    dmaSub += ` · 双向 ${Number(dma.bidir_dma_overlap_pct_of_min).toFixed(0)}%`;
  } else if (totalSyncCnt > 0) {
    dmaSub += ` · Sync ${totalSyncCnt}次`;
  }

  // 5. 规模 / 源格式 (N Ranks · nsys/torch + clock alignment status)
  const kindLab = kindShortLabel(s.trace_kind || (meta && meta.trace_kind) || s.source_kind) || 'trace';
  const flagsObj = s.flags || {};
  const clockUnaligned = Boolean(flagsObj.clock_unaligned_no_rendezvous || co.clock_unaligned_no_rendezvous);
  const kCountStr = `${Number(s.kernel_events || 0).toLocaleString()} kernels`;
  const scaleSub = nRanks <= 1
    ? `单卡时钟 · ${kCountStr}`
    : (clockUnaligned ? '⚠ 多卡时钟未对齐 (无 rendezvous)' : `✓ 多卡时钟已对齐 · ${kCountStr}`);

  const tiles = [
    tile('步长 (Step Span)', num(spanMs, '{:.1f}ms'), stepSub, null, false),
    tile('GPU 活跃率 (Busy)', busyPct != null ? `${busyPct.toFixed(1)}%` : '—', gpuSub, busyPct != null ? meter(busyPct, busyPct < 85) : null, busyPct != null && busyPct < 85),
    tile('暴露通信', num(commExp, '{:.1f}ms'), commSub, null, spanMs > 0 && commExp / spanMs > 0.08),
    tile('暴露 DMA', num(dmaExp, '{:.1f}ms'), dmaSub, null, holPerRk > 5 || serialAsyncPerRk > 20 || syncDrainPerRk > 200 || (spanMs > 0 && dmaExp / spanMs > 0.05)),
    tile('规模 / 源格式', `${nRanks} Rank${nRanks === 1 ? '' : 's'} · ${kindLab}`, scaleSub, null, nRanks > 1 && clockUnaligned),
  ];
  return `<div class=stats>${tiles.join('')}</div>`;
}

async function renderProfile(ref, seq, signal) {
  const url = ref.id
    ? '/api/exp/' + encodeURIComponent(ref.id)
    : '/api/exp?target=' + encodeURIComponent(ref.target || '');
  const resp = await api(url, { signal });
  if (seq != null && seq !== ROUTE_SEQ) return;
  if (!resp) {
    view().innerHTML = '<div class=card><div class=empty>无此实验</div></div>';
    return;
  }

  // Support BOTH Contract C `{meta, summary, tracelight_available, tracelight_url}` AND legacy flat response
  const isUnified = Boolean(resp.meta || ('summary' in resp) || ('tracelight_available' in resp));
  const meta = isUnified ? normalizeLibItem(resp.meta || {}, 0) : normalizeLibItem(resp, 0);
  let summary = isUnified ? (resp.summary || null) : null;
  const tlAvail = isUnified
    ? Boolean(resp.tracelight_available && resp.tracelight_url)
    : Boolean(meta.trace_kind === 'nsys' && meta.target && META.tracelight_url);
  const tlHref = isUnified
    ? (resp.tracelight_url || '')
    : (tlAvail ? `/tl/?path=${encodeURIComponent(meta.target)}` : '');

  // If legacy backend didn't bundle `summary`, fetch /api/execution-graph/data non-blockingly
  if (!isUnified && meta.target && !summary) {
    try {
      const mg = await api('/api/execution-graph/data?path=' + encodeURIComponent(meta.target), { signal });
      if (seq !== ROUTE_SEQ) return;
      if (mg && mg.status === 'ok' && mg.payload) summary = mg.payload;
    } catch (_) {}
  }

  document.title = `${meta.name || '实验'} · profiler_rsi`;

  const target = meta.target || ref.target || '';
  const indexed = Boolean(summary && summary.observe);
  const isRawTrace = Boolean(target && !/\.execution_graph\.json$/i.test(target) && !/summary\.json$/i.test(target));
  const exportTraceUrl = isRawTrace ? `/api/execution-graph/export-trace?path=${encodeURIComponent(target)}` : '';
  const dlReportUrl = target ? `/api/execution-graph/report?path=${encodeURIComponent(target)}` : '';

  telemetry(
    `<span>experiment <b>${esc(meta.name)}</b></span>` +
    (meta.rank_count ? `<span>ranks <b>${meta.rank_count}</b></span>` : '')
  );

  // Run Metadata / Config collapsed cleanly at the very bottom
  const mergedCfg = Object.assign({}, meta.config || {});
  const rm = (summary && summary.run_meta) || meta.run_meta || {};
  if (rm.git_sha && !mergedCfg.git_sha) mergedCfg.git_sha = rm.git_sha;
  if (rm.step_window && !mergedCfg.step_window) mergedCfg.step_window = JSON.stringify(rm.step_window);
  if (target && !mergedCfg.trace) mergedCfg.trace = target;
  const cfgEntries = Object.entries(mergedCfg).filter(([, v]) => v != null && v !== '');
  const cfgDrawer = cfgEntries.length ? `
    <details class="card fold"><summary class=head><h2>Run Metadata &amp; 配置参数</h2><span class=grow></span>
      <span class="meta dim f-sum">${cfgEntries.length} 项</span></summary>
      <div class=fold-body><div class=cfgrid>${cfgEntries.map(([k, v]) => `<div class=cfgrp><span class=kv1>${esc(k)}</span><b>${esc(typeof v === 'object' ? JSON.stringify(v) : v)}</b></div>`).join('')}</div></div>
    </details>` : '';

  view().innerHTML = `
    <div class=nav>
      <a class=ghost href="#/">← 实验库</a>
      <span class=t>${esc(meta.name)}</span>
      ${srcBadge(meta.trace_kind)}
      ${meta.rank_count ? `<span class="src-origin">${meta.rank_count}r</span>` : ''}
      <span class=sub>${esc(meta.sub || target)}</span>
      <span id=wb-swr-pill class=wb-swr-pill hidden></span>
      <span class=grow></span>
      ${indexed && dlReportUrl ? `<a class=ghost href="${esc(dlReportUrl)}" title="导出离线单文件 HTML 报告">导出 HTML ↓</a>` : ''}
      ${indexed && exportTraceUrl ? `<a class=ghost id=wb-export-trace href="${esc(exportTraceUrl)}" title="导出窗口 Perfetto Overlay 轨迹 (.json.gz)">导出窗口轨 ↓</a>` : ''}
      ${tlAvail ? `<a class=ghost target=_blank rel=noopener href="${esc(tlHref)}" title="在新窗口打开外部 Tracelight">Tracelight ↗</a>` : ''}
      ${indexed && target ? `<button class="ghost wb-force-icon" id=wb-recompute title="强制重新解析原始 trace（通常无需手动点击，系统会自动后台更新）" aria-label="强制重新解析">↻</button>` : ''}
    </div>
    ${buildUnifiedKpiTiles(meta, summary)}
    <div id=wb-job-host></div>
    <div id=mg-host></div>
    ${cfgDrawer}`;

  const jobHost = $('#wb-job-host');
  const mgHost = $('#mg-host');
  const swrPill = $('#wb-swr-pill');

  const renderJobProgress = (st, isSwr) => {
    const pct = Math.max(4, Math.min(100, Number((st && st.progress_pct) || 8)));
    if (isSwr && swrPill) {
      swrPill.hidden = false;
      swrPill.innerHTML = `<span class="mini-track"><i style="width:${pct}%"></i></span>后台升级视图中 · ${esc((st && st.stage) || 'updating')} ${Math.round(pct)}%`;
      return;
    }
    jobHost.innerHTML = `<div class=card>
      <div class=job-prog>
        <div class=job-prog-row><b>自动建立 Execution Graph 与 R-Tree 时间线索引 · ${esc((st && st.stage) || '准备中')}</b><span>${Math.round(pct)}%</span></div>
        <div class=bigmeter><i style="width:${pct}%"></i></div>
        <div class="meta dim">${esc((st && st.message) || target)}</div>
      </div></div>`;
  };

  const attachJobPoller = (jobObj, isSwr) => {
    if (!jobObj || !jobObj.job_id) return;
    ACTIVE_JOBS.set(target, jobObj);
    renderJobProgress(jobObj, isSwr);
    pollAnalyzeJob(target, jobObj.job_id, {
      onUpdate(st) { if (seq === ROUTE_SEQ) renderJobProgress(st, isSwr); },
      onDone() {
        toast(isSwr ? '已自动更新到最新索引视图' : '索引构建完成');
        if (seq === ROUTE_SEQ) route();
      },
      onError(err) {
        if (seq !== ROUTE_SEQ) return;
        if (isSwr && swrPill) {
          swrPill.hidden = true;
          toast('后台升级失败: ' + err.message);
        } else {
          jobHost.innerHTML = `<div class=card><div class=empty>自动索引失败: ${esc(err.message)}</div></div>`;
        }
      },
    });
  };

  const triggerAnalyze = (opts, isSwr) => {
    renderJobProgress({ stage: '提交任务', progress_pct: 5, message: target }, isSwr);
    startAnalyzeJob(target, opts, {
      onUpdate(st) { if (seq === ROUTE_SEQ) renderJobProgress(st, isSwr); },
      onDone() {
        toast(isSwr ? '已自动更新到最新索引视图' : '索引构建完成');
        if (seq === ROUTE_SEQ) route();
      },
      onError(err) {
        if (seq !== ROUTE_SEQ) return;
        if (isSwr && swrPill) {
          swrPill.hidden = true;
          toast('重新解析失败: ' + err.message);
        } else {
          jobHost.innerHTML = `<div class=card><div class=empty>分析失败: ${esc(err.message)}</div></div>`;
        }
      },
    });
  };

  if ($('#wb-recompute')) $('#wb-recompute').onclick = () => triggerAnalyze({ force: true }, indexed);

  const activeJob = resp.active_job || (target ? ACTIVE_JOBS.get(target) : null);

  if (!indexed) {
    if (!target) {
      mgHost.innerHTML = '<div class=card><div class=empty>这条实验未关联 trace 文件，仅展示声明配置与指标。</div></div>';
      return;
    }
    // Zero-manual-click UX: auto-attach or auto-start indexing immediately on page open
    if (activeJob && activeJob.job_id && (activeJob.status === 'queued' || activeJob.status === 'running')) {
      attachJobPoller(activeJob, false);
    } else {
      triggerAnalyze({ force: false }, false);
    }
    return;
  }

  // Stale-While-Revalidate: show existing workbench IMMEDIATELY while silently upgrading in background
  if (activeJob && activeJob.job_id && (activeJob.status === 'queued' || activeJob.status === 'running')) {
    attachJobPoller(activeJob, true);
  }

  // Render unified Nsight Swimlane + high-signal tabbed analytical workspace (zero duplicate KPIs)
  if (window.ExecutionGraphCharts) {
    window.ExecutionGraphCharts.renderReport(mgHost, summary, {
      target: target || ref.id,
      expId: ref.id || (meta && meta.id) || '',
      initialView: ref.initialView || null,
      liveTimelineUrl: '/api/timeline',
      exportTraceUrl,
      skipSummaryTiles: true,
      onToast: toast,
    });
  }
}

/* ── place 3: UNIFIED CROSS-EXPERIMENT COMPARE (#/compare) ─── */
async function renderCompare(q, seq, signal) {
  let sel = (q.get('sel') || q.get('ids') || '').split(',').filter(Boolean);
  if (!sel.length && SEL.size >= 2) sel = [...SEL];
  let base = q.get('base') || sel[0] || '';

  const qs = new URLSearchParams();
  if (sel.length) qs.set('ids', sel.join(','));
  if (base) qs.set('base', base);
  const d = await api('/api/compare' + (qs.toString() ? '?' + qs.toString() : ''), { signal });
  if (seq != null && seq !== ROUTE_SEQ) return;

  const S = d.strategies || [];
  if (!S.length) {
    telemetry('<span>compare <b>0</b></span>');
    view().innerHTML = `<div class=nav><a class=ghost href="#/">← 实验库</a><span class=t>跨实验对比</span></div>
      <div class=card><div class=empty>未找到可对比的实验；请返回实验库勾选 ≥2 条实验后再对比。</div></div>`;
    return;
  }
  const byId = Object.fromEntries(S.map(s => [s.id, s]));
  if (!byId[base]) base = S[0].id;
  const b = byId[base];
  const curIds = sel.length ? sel : S.map(s => s.id);
  const cats = d.categories || [];
  const catHueMap = d.category_hue || {};
  const getCatHue = (c) => {
    const dark = isDarkTheme();
    if (!dark && catHueMap[c]) return catHueMap[c];
    return catHue(c);
  };

  telemetry(`<span>compare <b>${S.length}</b></span><span>baseline <b>${esc(b.label || b.name || base)}</b></span>`);

  const mval = (s, key) => {
    const a = s.analysis || {}, pf = s.perf || s.declared || {}, ms = s.measured || {};
    if (key === 'step_ms') return ms.total_ms != null ? ms.total_ms : (a.span_s != null ? a.span_s * 1000 : undefined);
    if (pf && key in pf) return pf[key];
    if (ms && key in ms) return ms[key];
    return ({
      idle_pct: a.idle_pct, launches: a.launches, gpu_s: a.gpu_s,
      span_s: a.span_s, avg_us: a.avg_us, concurrency: a.concurrency,
      gpu_busy_pct: ms.gpu_busy_pct != null ? ms.gpu_busy_pct : (a.idle_pct != null ? 100 - a.idle_pct : undefined),
      exposed_comm_ms: ms.comm_exposed_ms,
    })[key];
  };

  // Block 1: Core Metrics Diff Matrix (filter empty rows; add Step ms w/ dir=-1 + compact inline budget strip)
  const rawMetrics = Array.isArray(d.metrics) ? d.metrics : [];
  const metricFmt = Object.assign({ step_ms: '{:.1f}ms' }, d.metric_fmt || {});
  const hasStepMs = S.some(s => mval(s, 'step_ms') != null);
  const metricsList = [];
  let insertedStep = false;
  for (const m of rawMetrics) {
    if (m.key === 'span_s' && hasStepMs) {
      if (!insertedStep) {
        metricsList.push({ key: 'step_ms', label: '步长 (Step Span)', dir: -1, src: 'measured', help: '实测单步墙钟跨度 (ms，越低越好)' });
        insertedStep = true;
      }
      continue;
    }
    if (S.some(s => mval(s, m.key) != null)) metricsList.push(m);
  }
  if (hasStepMs && !insertedStep) {
    metricsList.unshift({ key: 'step_ms', label: '步长 (Step Span)', dir: -1, src: 'measured', help: '实测单步墙钟跨度 (ms，越低越好)' });
  }

  let mx = `<table class=matrix><thead><tr><th class=row>核心指标</th>` + S.map(s =>
    `<th class="${s.id === base ? 'base' : ''}" data-base="${esc(s.id)}" title="${s.id === base ? '当前基准' : '点击设为基准'}"><span class=lab>${esc(s.label || s.name || s.id)}${srcBadge(s.trace_kind)}</span><span class=sb>${esc(s.sub || '')}</span>${s.id === base ? '<span class=basetag>◀ 基准</span>' : '<span class=setbase>设为基准</span>'}</th>`
  ).join('') + `</tr></thead><tbody>`;
  for (const m of metricsList) {
    const dirc = m.dir > 0 ? ' ↑' : m.dir < 0 ? ' ↓' : '';
    mx += `<tr><td class=row title="${esc(m.help || '')}">${esc(m.label)}<span class=rowdir>${dirc}</span>${m.src === 'declared' ? ' <span class="srctag decl" title="manifest / run_meta 声明值">声明</span>' : ''}</td>`;
    for (const s of S) {
      const v = mval(s, m.key), bv = mval(b, m.key);
      const dl = s.id === base ? { t: '', c: 'zero' } : delta(v, bv, m.dir);
      mx += `<td class="num ${s.id === base ? 'isbase' : ''}"><span class=v>${esc(num(v, metricFmt[m.key]))}</span>${dl.t ? `<span class="d ${dl.c}">${dl.t}</span>` : ''}</td>`;
    }
    mx += `</tr>`;
  }
  if (S.some(s => s.analysis && s.analysis.budget)) {
    mx += `<tr><td class=row title="墙钟结构：纯计算 / 算通重叠 / 暴露通信 / 暴露DMA / Idle（悬浮看明细）">墙钟结构</td>` +
      S.map(s => `<td class="num ${s.id === base ? 'isbase' : ''}">${inlineBudgetStrip(s.analysis, s.label || s.name || s.id)}</td>`).join('') + `</tr>`;
  }
  mx += `<tr><td class=row>单实验工作台</td>` + S.map(s => `<td class=num><a href="#/exp/${encodeURIComponent(s.id)}">打开 →</a></td>`).join('') + `</tr></tbody></table>`;

  // Block 2: Causal Step Waterfall data resolution
  const nonBase = S.filter(s => s.id !== base);
  const wfMap = (d.causal_waterfalls && typeof d.causal_waterfalls === 'object' && Object.keys(d.causal_waterfalls).length)
    ? d.causal_waterfalls
    : null;
  const wfCandidates = wfMap ? nonBase.filter(s => wfMap[s.id]) : [];
  const rawWf = wfCandidates.length ? wfMap : (d.causal_waterfall || null);
  const hasWf = Boolean(rawWf);

  // Block 3: Unified Tabbed Diff Table (L1 Category Diff | Top Kernel Diff | Config Diff)
  const buildL1DiffTable = () => {
    const dark = isDarkTheme();
    let rows = [];
    if (Array.isArray(d.category_diffs) && d.category_diffs.length) {
      rows = d.category_diffs.map(r => ({
        label: r.label_zh || r.label_en || r.key,
        en: r.label_en || r.key,
        color: dark ? (r.color_dark || getCatHue(r.key)) : (r.color_light || getCatHue(r.key)),
        values: r.values || {},
      }));
    } else if (cats.length) {
      rows = cats.map(c => {
        const values = {};
        for (const s of S) {
          const pct = Number(((s.analysis && s.analysis.by_category) || {})[c] || 0);
          values[s.id] = { pct, ms: 0 };
        }
        return { label: c, en: '', color: getCatHue(c), values };
      });
    }
    rows.sort((a, b2) => {
      const va = (a.values[base] && a.values[base].pct) || 0;
      const vb = (b2.values[base] && b2.values[base].pct) || 0;
      if (vb !== va) return vb - va;
      const ma = Math.max(...S.map(s => (a.values[s.id] && a.values[s.id].pct) || 0), 0);
      const mb = Math.max(...S.map(s => (b2.values[s.id] && b2.values[s.id].pct) || 0), 0);
      return mb - ma;
    });
    if (!rows.length) return '<div class=empty>暂无已索引算子类别数据</div>';
    return `<table class=matrix><thead><tr><th class=row>算子类别 (L1)</th>` +
      S.map(s => `<th class="num ${s.id === base ? 'base' : ''}"><span class=lab>${esc(s.label || s.name || s.id)}</span></th>`).join('') +
      `</tr></thead><tbody>` +
      rows.map(r => {
        const bv = r.values[base] || {};
        return `<tr><td class=row><span class=kdot style="background:${esc(r.color)}"></span>${esc(r.label)}${r.en && r.en !== r.label ? ` <span class="dim" style="font-size:10.5px">${esc(r.en)}</span>` : ''}</td>` +
          S.map(s => {
            const cell = r.values[s.id];
            if (!cell || (cell.pct <= 0 && cell.ms <= 0)) {
              return `<td class="num ${s.id === base ? 'isbase' : ''}"><span class="meta dim">—</span></td>`;
            }
            const useMs = bv.ms > 0 && cell.ms > 0;
            const dl = s.id === base ? { t: '', c: 'zero' } : delta(useMs ? cell.ms : cell.pct, useMs ? bv.ms : bv.pct, -1);
            const msTxt = cell.ms > 0 ? `<span class="meta dim" style="margin-left:6px;font-size:10.5px">${Number(cell.ms).toFixed(1)}ms</span>` : '';
            return `<td class="num ${s.id === base ? 'isbase' : ''}"><span class=v>${Number(cell.pct).toFixed(1)}%</span>${msTxt}${dl.t ? `<span class="d ${dl.c}">${dl.t}</span>` : ''}</td>`;
          }).join('') + `</tr>`;
      }).join('') + `</tbody></table>`;
  };

  const buildOpsDiffTable = () => {
    const opmap = {};
    let hasMs = false;
    for (const s of S) {
      for (const k of ((s.analysis && s.analysis.top_kernels) || [])) {
        const ms = k.per_rank_ms != null ? Number(k.per_rank_ms) : null;
        if (ms != null && isFinite(ms)) hasMs = true;
        (opmap[k.name] = opmap[k.name] || { name: k.name, cat: k.cat_l1 || k.cat, v: {} }).v[s.id] = {
          ms,
          pct: k.time_pct != null ? Number(k.time_pct) : null,
        };
      }
    }
    const metricVal = (cell) => {
      if (!cell) return 0;
      if (hasMs && cell.ms != null) return cell.ms;
      return cell.pct || 0;
    };
    const ops = Object.values(opmap).sort((a, b2) => {
      const dv = metricVal(b2.v[base]) - metricVal(a.v[base]);
      if (dv !== 0) return dv;
      const ma = Math.max(...S.map(s => metricVal(a.v[s.id])), 0);
      const mb = Math.max(...S.map(s => metricVal(b2.v[s.id])), 0);
      return mb - ma;
    }).slice(0, 20);
    if (!ops.length) return '<div class=empty>暂无已索引算子明细</div>';
    return `<table class=matrix><thead><tr><th class=row>${hasMs ? 'Top Kernel (ms/rk · % of GPU)' : 'Top Kernel (time% of GPU)'}</th>` +
      S.map(s => `<th class="num ${s.id === base ? 'base' : ''}"><span class=lab>${esc(s.label || s.name || s.id)}</span></th>`).join('') +
      `</tr></thead><tbody>` +
      ops.map(o => `<tr><td class=row title="${esc(o.name)}"><span class=kdot style="background:${esc(getCatHue(o.cat))}"></span>${esc(String(o.name || '').slice(0, 44))}</td>` +
        S.map(s => {
          const cell = o.v[s.id], bcell = o.v[base];
          if (!cell || (cell.ms == null && cell.pct == null)) {
            return `<td class="num ${s.id === base ? 'isbase' : ''}"><span class="meta dim">—</span></td>`;
          }
          const useMs = cell.ms != null && bcell && bcell.ms != null;
          const dl = s.id === base ? { t: '', c: 'zero' } : delta(useMs ? cell.ms : cell.pct, useMs ? bcell.ms : (bcell && bcell.pct), -1);
          if (cell.ms != null) {
            const pctTxt = cell.pct != null ? `<span class="meta dim" style="margin-left:5px;font-size:10.5px">${cell.pct.toFixed(1)}%</span>` : '';
            return `<td class="num ${s.id === base ? 'isbase' : ''}"><span class=v>${cell.ms.toFixed(1)} ms</span>${pctTxt}${dl.t ? `<span class="d ${dl.c}">${dl.t}</span>` : ''}</td>`;
          }
          return `<td class="num ${s.id === base ? 'isbase' : ''}"><span class=v>${Number(cell.pct).toFixed(1)}%</span>${dl.t ? `<span class="d ${dl.c}">${dl.t}</span>` : ''}</td>`;
        }).join('') + `</tr>`).join('') + `</tbody></table>`;
  };

  const activeCfgRows = (d.config_rows || []).filter(r => S.some(s => (s.config || {})[r.key] != null && (s.config || {})[r.key] !== ''));
  const cfgDiffCount = activeCfgRows.filter(r => {
    const vals = new Set(S.map(s => String((s.config || {})[r.key] ?? '')));
    return vals.size > 1;
  }).length;

  const buildCfgDiffTable = () => {
    if (!activeCfgRows.length) return '<div class=empty>暂无配置与拓扑参数</div>';
    let cf = `<table class=matrix><thead><tr><th class=row>配置 / 拓扑参数</th>` +
      S.map(s => `<th class="num ${s.id === base ? 'base' : ''}"><span class=lab>${esc(s.label || s.name || s.id)}</span></th>`).join('') +
      `</tr></thead><tbody>`;
    for (const r of activeCfgRows) {
      cf += `<tr><td class=row>${esc(r.label)}</td>`;
      let prev = null;
      for (const s of S) {
        const val = (s.config || {})[r.key], bval = (b.config || {})[r.key];
        const chg = prev !== null && String(val) !== String(prev);
        const vsb = s.id !== base && String(val) !== String(bval);
        cf += `<td class="num ${chg ? 'chg' : ''} ${vsb && !chg ? 'vsbase' : ''} ${String(val) === String(bval) && s.id !== base ? 'same' : ''}"><span class=v>${val == null ? '—' : esc(val)}</span></td>`;
        prev = val;
      }
      cf += `</tr>`;
    }
    return cf + `</tbody></table>`;
  };

  // Offline Compare HTML export link (respecting selected baseline `b`)
  const cmpBase = (b && (b.has_execution_graph || b.indexed) && (b.trace || b.target)) ? b : S.find(x => (x.has_execution_graph || x.indexed) && (x.trace || x.target));
  const cmpCand = cmpBase ? S.find(x => x.id !== cmpBase.id && (x.has_execution_graph || x.indexed) && (x.trace || x.target) && (x.trace || x.target) !== (cmpBase.trace || cmpBase.target)) : null;
  const cmpDlHref = (cmpBase && cmpCand)
    ? `/api/execution-graph/report?base=${encodeURIComponent(cmpBase.trace || cmpBase.target)}&cand=${encodeURIComponent(cmpCand.trace || cmpCand.target)}`
    : '';

  // Cross-format / rank-count caveat detection
  const kindsSet = new Set(S.map(s => kindShortLabel(s.trace_kind)).filter(Boolean));
  const ranksSet = new Set(S.map(s => Number(s.rank_count || (s.measured && s.measured.rank_count) || 0)).filter(n => n > 0));
  const caveats = [];
  if (kindsSet.size > 1) caveats.push(`跨格式对比 (${[...kindsSet].join(' vs ')})`);
  if (ranksSet.size > 1) caveats.push(`Rank 规模不同 (${[...ranksSet].map(n => n + 'R').join(' vs ')})`);
  const caveatHtml = caveats.length
    ? `<div class=mg-caveat>⚠ ${esc(caveats.join(' · '))} — 绝对耗时与通信拓扑口径可能存在差异，请结合步长与配置 Diff 审慎解读。</div>`
    : '';

  if (CMP_TAB !== 'l1' && CMP_TAB !== 'ops' && CMP_TAB !== 'cfg') CMP_TAB = 'l1';

  view().innerHTML = `
    <div class=nav>
      <a class=ghost href="#/">← 实验库</a>
      <span class=t>跨实验对比 (${S.length})</span>
      <span class=sub>基准 = ${esc(b.label || b.name || base)} · 点击列头切换基准</span>
      <span class=grow></span>
      ${cmpDlHref ? `<a class=ghost href="${esc(cmpDlHref)}" title="导出 ${esc(cmpBase.label || cmpBase.id)} vs ${esc(cmpCand.label || cmpCand.id)} 离线对比 HTML">导出对比 HTML ↓</a>` : ''}
    </div>
    ${caveatHtml}
    <div class=card>
      <div class=head><h2>核心指标对比</h2><span class=grow></span><span class="meta dim">点击列头切换基准 · 绿色代表优于基准</span></div>
      <div class=scroll style="max-height:none">${mx}</div>
    </div>
    ${hasWf ? `<div class=card id=cmp-wf-card>
      <div class=head><h2>步长因果瀑布图 · ΔCompute / ΔOverlap / ΔExposed Comm / ΔExposed DMA / ΔIdle</h2><span class=grow></span><div class=mg-seg-tabs id=cmp-wf-tabs style="display:none"></div></div>
      <div id=cmp-wf-host></div>
    </div>` : ''}
    <div class=card id=cmp-diff-card>
      <div class=tabs role=tablist>
        <button role=tab class="${CMP_TAB === 'l1' ? 'on' : ''}" data-cmptab="l1">算子类别 L1 Diff</button>
        <button role=tab class="${CMP_TAB === 'ops' ? 'on' : ''}" data-cmptab="ops">Top 算子耗时 Diff</button>
        <button role=tab class="${CMP_TAB === 'cfg' ? 'on' : ''}" data-cmptab="cfg">配置参数 Diff${cfgDiffCount ? ` (${cfgDiffCount})` : ''}</button>
      </div>
      <div class=scroll style="max-height:none" id=cmp-diff-host></div>
    </div>`;

  // Render Block 2: Causal Step Waterfall
  if (hasWf && window.ExecutionGraphCharts && typeof window.ExecutionGraphCharts.renderCausalWaterfall === 'function') {
    const wfHost = $('#cmp-wf-host');
    const wfTabs = $('#cmp-wf-tabs');
    const renderOneWf = (wfObj, candObj) => {
      wfHost.innerHTML = '';
      const node = window.ExecutionGraphCharts.renderCausalWaterfall(
        wfObj,
        b.label || b.name || base,
        (candObj && (candObj.label || candObj.name || candObj.id)) || 'Candidate'
      );
      if (node) wfHost.appendChild(node);
      else wfHost.innerHTML = '<div class=empty>无有效因果瀑布数据</div>';
    };
    const wireWfTabs = (cands, mapObj) => {
      if (cands.length > 1) {
        wfTabs.style.display = 'inline-flex';
        cands.forEach((cand, idx) => {
          const btn = document.createElement('button');
          btn.className = idx === 0 ? 'active' : '';
          btn.textContent = 'vs ' + (cand.label || cand.name || cand.id);
          btn.onclick = () => {
            for (const ch of wfTabs.children) ch.classList.remove('active');
            btn.classList.add('active');
            renderOneWf(mapObj[cand.id], cand);
          };
          wfTabs.appendChild(btn);
        });
      }
      renderOneWf(mapObj[cands[0].id], cands[0]);
    };
    if (wfCandidates.length) {
      wireWfTabs(wfCandidates, wfMap);
    } else if (('delta_step_ms' in rawWf) || ('delta_compute_ms' in rawWf)) {
      renderOneWf(rawWf, nonBase[0]);
    } else {
      const wfKeys = nonBase.filter(s => rawWf[s.id]);
      if (wfKeys.length) wireWfTabs(wfKeys, rawWf);
      else { const card = $('#cmp-wf-card'); if (card) card.remove(); }
    }
  }

  // Render Block 3: Unified Tabbed Diff Table
  const renderDiffTab = (tab) => {
    CMP_TAB = tab;
    const host = $('#cmp-diff-host');
    if (!host) return;
    if (tab === 'ops') host.innerHTML = buildOpsDiffTable();
    else if (tab === 'cfg') host.innerHTML = buildCfgDiffTable();
    else host.innerHTML = buildL1DiffTable();
  };
  renderDiffTab(CMP_TAB);

  view().querySelectorAll('[data-cmptab]').forEach(btn => {
    btn.onclick = () => {
      view().querySelectorAll('[data-cmptab]').forEach(x => x.classList.toggle('on', x === btn));
      renderDiffTab(btn.dataset.cmptab);
    };
  });
  view().querySelectorAll('th[data-base]').forEach(th => {
    th.onclick = () => go(`#/compare?sel=${curIds.map(encodeURIComponent).join(',')}&base=${encodeURIComponent(th.dataset.base)}`);
  });
}

/* ── tooltip + global chrome ───────────────────────────────── */
document.addEventListener('mousemove', e => {
  const t = e.target, tip = $('#tip');
  if (!tip) return;
  if (tip.dataset.owner === 'execution_graph') {
    if (t && t.closest && (t.closest('#mg-host') || t.closest('#cmp-wf-host'))) return;
    hideGlobalTip();
  }
  if (t && t.classList && t.classList.contains('seg') && t.dataset.pct) {
    const unit = t.dataset.unit || 'of step';
    tip.innerHTML = `<b>${esc(t.dataset.s || '')}</b><br>${esc(t.dataset.cat)}<br>${esc(t.dataset.pct)}% ${esc(unit)}`;
    tip.hidden = false;
    tip.style.display = 'block';
    const pad = 14, vw = window.innerWidth || 1024, vh = window.innerHeight || 768;
    const rect = tip.getBoundingClientRect();
    let x = e.clientX + pad, y = e.clientY + pad;
    if (x + rect.width + 8 > vw) x = Math.max(8, e.clientX - rect.width - pad);
    if (y + rect.height + 8 > vh) y = Math.max(8, e.clientY - rect.height - pad);
    tip.style.left = Math.max(8, x) + 'px';
    tip.style.top = Math.max(8, y) + 'px';
  } else {
    tip.hidden = true;
    tip.style.display = 'none';
  }
});

addEventListener('hashchange', route);
addEventListener('DOMContentLoaded', () => {
  $('#refresh').onclick = route;
  $('#help').onclick = () => toast('实验库勾选≥2→跨实验对比 · 点击行进入诊断工作台 · 泳道支持顶部缩略图拖拽/框选/滚轮/←→/±/0 · r 刷新 · ? 帮助');
  $('#theme').onclick = () => applyTheme(isDarkTheme() ? 'light' : 'dark');
  document.addEventListener('keydown', ev => {
    if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
    const ae = document.activeElement;
    if (ae && (ae.tagName === 'INPUT' || ae.tagName === 'TEXTAREA' || ae.tagName === 'SELECT' || ae.isContentEditable)) return;
    if (ev.key === 'r' || ev.key === 'R') { ev.preventDefault(); route(); }
    else if (ev.key === '?') { ev.preventDefault(); $('#help').click(); }
  });
  route();
});
