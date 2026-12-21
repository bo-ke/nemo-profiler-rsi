"use strict";
// profiler_rsi unified workbench SPA (Layer 4 — Cauldron / EDF design language).
// Pure vanilla JS, zero npm/CDN/external URLs. Hash-routed over view.py JSON API:
//   #/               -> Unified Experiment Library (manifest + auto-discovered)
//   #/exp/{id}       -> Unified Single-Experiment Workbench (Nsight Swimlane + MGraph)
//   #/exp?target=... -> Direct-target Single-Experiment Workbench
//   #/compare?...    -> Unified Cross-Experiment Comparison + Causal Waterfall
//   #/mgraph?...     -> Legacy route auto-redirect

const $ = s => document.querySelector(s);
const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const view = () => $('#view');

let META = {};
let SEL = new Set();
let SORT = { key: 'order', dir: 1 };
let LIB_FILTER = 'all'; // 'all' | 'manifest' | 'discovered' | 'indexed'
let LIB_SEARCH = '';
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
  if (Math.abs(pct) < 0.5) return { t: '±0', c: 'zero' };
  if (!dir) return { t: (pct > 0 ? '+' : '') + pct.toFixed(0) + '%', c: 'zero' };
  const better = (dir > 0) === (pct > 0);
  return { t: (pct > 0 ? '▲+' : '▼') + pct.toFixed(0) + '%', c: better ? 'up' : 'down' };
}

function catHue(c) {
  if (META.palette && META.palette.hue && META.palette.hue[c]) return META.palette.hue[c];
  if (window.MGraphCharts && typeof window.MGraphCharts.l1Color === 'function') {
    return window.MGraphCharts.l1Color(c, isDarkTheme());
  }
  return '#8a8a93';
}

function srcBadge(kind) {
  const k = String(kind || '').toLowerCase();
  if (k === 'nsys' || k === 'nsys_sqlite') return '<span class="src-badge src-nsys">nsys</span>';
  if (k === 'torch_chrome' || k === 'mgraph' || k === 'chrome_trace') return '<span class="src-badge src-torch">torch</span>';
  if (k === 'mgraph_tracker' || k === 'tracker') return '<span class="src-badge src-tracker">tracker</span>';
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
    : Boolean(raw.has_mgraph || (raw.has_trace && an && !an.mgraph_uncached && !an.error));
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

// Wall-clock span budget bar (4 or 5 slices summing to ~100%)
const BUDGET_SEG = [
  ['compute', '计算', 'var(--blue)'],
  ['overlap_comm', '算通重叠', 'var(--accent)'],
  ['exposed_comm', '暴露通信', 'var(--crimson)'],
  ['exposed_dma', '暴露DMA', 'var(--s2)'],
  ['idle', 'Idle 气泡', 'var(--pad-span)'],
];
function budgetSegs(an) {
  const b = (an && an.budget) || {};
  const spanTxt = an && an.span_s != null ? `span ${an.span_s}s` : (an && an.total_ms != null ? `span ${(an.total_ms / 1000).toFixed(2)}s` : 'span');
  return BUDGET_SEG.map(([k, lab, c]) => {
    const p = Number(b[k] || 0);
    return p > 0.1
      ? `<div class=seg data-cat="${esc(lab)}" data-pct="${p.toFixed(1)}" data-unit="of span" data-s="${esc(spanTxt)}" style="width:${p}%;background:${c}"></div>`
      : '';
  }).join('');
}
function budgetLegend(b, withVal) {
  const segs = b ? BUDGET_SEG.filter(([k]) => Number(b[k] || 0) > 0.05) : BUDGET_SEG;
  return '<div class=legend>' + segs.map(([k, lab, c]) =>
    `<span class="item" style="cursor:default"><i class=sw style="background:${c}"></i>${esc(lab)}${withVal ? ` ${Number(b[k] || 0).toFixed(1)}%` : ''}</span>`
  ).join('') + '</div>';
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
      if (cb.onUpdate) cb.onUpdate({ status: 'running', stage: 'compute', progress_pct: 50, message: '同步计算 MGraph 缓存中…' });
      try {
        const qs = new URLSearchParams({ path: target, compute: '1' });
        if (opts && opts.what_if) qs.set('what_if', '1');
        const res = await api('/api/mgraph/data?' + qs.toString());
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
async function redirectLegacyMGraph(q, seq, signal) {
  const base = q.get('base') || '';
  const cand = q.get('cand') || '';
  const path = q.get('path') || '';
  if (!base && !cand && !path) { go('#/'); return; }
  // Try resolving rel paths to experiment IDs from unified /api/library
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
  if (oldHost && window.MGraphCharts && typeof window.MGraphCharts.cleanup === 'function') {
    window.MGraphCharts.cleanup(oldHost);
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
    if (h.startsWith('#/mgraph')) {
      await redirectLegacyMGraph(new URLSearchParams(h.split('?')[1] || ''), seq, signal);
    } else if (h.startsWith('#/compare')) {
      await renderCompare(new URLSearchParams(h.split('?')[1] || ''), seq, signal);
    } else if (h.startsWith('#/exp?')) {
      const qs = new URLSearchParams(h.slice(6));
      await renderProfile({ target: qs.get('target') || '' }, seq, signal);
    } else if (h.startsWith('#/exp/')) {
      await renderProfile({ id: decodeURIComponent(h.slice(6).split('?')[0]) }, seq, signal);
    } else {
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
  { key: 'name', lab: '实验 / Trace', sort: s => s.name || s.id, cls: '' },
  { key: 'model', lab: '配置 / 拓扑', sort: s => (s.config && s.config.model) || '', cls: 'txt' },
  { key: 'tok_s', lab: 'tok/s', sort: s => (s.declared && s.declared.tok_s) || 0, cls: 'num' },
  { key: 'mfu', lab: 'MFU', sort: s => (s.declared && s.declared.mfu) || 0, cls: 'num' },
  { key: 'step_ms', lab: 'Step ms', sort: s => (s.measured && s.measured.step_ms) || 0, cls: 'num' },
  { key: 'busy', lab: 'GPU Busy', sort: s => (s.measured && s.measured.gpu_busy_pct) || 0, cls: 'num' },
  { key: 'exp_comm', lab: '暴露通信', sort: s => (s.measured && s.measured.exposed_comm_pct) || 0, cls: 'num' },
  { key: 'indexed', lab: '索引状态', sort: s => (s.has_timeline_index ? 3 : (s.indexed ? 2 : 0)), cls: 'num' },
];

async function renderLibrary(seq, signal) {
  const d = await api('/api/library', { signal });
  if (seq != null && seq !== ROUTE_SEQ) return;

  const rawList = Array.isArray(d.items) ? d.items : (d.strategies || []);
  const allItems = rawList.map(normalizeLibItem);
  const indexedCount = allItems.filter(x => x.indexed).length;
  const discCount = allItems.filter(x => x.source_origin === 'discovered').length;
  telemetry(`<span>indexed <b>${indexedCount}/${allItems.length}</b></span>` + (discCount ? `<span>discovered <b>${discCount}</b></span>` : ''));
  SEL = new Set([...SEL].filter(id => allItems.some(s => s.id === id)));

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
    LIB_COLS.map(c => `<th class="${c.cls === 'num' ? 'num' : ''}" data-sort="${esc(c.key)}" title="点击按此列排序">${esc(c.lab)}${arr(c.key)}</th>`).join('') +
    `<th class="nosort"></th></tr>`;

  const cfgSummary = (s) => {
    const c = s.config || {};
    const parts = [];
    if (c.model) parts.push(c.model);
    if (c.attn) parts.push(c.attn);
    const topo = ['tp', 'pp', 'ep', 'cp', 'dp'].filter(k => c[k] != null && c[k] !== '').map(k => `${k.toUpperCase()}${c[k]}`);
    if (topo.length) parts.push(topo.join('·'));
    else if (c.experts != null) parts.push(`${c.experts}E·top${c.topk ?? '?'}`);
    return parts.length ? parts.join(' · ') : '—';
  };

  const statusCell = (s) => {
    const job = ACTIVE_JOBS.get(s.target);
    if (job) {
      const pct = Math.max(4, Math.min(100, Number(job.progress_pct || 10)));
      return `<span class="job-inline" data-job-target="${esc(s.target)}"><span class="mini-track"><i style="width:${pct}%"></i></span>${esc(job.stage || '运行中')} ${Math.round(pct)}%</span>`;
    }
    if (s.indexed && s.has_timeline_index) {
      return '<span class="idx-badge idx-ok" title="已建 R-Tree 时间线索引，支持毫秒级高清缩放">⚡ 已索引</span>';
    }
    if (s.legacy_cache) {
      return `<span class="idx-badge idx-legacy" title="旧版缓存，建议升级以启用高清泳道索引">旧缓存</span>` +
        (s.target ? ` <button class="ghost" data-analyze="${esc(s.target)}" data-force="1" style="padding:1px 6px;font-size:11px">升级</button>` : '');
    }
    if (s.indexed) {
      return '<span class="idx-badge idx-ok">✓ 已分析</span>';
    }
    if (s.target) {
      return `<button class="primary" data-analyze="${esc(s.target)}" style="padding:2px 8px;font-size:11px">分析</button>`;
    }
    return '<span class="idx-badge idx-none">无 trace</span>';
  };

  const rows = sorted.map(s => {
    const m = s.measured || {}, decl = s.declared || {};
    const rkTag = s.rank_count > 0 ? `<span class="src-origin">${s.rank_count}r</span>` : '';
    const origTag = s.source_origin === 'discovered' ? '<span class="src-origin">auto</span>' : '';
    const flag = s.flags && s.flags.length && !s.flags.every(f => f === '待 MGraph 分析' || f === '无 trace');
    return `<tr data-id="${esc(s.id)}" data-go="${esc(expHref(s))}" title="点击进入统一诊断工作台 → ${esc(s.name)}">
      <td class=pickcell><input type=checkbox class=pick data-id="${esc(s.id)}" title="勾选以加入跨实验对比" ${SEL.has(s.id) ? 'checked' : ''}></td>
      <td class=name>
        <div><span class=nm>${esc(s.name)}</span><span class=goarrow>›</span>${srcBadge(s.trace_kind)}${rkTag}${origTag}${flag ? ` <span class="pill pill-warn flag">${esc(s.flags.join(' · '))}</span>` : ''}</div>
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

  const filterPill = (k, lab, cnt) =>
    `<button class="${LIB_FILTER === k ? 'active' : ''}" data-filter="${k}">${esc(lab)} (${cnt})</button>`;

  const baseTmpl = (d.strategies || []).find(s => s.id === d.baseline) || (d.strategies || [])[0] || null;
  view().innerHTML = `<div class="card lib">
     <div class=head><h2>统一实验库</h2><span class=grow></span>
       <span class="meta dim" id=selmeta></span>
       <button class=ghost id=addbtn title="录入新实验到 manifest">＋ 添加实验</button>
       <button class=primary id=cmpbtn disabled title="勾选 ≥2 个实验（支持 nsys / torch / tracker 跨格式对比）">对比选中</button></div>
     <div class=lib-tools>
       <div class=mg-seg-tabs>
         ${filterPill('all', '全部', allItems.length)}
         ${filterPill('manifest', 'Manifest', allItems.filter(x => x.source_origin === 'manifest').length)}
         ${filterPill('discovered', '自动发现', discCount)}
         ${filterPill('indexed', '已索引', indexedCount)}
       </div>
       <input type=search id=lib-search placeholder="搜索实验名 / trace 路径 / 模型…" value="${esc(LIB_SEARCH)}">
     </div>
     ${sorted.length
       ? `<div class=scroll style="max-height:none"><table class=lib><thead>${head}</thead><tbody>${rows}</tbody></table></div>`
       : `<div class=empty>${allItems.length ? '当前筛选条件下无匹配实验' : '还没有实验；将 <code>--dir</code> 指向含 trace 目录或点击「＋ 添加实验」录入'}</div>`}
     </div>${addForm(baseTmpl)}`;

  const upd = () => {
    $('#cmpbtn').disabled = SEL.size < 2;
    $('#cmpbtn').textContent = SEL.size ? `对比选中 (${SEL.size})` : '对比选中';
    $('#selmeta').textContent = SEL.size ? `${SEL.size} 选中` : '';
  };
  upd();

  view().querySelectorAll('.pick').forEach(c => {
    c.onclick = e => {
      e.stopPropagation();
      c.checked ? SEL.add(c.dataset.id) : SEL.delete(c.dataset.id);
      upd();
    };
  });
  view().querySelectorAll('th[data-sort]').forEach(th => {
    th.onclick = () => {
      const k = th.dataset.sort;
      if (SORT.key === k) SORT.dir *= -1;
      else { SORT.key = k; SORT.dir = (k === 'name' || k === 'model') ? 1 : -1; }
      renderLibrary(seq, signal);
    };
  });
  view().querySelectorAll('[data-filter]').forEach(b => {
    b.onclick = () => { LIB_FILTER = b.dataset.filter; renderLibrary(seq, signal); };
  });
  const searchEl = $('#lib-search');
  if (searchEl) {
    searchEl.oninput = () => { LIB_SEARCH = searchEl.value; renderLibrary(seq, signal); };
  }
  view().querySelectorAll('tr[data-go]').forEach(tr => {
    tr.onclick = e => {
      if (e.target.closest('.pick') || e.target.closest('[data-rm]') || e.target.closest('[data-analyze]')) return;
      go(tr.dataset.go);
    };
  });
  view().querySelectorAll('[data-analyze]').forEach(btn => {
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
          if (seq === ROUTE_SEQ) renderLibrary(seq, signal);
        },
      });
    };
  });
  view().querySelectorAll('[data-rm]').forEach(n => {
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

/* ── place 2: UNIFIED SINGLE-EXPERIMENT WORKBENCH (#/exp/...) ─ */
function buildUnifiedKpiTiles(meta, summary) {
  const decl = (meta && (meta.declared || meta.perf)) || {};
  const obs = (summary && summary.observe) || {};
  const diag = (summary && summary.diagnose) || null;
  const s = obs.summary || {};
  const cp = obs.critical_path || {};
  const co = obs.comm_overlap || {};
  const hs = obs.host_submission_stalls || {};
  const ds = obs.device_sync_serialization || {};
  const dma = obs.dma_window_analysis || {};
  const sb = obs.sync_bubbles || {};
  const ac = (summary && summary.analysis_compat) || {};

  const meter = (pct, bad) => `<div class=meter><i style="width:${Math.max(0, Math.min(100, Number(pct || 0))).toFixed(1)}%;${bad ? 'background:var(--warn)' : ''}"></i></div>`;
  const tile = (k, v, sub, m, flag, tag) => `<div class="stat ${flag ? 'flag' : ''}"><div class=k>${esc(k)}${tag ? `<span class="srctag ${tag === '声明' ? 'decl' : 'meas'}">${tag}</span>` : ''}</div><div class=v>${esc(v)}</div>${m || ''}${sub ? `<div class=sub>${esc(sub)}</div>` : ''}</div>`;

  const tiles = [];
  if (decl.tok_s != null) tiles.push(tile('tok/s/GPU', num(decl.tok_s, '{:,.0f}'), null, null, false, '声明'));
  if (decl.tflops != null) tiles.push(tile('TFLOP/s', num(decl.tflops, '{:.1f}'), null, null, false, '声明'));
  if (decl.mfu != null) tiles.push(tile('MFU', num(decl.mfu, '{:.1%}'), null, meter(Number(decl.mfu) * 100), false, '声明'));

  if (summary && summary.observe) {
    const ranks = s.ranks || [];
    const spanMs = Number(s.step_span_ms || ac.total_ms || 0);
    const cpMs = Number(cp.path_length_ms || 0);
    const cpPct = spanMs > 0 ? (100 * cpMs / spanMs) : 0;
    const busyPct = hs.applicable ? Number(hs.gpu_busy_pct || 0) : (ac.gpu_busy_pct != null ? Number(ac.gpu_busy_pct) : null);
    const commRec = (co.comm_by_kind && Object.values(co.comm_by_kind)[0]) || null;
    const commExp = Number(co.total_exposed_comm_ms != null ? co.total_exposed_comm_ms : (ac.comm_exposed_ms || 0));
    const commWait = commRec ? Number(commRec.barrier_wait_per_rank_ms || 0) : 0;
    const commCov = commRec ? Number(commRec.coverage_pct || 0) : Number(ac.comm_overlap_pct || 0);
    const dmaExp = Number(co.total_exposed_memcpy_ms != null ? co.total_exposed_memcpy_ms : (ac.dma_exposed_ms || 0));
    const holMs = Number(dma.hol_blocked_ms || 0);
    const syncDrain = Number(sb.sync_drain_bubble_ms || 0);
    const serialAsync = Number(ds.serialized_async_ms || 0);

    tiles.push(tile('Step Span', num(spanMs, '{:.1f}ms'), `${ranks.length} rank${ranks.length === 1 ? '' : 's'} · ${Number(s.kernel_events || 0).toLocaleString()} kernels`, null, false, '实测'));
    tiles.push(tile('Critical Path |P|', num(cpMs, '{:.1f}ms'), `${cpPct.toFixed(1)}% of span · gap+skew ${num(cp.gap_and_skew_ms, '{:.1f}ms')}`, meter(cpPct), false, '实测'));
    tiles.push(tile('GPU Busy', busyPct != null ? `${busyPct.toFixed(1)}%` : '—', hs.applicable ? `idle ${num(hs.gpu_idle_ms, '{:.1f}ms')} · host stall ${num(hs.host_submission_stall_ms, '{:.1f}ms')}` : '', busyPct != null ? meter(busyPct, busyPct < 88) : null, busyPct != null && busyPct < 88, '实测'));
    tiles.push(tile('Exposed Comm', num(commExp, '{:.1f}ms'), `wait ${num(commWait, '{:.1f}ms')} · cov ${commCov.toFixed(1)}%`, null, spanMs > 0 && commExp / spanMs > 0.08, '实测'));
    tiles.push(tile('Exposed DMA', num(dmaExp, '{:.1f}ms'), holMs > 0 ? `HoL blocked ${num(holMs, '{:.1f}ms')}` : `bidir overlap ${Number(dma.bidir_dma_overlap_pct_of_min || 0).toFixed(1)}%`, null, holMs > 5 || (spanMs > 0 && dmaExp / spanMs > 0.05), '实测'));
    tiles.push(tile('Sync & Serial', num(syncDrain + serialAsync, '{:.1f}ms'), `drain ${num(syncDrain, '{:.1f}ms')} · devSync ${num(serialAsync, '{:.1f}ms')}` + (diag ? ` · ${Number(diag.root_cause_count || 0)} roots` : ''), null, syncDrain > 200 || serialAsync > 20, '实测'));
  }
  return tiles.length ? `<div class=stats>${tiles.join('')}</div>` : '';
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

  // If legacy backend didn't bundle `summary`, fetch /api/mgraph/data non-blockingly
  if (!isUnified && meta.target && !summary) {
    try {
      const mg = await api('/api/mgraph/data?path=' + encodeURIComponent(meta.target), { signal });
      if (seq !== ROUTE_SEQ) return;
      if (mg && mg.status === 'ok' && mg.payload) summary = mg.payload;
    } catch (_) {}
  }

  const target = meta.target || ref.target || '';
  const indexed = Boolean(summary && summary.observe);
  const isRawTrace = Boolean(target && !/\.mgraph\.json$/i.test(target) && !/summary\.json$/i.test(target));
  const exportTraceUrl = isRawTrace ? `/api/mgraph/export-trace?path=${encodeURIComponent(target)}` : '';
  const dlReportUrl = target ? `/api/mgraph/report?path=${encodeURIComponent(target)}` : '';

  telemetry(`<span>experiment <b>${esc(meta.name)}</b></span>` + (meta.rank_count ? `<span>ranks <b>${meta.rank_count}</b></span>` : ''));

  // Unified config + run_meta drawer
  const mergedCfg = Object.assign({}, meta.config || {});
  const rm = (summary && summary.run_meta) || meta.run_meta || {};
  if (rm.git_sha && !mergedCfg.git_sha) mergedCfg.git_sha = rm.git_sha;
  if (rm.step_window && !mergedCfg.step_window) mergedCfg.step_window = JSON.stringify(rm.step_window);
  const cfgEntries = Object.entries(mergedCfg).filter(([, v]) => v != null && v !== '');
  const cfgDrawer = cfgEntries.length ? `
    <details class="card fold"><summary class=head><h2>配置参数 & Run Metadata</h2><span class=grow></span>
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
      <span class=grow></span>
      ${tlAvail ? `<a class=ghost target=_blank rel=noopener href="${esc(tlHref)}" title="在新窗口打开外部 Tracelight 显微镜">Tracelight 显微镜 ↗</a>` : ''}
      ${indexed && target ? `<button id=wb-recompute title="重新解析 trace 并刷新统一缓存与时间线索引">重算</button>` : ''}
      ${indexed && target ? `<button id=wb-whatif title="运行 What-If 仿真 presets">跑 What-If</button>` : ''}
      ${indexed && dlReportUrl ? `<a class=primary href="${esc(dlReportUrl)}" style="text-decoration:none">导出离线 HTML ↓</a>` : ''}
    </div>
    ${buildUnifiedKpiTiles(meta, summary)}
    <div id=wb-job-host></div>
    <div id=mg-host></div>
    ${cfgDrawer}`;

  const jobHost = $('#wb-job-host');
  const mgHost = $('#mg-host');

  const renderJobProgress = (st) => {
    const pct = Math.max(4, Math.min(100, Number((st && st.progress_pct) || 8)));
    jobHost.innerHTML = `<div class=card>
      <div class=job-prog>
        <div class=job-prog-row><b>${esc((st && st.stage) || '正在分析 Trace & 构建时间线索引…')}</b><span>${Math.round(pct)}%</span></div>
        <div class=bigmeter><i style="width:${pct}%"></i></div>
        <div class="meta dim">${esc((st && st.message) || target)}</div>
      </div></div>`;
  };

  const triggerAnalyze = (opts) => {
    renderJobProgress({ stage: '提交任务', progress_pct: 5, message: target });
    startAnalyzeJob(target, opts, {
      onUpdate(st) { if (seq === ROUTE_SEQ) renderJobProgress(st); },
      onDone() {
        toast('分析与索引构建完成');
        if (seq === ROUTE_SEQ) route();
      },
      onError(err) {
        if (seq !== ROUTE_SEQ) return;
        jobHost.innerHTML = `<div class=card><div class=empty>分析失败: ${esc(err.message)}</div></div>`;
      },
    });
  };

  if ($('#wb-recompute')) $('#wb-recompute').onclick = () => triggerAnalyze({ force: true });
  if ($('#wb-whatif')) $('#wb-whatif').onclick = () => triggerAnalyze({ force: true, what_if: true });

  if (!indexed) {
    if (!target) {
      mgHost.innerHTML = '<div class=card><div class=empty>这条实验未关联 trace 文件，仅展示声明配置与指标。</div></div>';
      return;
    }
    mgHost.innerHTML = `<div class=card><div class=empty style="max-width:48em">
      <div>该实验尚未完成统一分析与 R-Tree 时间线索引构建（<code>${esc(target)}</code>）。</div>
      <div class=btns style="margin-top:12px;justify-content:center">
        <button class=primary id=wb-run-now>立即运行统一分析 & 构建时间线索引</button>
        <button id=wb-run-wf>分析 + What-If 仿真</button>
      </div></div></div>`;
    $('#wb-run-now').onclick = () => triggerAnalyze({ force: false });
    $('#wb-run-wf').onclick = () => triggerAnalyze({ force: true, what_if: true });
    return;
  }

  // Render unified Nsight Swimlane + Overlap + Phase/Module + Collapsible Deep Passes (ZERO duplicate KPIs!)
  if (window.MGraphCharts) {
    window.MGraphCharts.renderReport(mgHost, summary, {
      target: target || ref.id,
      liveTimelineUrl: '/api/timeline',
      exportTraceUrl,
      skipSummaryTiles: true,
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
  const getCatHue = (c) => catHueMap[c] || catHue(c);

  telemetry(`<span>compare <b>${S.length}</b></span><span>categories <b>${cats.length}</b></span>`);

  const mval = (s, key) => {
    const a = s.analysis || {}, pf = s.perf || s.declared || {}, ms = s.measured || {};
    if (pf && key in pf) return pf[key];
    if (ms && key in ms) return ms[key];
    return ({
      idle_pct: a.idle_pct, launches: a.launches, gpu_s: a.gpu_s,
      span_s: a.span_s, avg_us: a.avg_us, concurrency: a.concurrency,
      step_ms: ms.total_ms || (a.span_s != null ? a.span_s * 1000 : undefined),
      gpu_busy_pct: ms.gpu_busy_pct != null ? ms.gpu_busy_pct : (a.idle_pct != null ? 100 - a.idle_pct : undefined),
      exposed_comm_ms: ms.comm_exposed_ms,
    })[key];
  };

  // 1. Core metric matrix
  let mx = `<table class=matrix><thead><tr><th class=row>指标</th>` + S.map(s =>
    `<th class="${s.id === base ? 'base' : ''}" data-base="${esc(s.id)}" title="${s.id === base ? '当前基准' : '点击设为基准'}"><span class=lab>${esc(s.label || s.name || s.id)}${srcBadge(s.trace_kind)}</span><span class=sb>${esc(s.sub || '')}</span>${s.id === base ? '<span class=basetag>◀ 基准</span>' : '<span class=setbase>设为基准</span>'}</th>`
  ).join('') + `</tr></thead><tbody>`;
  for (const m of (d.metrics || [])) {
    const dirc = m.dir > 0 ? ' ↑' : m.dir < 0 ? ' ↓' : '';
    mx += `<tr><td class=row title="${esc(m.help || '')}">${esc(m.label)}<span class=rowdir>${dirc}</span>${m.src === 'declared' ? ' <span class="srctag decl" title="manifest 手填值">声明</span>' : ''}</td>`;
    for (const s of S) {
      const v = mval(s, m.key), bv = mval(b, m.key);
      const dl = s.id === base ? { t: '', c: 'zero' } : delta(v, bv, m.dir);
      mx += `<td class="num ${s.id === base ? 'isbase' : ''}"><span class=v>${esc(num(v, (d.metric_fmt || {})[m.key]))}</span>${dl.t ? `<span class="d ${dl.c}">${dl.t}</span>` : ''}</td>`;
    }
    mx += `</tr>`;
  }
  mx += `<tr><td class=row>工作台</td>` + S.map(s => `<td class=num><a href="#/exp/${encodeURIComponent(s.id)}">打开 →</a></td>`).join('') + `</tr></tbody></table>`;

  // 2. 100% Wall-clock budget bars
  const budMax = {};
  for (const s of S) {
    const bb = (s.analysis && s.analysis.budget) || {};
    for (const [k] of BUDGET_SEG) budMax[k] = Math.max(budMax[k] || 0, Number(bb[k] || 0));
  }
  const budrows = S.map(s => {
    const a = s.analysis || {};
    return `<div class=catrow><div class=nm data-go="#/exp/${encodeURIComponent(s.id)}">${esc(s.label || s.name || s.id)}<span class=mb> ${(a.idle_pct || 0).toFixed(0)}% idle · ${(a.concurrency || 0).toFixed(2)}×</span></div>
      <div class=catbar>${a.budget ? budgetSegs(a) : '<span class="meta dim" style="padding:0 8px">未索引</span>'}</div></div>`;
  }).join('');

  // 3. Unified 8+1 category composition
  const bbc = (b.analysis && b.analysis.by_category) || {};
  let acc = 0;
  const guides = cats.map(c => { acc += Number(bbc[c] || 0); return acc; }).slice(0, -1);
  const catrows = S.map(s => {
    const bc = (s.analysis && s.analysis.by_category) || {};
    const segs = cats.map(c => {
      const p = Number(bc[c] || 0);
      return p > 0 ? `<div class=seg data-cat="${esc(c)}" style="width:${p}%;background:${esc(getCatHue(c))}" data-pct="${p.toFixed(1)}" data-unit="of GPU-active" data-s="${esc(s.label || s.name || s.id)}"></div>` : '';
    }).join('');
    return `<div class=catrow><div class=nm data-go="#/exp/${encodeURIComponent(s.id)}">${esc(s.label || s.name || s.id)}<span class=mb> mbs${esc((s.config || {}).mbs ?? '?')}</span></div>
      <div class=catbar>${segs}<div class=guides>${guides.map(g => `<i style="left:${g}%"></i>`).join('')}</div></div></div>`;
  }).join('');
  const legend = `<div class=legend>` + cats.map(c => `<span class="item" data-cat="${esc(c)}"><i class=sw style="background:${esc(getCatHue(c))}"></i>${esc(c)}</span>`).join('') + `</div>`;

  // 4. Operator diff matrix
  const opmap = {};
  for (const s of S) {
    for (const k of ((s.analysis && s.analysis.top_kernels) || [])) {
      (opmap[k.name] = opmap[k.name] || { name: k.name, cat: k.cat, v: {} }).v[s.id] = k.time_pct;
    }
  }
  const ops = Object.values(opmap).sort((a, b2) => ((b2.v[base] || 0) - (a.v[base] || 0))).slice(0, 20);
  const opt = ops.length ? (`<table class=matrix><thead><tr><th class=row>kernel</th>` + S.map(s => `<th class="num ${s.id === base ? 'base' : ''}"><span class=lab>${esc(s.label || s.name || s.id)}</span></th>`).join('') + `</tr></thead><tbody>` +
    ops.map(o => `<tr><td class=row title="${esc(o.name)}"><span class=kdot style="background:${esc(getCatHue(o.cat))}"></span>${esc(String(o.name || '').slice(0, 40))}</td>` +
      S.map(s => {
        const v = o.v[s.id], bv = o.v[base];
        const dl = (s.id === base || v == null) ? { t: '', c: 'zero' } : delta(v, bv, -1);
        return `<td class="num ${s.id === base ? 'isbase' : ''}">${v == null ? '<span class="meta dim">—</span>' : `<span class=v>${Number(v).toFixed(1)}%</span>${dl.t ? `<span class="d ${dl.c}">${dl.t}</span>` : ''}`}</td>`;
      }).join('') + `</tr>`).join('') + `</tbody></table>`) : '<div class=empty>暂无已索引算子明细</div>';

  // 5. Config & topology diff matrix
  let cf = `<table class=matrix><thead><tr><th class=row>参数</th>` + S.map(s => `<th class="num ${s.id === base ? 'base' : ''}"><span class=lab>${esc(s.label || s.name || s.id)}</span></th>`).join('') + `</tr></thead><tbody>`;
  for (const r of (d.config_rows || [])) {
    cf += `<tr><td class=row>${esc(r.label)}</td>`;
    let prev = null;
    for (const s of S) {
      const val = (s.config || {})[r.key], bval = (b.config || {})[r.key];
      const chg = prev !== null && String(val) !== String(prev);
      const vsb = s.id !== base && String(val) !== String(bval);
      cf += `<td class="num ${chg ? 'chg' : ''} ${vsb && !chg ? 'vsbase' : ''} ${val == bval && s.id !== base ? 'same' : ''}"><span class=v>${val == null ? '—' : esc(val)}</span></td>`;
      prev = val;
    }
    cf += `</tr>`;
  }
  cf += `</tbody></table>`;

  // Offline Compare HTML export link (respecting selected baseline `b`)
  const cmpBase = (b && (b.has_mgraph || b.indexed) && (b.trace || b.target)) ? b : S.find(x => (x.has_mgraph || x.indexed) && (x.trace || x.target));
  const cmpCand = cmpBase ? S.find(x => x.id !== cmpBase.id && (x.has_mgraph || x.indexed) && (x.trace || x.target) && (x.trace || x.target) !== (cmpBase.trace || cmpBase.target)) : null;
  const cmpDlHref = (cmpBase && cmpCand)
    ? `/api/mgraph/report?base=${encodeURIComponent(cmpBase.trace || cmpBase.target)}&cand=${encodeURIComponent(cmpCand.trace || cmpCand.target)}`
    : '';

  // Contract C causal_waterfalls (map keyed by cand id) & causal_waterfall (single primary dict)
  const nonBase = S.filter(s => s.id !== base);
  const wfMap = (d.causal_waterfalls && typeof d.causal_waterfalls === 'object' && Object.keys(d.causal_waterfalls).length)
    ? d.causal_waterfalls
    : null;
  const wfCandidates = wfMap ? nonBase.filter(s => wfMap[s.id]) : [];
  const rawWf = wfCandidates.length ? wfMap : (d.causal_waterfall || null);
  const hasWf = Boolean(rawWf);

  view().innerHTML = `
    <div class=nav>
      <a class=ghost href="#/">← 实验库</a>
      <span class=t>跨实验对比 (${S.length})</span>
      <span class=sub>基准 = ${esc(b.label || b.name || base)} · 点列头切换基准</span>
      <span class=grow></span>
      ${cmpDlHref ? `<a class=primary href="${esc(cmpDlHref)}" style="text-decoration:none" title="导出 ${esc(cmpBase.label || cmpBase.id)} vs ${esc(cmpCand.label || cmpCand.id)} 离线对比 HTML">导出对比 HTML ↓</a>` : ''}
    </div>
    <div class=card><div class=head><h2>核心指标 · 值 + Δ vs 基准</h2></div><div class=scroll style="max-height:none">${mx}</div></div>
    ${hasWf ? `<div class=card id=cmp-wf-card><div class=head><h2>MGraph 步长因果瀑布图 · ΔCompute / ΔWait / ΔBody / ΔDMA / ΔIdle</h2><span class=grow></span><div class=btns id=cmp-wf-tabs></div></div><div id=cmp-wf-host></div></div>` : ''}
    <div class=card><div class=head><h2>墙钟预算对比 · 100% 墙钟守恒</h2><span class=grow></span><span class="meta dim">每条归一到各自 step span</span></div>
      ${budgetLegend(budMax)}<div class=catwrap>${budrows}</div></div>
    ${cats.length ? `<div class=card><div class=head><h2>统一 8+1 类 KERNEL 时间构成 · 100% GPU-active</h2><span class=grow></span><span class="meta dim">点图例只看一类</span></div>
      ${legend}<div class=catwrap>${catrows}</div></div>` : ''}
    <div class=card><div class=head><h2>算子 DIFF · union top kernels × 实验 · time% (Δ vs 基准)</h2><span class=grow></span><span class="meta dim">「—」= 不在该实验 top 列表</span></div><div class=scroll style="max-height:none">${opt}</div></div>
    <div class=card><div class=head><h2>配置 & 拓扑参数 DIFF · 相邻列变化高亮 · 对基准不同加左边框</h2></div><div class=scroll style="max-height:none">${cf}</div></div>`;

  // Render Causal Delta Waterfall if supplied by backend (prefer multi-candidate causal_waterfalls map)
  if (hasWf && window.MGraphCharts && typeof window.MGraphCharts.renderCausalWaterfall === 'function') {
    const wfHost = $('#cmp-wf-host');
    const wfTabs = $('#cmp-wf-tabs');
    const renderOneWf = (wfObj, candObj) => {
      wfHost.innerHTML = '';
      const node = window.MGraphCharts.renderCausalWaterfall(wfObj, b.label || b.name || base, (candObj && (candObj.label || candObj.name || candObj.id)) || 'Candidate');
      if (node) wfHost.appendChild(node);
      else wfHost.innerHTML = '<div class=empty>无有效因果瀑布数据</div>';
    };
    if (wfCandidates.length) {
      if (wfCandidates.length > 1) {
        wfCandidates.forEach((cand, idx) => {
          const btn = document.createElement('button');
          btn.className = idx === 0 ? 'primary' : '';
          btn.textContent = 'vs ' + (cand.label || cand.name || cand.id);
          btn.onclick = () => {
            for (const ch of wfTabs.children) ch.classList.remove('primary');
            btn.classList.add('primary');
            renderOneWf(wfMap[cand.id], cand);
          };
          wfTabs.appendChild(btn);
        });
      }
      renderOneWf(wfMap[wfCandidates[0].id], wfCandidates[0]);
    } else if (('delta_step_ms' in rawWf) || ('delta_compute_ms' in rawWf)) {
      renderOneWf(rawWf, nonBase[0]);
    } else {
      const wfKeys = nonBase.filter(s => rawWf[s.id]);
      if (wfKeys.length) {
        wfKeys.forEach((cand, idx) => {
          const btn = document.createElement('button');
          btn.className = idx === 0 ? 'primary' : '';
          btn.textContent = 'vs ' + (cand.label || cand.name || cand.id);
          btn.onclick = () => {
            for (const ch of wfTabs.children) ch.classList.remove('primary');
            btn.classList.add('primary');
            renderOneWf(rawWf[cand.id], cand);
          };
          wfTabs.appendChild(btn);
        });
        renderOneWf(rawWf[wfKeys[0].id], wfKeys[0]);
      } else {
        $('#cmp-wf-card').remove();
      }
    }
  }

  view().querySelectorAll('[data-go]').forEach(n => { n.onclick = () => go(n.dataset.go); });
  view().querySelectorAll('th[data-base]').forEach(th => {
    th.onclick = () => go(`#/compare?sel=${curIds.map(encodeURIComponent).join(',')}&base=${encodeURIComponent(th.dataset.base)}`);
  });
  view().querySelectorAll('.legend .item[data-cat]').forEach(it => {
    it.onclick = () => {
      const on = it.classList.toggle('off');
      it.style.opacity = on ? '.4' : '';
      const cat = it.dataset.cat;
      view().querySelectorAll(`.seg[data-cat="${CSS.escape(cat)}"]`).forEach(se => se.classList.toggle('dim', on));
    };
  });
}

/* ── tooltip + global chrome ───────────────────────────────── */
document.addEventListener('mousemove', e => {
  const t = e.target, tip = $('#tip');
  if (!tip) return;
  if (tip.dataset.owner === 'mgraph') {
    if (t && t.closest && (t.closest('#mg-host') || t.closest('#cmp-wf-host'))) return;
    hideGlobalTip();
  }
  if (t && t.classList && t.classList.contains('seg') && t.dataset.pct) {
    const unit = t.dataset.unit || 'of GPU-active';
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
  $('#help').onclick = () => toast('实验库勾选≥2→跨实验对比 · 点击行进入统一工作台 · 泳道支持顶部缩略图拖拽/框选/滚轮/←→/±/0 · r 刷新 · ? 帮助');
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
