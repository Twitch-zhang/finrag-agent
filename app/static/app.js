'use strict';

const $ = (sel, el = document) => el.querySelector(sel);
const $$ = (sel, el = document) => Array.from(el.querySelectorAll(sel));
const TOKEN_KEY = 'finrag_token';
const KB_KEY = 'finrag_kb';

const state = {
  health: null,
  kbs: [],
  kbId: null,
  viewKbId: null,
  view: 'chat',
  kbPage: 'home',
  kbTab: 'docs',
  kbQuery: '',
  kbTimer: null,
  docs: [],
  docMap: {},
  docsLoaded: false,
  docCache: {},
  chatDocs: [],
  chatDocsLoaded: false,
  selected: new Set(),
  docFilter: { q: '', status: 'all', type: '', sort: 'created' },
  retrieve: { result: null, loading: false, error: '' },
  pendingDoc: null,
  sessionId: null,
  scope: new Set(),
  streaming: null,
  currentDoc: null,
  docTab: 'preview',
  page: 1,
  focusBlock: null,
  blockFilter: 'all',
  pollTimer: null,
};

const STATUS = {
  queued: ['排队中', 'brand'], parsing: ['解析中', 'brand'], indexing: ['建索引', 'brand'],
  done: ['已完成', 'ok'], failed: ['失败', 'danger'], cancelled: ['已取消', 'warn'],
};
const BLOCK_LABEL = { heading: '标题', text: '正文', table: '表格', image: '图片' };
const CHUNK_LABEL = {
  text: '正文', table: '整表', table_row: '表格行', table_summary: '表格摘要', image: '图片', facts: '指标事实',
};
const EXAMPLES = [
  '2025 年营业收入和归母净利润分别是多少？同比增长多少？',
  '前三季度经营情况如何？第三季度单季营收是多少？',
  '对比可比公司的市盈率和市值',
  '公司的利润分配方案是什么？',
  '公司面临的主要风险有哪些？',
];

// ---------------- 基础工具 ----------------
function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
function token() { return localStorage.getItem(TOKEN_KEY) || ''; }
function withToken(url) {
  const t = token();
  return t ? `${url}${url.includes('?') ? '&' : '?'}token=${encodeURIComponent(t)}` : url;
}
let askingToken = false;
function askToken() {
  if (askingToken) return;
  askingToken = true;
  const t = prompt('该服务需要访问口令，请输入：');
  if (t !== null) {
    localStorage.setItem(TOKEN_KEY, t.trim());
    location.reload();
  }
  askingToken = false;
}
function authHeaders(extra = {}) {
  const h = { ...extra };
  if (token()) h['X-FinRAG-Token'] = token();
  return h;
}
async function api(path, opts = {}) {
  const init = { method: opts.method || 'GET', headers: authHeaders(opts.headers) };
  if (opts.json !== undefined) {
    init.headers['Content-Type'] = 'application/json';
    init.body = JSON.stringify(opts.json);
  }
  const res = await fetch(path, init);
  if (res.status === 401) {
    askToken();
    throw new Error('未授权');
  }
  if (!res.ok) {
    let msg = res.statusText;
    try {
      const body = await res.json();
      msg = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail || body);
    } catch { /* 非 JSON 响应 */ }
    throw new Error(msg || `HTTP ${res.status}`);
  }
  return res.json();
}
let toastTimer;
function toast(msg, type = '') {
  const el = $('#toast');
  const ico = type === 'error' ? icon('alert', 13) : icon('check', 13);
  el.innerHTML = `<span class="toast-ico">${ico}</span><span>${esc(msg)}</span>`;
  el.className = `toast${type ? ` ${type}` : ''}`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add('hidden'), type === 'error' ? 5000 : 2500);
}
function fmtSize(n) {
  if (!n) return '';
  if (n > 1 << 20) return `${(n / (1 << 20)).toFixed(1)} MB`;
  return `${Math.max(1, Math.round(n / 1024))} KB`;
}
function fmtValue(v, unit) {
  if (v === null || v === undefined || v === '') return '';
  if (unit === '元') {
    const a = Math.abs(v);
    if (a >= 1e8) return `${(v / 1e8).toLocaleString('zh-CN', { maximumFractionDigits: 2 })} 亿元`;
    if (a >= 1e4) return `${(v / 1e4).toLocaleString('zh-CN', { maximumFractionDigits: 2 })} 万元`;
    return `${v.toLocaleString('zh-CN', { maximumFractionDigits: 2 })} 元`;
  }
  return `${Number(v).toLocaleString('zh-CN', { maximumFractionDigits: 4 })}${unit ? ` ${unit}` : ''}`;
}
function periodLabel(d) {
  if (!d.report_year) return d.report_period || '';
  return `${d.report_year} 年${d.report_period && !String(d.report_period).includes(d.report_year) ? ` ${d.report_period}` : ''}`;
}
function pageRange(a, b) {
  if (!a) return '';
  return a === b || !b ? `第 ${a} 页` : `第 ${a}-${b} 页`;
}
function safeTableHtml(html) {
  // 表格 HTML 由服务端解析器生成且已转义；这里只放行以 <table 开头的片段。
  return /^\s*<table[\s>]/i.test(html || '') ? html.replace(/<table/i, '<table class="tbl"') : '';
}
function assetUrl(docId, asset) {
  return withToken(`/api/documents/${encodeURIComponent(docId)}/${asset.split('/').map(encodeURIComponent).join('/')}`);
}

// ---------------- Markdown 渲染（够用的子集）----------------
function inlineMd(s) {
  s = s.replace(/`([^`]+)`/g, '<code>$1</code>');
  s = s.replace(/\*\*([^*]+?)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(^|[^*\w])\*([^*\s][^*]*?)\*(?!\w)/g, '$1<em>$2</em>');
  s = s.replace(/\[(\d{1,3}(?:\s*[,，、]\s*\d{1,3})*)\]/g, (_, grp) =>
    grp.split(/\s*[,，、]\s*/).map(n => `<a class="cite" data-n="${n}">${n}</a>`).join(''));
  return s;
}
function splitRow(line) {
  let t = line.trim();
  if (t.startsWith('|')) t = t.slice(1);
  if (t.endsWith('|')) t = t.slice(0, -1);
  return t.split(/(?<!\\)\|/).map(c => c.trim().replace(/\\\|/g, '|'));
}
const NUM_CELL = /^[-+(（]?[\d,.]+%?[)）]?$/;
function md(src) {
  const lines = esc(src || '').split('\n');
  const out = [];
  let i = 0;
  const isBlockStart = l => /^(#{1,6}\s|&gt;|```|\s*[-*+]\s+|\s*\d+[.)、]\s+)/.test(l) || /^\s*\|.*\|\s*$/.test(l);
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }
    if (/^```/.test(line)) {
      const buf = [];
      i++;
      while (i < lines.length && !/^```/.test(lines[i])) buf.push(lines[i++]);
      i++;
      out.push(`<pre><code>${buf.join('\n')}</code></pre>`);
      continue;
    }
    if (/^\s*\|.*\|\s*$/.test(line) && i + 1 < lines.length && /^\s*\|?\s*:?-{2,}/.test(lines[i + 1])) {
      const head = splitRow(line);
      i += 2;
      const rows = [];
      while (i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i])) rows.push(splitRow(lines[i++]));
      out.push('<table><thead><tr>' + head.map(h => `<th>${inlineMd(h)}</th>`).join('') + '</tr></thead><tbody>' +
        rows.map(r => '<tr>' + r.map(c => `<td${NUM_CELL.test(c) ? ' class="num"' : ''}>${inlineMd(c)}</td>`).join('') + '</tr>').join('') +
        '</tbody></table>');
      continue;
    }
    let m = line.match(/^(#{1,6})\s+(.*)$/);
    if (m) {
      out.push(`<h${m[1].length}>${inlineMd(m[2])}</h${m[1].length}>`);
      i++;
      continue;
    }
    if (/^-{3,}\s*$/.test(line)) { out.push('<hr>'); i++; continue; }
    if (/^&gt;/.test(line)) {
      const buf = [];
      while (i < lines.length && /^&gt;/.test(lines[i])) buf.push(lines[i++].replace(/^&gt;\s?/, ''));
      out.push(`<blockquote>${md(buf.join('\n').replace(/&gt;/g, '>').replace(/&lt;/g, '<').replace(/&quot;/g, '"')
        .replace(/&#39;/g, "'").replace(/&amp;/g, '&'))}</blockquote>`);
      continue;
    }
    m = line.match(/^(\s*)([-*+]|\d+[.)、])\s+/);
    if (m) {
      const ordered = /\d/.test(m[2]);
      const items = [];
      while (i < lines.length) {
        const mm = lines[i].match(/^(\s*)([-*+]|\d+[.)、])\s+(.*)$/);
        if (mm && /\d/.test(mm[2]) === ordered) {
          items.push({ indent: mm[1].length, text: mm[3] });
          i++;
        } else if (lines[i].trim() && /^\s{2,}/.test(lines[i]) && items.length) {
          items[items.length - 1].text += ' ' + lines[i].trim();
          i++;
        } else break;
      }
      const tag = ordered ? 'ol' : 'ul';
      out.push(`<${tag}>` + items.map(it =>
        `<li${it.indent >= 2 ? ` style="margin-left:${Math.min(it.indent, 8) * 6}px"` : ''}>${inlineMd(it.text)}</li>`).join('') + `</${tag}>`);
      continue;
    }
    const buf = [line];
    i++;
    while (i < lines.length && lines[i].trim() && !isBlockStart(lines[i])) buf.push(lines[i++]);
    out.push(`<p>${buf.map(inlineMd).join('<br>')}</p>`);
  }
  return out.join('');
}

// ---------------- 顶栏状态 ----------------
async function loadHealth() {
  try {
    const h = await api('/api/health');
    state.health = h;
    const parts = [];
    if (h.offline) parts.push('<span class="badge warn" title="未配置问答模型 API Key：使用哈希向量、词法重排与摘录式回答">离线模式</span>');
    else parts.push(`<span class="badge ok" title="问答：${esc(h.models.chat)}；扫描件/图片：${esc(h.models.vision || '本地 OCR')}；向量：${esc(h.models.embedding)}；重排：${esc(h.models.rerank)}">模型 ${esc(h.models.chat)}</span>`);
    const vecLabel = h.vector_mode === 'standalone' ? 'Milvus Standalone'
      : (h.vector_mode === 'lite' ? 'Milvus Lite' : h.vector_backend);
    const vecTip = `向量数 ${h.vector_count}${h.vector_kb_partitioned ? ' · 已启用 kb_id 分区过滤' : ''}${h.bm25_backend ? ` · 关键词索引 ${h.bm25_backend}` : ''}`;
    parts.push(`<span class="badge${h.vector_mode === 'standalone' ? ' ok' : ''}" title="${esc(vecTip)}">向量库 ${esc(vecLabel)}</span>`);
    parts.push(`<span class="badge">切片 ${h.chunk_count}</span>`);
    if (h.mineru_enabled) parts.push('<span class="badge brand">MinerU</span>');
    if (h.reindex && h.reindex.running) {
      parts.push(`<span class="badge brand">重建索引 ${h.reindex.done}/${h.reindex.total}</span>`);
      setTimeout(loadHealth, 2000);
    } else if (h.needs_reindex) {
      parts.push('<span class="badge danger" title="向量模型与已建索引不一致，检索结果可能失真">需重建向量索引</span>' +
        '<button type="button" class="btn small" id="reindexBtn">重建</button>');
    }
    if (h.reindex && h.reindex.error) parts.push(`<span class="badge danger" title="${esc(h.reindex.error)}">重建失败</span>`);
    $('#health').innerHTML = parts.join('');
    const btn = $('#reindexBtn');
    if (btn) btn.onclick = async () => {
      if (!await confirmBox('重建向量索引？', '将使用当前向量模型重建全部切片的向量索引，期间检索结果可能不完整。', { okText: '开始重建' })) return;
      await api('/api/admin/reindex', { method: 'POST' });
      toast('已开始重建向量索引');
      setTimeout(loadHealth, 800);
    };
  } catch (e) {
    $('#health').innerHTML = `<span class="badge danger">服务不可用：${esc(e.message)}</span>`;
  }
}

// ---------------- 图标、菜单与弹窗 ----------------
const ICON_PATHS = {
  search: '<circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  upload: '<path d="M12 16V4m0 0L7 9m5-5l5 5M4 16v3a1 1 0 001 1h14a1 1 0 001-1v-3"/>',
  download: '<path d="M12 4v12m0 0l-5-5m5 5l5-5M4 20h16"/>',
  more: '<circle cx="5" cy="12" r="1.3" fill="currentColor"/><circle cx="12" cy="12" r="1.3" fill="currentColor"/><circle cx="19" cy="12" r="1.3" fill="currentColor"/>',
  chat: '<path d="M4 5h16v11H10l-5 4v-4H4z"/>',
  doc: '<path d="M7 3h7l5 5v13H7z"/><path d="M14 3v5h5M10 13h6M10 17h6"/>',
  layers: '<path d="M12 3l9 5-9 5-9-5 9-5z"/><path d="M3 12l9 5 9-5M3 16l9 5 9-5"/>',
  chart: '<path d="M4 20V10M10 20V4M16 20v-7M21 20H3"/>',
  pages: '<rect x="5" y="3" width="11" height="15" rx="1"/><path d="M8 21h11V7"/>',
  disk: '<ellipse cx="12" cy="6" rx="8" ry="3"/><path d="M4 6v12c0 1.7 3.6 3 8 3s8-1.3 8-3V6M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>',
  edit: '<path d="M4 20h4L19 9l-4-4L4 16z"/><path d="M13 7l4 4"/>',
  trash: '<path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13M10 11v6M14 11v6"/>',
  refresh: '<path d="M20 11a8 8 0 10-2.3 5.7"/><path d="M20 4v7h-7"/>',
  move: '<path d="M3 6h6l2 2h10v11H3z"/><path d="M10 13.5h6m0 0l-2-2m2 2l-2 2"/>',
  folder: '<path d="M3 6h6l2 2h10v11H3z"/>',
  eye: '<path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>',
  target: '<circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="3"/>',
  power: '<path d="M12 3v9"/><path d="M6.3 7a8 8 0 1011.4 0"/>',
  undo: '<path d="M9 14L4 9l5-5"/><path d="M4 9h11a5 5 0 010 10h-3"/>',
  sliders: '<path d="M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3M1 14h6M9 8h6M17 16h6"/>',
  check: '<path d="M20 6L9 17l-5-5"/>',
  alert: '<path d="M10.3 3.9L1.8 18a2 2 0 001.7 3h17a2 2 0 001.7-3L13.7 3.9a2 2 0 00-3.4 0z"/><path d="M12 9v4M12 17h.01"/>',
  save: '<path d="M19 21H5a2 2 0 01-2-2V5a2 2 0 012-2h11l5 5v11a2 2 0 01-2 2z"/><path d="M17 21v-8H7v8M7 3v5h8"/>',
  columns: '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M12 4v16"/>',
  sparkles: '<path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9L12 3z"/><path d="M19 16l.9 2.1L22 19l-2.1.9L19 22l-.9-2.1L16 19l2.1-.9L19 16z"/>',
  play: '<polygon points="6 4 20 12 6 20 6 4"/>',
  help: '<circle cx="12" cy="12" r="9"/><path d="M9.5 9.5a2.5 2.5 0 014.5 1.5c0 1.5-2 2-2 3M12 17.5h.01"/>',
};
function icon(name, size = 16) {
  return `<svg viewBox="0 0 24 24" width="${size}" height="${size}" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICON_PATHS[name] || ''}</svg>`;
}
const ICON = Object.fromEntries(Object.keys(ICON_PATHS).map(k => [k, icon(k)]));

// 轮询会频繁重绘；内容没变就不动 DOM，避免打断悬停、选中和下拉框。
function setHtml(el, html) {
  if (el._html !== html) {
    el.innerHTML = html;
    el._html = html;
  }
}

function openMenu(anchor, items) {
  const list = items.filter(Boolean);
  const menu = $('#rowMenu');
  // disabled 的项照常列出、变灰不可点，hint 写在右侧说明原因
  menu.innerHTML = list.map((it, i) => it === '-' ? '<hr>'
    : `<button type="button" role="menuitem" data-i="${i}" class="${it.danger ? 'danger' : ''}" ${it.disabled ? 'disabled' : ''}>${it.icon ? ICON[it.icon] : ''}<span>${esc(it.label)}</span>${it.hint ? `<em>${esc(it.hint)}</em>` : ''}</button>`).join('');
  menu.classList.remove('hidden');
  document.body.classList.add('menu-open');
  const r = anchor.getBoundingClientRect();
  const w = menu.offsetWidth;
  const h = menu.offsetHeight;
  menu.style.left = `${Math.max(8, Math.min(window.innerWidth - w - 8, r.right - w))}px`;
  menu.style.top = `${r.bottom + h + 8 > window.innerHeight ? Math.max(8, r.top - h - 4) : r.bottom + 4}px`;
  menu.onclick = e => {
    const btn = e.target.closest('button');
    if (!btn || btn.disabled) return;
    closeMenu();
    Promise.resolve(list[Number(btn.dataset.i)].run()).catch(err => toast(`操作失败：${err.message}`, 'error'));
  };
}
function closeMenu() {
  $('#rowMenu').classList.add('hidden');
  document.body.classList.remove('menu-open');
}

// 统一的模态框：onOk 抛错时在框内显示错误并保持打开；返回 onOk 的结果，取消返回 false。
function openDialog({ title, html = '', okText = '确定', cancelText = '取消', danger = false, wide = false, onOk }) {
  const dlg = $('#dlg');
  if (dlg.open) dlg.close();
  dlg.classList.toggle('wide', wide);
  $('#dlgTitle').textContent = title;
  const body = $('#dlgBody');
  body.innerHTML = html;
  body.onchange = body.oninput = body.onclick = null;
  $('#dlgErr').textContent = '';
  $('#dlgCancel').textContent = cancelText;
  const ok = $('#dlgOk');
  ok.textContent = okText;
  ok.className = `btn ${danger ? 'danger-solid' : 'primary'}`;
  ok.disabled = false;
  return new Promise(resolve => {
    const finish = value => {
      if (dlg.open) dlg.close();
      resolve(value);
    };
    $('#dlgForm').onsubmit = async e => {
      e.preventDefault();
      ok.disabled = true;
      try {
        const value = onOk ? await onOk($('#dlgBody')) : true;
        finish(value ?? true);
      } catch (err) {
        $('#dlgErr').textContent = err.message;
      } finally {
        ok.disabled = false;
      }
    };
    $('#dlgCancel').onclick = () => finish(false);
    dlg.oncancel = e => { e.preventDefault(); finish(false); };
    dlg.showModal();
    const first = $('input, textarea, select', $('#dlgBody'));
    (first || ok).focus();
    if (first && first.select) first.select();
  });
}
function confirmBox(title, message, opts = {}) {
  return openDialog({ title, html: `<p class="dlg-msg">${esc(message)}</p>`, ...opts });
}

function fmtTime(iso) {
  const d = new Date(iso);
  if (!iso || Number.isNaN(d.getTime())) return iso || '';
  const pad = n => String(n).padStart(2, '0');
  const year = d.getFullYear() === new Date().getFullYear() ? '' : `${d.getFullYear()}-`;
  return `${year}${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}
function fmtAgo(iso) {
  const t = new Date(iso).getTime();
  if (!iso || Number.isNaN(t)) return '';
  const m = Math.floor((Date.now() - t) / 60000);
  if (m < 1) return '刚刚';
  if (m < 60) return `${m} 分钟前`;
  if (m < 1440) return `${Math.floor(m / 60)} 小时前`;
  if (m < 43200) return `${Math.floor(m / 1440)} 天前`;
  return fmtTime(iso);
}

// ---------------- 路由 ----------------
// #chat ｜ #kb（总览）｜ #kb/<知识库>[/retrieve|settings] ｜ #kb/<知识库>/doc/<文档> ｜ #rules[/preview|logs|strategies]
const KB_TABS = ['docs', 'retrieve', 'settings'];
const RULE_TABS = ['list', 'preview', 'logs', 'strategies'];
function parseRoute() {
  const parts = location.hash.replace(/^#/, '').split('/').filter(Boolean).map(decodeURIComponent);
  if (parts[0] === 'rules') return { view: 'rules', tab: RULE_TABS.includes(parts[1]) ? parts[1] : 'list' };
  if (parts[0] !== 'kb') return { view: 'chat' };
  if (!parts[1]) return { view: 'kb' };
  if (parts[2] === 'doc' && parts[3]) return { view: 'kb', kbId: parts[1], docId: parts[3] };
  return { view: 'kb', kbId: parts[1], tab: KB_TABS.includes(parts[2]) ? parts[2] : 'docs' };
}
function kbHash(kbId, tab) { return `#kb/${encodeURIComponent(kbId)}${tab && tab !== 'docs' ? `/${tab}` : ''}`; }
function docHash(kbId, docId) { return `#kb/${encodeURIComponent(kbId)}/doc/${encodeURIComponent(docId)}`; }
function go(hash) {
  if (location.hash === hash) applyRoute();
  else location.hash = hash;
}
function showView(view) {
  state.view = view;
  $$('#tabs button').forEach(b => b.classList.toggle('active', b.dataset.view === view));
  $('#view-chat').classList.toggle('hidden', view !== 'chat');
  $('#view-kb').classList.toggle('hidden', view !== 'kb');
  $('#view-rules').classList.toggle('hidden', view !== 'rules');
}
function showKbPage(name) {
  state.kbPage = name;
  $('#kbHome').classList.toggle('hidden', name !== 'home');
  $('#kbDetail').classList.toggle('hidden', name !== 'detail');
  $('#docPage').classList.toggle('hidden', name !== 'doc');
}

let routeSeq = 0;
async function applyRoute() {
  const r = parseRoute();
  const seq = ++routeSeq;
  closeMenu();
  showView(r.view);
  if (r.view === 'chat') {
    loadChatDocs();
    return;
  }
  if (r.view === 'rules') {
    showRules(r.tab);
    return;
  }
  if (!r.kbId) {
    showKbPage('home');
    renderKbHome();
    loadKbs();
    return;
  }
  if (!state.kbs.some(k => k.id === r.kbId)) {
    await loadKbs();
    if (seq !== routeSeq) return;
    if (!state.kbs.some(k => k.id === r.kbId)) {
      toast('知识库不存在或已被删除', 'error');
      go('#kb');
      return;
    }
  }
  if (state.viewKbId !== r.kbId) enterKb(r.kbId);
  if (r.docId) {
    if (!state.docMap[r.docId]) {
      await loadDocs();
      if (seq !== routeSeq) return;
    }
    const d = state.docMap[r.docId];
    if (!d) {
      toast('文档不存在或已被删除', 'error');
      go(kbHash(r.kbId));
      return;
    }
    const opts = state.pendingDoc && state.pendingDoc.id === r.docId ? state.pendingDoc : null;
    state.pendingDoc = null;
    if (state.currentDoc !== r.docId || opts) {
      state.currentDoc = r.docId;
      state.docTab = (opts && opts.tab) || (d.has_preview ? 'preview' : 'blocks');
      state.page = (opts && opts.page) || 1;
      state.focusBlock = (opts && opts.block) || null;
      state.blockFilter = 'all';
    }
    showKbPage('doc');
    renderDocPage();
    $('#view-kb').scrollTop = 0;
    return;
  }
  state.kbTab = r.tab;
  state.currentDoc = null;
  showKbPage('detail');
  renderKbDetail();
  loadDocs();
}

// ---------------- 知识库：数据 ----------------
function viewKb() { return state.kbs.find(k => k.id === state.viewKbId) || null; }
function chatKb() { return state.kbs.find(k => k.id === state.kbId) || null; }

async function loadKbs() {
  clearTimeout(state.kbTimer);
  let items;
  let def;
  try {
    ({ items, default_kb_id: def } = await api('/api/kbs'));
  } catch (e) {
    toast(`知识库加载失败：${e.message}`, 'error');
    return;
  }
  state.kbs = items;
  const pick = [state.kbId, localStorage.getItem(KB_KEY), def].find(id => id && items.some(k => k.id === id))
    || (items[0] && items[0].id) || null;
  renderKbChrome();
  // 首次加载，或问答使用的知识库已被删除：切到可用的知识库并开始新对话。
  if (pick !== state.kbId) setChatKb(pick);
  if (state.view === 'kb' && state.kbPage === 'home' && items.some(k => k.active_count)) {
    state.kbTimer = setTimeout(loadKbs, 3000);
  }
}

function renderKbChrome() {
  $('#kbCount').textContent = state.kbs.length || '';
  renderChatKbSelect();
  if (state.view !== 'kb') return;
  if (state.kbPage === 'home') renderKbHome();
  else if (state.kbPage === 'detail') renderKbHeader();
  else if (state.kbPage === 'doc') renderCrumbs();
}

function renderChatKbSelect() {
  const select = $('#chatKb');
  setHtml(select, state.kbs.map(k => `<option value="${k.id}">${esc(k.name)}（${k.doc_count || 0}）</option>`).join(''));
  if (state.kbId) select.value = state.kbId;
  const kb = chatKb();
  const now = $('.empty-chat .kb-now');
  if (now && kb) now.innerHTML = `当前知识库：<b>${esc(kb.name)}</b>（${kb.doc_count || 0} 个文档）`;
}

function setChatKb(id) {
  if (!id || id === state.kbId) return;
  state.kbId = id;
  localStorage.setItem(KB_KEY, id);
  state.scope.clear();
  state.chatDocs = [];
  state.chatDocsLoaded = false;
  renderChatKbSelect();
  renderScopeButton();
  newChat();
  loadChatDocs();
  if (state.view === 'kb') renderKbChrome();
}

// 跳到问答页：切换到指定知识库；带文档时把检索范围限定为该文档并开始新对话。
function askIn(kbId, docId) {
  setChatKb(kbId);
  if (docId) {
    state.scope = new Set([docId]);
    newChat();
  }
  renderScopeButton();
  go('#chat');
  $('#question').focus();
}

async function loadChatDocs() {
  const kbId = state.kbId;
  if (!kbId) return;
  try {
    const { items } = await api(`/api/documents?kb_id=${encodeURIComponent(kbId)}`);
    if (kbId === state.kbId) setChatDocs(items);
  } catch { /* 顶栏会显示服务状态 */ }
}
function setChatDocs(items) {
  state.chatDocs = items.filter(d => d.status === 'done' && d.enabled);
  state.chatDocsLoaded = true;
  for (const d of items) state.docCache[d.id] = d;
  const usable = new Set(state.chatDocs.map(d => d.id));
  for (const id of [...state.scope]) if (!usable.has(id)) state.scope.delete(id);
  renderScopeButton();
}

function enterKb(id) {
  clearTimeout(state.pollTimer);
  state.viewKbId = id;
  state.docs = [];
  state.docMap = {};
  state.docsLoaded = false;
  state.selected.clear();
  state.currentDoc = null;
  state.docFilter = { q: '', status: 'all', type: '', sort: 'created' };
  state.retrieve = { result: null, loading: false, error: '' };
  $('#docSearch').value = '';
  $('#sortBy').value = 'created';
  $('#retrieveQuery').value = '';
  $('#uploadList').innerHTML = '';
}

// ---------------- 知识库：总览 ----------------
const KB_COLORS = [['#1172ed', '#0a52b8'], ['#20a86a', '#12805a'], ['#e67e22', '#c75f0c'], ['#8e44ad', '#6c2f8c'],
  ['#0aa5b5', '#087887'], ['#e5484d', '#b9353a']];
function kbAvatar(kb, cls = '') {
  let h = 0;
  for (const ch of kb.id) h = (h * 31 + ch.charCodeAt(0)) >>> 0;
  const [a, b] = KB_COLORS[h % KB_COLORS.length];
  return `<span class="kb-avatar ${cls}" style="background:linear-gradient(135deg,${a},${b})">${esc([...kb.name.trim()][0] || '库')}</span>`;
}

function renderKbHome() {
  const q = state.kbQuery.trim().toLowerCase();
  const list = state.kbs.filter(k => !q || `${k.name} ${k.description || ''}`.toLowerCase().includes(q));
  const cards = list.map(kb => {
    const updated = [kb.last_doc_at, kb.updated_at].filter(Boolean).sort().pop();
    const badges = [
      kb.id === state.kbId ? '<span class="badge brand" title="问答页当前使用的知识库">当前问答库</span>' : '',
      kb.active_count ? `<span class="badge brand"><span class="spinner"></span>解析中 ${kb.active_count}</span>` : '',
      kb.failed_count ? `<span class="badge danger">失败 ${kb.failed_count}</span>` : '',
    ].join('');
    return `<article class="kb-card" data-kb="${kb.id}" tabindex="0" role="link" aria-label="打开知识库 ${esc(kb.name)}">
      <div class="kb-card-top">${kbAvatar(kb)}
        <div class="kb-card-title"><b title="${esc(kb.name)}">${esc(kb.name)}</b><span>更新于 ${esc(fmtAgo(updated))}</span></div>
        <button type="button" class="icon-btn" data-kb-menu="${kb.id}" title="更多操作" aria-label="更多操作">${ICON.more}</button></div>
      <p class="kb-card-desc">${kb.description ? esc(kb.description) : '<span class="muted">暂无描述</span>'}</p>
      <div class="kb-card-stats">
        <div><b>${kb.doc_count || 0}</b><span>文档</span></div>
        <div><b>${kb.chunk_count || 0}</b><span>切片</span></div>
        <div><b>${fmtSize(kb.total_size) || '0 KB'}</b><span>大小</span></div></div>
      <div class="kb-card-foot">${badges}<button type="button" class="btn small" data-kb-chat="${kb.id}">${ICON.chat}去问答</button></div>
    </article>`;
  });
  if (!q) {
    cards.push(`<article class="kb-card new" data-new-kb tabindex="0" role="button">${icon('plus', 28)}
      <b>新建知识库</b><span>为新的项目、公司或主题单独建库</span></article>`);
  }
  setHtml($('#kbGrid'), cards.join('') || `<div class="empty" style="grid-column:1/-1"><b>没有匹配“${esc(state.kbQuery.trim())}”的知识库</b>
    <button type="button" class="btn" data-clear-kb-search>清除搜索</button></div>`);
}

function openKbMenu(anchor, kb) {
  openMenu(anchor, [
    { icon: 'doc', label: '管理文档', run: () => go(kbHash(kb.id)) },
    { icon: 'target', label: '召回测试', run: () => go(kbHash(kb.id, 'retrieve')) },
    { icon: 'chat', label: '去问答', run: () => askIn(kb.id) },
    '-',
    { icon: 'edit', label: '编辑名称与描述', run: () => kbFormDialog(kb) },
    { icon: 'trash', label: '删除知识库', danger: true, run: () => deleteKb(kb) },
  ]);
}

async function kbFormDialog(kb) {
  const saved = await openDialog({
    title: kb ? '编辑知识库' : '新建知识库',
    okText: kb ? '保存' : '创建',
    html: `<label>名称<input name="name" maxlength="60" required value="${esc(kb ? kb.name : '')}" placeholder="例如：2025 年报合集、半导体行业研究"></label>
      <label>描述（可选）<textarea name="description" rows="3" maxlength="500" placeholder="用途、收录的文档范围等">${esc(kb ? kb.description || '' : '')}</textarea></label>`,
    onOk: body => {
      const name = $('[name=name]', body).value.trim();
      if (!name) throw new Error('名称不能为空');
      const json = { name, description: $('[name=description]', body).value.trim() };
      return kb ? api(`/api/kbs/${kb.id}`, { method: 'PATCH', json }) : api('/api/kbs', { method: 'POST', json });
    },
  });
  if (!saved) return;
  toast(kb ? '知识库已更新' : `已创建知识库“${saved.name}”，可以开始上传文档`);
  await loadKbs();
  if (!kb) go(kbHash(saved.id));
}

async function deleteKb(kb) {
  const last = state.kbs.length === 1 ? '<br>这是最后一个知识库，删除后会自动创建一个空的“默认知识库”。' : '';
  const res = await openDialog({
    title: `删除知识库“${kb.name}”？`,
    danger: true,
    okText: '删除',
    html: `<p class="dlg-msg">将同时删除其中 <b>${kb.doc_count || 0}</b> 个文档及其切片、向量，以及该知识库下的
      <b>${kb.session_count || 0}</b> 个对话，不可恢复。${last}</p>`,
    onOk: () => api(`/api/kbs/${kb.id}`, { method: 'DELETE' }),
  });
  if (!res) return;
  toast(res.background
    ? `已删除知识库“${kb.name}”，${res.deleted_documents} 个文档的索引和文件正在后台清理，不影响继续使用`
    : `已删除知识库“${kb.name}”${res.deleted_documents ? `（${res.deleted_documents} 个文档）` : ''}`);
  if (state.viewKbId === kb.id) {
    clearTimeout(state.pollTimer);
    state.viewKbId = null;
  }
  await loadKbs();
  loadHealth();
  if (parseRoute().kbId === kb.id) go('#kb');
}

// ---------------- 知识库：详情 ----------------
function renderKbDetail() {
  renderKbHeader();
  $$('#kbTabs button').forEach(b => b.classList.toggle('active', b.dataset.kbtab === state.kbTab));
  for (const t of KB_TABS) $(`#kbPanel-${t}`).classList.toggle('hidden', t !== state.kbTab);
  if (state.kbTab === 'docs') renderDocs();
  else if (state.kbTab === 'retrieve') renderRetrieve();
  else renderSettings();
}

function renderKbHeader() {
  const kb = viewKb();
  if (!kb) return;
  $('#crumbKb').textContent = kb.name;
  setHtml($('#kbHero'), `${kbAvatar(kb, 'lg')}
    <div class="kb-hero-main"><h2><span title="${esc(kb.name)}">${esc(kb.name)}</span>${kb.id === state.kbId ? '<span class="badge brand" title="问答页当前使用的知识库">当前问答库</span>' : ''}</h2>
      <p>${kb.description ? esc(kb.description) : '<span class="muted">暂无描述，可在“设置”中补充</span>'}</p>
      <small>创建于 ${esc(fmtTime(kb.created_at))}</small></div>
    <div class="kb-hero-actions"><button type="button" class="btn" data-hero="chat">${ICON.chat}去问答</button>
      <button type="button" class="btn" data-hero="upload-dir">${ICON.folder}上传文件夹</button>
      <button type="button" class="btn primary" data-hero="upload">${ICON.upload}上传文档</button></div>`);
  const sub = [kb.active_count ? `解析中 ${kb.active_count}` : '', kb.failed_count ? `失败 ${kb.failed_count}` : '',
    kb.disabled_count ? `停用 ${kb.disabled_count}` : ''].filter(Boolean).join(' · ');
  const tiles = [
    ['doc', kb.doc_count || 0, `文档${sub ? `（${sub}）` : ''}`],
    ['layers', kb.chunk_count || 0, '检索切片'],
    ['pages', kb.page_count || 0, '总页数'],
    ['disk', fmtSize(kb.total_size) || '0 KB', '原文大小'],
    ['chat', kb.session_count || 0, '历史对话'],
  ];
  setHtml($('#kbStats'), tiles.map(([ic, value, label]) => `<div class="stat"><span class="ico">${icon(ic, 18)}</span>
    <div><b>${esc(value)}</b><span title="${esc(label)}">${esc(label)}</span></div></div>`).join(''));
  $('#dropMask').textContent = `松开鼠标，上传到“${kb.name}”`;
}

function renderCrumbs() {
  const kb = viewKb();
  const d = state.docMap[state.currentDoc];
  const link = $('#crumbDocKb');
  link.textContent = kb ? kb.name : '';
  link.href = kbHash(state.viewKbId || '');
  $('#crumbDoc').textContent = d ? d.filename : '';
}

// ---------------- 文档列表 ----------------
function isActive(d) { return !['done', 'failed', 'cancelled'].includes(d.status); }
function statusBadge(d) {
  const [label, cls] = STATUS[d.status] || [d.status, ''];
  return `<span class="badge ${cls}">${esc(label)}</span>`;
}
function progressHtml(d) {
  if (!isActive(d)) return '';
  const pct = Math.round((d.progress || 0) * 100);
  return `<div class="progress"><div style="width:${pct}%"></div></div>
    <div class="progress-text"><span>${esc(d.message || '')}</span><span>${pct}%</span></div>`;
}
function kbStats(docs) {
  return {
    doc_count: docs.length,
    done_count: docs.filter(d => d.status === 'done').length,
    active_count: docs.filter(isActive).length,
    failed_count: docs.filter(d => d.status === 'failed').length,
    disabled_count: docs.filter(d => !d.enabled).length,
    total_size: docs.reduce((n, d) => n + (d.size || 0), 0),
    page_count: docs.reduce((n, d) => n + (d.page_count || 0), 0),
  };
}

const STATUS_FILTERS = [['all', '全部'], ['done', '已完成'], ['active', '处理中'], ['failed', '失败'], ['disabled', '已停用']];
function docMatches(d, key) {
  if (key === 'done') return d.status === 'done';
  if (key === 'active') return isActive(d);
  if (key === 'failed') return d.status === 'failed' || d.status === 'cancelled';
  if (key === 'disabled') return !d.enabled;
  return true;
}
function visibleDocs() {
  const f = state.docFilter;
  const q = f.q.trim().toLowerCase();
  const list = state.docs.filter(d => docMatches(d, f.status) && (!f.type || (d.doc_type || 'other') === f.type)
    && (!q || [d.filename, d.rel_path, d.company, d.short_name, d.stock_code].some(v => (v || '').toLowerCase().includes(q))));
  const fullName = d => (d.rel_path ? `${d.rel_path}/` : '') + d.filename;
  if (f.sort === 'name') list.sort((a, b) => fullName(a).localeCompare(fullName(b), 'zh-CN'));
  else if (f.sort === 'size') list.sort((a, b) => (b.size || 0) - (a.size || 0));
  else if (f.sort === 'chunks') list.sort((a, b) => ((b.stats || {}).chunks || 0) - ((a.stats || {}).chunks || 0));
  return list;
}

function docRow(d) {
  const st = d.stats || {};
  const ext = (d.ext || '').slice(1);
  const sub = [d.short_name || d.company, d.stock_code, periodLabel(d)].filter(Boolean).join(' · ');
  const mobile = [d.doc_type_label, st.chunks ? `${st.chunks} 切片` : '', fmtSize(d.size)].filter(Boolean).join(' · ');
  const pct = Math.round((d.progress || 0) * 100);
  const status = isActive(d)
    ? `<div class="dt-progress"><div class="progress"><div style="width:${pct}%"></div></div><span>${esc(d.message || (STATUS[d.status] || [''])[0])} ${pct}%</span></div>`
    : `${statusBadge(d)}${d.status === 'failed' && d.error ? `<span class="dt-err" title="${esc(d.error)}">${esc(d.error.slice(0, 80))}</span>` : ''}`;
  const sel = state.selected.has(d.id);
  return `<div class="dt-row${sel ? ' selected' : ''}${d.enabled ? '' : ' off'}" data-id="${d.id}">
    <label class="ck"><input type="checkbox" data-ck="${d.id}"${sel ? ' checked' : ''} aria-label="选择 ${esc(d.filename)}"></label>
    <div class="dt-name"><span class="ext ${esc(ext)}">${esc(ext)}</span><div>
      <a class="fname" href="${docHash(d.kb_id, d.id)}" title="${esc(d.rel_path ? `${d.rel_path}/${d.filename}` : d.filename)}">${esc(d.filename)}</a>
      ${d.rel_path ? `<small class="dt-path" title="上传时所在文件夹：${esc(d.rel_path)}">${icon('folder', 12)}${esc(d.rel_path)}</small>` : ''}
      ${sub ? `<small>${esc(sub)}</small>` : ''}<small class="m-only">${esc(mobile)}</small></div></div>
    <div class="c-type">${d.doc_type_label ? `<span class="badge brand">${esc(d.doc_type_label)}</span>` : ''}</div>
    <div class="num c-pages">${d.page_count || '-'}</div>
    <div class="num c-chunks">${st.chunks ?? '-'}</div>
    <div class="num c-size">${fmtSize(d.size)}</div>
    <div class="c-status">${status}</div>
    <div class="c-enable"><label class="switch" title="${d.enabled ? '已启用：问答时会检索该文档' : '已停用：问答时不检索该文档'}">
      <input type="checkbox" data-enable="${d.id}"${d.enabled ? ' checked' : ''} aria-label="启用 ${esc(d.filename)}"><i></i></label></div>
    <div class="c-time" title="${esc(d.created_at || '')}">${esc(fmtTime(d.created_at))}</div>
    <div class="c-ops"><button type="button" class="icon-btn" data-menu="${d.id}" title="更多操作" aria-label="更多操作">${ICON.more}</button></div>
  </div>`;
}

function renderBatchBar() {
  const bar = $('#batchBar');
  const n = state.selected.size;
  bar.classList.toggle('hidden', !n);
  if (!n) return;
  setHtml(bar, `<b>已选 ${n} 个文档</b>
    <button type="button" class="btn small" data-batch="reparse">${ICON.refresh}重新解析</button>
    <button type="button" class="btn small" data-batch="enable">启用</button>
    <button type="button" class="btn small" data-batch="disable">停用</button>
    ${state.kbs.length > 1 ? `<button type="button" class="btn small" data-batch="move">${ICON.move}移动到…</button>` : ''}
    <button type="button" class="btn small danger" data-batch="delete">${ICON.trash}删除</button>
    <span class="spacer"></span><button type="button" class="link" data-batch="clear">取消选择</button>`);
}

// 勾选后只更新勾选状态和批量栏，不重建整个表格（避免滚动位置和连续勾选被重绘打断）。
function syncSelectionDom() {
  $$('#docTable [data-ck]').forEach(cb => {
    cb.checked = state.selected.has(cb.dataset.ck);
    cb.closest('.dt-row').classList.toggle('selected', cb.checked);
  });
  const list = visibleDocs();
  const nSel = list.filter(d => state.selected.has(d.id)).length;
  const all = $('#ckAll');
  if (all) {
    all.checked = list.length > 0 && nSel === list.length;
    all.indeterminate = nSel > 0 && nSel < list.length;
  }
  renderBatchBar();
}

function renderDocs() {
  const kb = viewKb();
  if (!kb) return;
  const f = state.docFilter;
  const counts = Object.fromEntries(STATUS_FILTERS.map(([k]) => [k, state.docs.filter(d => docMatches(d, k)).length]));
  setHtml($('#statusFilter'), STATUS_FILTERS.filter(([k]) => k === 'all' || counts[k] || f.status === k)
    .map(([k, label]) => `<button type="button" data-status="${k}" class="${f.status === k ? 'active' : ''}">${label}<em>${counts[k]}</em></button>`).join(''));
  const types = new Map();
  for (const d of state.docs) types.set(d.doc_type || 'other', d.doc_type_label || '其他文档');
  if (f.type && !types.has(f.type)) f.type = '';
  const typeSel = $('#typeFilter');
  setHtml(typeSel, '<option value="">全部类型</option>' + [...types].map(([k, label]) => `<option value="${esc(k)}">${esc(label)}</option>`).join(''));
  typeSel.value = f.type;
  renderBatchBar();

  const table = $('#docTable');
  const foot = $('#docFoot');
  const list = state.docsLoaded ? visibleDocs() : [];
  table.classList.toggle('plain', !list.length);
  foot.textContent = '';
  if (!state.docsLoaded) {
    setHtml(table, '<div class="empty"><span class="spinner"></span>加载中…</div>');
    return;
  }
  if (!state.docs.length) {
    setHtml(table, `<div class="empty drop" data-pick role="button" tabindex="0"><span class="ico">${icon('upload', 26)}</span>
      <b>把文件或文件夹拖到这里，或点击选择文件</b>
      <span>支持 PDF（含扫描件）、Word、Excel、PPT、图片、TXT / Markdown / CSV / HTML，可一次选择多个</span>
      <span>也可以<button type="button" class="link" data-pick-dir>选择整个文件夹</button>，会包含子文件夹，自动跳过不支持的文件</span>
      <span class="muted">上传后自动解析版面、表格和图片</span></div>`);
    return;
  }
  if (!list.length) {
    setHtml(table, `<div class="empty"><b>没有符合条件的文档</b><span>换个关键词，或清除筛选条件</span>
      <button type="button" class="btn" data-clear-filter>清除筛选</button></div>`);
    return;
  }
  const nSel = list.filter(d => state.selected.has(d.id)).length;
  setHtml(table, `<div class="dt-row dt-head"><label class="ck"><input type="checkbox" id="ckAll" aria-label="全选当前列表"></label>
    <div class="dt-name">文档</div><div class="c-type">类型</div><div class="num c-pages">页数</div><div class="num c-chunks">切片</div>
    <div class="num c-size">大小</div><div class="c-status">状态</div><div class="c-enable">启用</div>
    <div class="c-time">上传时间</div><div class="c-ops"></div></div>${list.map(docRow).join('')}`);
  const all = $('#ckAll');
  all.checked = nSel === list.length;
  all.indeterminate = nSel > 0 && nSel < list.length;
  foot.textContent = list.length === state.docs.length ? `共 ${list.length} 个文档` : `筛选出 ${list.length} 个，共 ${state.docs.length} 个文档`;
}

function clearDocFilter() {
  state.docFilter = { ...state.docFilter, q: '', status: 'all', type: '' };
  $('#docSearch').value = '';
  renderDocs();
}

function openDocMenu(anchor, d) {
  if (!d) return;
  openMenu(anchor, [
    { icon: 'eye', label: '查看解析结果', run: () => go(docHash(d.kb_id, d.id)) },
    d.status === 'done' && d.enabled && { icon: 'chat', label: '针对此文档提问', run: () => askIn(d.kb_id, d.id) },
    { icon: 'download', label: '下载原文', run: () => { window.open(withToken(`/api/documents/${d.id}/file`), '_blank', 'noopener'); } },
    '-',
    { icon: 'edit', label: '重命名', run: () => renameDoc(d) },
    state.kbs.length > 1 && { icon: 'move', label: '移动到其他知识库', run: () => moveDocs([d.id]) },
    { icon: 'power', label: d.enabled ? '停用（不参与检索）' : '启用（参与检索）', run: () => setDocsEnabled([d.id], !d.enabled) },
    { icon: 'refresh', label: '重新解析', run: () => reparseDocs([d.id]) },
    '-',
    { icon: 'trash', label: '删除', danger: true, run: () => deleteDocs([d.id]) },
  ]);
}

async function loadDocs() {
  clearTimeout(state.pollTimer);
  const kbId = state.viewKbId;
  if (!kbId) return;
  let items;
  try {
    ({ items } = await api(`/api/documents?kb_id=${encodeURIComponent(kbId)}`));
  } catch (e) {
    if (kbId === state.viewKbId) state.pollTimer = setTimeout(loadDocs, 5000);
    return;
  }
  // 请求期间切换了知识库：丢弃过期结果。
  if (kbId !== state.viewKbId) return;
  const prev = state.docMap;
  state.docs = items;
  state.docMap = Object.fromEntries(items.map(d => [d.id, d]));
  state.docsLoaded = true;
  for (const d of items) state.docCache[d.id] = d;
  for (const id of [...state.selected]) if (!state.docMap[id]) state.selected.delete(id);
  if (kbId === state.kbId) setChatDocs(items);
  const kb = viewKb();
  if (kb) Object.assign(kb, kbStats(items));
  if (items.some(d => prev[d.id] && isActive(prev[d.id]) && !isActive(d))) {
    loadKbs();
    loadHealth();
  }
  if (state.view === 'kb' && state.kbPage === 'detail') {
    renderKbHeader();
    if (state.kbTab === 'docs') renderDocs();
  } else if (state.view === 'kb' && state.kbPage === 'doc') {
    const cur = state.docMap[state.currentDoc];
    const old = prev[state.currentDoc];
    if (!cur) go(kbHash(kbId));
    else if (!old || old.status !== cur.status || old.filename !== cur.filename || old.enabled !== cur.enabled) renderDocPage();
    else if (isActive(cur)) renderDetailProgress(cur);
  }
  if (items.some(isActive)) state.pollTimer = setTimeout(loadDocs, 1500);
}

function refreshAfterDocs() {
  $('#docTable')._html = null;
  loadKbs();
  loadHealth();
  return loadDocs();
}
function batchToast(res, verb) {
  if (res.failed.length) {
    const f = res.failed[0];
    toast(`${verb}：成功 ${res.done.length} 个，失败 ${res.failed.length} 个（${f.filename || f.id}：${f.error}）`, 'error');
  } else if (res.background) toast(`已${verb} ${res.done.length} 个文档，索引和文件正在后台清理，不影响继续使用`);
  else toast(`已${verb} ${res.done.length} 个文档`);
}
function batchApi(ids, action, extra = {}) {
  return api('/api/documents/batch', { method: 'POST', json: { ids, action, ...extra } });
}
function docNames(ids) {
  const names = ids.map(id => state.docMap[id]).filter(Boolean).map(d => `《${d.filename}》`);
  return names.slice(0, 3).join('、') + (names.length > 3 ? ` 等 ${names.length} 个文档` : '');
}
// 当前打开的文档被删除或移走后，回到所在知识库的文档列表。
function leaveDocPageIf(ids) {
  if (state.kbPage === 'doc' && ids.includes(state.currentDoc)) go(kbHash(state.viewKbId));
}

async function renameDoc(d) {
  const ext = d.ext || '';
  const base = ext && d.filename.toLowerCase().endsWith(ext) ? d.filename.slice(0, -ext.length) : d.filename;
  const saved = await openDialog({
    title: '重命名文档',
    okText: '保存',
    html: `<label>文件名<div class="input-affix"><input name="filename" maxlength="180" required value="${esc(base)}"><span>${esc(ext)}</span></div></label>`,
    onOk: body => {
      const name = $('[name=filename]', body).value.trim();
      if (!name) throw new Error('文件名不能为空');
      return api(`/api/documents/${d.id}`, { method: 'PATCH', json: { filename: name + ext } });
    },
  });
  if (!saved) return;
  toast('已重命名');
  await refreshAfterDocs();
}

async function retypeDoc(d) {
  const types = (state.health && state.health.doc_types) || [];
  const how = d.type_source === 'manual' ? '这是人工指定的类型。'
    : `系统${d.type_source === 'model' ? '请模型' : '按关键词'}判断为「${d.doc_type_label}」${d.type_reason ? `，依据：${d.type_reason}` : ''}。`;
  const saved = await openDialog({
    title: '修改文件类型',
    okText: '保存并重新切片',
    html: `<p class="dlg-msg hint">${esc(how)}</p>
      <label>文件类型<select name="doc_type">
        ${d.type_source === 'manual' ? '<option value="auto">撤销人工指定，重新自动识别</option>' : ''}
        ${types.map(t => `<option value="${esc(t.key)}" ${t.key === d.doc_type ? 'selected' : ''}>${esc(t.label)}</option>`).join('')}
      </select></label>
      <p class="dlg-msg hint">保存后，这份文件按新类型对应的切片规则重新切片，不重新解析原文。以后重新解析这份文件，也会保留你指定的类型。</p>`,
    onOk: body => {
      const value = $('[name=doc_type]', body).value;
      if (value === d.doc_type && d.type_source === 'manual') return true;
      return api(`/api/documents/${d.id}`, { method: 'PATCH', json: { doc_type: value } });
    },
  });
  if (!saved || saved === true) return;
  toast(saved.type_source === 'pending' ? '正在重新识别类型并重新切片' : `已改为「${saved.doc_type_label}」，正在重新切片`);
  await refreshAfterDocs();
}

async function moveDocs(ids) {
  const others = state.kbs.filter(k => k.id !== state.viewKbId);
  if (!others.length) {
    toast('没有其他知识库，请先新建一个', 'error');
    return;
  }
  const res = await openDialog({
    title: ids.length === 1 ? '移动文档' : `移动 ${ids.length} 个文档`,
    okText: '移动',
    html: `<p class="dlg-msg">${esc(docNames(ids))}</p>
      <label>目标知识库<select name="kb">${others.map(k => `<option value="${k.id}">${esc(k.name)}（${k.doc_count || 0} 个文档）</option>`).join('')}</select></label>
      <p class="dlg-msg hint">解析结果和索引会一并移动，无需重新解析；目标知识库里已有相同文件的会跳过。</p>`,
    onOk: body => batchApi(ids, 'move', { kb_id: $('[name=kb]', body).value }),
  });
  if (!res) return;
  batchToast(res, '移动');
  for (const id of res.done) state.selected.delete(id);
  leaveDocPageIf(res.done);
  await refreshAfterDocs();
}

async function deleteDocs(ids) {
  const res = await openDialog({
    title: ids.length === 1 ? '删除文档？' : `删除 ${ids.length} 个文档？`,
    danger: true,
    okText: '删除',
    html: `<p class="dlg-msg">${esc(docNames(ids))}及其切片与向量将被删除，不可恢复。</p>`,
    onOk: () => batchApi(ids, 'delete'),
  });
  if (!res) return;
  batchToast(res, '删除');
  for (const id of res.done) {
    state.selected.delete(id);
    state.scope.delete(id);
    delete state.docCache[id];
  }
  leaveDocPageIf(res.done);
  await refreshAfterDocs();
}

async function reparseDocs(ids) {
  const res = await openDialog({
    title: ids.length === 1 ? '重新解析文档？' : `重新解析 ${ids.length} 个文档？`,
    okText: '重新解析',
    html: `<p class="dlg-msg">${esc(docNames(ids))}现有的切片会被新的解析结果替换，解析期间这些文档暂时无法检索。</p>`,
    onOk: () => batchApi(ids, 'reparse'),
  });
  if (!res) return;
  batchToast(res, '重新排队解析');
  for (const id of res.done) state.selected.delete(id);
  await refreshAfterDocs();
}

async function setDocsEnabled(ids, on) {
  try {
    const res = await batchApi(ids, on ? 'enable' : 'disable');
    if (ids.length > 1) for (const id of res.done) state.selected.delete(id);
    if (ids.length > 1 || res.failed.length) batchToast(res, on ? '启用' : '停用');
    else toast(on ? '已启用，问答时会检索该文档' : '已停用，问答时不再检索该文档');
  } catch (e) {
    toast(`操作失败：${e.message}`, 'error');
  }
  await refreshAfterDocs();
}

// ---------------- 上传 ----------------
// 文件夹上传：浏览器端先过滤和确认，再分批提交；服务端按内容去重、排队解析。
const UPLOAD_BATCH_FILES = 10;
const UPLOAD_BATCH_BYTES = 150 * 1024 * 1024;
const FILE_GROUPS = [
  ['PDF', ['.pdf']],
  ['Word', ['.docx', '.doc', '.wps', '.rtf', '.odt']],
  ['Excel', ['.xlsx', '.xlsm', '.xls', '.ods', '.et']],
  ['PPT', ['.pptx', '.ppt', '.odp', '.dps']],
  ['图片', ['.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp']],
  ['文本', ['.txt', '.md', '.markdown', '.csv']],
  ['网页', ['.html', '.htm']],
];
const IMAGE_EXTS = new Set(FILE_GROUPS[4][1]);
const SYSTEM_FILES = new Set(['.ds_store', 'thumbs.db', 'desktop.ini', 'icon\r']);

function extOf(name) {
  const i = name.lastIndexOf('.');
  return i > 0 ? name.slice(i).toLowerCase() : '';
}

function skipReason(item, types, limitMb) {
  const name = item.file.name;
  const lower = name.toLowerCase();
  const dirs = (item.path || '').split('/').slice(0, -1);
  if (lower.startsWith('~$') || lower.startsWith('.~') || lower.endsWith('~') || ['.tmp', '.temp', '.crdownload', '.part'].includes(extOf(lower))) return '临时文件';
  if (SYSTEM_FILES.has(lower) || name.startsWith('.') || dirs.some(d => d.startsWith('.') || d === '__MACOSX')) return '隐藏或系统文件';
  if (!types.has(extOf(name))) return '类型不支持';
  if (!item.file.size) return '空文件';
  if (item.file.size > limitMb * 1024 * 1024) return `超过 ${limitMb} MB 上限`;
  return '';
}

// 拖入的内容可能包含文件夹：用 webkitGetAsEntry 递归读取。必须在 drop 事件内同步取得 entry，否则会失效。
async function filesFromDrop(dt) {
  const entries = [...(dt.items || [])].filter(i => i.kind === 'file')
    .map(i => (i.webkitGetAsEntry ? i.webkitGetAsEntry() : null)).filter(Boolean);
  const plain = [...dt.files];
  if (!entries.length) return { items: plain.map(file => ({ file, path: file.name })), folders: [] };
  const items = [];
  const folders = [];
  const readAll = reader => new Promise((resolve, reject) => reader.readEntries(resolve, reject));
  const walk = async (entry, prefix) => {
    const path = prefix + entry.name;
    if (entry.isFile) {
      try {
        items.push({ file: await new Promise((resolve, reject) => entry.file(resolve, reject)), path });
      } catch {
        items.push({ file: { name: entry.name, size: 0 }, path, error: '无法读取' });
      }
      return;
    }
    if (!entry.isDirectory) return;
    if (!prefix) folders.push(entry.name);
    // 隐藏目录（.git 等）可能有成千上万个文件，不进入
    if (entry.name.startsWith('.') || entry.name === '__MACOSX') {
      items.push({ file: { name: `${entry.name}/`, size: 0 }, path: `${path}/`, error: '隐藏或系统文件' });
      return;
    }
    const reader = entry.createReader();
    for (;;) {
      let batch;
      try { batch = await readAll(reader); } catch { items.push({ file: { name: entry.name, size: 0 }, path, error: '无法读取' }); return; }
      if (!batch.length) break;
      for (const child of batch) await walk(child, `${path}/`);
    }
  };
  for (const entry of entries) await walk(entry, '');
  return { items, folders };
}

function filesFromDirInput(input) {
  const items = [...input.files].map(file => ({ file, path: file.webkitRelativePath || file.name }));
  const folders = [...new Set(items.map(it => it.path.split('/')[0]).filter(Boolean))];
  return { items, folders: items.some(it => it.path.includes('/')) ? folders : [] };
}

function countLine(entries) {
  return entries.map(([k, n]) => `${esc(k)} ${n}`).join(' · ');
}

function reasonCounts(list) {
  const m = new Map();
  for (const it of list) m.set(it.reason, (m.get(it.reason) || 0) + 1);
  return [...m].sort((a, b) => b[1] - a[1]);
}

function pathList(list, render) {
  const shown = list.slice(0, 200);
  return `<ul class="imp-list">${shown.map(render).join('')}${list.length > shown.length ? `<li class="muted">……另有 ${list.length - shown.length} 个</li>` : ''}</ul>`;
}

function confirmImport(kb, ok, skipped, folders) {
  const total = ok.length + skipped.length;
  const bytes = ok.reduce((s, it) => s + it.file.size, 0);
  const groups = FILE_GROUPS.map(([label, exts]) => [label, ok.filter(it => exts.includes(extOf(it.file.name))).length]).filter(([, n]) => n);
  const images = ok.filter(it => IMAGE_EXTS.has(extOf(it.file.name))).length;
  const pdfs = ok.filter(it => extOf(it.file.name) === '.pdf').length;
  const h = state.health || {};
  const vision = h.models && h.models.vision;
  const notes = [];
  if (vision && (images || pdfs)) {
    notes.push(`${images ? `图片 ${images} 个` : ''}${images && pdfs ? '，以及' : ''}${pdfs ? `PDF 中的扫描页` : ''}会调用多模态模型（${esc(vision)}）识别，消耗模型额度。`);
  }
  if (ok.length > 3) notes.push(`解析按队列进行（同时解析 ${h.workers || 1} 个文档），${ok.length} 个文件需要一段时间，可在列表中查看进度。`);
  notes.push('知识库中已有相同内容的文件会自动跳过。');
  const where = folders.length ? `文件夹“${esc(folders.join('”“'))}”中` : '';
  const html = `<p class="dlg-msg">${where}共找到 <b>${total}</b> 个文件，将导入 <b>${ok.length}</b> 个（${esc(fmtSize(bytes) || '0 KB')}）到“${esc(kb.name)}”${skipped.length ? `，跳过 <b>${skipped.length}</b> 个` : ''}。</p>
    ${groups.length ? `<div class="imp-groups">${countLine(groups)}</div>` : ''}
    ${skipped.length ? `<details class="imp-skip"><summary>跳过的文件：${countLine(reasonCounts(skipped))}</summary>
      ${pathList(skipped, it => `<li><span title="${esc(it.path)}">${esc(it.path)}</span><em>${esc(it.reason)}</em></li>`)}</details>` : ''}
    ${notes.map(n => `<p class="dlg-msg hint">${n}</p>`).join('')}`;
  return openDialog({ title: folders.length ? '导入文件夹' : '导入文件', html, okText: `导入 ${ok.length} 个文件` });
}

function sendBatch(kbId, batch, onProgress, ctrl) {
  return new Promise((resolve, reject) => {
    const form = new FormData();
    form.append('kb_id', kbId);
    for (const it of batch) {
      form.append('files', it.file, it.file.name);
      form.append('paths', it.path || it.file.name);
    }
    const xhr = new XMLHttpRequest();
    ctrl.xhr = xhr;
    xhr.open('POST', '/api/documents');
    for (const [k, v] of Object.entries(authHeaders())) xhr.setRequestHeader(k, v);
    xhr.upload.onprogress = e => { if (e.lengthComputable) onProgress(e.loaded / e.total); };
    xhr.onload = () => {
      let body = {};
      try { body = JSON.parse(xhr.responseText); } catch { /* ignore */ }
      if (xhr.status === 401) reject(Object.assign(new Error('未授权'), { auth: true }));
      else if (xhr.status >= 300) reject(new Error(typeof body.detail === 'string' ? body.detail : `HTTP ${xhr.status}`));
      else resolve(body.items || []);
    };
    xhr.onerror = () => reject(new Error('网络错误'));
    xhr.onabort = () => reject(Object.assign(new Error('已取消'), { aborted: true }));
    xhr.send(form);
  });
}

function makeBatches(items) {
  const batches = [];
  let cur = [];
  let size = 0;
  for (const it of items) {
    if (cur.length && (cur.length >= UPLOAD_BATCH_FILES || size + it.file.size > UPLOAD_BATCH_BYTES)) {
      batches.push(cur);
      cur = [];
      size = 0;
    }
    cur.push(it);
    size += it.file.size;
  }
  if (cur.length) batches.push(cur);
  return batches;
}

async function uploadItems(kb, items, label) {
  const row = document.createElement('div');
  row.className = 'upload-item';
  row.innerHTML = `<span class="name" title="${esc(label)}">${esc(label)}</span><div class="progress"><div style="width:0"></div></div>
    <span class="pct">准备上传</span>${items.length > 1 ? '<button type="button" class="link" data-cancel>取消</button>' : ''}`;
  $('#uploadList').prepend(row);
  const ctrl = { cancelled: false, xhr: null };
  const cancelBtn = $('[data-cancel]', row);
  if (cancelBtn) cancelBtn.onclick = () => { ctrl.cancelled = true; if (ctrl.xhr) ctrl.xhr.abort(); };
  const totalBytes = items.reduce((s, it) => s + it.file.size, 0) || 1;
  let doneBytes = 0;
  let doneFiles = 0;
  const results = { added: [], dups: [], errors: [], cancelled: 0 };
  const paint = frac => {
    const pct = Math.min(100, Math.round(frac * 100));
    $('.progress > div', row).style.width = `${pct}%`;
    $('.pct', row).textContent = items.length > 1 ? `${doneFiles}/${items.length} · ${pct}%` : (pct < 100 ? `上传 ${pct}%` : '处理中…');
  };
  for (const batch of makeBatches(items)) {
    if (ctrl.cancelled) { results.cancelled += batch.length; continue; }
    const batchBytes = batch.reduce((s, it) => s + it.file.size, 0);
    try {
      const out = await sendBatch(kb.id, batch, frac => paint((doneBytes + batchBytes * frac) / totalBytes), ctrl);
      out.forEach((x, i) => {
        const path = (batch[i] && batch[i].path) || x.filename;
        if (x.error) results.errors.push({ path, reason: x.error });
        else if (x.duplicate) results.dups.push({ path, reason: `与已有文档“${x.existing_filename || x.filename}”内容相同` });
        else results.added.push(x);
      });
    } catch (e) {
      if (e.auth) { row.remove(); askToken(); return; }
      if (e.aborted) results.cancelled += batch.length;
      else batch.forEach(it => results.errors.push({ path: it.path, reason: `上传失败：${e.message}` }));
    }
    doneBytes += batchBytes;
    doneFiles += batch.length;
    paint(doneBytes / totalBytes);
    if (kb.id === state.viewKbId && results.added.length) loadDocs();
  }
  row.remove();
  if (kb.id === state.viewKbId) loadDocs();
  loadKbs();
  reportUpload(kb, results, items.length);
}

function reportUpload(kb, r, total) {
  const head = [`已导入 ${r.added.length} 个`, r.dups.length ? `重复跳过 ${r.dups.length} 个` : '',
    r.errors.length ? `失败 ${r.errors.length} 个` : '', r.cancelled ? `取消 ${r.cancelled} 个` : ''].filter(Boolean).join('，');
  if (total === 1 || (!r.errors.length && r.dups.length <= 3)) {
    if (r.errors.length) toast(`${r.errors[0].path}：${r.errors[0].reason}`, 'error');
    else if (r.dups.length) toast(`${r.added.length ? `已导入 ${r.added.length} 个；` : ''}该知识库已存在相同文件，已跳过：${r.dups.map(d => d.path).join('、')}`);
    else if (r.cancelled) toast(`${head}`);
    else toast(`已上传 ${r.added.length} 个文件到“${kb.name}”，正在后台解析`);
    return;
  }
  const section = (title, list) => list.length ? `<details class="imp-skip"${title.startsWith('失败') ? ' open' : ''}><summary>${esc(title)}（${list.length}）</summary>
    ${pathList(list, it => `<li><span title="${esc(it.path)}">${esc(it.path)}</span><em>${esc(it.reason)}</em></li>`)}</details>` : '';
  openDialog({
    title: '导入结果', okText: '知道了',
    html: `<p class="dlg-msg">${esc(head)}。${r.added.length ? '已导入的文件正在后台解析。' : ''}</p>${section('失败的文件', r.errors)}${section('重复跳过的文件', r.dups)}`,
  });
  $('#dlgCancel').classList.add('hidden');
  $('#dlg').addEventListener('close', () => $('#dlgCancel').classList.remove('hidden'), { once: true });
}

async function importFiles(items, { folders = [] } = {}) {
  if (!items.length) return;
  const kb = viewKb();
  if (!kb) {
    toast('请先进入一个知识库再上传', 'error');
    return;
  }
  const h = state.health || {};
  const types = new Set(h.supported_types || FILE_GROUPS.flatMap(([, exts]) => exts));
  const limitMb = h.max_upload_mb || 200;
  const ok = [];
  const skipped = [];
  for (const it of items) {
    const reason = it.error || skipReason(it, types, limitMb);
    if (reason) skipped.push({ ...it, reason }); else ok.push(it);
  }
  if (!ok.length) {
    await openDialog({
      title: '没有可导入的文件', okText: '知道了',
      html: `<p class="dlg-msg">共 ${skipped.length} 个文件，均不能导入：${countLine(reasonCounts(skipped))}。</p>
        <details class="imp-skip"><summary>查看文件</summary>${pathList(skipped, it => `<li><span title="${esc(it.path)}">${esc(it.path)}</span><em>${esc(it.reason)}</em></li>`)}</details>
        <p class="dlg-msg hint">支持 PDF、Word、Excel、PPT、图片、TXT / Markdown / CSV、HTML。</p>`,
    });
    return;
  }
  if (folders.length || skipped.length) {
    if (!await confirmImport(kb, ok, skipped, folders)) return;
  }
  const label = folders.length ? `文件夹“${folders.join('”“')}”（${ok.length} 个文件）`
    : ok.length === 1 ? ok[0].file.name : `${ok[0].file.name} 等 ${ok.length} 个文件`;
  await uploadItems(kb, ok, label);
}

function uploadFiles(files) {
  return importFiles(files.map(file => ({ file, path: file.name })));
}
// ---------------- 召回测试 ----------------
const VIA_LABEL = { vector: '向量', bm25: '关键词' };
const INTENT_LABEL = { lookup: '取数', compare: '对比', calc: '计算', summary: '概述', list: '列举', other: '其他' };
const RERANK_LABEL = { dashscope: '模型重排', lexical: '词法重排' };
const EMPTY_REASON = {
  empty_scope: '知识库里还没有可检索的文档（需要解析完成并处于启用状态）。',
  no_recall: '没有召回任何切片，换个问法或检查文档是否解析成功。',
};

async function runRetrieve() {
  const kbId = state.viewKbId;
  const query = $('#retrieveQuery').value.trim();
  if (!query || state.retrieve.loading) return;
  state.retrieve = { result: null, loading: true, error: '' };
  renderRetrieve();
  try {
    const result = await api(`/api/kbs/${kbId}/retrieve`, { method: 'POST', json: { query } });
    if (kbId !== state.viewKbId) return;
    state.retrieve = { result, loading: false, error: '' };
  } catch (e) {
    if (kbId !== state.viewKbId) return;
    state.retrieve = { result: null, loading: false, error: e.message };
  }
  renderRetrieve();
}

function renderRetrieve() {
  const box = $('#retrieveResult');
  const { result, loading, error } = state.retrieve;
  if (loading) {
    box.innerHTML = '<div class="empty"><span class="spinner"></span>检索中…</div>';
    return;
  }
  if (error) {
    box.innerHTML = `<div class="err">召回失败：${esc(error)}</div>`;
    return;
  }
  if (!result) {
    box.innerHTML = `<div class="empty"><span class="ico">${icon('target', 26)}</span><b>还没有测试</b><span>输入问题后查看召回结果，或试试这些例子</span>
      <div class="examples">${EXAMPLES.slice(0, 4).map(q => `<button type="button" data-example>${esc(q)}</button>`).join('')}</div></div>`;
    return;
  }
  const chunks = result.sources.filter(s => s.type === 'chunk');
  const plan = result.plan || {};
  const debug = result.debug || {};
  const chips = [['改写', plan.rewritten], ['公司', (plan.companies || []).join('、')], ['年份', (plan.years || []).join('、')],
    ['指标', (plan.metrics || []).join('、')], ['意图', INTENT_LABEL[plan.intent] || plan.intent], ['理解方式', plan.source === 'llm' ? '大模型' : '规则']]
    .filter(([, v]) => v).map(([k, v]) => `<span class="badge">${k}：${esc(v)}</span>`).join('');
  const max = Math.max(...chunks.map(s => s.score || 0), 0) || 1;
  const hits = chunks.map((s, i) => `<div class="hit" data-hit="${i}">
    <div class="hit-head"><span class="num-n">${i + 1}</span><a href="#" class="hit-file" data-open>${esc(s.filename)}</a>
      <span class="badge brand">${CHUNK_LABEL[s.chunk_type] || esc(s.chunk_type)}</span>
      ${s.page_start ? `<span class="muted">${pageRange(s.page_start, s.page_end)}</span>` : ''}
      ${(s.via || []).map(v => `<span class="badge" title="命中通道">${VIA_LABEL[v] || esc(v)}</span>`).join('')}
      <span class="score" title="重排相关度"><i style="--w:${Math.max(2, Math.round((s.score || 0) / max * 100))}%"></i>${s.score}</span></div>
    ${s.section_path ? `<div class="section-path">章节：${esc(s.section_path)}</div>` : ''}
    <div class="hit-text">${esc(s.content)}</div>
    ${(s.content || '').length > 220 ? '<button type="button" class="link" data-expand>展开全文</button>' : ''}</div>`).join('');
  box.innerHTML = `<div class="result-summary"><b>召回 ${chunks.length} 个切片</b>
      <span class="badge">耗时 ${result.elapsed_ms} ms</span>
      ${debug.reranker ? `<span class="badge">${RERANK_LABEL[debug.reranker] || esc(debug.reranker)}</span>` : ''}
      ${debug.candidates ? `<span class="badge">候选 ${debug.candidates} 个</span>` : ''}</div>
    <div class="plan-chips">${chips}</div>
    ${!chunks.length ? `<div class="warn-box">${EMPTY_REASON[debug.reason] || '没有召回结果。'}</div>` : ''}
    ${hits}`;
}

// ---------------- 设置 ----------------
function renderSettings() {
  const kb = viewKb();
  const box = $('#kbPanel-settings');
  if (!kb) return;
  box.innerHTML = `<div class="settings">
    <form class="form" id="kbSettingsForm"><h4>基本信息</h4>
      <label>名称<input name="name" maxlength="60" required value="${esc(kb.name)}"></label>
      <label>描述<textarea name="description" rows="4" maxlength="500" placeholder="用途、收录的文档范围等">${esc(kb.description || '')}</textarea></label>
      <div class="err" id="settingsErr"></div>
      <button type="submit" class="btn primary">保存修改</button></form>
    <div><h4>知识库信息</h4><dl class="info-list">
      <dt>知识库 ID</dt><dd class="mono">${esc(kb.id)}</dd>
      <dt>创建时间</dt><dd>${esc((kb.created_at || '').replace('T', ' '))}</dd>
      <dt>最近修改</dt><dd>${esc((kb.updated_at || '').replace('T', ' '))}</dd>
      <dt>文档</dt><dd>${kb.doc_count || 0} 个，已解析 ${kb.done_count || 0} 个${kb.disabled_count ? `，停用 ${kb.disabled_count} 个` : ''}</dd>
      <dt>历史对话</dt><dd>${kb.session_count || 0} 个</dd>
      <dt>接口调用</dt><dd>问答或上传时传 <span class="mono">kb_id=${esc(kb.id)}</span></dd></dl></div>
    <div class="danger-zone"><div><b>删除知识库</b><p>连同其中 ${kb.doc_count || 0} 个文档、索引和 ${kb.session_count || 0} 个对话一起删除，不可恢复。</p></div>
      <button type="button" class="btn danger-solid" id="kbDeleteBtn">${ICON.trash}删除此知识库</button></div></div>`;
  $('#kbSettingsForm').onsubmit = async e => {
    e.preventDefault();
    const name = $('[name=name]', box).value.trim();
    const err = $('#settingsErr');
    err.textContent = '';
    if (!name) {
      err.textContent = '名称不能为空';
      return;
    }
    try {
      await api(`/api/kbs/${kb.id}`, { method: 'PATCH', json: { name, description: $('[name=description]', box).value.trim() } });
      toast('知识库已更新');
      await loadKbs();
      if (state.kbPage === 'detail' && state.kbTab === 'settings') renderSettings();
    } catch (ex) {
      err.textContent = ex.message;
    }
  };
  $('#kbDeleteBtn').onclick = () => deleteKb(kb).catch(ex => toast(`删除失败：${ex.message}`, 'error'));
}
// ---------------- 文档详情 ----------------
function openDoc(kbId, id, opts = {}) {
  state.pendingDoc = { id, ...opts };
  go(docHash(kbId, id));
}

function renderDocPage() {
  renderCrumbs();
  renderDocDetail();
}

function renderDetailProgress(d) {
  const el = $('#detailProgress');
  if (el) el.innerHTML = progressHtml(d);
}

function renderDocDetail() {
  const box = $('#docDetail');
  const d = state.docMap[state.currentDoc];
  if (!d) {
    box.innerHTML = '<div class="placeholder">文档不存在或已被删除</div>';
    return;
  }
  const st = d.stats || {};
  const typeKv = d.doc_type_label ? `<span>类型：<b>${esc(d.doc_type_label)}</b>${d.type_source_label
    ? ` <span class="badge${d.type_source === 'manual' ? ' warn' : ''}" title="${esc(d.type_reason || '')}">${esc(d.type_source_label)}</span>` : ''}</span>` : '';
  const kv = [
    ['公司', d.company], ['简称', d.short_name], ['代码', d.stock_code],
    ['报告期', periodLabel(d)], ['金额单位', d.unit],
    ['页数', d.page_count], ['解析器', d.parser], ['耗时', st.seconds ? `${st.seconds} 秒` : ''],
  ].filter(([, v]) => v).map(([k, v]) => `<span>${k}：<b>${esc(v)}</b></span>`).join('');
  const counts = st.blocks ? Object.entries(st.blocks).map(([k, v]) => `${BLOCK_LABEL[k] || k} ${v}`).join(' / ') : '';
  const done = d.status === 'done';
  const rule = st.chunk_rule;
  const ruleKv = rule ? `<span>切片规则：<b title="${esc(ruleUsedTitle(rule))}">${esc(rule.strategy_label)}</b></span>` : '';
  const tabs = [['preview', '页面预览', d.has_preview], ['blocks', '解析结果', true],
    ['chunks', `切片${st.chunks ? ` (${st.chunks})` : ''}`, true]].filter(t => t[2]);
  if (!tabs.some(t => t[0] === state.docTab)) state.docTab = tabs[0][0];
  box.innerHTML = `
    <div class="detail-head">
      <h3><span class="ext ${esc((d.ext || '').slice(1))}">${esc((d.ext || '').slice(1))}</span><span title="${esc(d.filename)}">${esc(d.filename)}</span>${statusBadge(d)}${d.enabled ? '' : '<span class="badge warn" title="问答时不检索该文档">已停用</span>'}</h3>
      <div class="kv">${typeKv}${kv}${counts ? `<span>版面块：<b>${esc(counts)}</b></span>` : ''}${ruleKv}</div>
      ${d.type_reason && d.type_source !== 'manual' ? `<div class="muted type-reason">类型依据：${esc(d.type_reason)}</div>` : ''}
      <div id="detailProgress">${progressHtml(d)}</div>
      ${d.status === 'failed' && d.error ? `<div class="err">${esc(d.error)}</div>` : ''}
      <div class="detail-actions">
        ${done && d.enabled ? `<button type="button" class="btn small primary" data-act="ask">${ICON.chat}针对此文档提问</button>` : ''}
        <a class="btn small" href="${withToken(`/api/documents/${d.id}/file`)}" target="_blank" rel="noopener">${ICON.download}下载原文</a>
        <button type="button" class="btn small" data-act="rename">${ICON.edit}重命名</button>
        ${done ? `<button type="button" class="btn small" data-act="retype">${ICON.layers}修改类型</button>` : ''}
        ${state.kbs.length > 1 ? `<button type="button" class="btn small" data-act="move">${ICON.move}移动</button>` : ''}
        <button type="button" class="btn small" data-act="toggle">${ICON.power}${d.enabled ? '停用' : '启用'}</button>
        <button type="button" class="btn small" data-act="reparse">${ICON.refresh}重新解析</button>
        <button type="button" class="btn small danger" data-act="delete">${ICON.trash}删除</button>
      </div>
    </div>
    ${done ? `<div class="subtabs">${tabs.map(([k, label]) => `<button type="button" data-tab="${k}" class="${k === state.docTab ? 'active' : ''}">${label}</button>`).join('')}</div>
    <div class="detail-body" id="detailBody"></div>` : `<div class="placeholder">${d.status === 'failed' ? '解析失败，可修正后重新解析' : '文档解析中，完成后可查看解析结果'}</div>`}`;
  $$('.subtabs button', box).forEach(b => b.onclick = () => {
    state.docTab = b.dataset.tab;
    state.focusBlock = null;
    renderDocDetail();
  });
  $$('[data-act]', box).forEach(b => b.onclick = () => docAction(d, b.dataset.act));
  if (done) renderDocTab(d);
}

function docAction(d, act) {
  const run = {
    ask: () => askIn(d.kb_id, d.id),
    rename: () => renameDoc(d),
    retype: () => retypeDoc(d),
    move: () => moveDocs([d.id]),
    toggle: () => setDocsEnabled([d.id], !d.enabled),
    reparse: () => reparseDocs([d.id]),
    delete: () => deleteDocs([d.id]),
  }[act];
  Promise.resolve(run()).catch(e => toast(`操作失败：${e.message}`, 'error'));
}

function renderDocTab(d) {
  const body = $('#detailBody');
  if (!body) return;
  body.innerHTML = '<div class="muted">加载中…</div>';
  const run = { preview: renderPreviewTab, blocks: renderBlocksTab, chunks: renderChunksTab }[state.docTab];
  run(d, body).catch(e => { body.innerHTML = `<div class="err">加载失败：${esc(e.message)}</div>`; });
}

// 页面图片 + 定位框；dims 为 PDF 页面尺寸（pt），框按百分比定位，与渲染分辨率无关。
function pageView(docId, page, dims, boxes) {
  const [w, h] = dims || [0, 0];
  const items = w && h ? boxes.filter(b => b.bbox).map(b => {
    const [x0, y0, x1, y1] = b.bbox;
    const style = `left:${x0 / w * 100}%;top:${y0 / h * 100}%;width:${(x1 - x0) / w * 100}%;height:${(y1 - y0) / h * 100}%`;
    return `<div class="${b.cls}" style="${style}"${b.id ? ` data-block="${b.id}"` : ''}${b.title ? ` title="${esc(b.title)}"` : ''}></div>`;
  }).join('') : '';
  return `<div class="page-view"><img alt="第 ${page} 页" src="${withToken(`/api/documents/${docId}/pages/${page}.png?dpi=130`)}">${items}</div>`;
}
function pageNav(page, total, extra = '') {
  return `<div class="page-nav">
    <button type="button" class="btn small" data-nav="-1" ${page <= 1 ? 'disabled' : ''}>上一页</button>
    <span>第 <input type="number" min="1" max="${total}" value="${page}" data-goto> / ${total} 页</span>
    <button type="button" class="btn small" data-nav="1" ${page >= total ? 'disabled' : ''}>下一页</button>${extra}</div>`;
}
function bindPageNav(root, page, total, go) {
  $$('[data-nav]', root).forEach(b => b.onclick = () => go(Math.min(total, Math.max(1, page + Number(b.dataset.nav)))));
  const input = $('[data-goto]', root);
  if (input) input.onchange = () => go(Math.min(total, Math.max(1, Number(input.value) || 1)));
}

function blockView(b, docId) {
  const head = `<div class="bh"><span class="badge">${BLOCK_LABEL[b.type] || b.type}${b.type === 'heading' && b.level ? ` H${b.level}` : ''}</span>
    ${b.locs && b.locs.length ? b.locs.map(l => `<a href="#" data-page="${l.page}" data-block="${b.id}">第 ${l.page} 页</a>`).join(' ') : ''}
    ${b.data && b.data.source ? `<span class="badge">${esc(b.data.source)}</span>` : ''}
    ${b.section_path && b.type !== 'heading' ? `<span class="muted" title="${esc(b.section_path)}">${esc(b.section_path.slice(-60))}</span>` : ''}</div>`;
  let main = '';
  if (b.type === 'table') {
    const caption = (b.data && b.data.caption) || '';
    const tableHtml = safeTableHtml(b.html);
    main = `${caption ? `<div class="block-title">${esc(caption)}</div>` : ''}
      ${tableHtml ? `<div class="table-wrap">${tableHtml}</div>` : `<div class="bt">${esc(b.text)}</div>`}
      ${b.data && b.data.unit ? `<div class="muted">单位：${esc(b.data.unit)}</div>` : ''}`;
  } else if (b.type === 'image') {
    main = `${b.asset ? `<img class="src-image" loading="lazy" src="${assetUrl(docId, b.asset)}" alt="">` : ''}
      <div class="bt">${esc(b.text)}</div>`;
  } else {
    main = `<div class="bt">${esc(b.text)}</div>`;
  }
  return `<div class="block-item ${b.type}" id="blk-${b.id}">${head}${main}</div>`;
}

async function renderPreviewTab(d, body) {
  const total = d.page_count || d.pages.length || 1;
  const page = Math.min(Math.max(1, state.page), total);
  const { items } = await api(`/api/documents/${d.id}/blocks?page=${page}`);
  if (state.currentDoc !== d.id || state.docTab !== 'preview') return;
  const onPage = items.filter(b => (b.locs || []).some(l => l.page === page));
  const boxes = [];
  for (const b of onPage) for (const l of b.locs) if (l.page === page && l.bbox) {
    boxes.push({ bbox: l.bbox, id: b.id, cls: `ov t-${b.type}${b.id === state.focusBlock ? ' active' : ''}`, title: `${BLOCK_LABEL[b.type] || b.type}：${(b.text || '').slice(0, 60)}` });
  }
  const legend = `<span class="legend">${Object.entries({ heading: '#8e44ad', text: '#1172ed', table: '#20a86a', image: '#e67e22' })
    .map(([k, c]) => `<span><i style="border-color:${c}"></i>${BLOCK_LABEL[k]}</span>`).join('')}</span>`;
  const byVlm = onPage.some(b => b.data && b.data.ocr_by === 'vlm');
  const scanned = (d.stats.scanned_pages || []).includes(page)
    ? `<span class="badge warn">扫描页 · ${byVlm ? '大模型识别' : 'OCR'}</span>` : '';
  const noLayout = d.ext !== '.pdf' && !onPage.length;
  body.innerHTML = `
    ${pageNav(page, total, `<span style="margin-left:auto"></span>${scanned}${legend}`)}
    ${noLayout ? '<div class="warn-box">该文档按原生结构解析（非版面解析），预览页由转换生成，不显示定位框；解析内容见“解析结果”。</div>' : ''}
    <div class="preview-grid">
      <div>${pageView(d.id, page, d.pages[page - 1], boxes)}</div>
      <div class="block-detail" id="blockDetail"><div class="muted">点击页面上的色框查看该块的解析内容（本页 ${onPage.length} 块）。</div></div>
    </div>`;
  bindPageNav(body, page, total, p => { state.page = p; state.focusBlock = null; renderDocTab(d); });
  const show = id => {
    const b = onPage.find(x => x.id === id);
    if (!b) return;
    $$('.ov', body).forEach(o => o.classList.toggle('active', o.dataset.block === id));
    $('#blockDetail').innerHTML = blockView(b, d.id);
    bindBlockLinks($('#blockDetail'), d);
  };
  $$('.ov', body).forEach(o => o.onclick = () => show(o.dataset.block));
  if (state.focusBlock) show(state.focusBlock);
}

function bindBlockLinks(root, d) {
  $$('a[data-page]', root).forEach(a => a.onclick = e => {
    e.preventDefault();
    state.docTab = 'preview';
    state.page = Number(a.dataset.page);
    state.focusBlock = a.dataset.block || null;
    renderDocDetail();
  });
}

async function renderBlocksTab(d, body) {
  const { items } = await api(`/api/documents/${d.id}/blocks`);
  if (state.currentDoc !== d.id || state.docTab !== 'blocks') return;
  const draw = () => {
    const list = items.filter(b => state.blockFilter === 'all' || b.type === state.blockFilter);
    const counts = items.reduce((m, b) => (m[b.type] = (m[b.type] || 0) + 1, m), {});
    const warnings = (d.stats.warnings || []);
    body.innerHTML = `
      ${warnings.length ? `<div class="warn-box">${warnings.map(esc).join('<br>')}</div>` : ''}
      <div class="filter-row">${[['all', `全部 ${items.length}`], ...Object.keys(BLOCK_LABEL).filter(k => counts[k]).map(k => [k, `${BLOCK_LABEL[k]} ${counts[k]}`])]
        .map(([k, label]) => `<button type="button" class="btn small${state.blockFilter === k ? ' active' : ''}" data-f="${k}">${label}</button>`).join('')}
        ${items.length >= 3000 ? '<span class="muted">仅显示前 3000 块</span>' : ''}</div>
      ${list.slice(0, 800).map(b => blockView(b, d.id)).join('')}
      ${list.length > 800 ? `<div class="muted">还有 ${list.length - 800} 块未显示，请使用筛选。</div>` : ''}`;
    $$('[data-f]', body).forEach(b => b.onclick = () => { state.blockFilter = b.dataset.f; draw(); });
    bindBlockLinks(body, d);
  };
  draw();
}

async function renderChunksTab(d, body) {
  const { items } = await api(`/api/documents/${d.id}/chunks?limit=2000`);
  if (state.currentDoc !== d.id || state.docTab !== 'chunks') return;
  const rule = (d.stats || {}).chunk_rule;
  const intro = rule ? `这份文件按 <b>${esc(ruleUsedTitle(rule))}</b> 切片。<a href="#rules">查看或修改切片策略</a>`
    : '这份文件是切片策略上线前入库的，按当时的默认方式切片。<a href="#rules">查看切片策略</a>';
  body.innerHTML = `<div class="muted" style="margin-bottom:8px">${intro}</div>` +
    items.map(c => `<div class="block-item"><div class="bh"><span class="badge brand">${CHUNK_LABEL[c.chunk_type] || c.chunk_type}</span>
      ${c.page_start ? `<span>${pageRange(c.page_start, c.page_end)}</span>` : ''}<span class="muted">${esc(c.section_path || '')}</span>
      <span class="muted mono" style="margin-left:auto">${c.content.length} 字</span></div>
      <div class="bt">${esc(c.content.length > 600 ? `${c.content.slice(0, 600)}…` : c.content)}</div></div>`).join('');
}

// ---------------- 检索范围 ----------------
function renderScopeButton() {
  const n = state.scope.size;
  const names = [...state.scope].map(id => state.docCache[id] && state.docCache[id].filename).filter(Boolean);
  $('#scopeBtn').textContent = n ? (n === 1 && names[0] ? `仅：${names[0]}` : `已选 ${n} 个文档`) : '库内全部文档';
  $('#scopeHint').textContent = !state.chatDocsLoaded || state.chatDocs.length ? ''
    : '当前知识库还没有可检索的文档，请先到“知识库”上传';
}
function renderScopeMenu() {
  const menu = $('#scopeMenu');
  const docs = state.chatDocs;
  menu.innerHTML = (docs.length ? docs.map(d => `<label><input type="checkbox" value="${d.id}" ${state.scope.has(d.id) ? 'checked' : ''}>
      <span><b>${esc(d.filename)}</b><br><span class="muted">${esc([d.doc_type_label, d.short_name || d.company, d.report_year].filter(Boolean).join(' · '))}</span></span></label>`).join('')
    : '<div class="muted" style="padding:6px">暂无可检索的文档（需解析完成并启用）</div>') +
    '<div class="pop-actions"><button type="button" class="btn small" data-scope="all">库内全部文档</button><button type="button" class="btn small primary" data-scope="ok">确定</button></div>';
  $$('input', menu).forEach(cb => cb.onchange = () => {
    if (cb.checked) state.scope.add(cb.value); else state.scope.delete(cb.value);
    renderScopeButton();
  });
  $('[data-scope="all"]', menu).onclick = () => { state.scope.clear(); renderScopeButton(); menu.classList.add('hidden'); };
  $('[data-scope="ok"]', menu).onclick = () => menu.classList.add('hidden');
}
// ---------------- 会话 ----------------
async function loadSessions() {
  try {
    const kbId = state.kbId;
    if (!kbId) return;
    const { items } = await api(`/api/sessions?kb_id=${encodeURIComponent(kbId)}`);
    if (kbId !== state.kbId) return;
    $('#sessionList').innerHTML = items.map(s => `<div class="session-item${s.id === state.sessionId ? ' active' : ''}" data-id="${s.id}">
      <span title="${esc(s.title)}">${esc(s.title || '未命名对话')}</span><button type="button" data-del="${s.id}" title="删除">×</button></div>`).join('') ||
      '<div class="muted" style="padding:6px 4px">暂无对话</div>';
  } catch { /* 顶栏会显示服务状态 */ }
}
function newChat() {
  if (state.streaming) state.streaming.abort();
  state.sessionId = null;
  renderEmptyChat();
  closeSource();
  loadSessions();
}
async function openSession(id) {
  if (state.streaming) state.streaming.abort();
  const s = await api(`/api/sessions/${id}`);
  state.sessionId = id;
  const usable = new Set(state.chatDocs.map(d => d.id));
  state.scope = new Set((s.doc_ids || []).filter(x => usable.has(x)));
  renderScopeButton();
  const box = $('#messages');
  box.innerHTML = '';
  for (const m of s.messages) {
    if (m.role === 'user') appendUser(m.content);
    else {
      const view = appendAssistant();
      view.finish(m.content, m.sources, m.meta || {});
    }
  }
  box.scrollTop = box.scrollHeight;
  closeSource();
  loadSessions();
}
function renderEmptyChat() {
  const kb = chatKb();
  $('#messages').innerHTML = `<div class="empty-chat"><h2>基于知识库的金融文档问答</h2>
    ${kb ? `<div class="kb-now">当前知识库：<b>${esc(kb.name)}</b>（${kb.doc_count || 0} 个文档）</div>` : ''}
    <div>回答只依据当前知识库中的文档，每个数字标注出处，计算由工具完成并经过数字校验；点击引用编号可定位到原文页面。</div>
    <div class="examples">${EXAMPLES.map(q => `<button type="button">${esc(q)}</button>`).join('')}</div></div>`;
  $$('.examples button').forEach(b => b.onclick = () => { $('#question').value = b.textContent; ask(); });
}

function appendUser(text) {
  const box = $('#messages');
  $('.empty-chat', box)?.remove();
  const el = document.createElement('div');
  el.className = 'msg user';
  el.innerHTML = `<div class="avatar">我</div><div class="bubble"><div class="content"></div></div>`;
  $('.content', el).textContent = text;
  box.appendChild(el);
  return el;
}

function appendAssistant() {
  const box = $('#messages');
  const el = document.createElement('div');
  el.className = 'msg assistant';
  el.innerHTML = `<div class="avatar">AI</div><div class="bubble">
    <div class="status-line"><span class="spinner"></span><span class="status-text">准备中</span></div>
    <div class="content md hidden"></div>
    <div class="meta-row"></div>
    <div class="calc-box"></div>
    <div class="sources"></div>
    <div class="plan-box"></div></div>`;
  box.appendChild(el);
  let text = '';
  let sources = [];
  let cited = null;
  let raf = 0;
  const calc = [];
  const content = $('.content', el);
  const nearBottom = () => box.scrollHeight - box.scrollTop - box.clientHeight < 120;
  const draw = () => {
    raf = 0;
    const stick = nearBottom();
    content.classList.toggle('hidden', !text);
    content.innerHTML = md(text);
    markCitations();
    if (stick) box.scrollTop = box.scrollHeight;
  };
  const markCitations = () => {
    $$('.cite', content).forEach(c => {
      const n = Number(c.dataset.n);
      const src = sources.find(s => s.n === n);
      c.classList.toggle('bad', !src);
      c.title = src ? `${src.filename} ${pageRange(src.page_start, src.page_end)}` : '无效引用：资料中没有该编号';
    });
  };
  const card = s => `<div class="src-card" data-n="${s.n}">
      <div class="src-top"><span class="num-n">${s.n}</span><span class="src-name" title="${esc(s.filename)}">${esc(s.filename)}</span>
      <span class="badge">${CHUNK_LABEL[s.chunk_type] || s.chunk_type}</span></div>
      <div class="muted">${esc([pageRange(s.page_start, s.page_end), s.type === 'facts' ? `${(s.facts || []).length} 条指标` : '', s.score !== undefined ? `相关度 ${s.score}` : ''].filter(Boolean).join(' · '))}</div>
      <div class="src-snippet">${esc((s.section_path ? `${s.section_path}｜` : '') + (s.content || '').replace(/\s+/g, ' ').slice(0, 120))}</div></div>`;
  // 回答生成完之前不知道引用了哪些，先全部列出；校验结果到达后把未被引用的资料收起
  const renderSources = () => {
    if (!cited) { $('.sources', el).innerHTML = sources.map(card).join(''); return; }
    const used = sources.filter(s => cited.has(s.n));
    const rest = sources.filter(s => !cited.has(s.n));
    $('.sources', el).innerHTML = (used.length ? `<div class="src-group-title">回答引用的资料（${used.length}）</div>${used.map(card).join('')}` : '')
      + (rest.length ? `<details class="src-rest"><summary>检索到但未引用（${rest.length}）</summary><div class="src-grid">${rest.map(card).join('')}</div></details>` : '');
  };
  const renderCalc = () => {
    if (!calc.length) return;
    const hasDocTool = calc.some(c => c.tool && c.tool !== 'calculate');
    const title = hasDocTool ? `工具调用过程（${calc.length} 步）` : `计算过程（${calc.length} 步，由计算工具完成）`;
    $('.calc-box', el).innerHTML = `<details class="meta" open><summary>${title}</summary><div class="meta-body">
      ${calc.map(c => c.tool && c.tool !== 'calculate'
        ? `<div class="calc-item">${esc(c.expression || c.tool)}${c.result ? ` → <b>${esc(c.result)}</b>` : ''}${c.error ? ` <span class="err">${esc(c.error)}</span>` : ''}</div>`
        : `<div class="calc-item">${c.purpose ? `${esc(c.purpose)}：` : ''}${esc(c.expression)} = <b>${esc(c.result ?? c.value ?? c.error ?? '')}</b>${c.error ? ` <span class="err">${esc(c.error)}</span>` : ''}</div>`).join('')}
      </div></details>`;
  };
  const renderPlan = plan => {
    if (!plan) return;
    const rows = [['改写问题', plan.rewritten], ['子查询', (plan.sub_queries || []).join('；')], ['公司', (plan.companies || []).join('、')],
      ['年份', (plan.years || []).join('、')], ['指标', (plan.metrics || []).join('、')], ['意图', plan.intent],
      ['需要计算', plan.needs_calc ? '是' : '否'], ['理解方式', plan.source === 'llm' ? '大模型' : '规则']]
      .filter(([, v]) => v);
    $('.plan-box', el).innerHTML = `<details class="meta"><summary>查询理解</summary><div class="meta-body">
      ${rows.map(([k, v]) => `<div><span class="muted">${k}：</span>${esc(v)}</div>`).join('')}</div></details>`;
  };
  const renderVerify = (verify, error) => {
    const parts = [];
    if (verify) {
      if (verify.checked) {
        parts.push(verify.unverified && verify.unverified.length
          ? `<span class="badge warn" title="这些数字未能在引用资料或计算结果中找到，请人工核对">待核对数字：${esc(verify.unverified.slice(0, 6).join('、'))}</span>`
          : `<span class="badge ok">数字校验通过（${verify.checked} 处）</span>`);
      }
      if (verify.citation_mismatches && verify.citation_mismatches.length) {
        const tip = verify.citation_mismatches.map(m => `${m.raw} 标注了[${m.cited.join(',')}]，但实际出现在[${m.found_in.join(',')}]`).join('；');
        parts.push(`<span class="badge danger" title="${esc(tip)}">引用错位 ${verify.citation_mismatches.length} 处</span>`);
      }
      if (verify.self_corrected) parts.push(`<span class="badge ok" title="自动检测到数字或引用偏差并已完成复核修正">已自动校验修正</span>`);
      if (verify.cited && verify.cited.length) parts.push(`<span class="badge">引用 ${verify.cited.length} 处</span>`);
      if (verify.invalid_citations && verify.invalid_citations.length) parts.push(`<span class="badge danger">无效引用 ${verify.invalid_citations.join('、')}</span>`);
    }
    if (error) parts.push(`<span class="badge danger" title="${esc(error)}">模型调用失败，已降级</span>`);
    $('.meta-row', el).innerHTML = parts.join('');
  };
  const setCited = v => {
    if (!v || !Array.isArray(v.cited)) return;
    cited = new Set(v.cited.map(Number));
    renderSources();
  };
  const api_ = {
    el,
    get sources() { return sources; },
    status(msg) { $('.status-text', el).textContent = msg; },
    delta(t) { text += t; if (!raf) raf = requestAnimationFrame(draw); },
    replace(t) { text = t || ''; draw(); },
    setSources(list) { sources = list || []; renderSources(); markCitations(); },
    plan: renderPlan,
    tool(ev) { calc.push(ev); renderCalc(); },
    verify(v) { renderVerify(v); setCited(v); },
    fail(msg) {
      $('.status-line', el).remove();
      text += `${text ? '\n\n' : ''}> 出错：${msg}`;
      draw();
    },
    done() {
      $('.status-line', el)?.remove();
      if (raf) cancelAnimationFrame(raf);
      draw();
    },
    finish(fullText, srcs, meta) {
      text = fullText || '';
      api_.setSources(srcs);
      (meta.calc || []).forEach(c => calc.push(c));
      renderCalc();
      renderPlan(meta.plan);
      renderVerify(meta.verify, meta.error);
      setCited(meta.verify);
      api_.done();
    },
  };
  el._view = api_;
  return api_;
}

async function ask() {
  const input = $('#question');
  const question = input.value.trim();
  if (!question || state.streaming) return;
  input.value = '';
  appendUser(question);
  const view = appendAssistant();
  $('#messages').scrollTop = $('#messages').scrollHeight;
  const ctrl = new AbortController();
  state.streaming = ctrl;
  setSending(true);
  try {
    const res = await fetch('/api/chat', {
      method: 'POST', signal: ctrl.signal,
      headers: authHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ question, session_id: state.sessionId, kb_id: state.kbId, doc_ids: [...state.scope] }),
    });
    if (res.status === 401) { askToken(); throw new Error('未授权'); }
    if (!res.ok) {
      let msg = `HTTP ${res.status}`;
      try { const b = await res.json(); msg = typeof b.detail === 'string' ? b.detail : JSON.stringify(b.detail); } catch { /* ignore */ }
      throw new Error(msg);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf('\n\n')) >= 0) {
        const raw = buf.slice(0, idx);
        buf = buf.slice(idx + 2);
        const data = raw.split('\n').filter(l => l.startsWith('data:')).map(l => l.slice(5).trimStart()).join('\n');
        if (data) handleEvent(view, JSON.parse(data));
      }
    }
    view.done();
  } catch (e) {
    if (e.name === 'AbortError') view.fail('已停止生成');
    else view.fail(e.message);
  } finally {
    state.streaming = null;
    setSending(false);
    loadSessions();
  }
}
function handleEvent(view, ev) {
  switch (ev.type) {
    case 'session': state.sessionId = ev.session_id; break;
    case 'status': view.status(ev.message); break;
    case 'plan': view.plan(ev.plan); break;
    case 'sources': view.setSources(ev.sources); view.status(ev.sources.length ? `检索到 ${ev.sources.length} 条资料，生成回答` : '未检索到资料'); break;
    case 'delta': view.delta(ev.text); break;
    case 'replace': view.replace(ev.text); break;
    case 'tool': view.tool(ev); view.status(`计算：${ev.expression}`); break;
    case 'verify': view.verify(ev.verify); break;
    case 'error': view.fail(ev.message); break;
    case 'done': view.done(); break;
    default: break;
  }
}
function setSending(on) {
  const btn = $('#sendBtn');
  btn.textContent = on ? '停止' : '发送';
  btn.classList.toggle('danger', on);
}

// ---------------- 引用原文面板 ----------------
function closeSource() {
  $('#sourcePanel').classList.add('hidden');
  $$('.src-card.active').forEach(c => c.classList.remove('active'));
}

async function ensureDoc(docId) {
  if (!state.docCache[docId]) {
    try { state.docCache[docId] = await api(`/api/documents/${docId}`); } catch { return null; }
  }
  return state.docCache[docId];
}

async function openSource(msgEl, n) {
  const view = msgEl._view;
  const src = view && view.sources.find(s => s.n === n);
  $$('.src-card', msgEl.closest('.messages')).forEach(c => c.classList.toggle('active', c.closest('.msg') === msgEl && Number(c.dataset.n) === n));
  const panel = $('#sourcePanel');
  panel.classList.remove('hidden');
  const body = $('#sourceBody');
  if (!src) {
    $('#sourceTitle').textContent = `[${n}] 无效引用`;
    body.innerHTML = '<div class="err">回答中引用的编号不在本轮检索资料中。</div>';
    return;
  }
  $('#sourceTitle').textContent = `[${n}] ${src.filename}`;
  if (src.type === 'facts') return renderFactsSource(src, body);
  const doc = await ensureDoc(src.doc_id);
  const own = (src.locs || []).filter(l => l.page);
  const ctxLocs = (src.context_locs || []).filter(l => l.page);
  const locPages = [...new Set([...own, ...ctxLocs].map(l => l.page))].sort((a, b) => a - b);
  const ownPages = new Set(own.map(l => l.page));
  const meta = `<div class="src-meta">
    ${src.doc_type ? `<span class="badge brand">${esc(src.doc_type)}</span>` : ''}
    <span class="badge">${CHUNK_LABEL[src.chunk_type] || src.chunk_type}</span>
    ${src.page_start ? `<span class="badge">${pageRange(src.page_start, src.page_end)}</span>` : ''}
    <span class="badge" title="检索通道：${esc((src.via || []).join(' + '))}">相关度 ${src.score}</span>
    ${doc ? `<a href="#" class="btn small" data-open-kb style="margin-left:auto">在知识库中查看</a>` : ''}</div>
    ${src.section_path ? `<div class="section-path">章节：${esc(src.section_path)}</div>` : ''}`;
  const tableHtml = safeTableHtml(src.html);
  const content = `
    ${tableHtml ? `<div class="block-title">表格内容</div><div class="table-wrap">${tableHtml}</div>` : ''}
    ${src.asset ? `<div class="block-title">图片</div><img class="src-image" src="${assetUrl(src.doc_id, src.asset)}" alt="">` : ''}
    <div class="block-title">${src.chunk_type === 'image' ? '图片描述与 OCR 文字' : '命中切片'}</div><div class="src-text">${esc(src.content)}</div>
    ${src.context && src.context.trim() !== (src.content || '').trim() ? `<details class="ctx-box"><summary>提供给模型的完整内容（${src.context.length} 字，含命中切片前后文）</summary><div class="src-text">${esc(src.context)}</div></details>` : ''}`;
  const canPreview = doc && doc.has_preview && locPages.length;
  body.innerHTML = `${meta}<div id="srcPage"></div>${content}`;
  const kb = $('[data-open-kb]', body);
  if (kb) kb.onclick = e => {
    e.preventDefault();
    openDoc(doc.kb_id, src.doc_id, { tab: canPreview ? 'preview' : 'blocks', page: locPages[0] || 1, block: src.block_id || null });
  };
  if (!canPreview) {
    if (doc && !doc.has_preview) $('#srcPage').innerHTML = '<div class="warn-box">该文档没有版面预览（如 Excel、纯文本），下方为原文内容。</div>';
    else if (doc && doc.has_preview) $('#srcPage').innerHTML = '<div class="warn-box">该文档按原生结构解析，无法定位到具体页面，下方为原文内容。</div>';
    return;
  }
  const total = doc.page_count || doc.pages.length || 1;
  const draw = page => {
    const boxes = [
      ...ctxLocs.filter(l => l.page === page && l.bbox).map(l => ({ bbox: l.bbox, cls: 'hl-ctx', title: '前后文（一并提供给模型）' })),
      ...own.filter(l => l.page === page && l.bbox).map(l => ({ bbox: l.bbox, cls: 'hl', title: '命中切片' })),
    ];
    const legend = ctxLocs.length ? '<span class="hl-legend"><i class="lg-hit"></i>命中切片 <i class="lg-ctx"></i>前后文</span>' : '';
    const hint = locPages.length > 1 ? `<span class="muted" style="margin-left:auto">涉及 ${locPages.length} 页：${locPages.map(p => `<a href="#" data-jump="${p}"${ownPages.has(p) ? ' class="strong"' : ''}>${p}</a>`).join(' ')}</span>` : '';
    const holder = $('#srcPage');
    holder.innerHTML = pageNav(page, total, legend + hint) + pageView(src.doc_id, page, doc.pages[page - 1], boxes);
    bindPageNav(holder, page, total, draw);
    $$('[data-jump]', holder).forEach(a => a.onclick = e => { e.preventDefault(); draw(Number(a.dataset.jump)); });
    const img = $('img', holder);
    const hl = $('.hl', holder) || $('.hl-ctx', holder);
    if (img && hl) img.onload = () => hl.scrollIntoView({ block: 'center', behavior: 'smooth' });
  };
  draw(own.length ? own[0].page : locPages[0]);
}

function renderFactsSource(src, body) {
  const facts = src.facts || [];
  body.innerHTML = `<div class="src-meta"><span class="badge brand">指标事实表</span><span class="badge">${facts.length} 条</span></div>
    <div class="muted" style="margin-bottom:8px">从文档财务表格中结构化抽取的指标，标准值统一换算为“元”。点击页码查看原表所在页面。</div>
    <div class="table-wrap"><table class="tbl"><thead><tr><th>公司</th><th>原始科目</th><th>期间</th><th>原值</th><th>标准值</th><th>出处</th></tr></thead><tbody>
    ${facts.map((f, i) => `<tr><td>${esc(f.company || '')}</td><td>${esc(f.metric_raw)}${f.scope === 'parent' ? ' <span class="badge">母公司</span>' : ''}</td><td>${esc(f.period)}</td>
      <td class="num">${esc(f.value ?? '')}</td><td class="num">${esc(fmtValue(f.value_std, f.unit))}${f.currency && f.currency !== 'CNY' ? ` ${esc(f.currency)}` : ''}</td>
      <td>${esc(f.filename || '')}${f.page ? ` <a href="#" data-fact="${i}">第 ${f.page} 页</a>` : ''}${f.caption ? `<div class="muted">${esc(f.caption)}</div>` : ''}</td></tr>`).join('')}
    </tbody></table></div><div id="factPage" style="margin-top:10px"></div>`;
  $$('[data-fact]', body).forEach(a => a.onclick = async e => {
    e.preventDefault();
    const f = facts[Number(a.dataset.fact)];
    const doc = await ensureDoc(f.doc_id);
    const holder = $('#factPage');
    if (!doc || !doc.has_preview) { holder.innerHTML = '<div class="warn-box">该文档没有版面预览。</div>'; return; }
    const total = doc.page_count || doc.pages.length || 1;
    const draw = page => {
      const boxes = (f.locs || []).filter(l => l.page === page && l.bbox).map(l => ({ bbox: l.bbox, cls: 'hl', title: f.caption || '指标所在表格' }));
      holder.innerHTML = pageNav(page, total, `<span class="muted" style="margin-left:auto">${esc(doc.filename)}</span>`) + pageView(doc.id, page, doc.pages[page - 1], boxes);
      bindPageNav(holder, page, total, draw);
    };
    draw(f.page);
    holder.scrollIntoView({ behavior: 'smooth' });
  });
}

// ---------------- 事件绑定 ----------------
function bindChat() {
  // 窄屏历史对话抽屉：☰ 历史 打开，遮罩/选中会话/Esc 关闭
  const drawer = $('.sessions');
  const backdrop = $('#drawerBackdrop');
  const closeDrawer = () => { drawer.classList.remove('open'); backdrop.classList.remove('show'); };
  $('#historyToggle').onclick = () => {
    const open = drawer.classList.toggle('open');
    backdrop.classList.toggle('show', open);
  };
  backdrop.onclick = closeDrawer;
  $('#drawerClose').onclick = closeDrawer;
  $$('#tabs button').forEach(b => b.addEventListener('click', closeDrawer));
  drawer.addEventListener('click', e => {
    if (e.target.closest('.session-item') || e.target.closest('#newChat')) closeDrawer();
  });
  document.addEventListener('keydown', e => { if (e.key === 'Escape') closeDrawer(); });
  window.addEventListener('resize', () => { if (window.innerWidth > 1280) closeDrawer(); });

  $('#newChat').onclick = () => newChat();
  $('#chatKb').onchange = e => setChatKb(e.target.value);
  $('#sessionList').onclick = async e => {
    const del = e.target.closest('[data-del]');
    if (del) {
      e.stopPropagation();
      if (!await confirmBox('删除该对话？', '对话记录删除后不可恢复。', { danger: true, okText: '删除' })) return;
      await api(`/api/sessions/${del.dataset.del}`, { method: 'DELETE' });
      if (state.sessionId === del.dataset.del) newChat();
      else loadSessions();
      return;
    }
    const item = e.target.closest('.session-item');
    if (item) openSession(item.dataset.id).catch(err => toast(err.message, 'error'));
  };
  $('#askForm').onsubmit = e => {
    e.preventDefault();
    if (state.streaming) state.streaming.abort();
    else ask();
  };
  $('#question').addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      if (!state.streaming) ask();
    }
  });
  $('#messages').addEventListener('click', e => {
    const target = e.target.closest('.cite, .src-card');
    if (!target) return;
    openSource(target.closest('.msg'), Number(target.dataset.n)).catch(err => toast(err.message, 'error'));
  });
  $('#closeSource').onclick = closeSource;
  $('#scopeBtn').onclick = e => {
    e.stopPropagation();
    const menu = $('#scopeMenu');
    if (menu.classList.contains('hidden')) { renderScopeMenu(); menu.classList.remove('hidden'); } else menu.classList.add('hidden');
  };
}

function bindKbHome() {
  $('#newKb').onclick = () => kbFormDialog(null);
  $('#kbSearch').oninput = e => { state.kbQuery = e.target.value; renderKbHome(); };
  const onCard = e => {
    if (e.target.closest('[data-clear-kb-search]')) {
      state.kbQuery = '';
      $('#kbSearch').value = '';
      renderKbHome();
      return;
    }
    const menu = e.target.closest('[data-kb-menu]');
    if (menu) {
      openKbMenu(menu, state.kbs.find(k => k.id === menu.dataset.kbMenu));
      return;
    }
    const chatBtn = e.target.closest('[data-kb-chat]');
    if (chatBtn) {
      askIn(chatBtn.dataset.kbChat);
      return;
    }
    if (e.target.closest('[data-new-kb]')) {
      kbFormDialog(null);
      return;
    }
    const card = e.target.closest('[data-kb]');
    if (card) go(kbHash(card.dataset.kb));
  };
  const grid = $('#kbGrid');
  grid.onclick = onCard;
  grid.onkeydown = e => {
    if ((e.key === 'Enter' || e.key === ' ') && e.target.matches('.kb-card')) {
      e.preventDefault();
      onCard(e);
    }
  };
}

function bindKbDetail() {
  const guard = p => Promise.resolve(p).catch(err => toast(`操作失败：${err.message}`, 'error'));
  $('#kbTabs').onclick = e => {
    const b = e.target.closest('[data-kbtab]');
    if (b && state.viewKbId) go(kbHash(state.viewKbId, b.dataset.kbtab));
  };
  $('#kbHero').onclick = e => {
    const b = e.target.closest('[data-hero]');
    if (!b) return;
    if (b.dataset.hero === 'chat') {
      askIn(state.viewKbId);
      return;
    }
    if (state.kbTab !== 'docs') go(kbHash(state.viewKbId));
    $(b.dataset.hero === 'upload-dir' ? '#dirInput' : '#fileInput').click();
  };

  $('#docSearch').oninput = e => { state.docFilter.q = e.target.value; renderDocs(); };
  $('#statusFilter').onclick = e => {
    const b = e.target.closest('[data-status]');
    if (!b) return;
    state.docFilter.status = b.dataset.status;
    renderDocs();
  };
  $('#typeFilter').onchange = e => { state.docFilter.type = e.target.value; renderDocs(); };
  $('#sortBy').onchange = e => { state.docFilter.sort = e.target.value; renderDocs(); };
  const input = $('#fileInput');
  input.onchange = () => { uploadFiles([...input.files]); input.value = ''; };
  const dirInput = $('#dirInput');
  dirInput.onchange = () => {
    const { items, folders } = filesFromDirInput(dirInput);
    dirInput.value = '';
    guard(importFiles(items, { folders }));
  };

  $('#batchBar').onclick = e => {
    const b = e.target.closest('[data-batch]');
    if (!b) return;
    const ids = [...state.selected];
    const run = {
      reparse: () => reparseDocs(ids),
      enable: () => setDocsEnabled(ids, true),
      disable: () => setDocsEnabled(ids, false),
      move: () => moveDocs(ids),
      delete: () => deleteDocs(ids),
      clear: () => { state.selected.clear(); renderDocs(); },
    }[b.dataset.batch];
    guard(run());
  };

  const table = $('#docTable');
  table.addEventListener('change', e => {
    const t = e.target;
    if (t.id === 'ckAll') {
      for (const d of visibleDocs()) {
        if (t.checked) state.selected.add(d.id); else state.selected.delete(d.id);
      }
      syncSelectionDom();
    } else if (t.dataset.ck) {
      if (t.checked) state.selected.add(t.dataset.ck); else state.selected.delete(t.dataset.ck);
      syncSelectionDom();
    } else if (t.dataset.enable) {
      guard(setDocsEnabled([t.dataset.enable], t.checked));
    }
  });
  table.addEventListener('click', e => {
    if (e.target.closest('[data-pick-dir]')) {
      dirInput.click();
      return;
    }
    if (e.target.closest('[data-pick]')) {
      input.click();
      return;
    }
    if (e.target.closest('[data-clear-filter]')) {
      clearDocFilter();
      return;
    }
    const menuBtn = e.target.closest('[data-menu]');
    if (menuBtn) {
      openDocMenu(menuBtn, state.docMap[menuBtn.dataset.menu]);
      return;
    }
    if (e.target.closest('a, label, input, button')) return;
    const row = e.target.closest('.dt-row[data-id]');
    if (row) go(docHash(state.viewKbId, row.dataset.id));
  });
  table.addEventListener('keydown', e => {
    if ((e.key === 'Enter' || e.key === ' ') && e.target.matches('[data-pick]')) {
      e.preventDefault();
      input.click();
    }
  });

  // 整个知识库详情区域都可以拖入文件上传。
  const detail = $('#kbDetail');
  let dragDepth = 0;
  const hasFiles = e => e.dataTransfer && [...e.dataTransfer.types].includes('Files');
  detail.addEventListener('dragenter', e => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    dragDepth++;
    detail.classList.add('dragging');
  });
  detail.addEventListener('dragover', e => { if (hasFiles(e)) e.preventDefault(); });
  detail.addEventListener('dragleave', e => {
    if (!hasFiles(e)) return;
    dragDepth = Math.max(0, dragDepth - 1);
    if (!dragDepth) detail.classList.remove('dragging');
  });
  detail.addEventListener('drop', e => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    dragDepth = 0;
    detail.classList.remove('dragging');
    if (state.kbTab !== 'docs') go(kbHash(state.viewKbId));
    guard(filesFromDrop(e.dataTransfer).then(({ items, folders }) => importFiles(items, { folders })));
  });

  $('#retrieveForm').onsubmit = e => { e.preventDefault(); runRetrieve(); };
  $('#retrieveResult').onclick = e => {
    const example = e.target.closest('[data-example]');
    if (example) {
      $('#retrieveQuery').value = example.textContent;
      runRetrieve();
      return;
    }
    const sources = (state.retrieve.result || {}).sources || [];
    const hit = e.target.closest('.hit');
    if (!hit) return;
    const expand = e.target.closest('[data-expand]');
    if (expand) {
      expand.textContent = hit.classList.toggle('open') ? '收起' : '展开全文';
      return;
    }
    if (e.target.closest('[data-open]')) {
      e.preventDefault();
      const s = sources.filter(x => x.type === 'chunk')[Number(hit.dataset.hit)];
      const pages = [...new Set((s.locs || []).filter(l => l.page).map(l => l.page))];
      const doc = state.docMap[s.doc_id];
      const preview = doc && doc.has_preview && pages.length;
      openDoc(state.viewKbId, s.doc_id, { tab: preview ? 'preview' : 'blocks', page: pages[0] || 1, block: s.block_id || null });
    }
  };
}

// ---------------- 切片策略 ----------------
const FALLBACK_RULE = '*';
const RULE_ACTION = { create: '新建', update: '修改', delete: '改回通用规则', restore: '恢复', reset: '恢复系统默认' };
const PARAM_SHORT = {
  child_size: v => `小段 ${v} 字`, child_overlap: v => `重叠 ${v} 字`, parent_size: v => `上下文 ${v} 字`,
  table_chunk_chars: v => `大表分段 ${v} 字`, table_row_chunks: v => (v ? '表格按行另存' : '关闭表格按行另存'),
  table_row_max_rows: v => `按行上限 ${v} 行`, whole_max_chars: v => `整份上限 ${v} 字`,
};
const PARAM_UNIT = {
  child_size: '字', child_overlap: '字', parent_size: '字',
  table_chunk_chars: '字', table_row_max_rows: '行', whole_max_chars: '字',
};
const STRATEGY_META = {
  auto: { short: '通用推荐', icon: 'sparkles' },
  section: { short: '年报 / 招股书', icon: 'pages' },
  article: { short: '制度 / 合同', icon: 'layers' },
  qa: { short: '访谈 / 问询', icon: 'chat' },
  whole: { short: '证照 / 短文', icon: 'doc' },
};
const rules = {
  data: null, tab: 'list', filter: 'all', kbId: '', q: '', logFilter: '', poll: null, jobs: {},
  preview: {
    source: 'kb', kbId: '', docType: '', q: '', docs: [], docId: '', sample: null, pollTimer: null,
    strategy: '', params: null, result: null, lastDocId: '', saveType: '', loading: false,
    dirty: false, error: '', open: new Set(), view: 'after', chunkType: 'all',
    onlyFlagged: false, search: '', showExample: false,
  },
};

function ruleUsedTitle(r) { return `${r.strategy_label}（${r.rule_label} 第 ${r.version} 版）`; }
function fmtFull(iso) { return (iso || '').replace('T', ' ').slice(0, 16); }
function strategyOf(key) {
  return ((rules.data && rules.data.strategies) || []).find(s => s.key === key) || { key, label: key, params: [] };
}
function ruleTypeLabel(docType) {
  if (docType === FALLBACK_RULE) return '通用规则';
  const t = rules.data.types.find(x => x.doc_type === docType);
  return t ? t.label : docType;
}
function ruleEntry(docType) {
  return docType === FALLBACK_RULE ? rules.data.fallback : rules.data.types.find(x => x.doc_type === docType);
}
function effectiveRule(docType) {
  const t = docType && docType !== FALLBACK_RULE && rules.data.types.find(x => x.doc_type === docType);
  return t && !t.follows_fallback ? t : rules.data.fallback;
}
function paramsFor(strategy, rule) {
  const base = { ...rules.data.defaults[strategy] };
  if (rule && rule.strategy === strategy) Object.keys(base).forEach(k => { if (rule.params[k] !== undefined) base[k] = rule.params[k]; });
  return base;
}
function fmtParam(key, v) {
  if (v === undefined || v === null) return '—';
  return rules.data.params[key].type === 'bool' ? (v ? '开' : '关') : String(v);
}
function paramSummary(strategy, params) {
  return strategyOf(strategy).params
    .filter(k => params && params[k] !== undefined && !(k === 'table_row_max_rows' && !params.table_row_chunks))
    .map(k => PARAM_SHORT[k](params[k])).join(' · ');
}
function paramDiffHtml(strategy, params) {
  const def = rules.data.defaults[strategy] || {};
  const diff = strategyOf(strategy).params.filter(k => params && params[k] !== undefined && params[k] !== def[k]
    && !(k === 'table_row_max_rows' && !params.table_row_chunks));
  if (!diff.length) return '<span class="muted">默认参数</span>';
  return `<div class="param-chips">${diff.map(k =>
    `<span class="pchip" title="${esc(rules.data.params[k].label)}：默认 ${esc(fmtParam(k, def[k]))}">${esc(PARAM_SHORT[k](params[k]))}</span>`).join('')}</div>`;
}
function strategyHow(key) {
  const s = strategyOf(key);
  return `<b>${esc(s.label)}</b>：${esc(s.how)}<div class="how-ex">示例：${esc(s.example)}</div>`;
}

// ---- 参数表单：紧凑双列 + 单位后缀 + 悬停说明 + 联动禁用 + 即时校验 ----
function paramField(k, value, def, compact = false, disabled = false) {
  const s = rules.data.params[k];
  const changed = value !== def;
  if (s.type === 'bool') {
    return `<div class="pf pf-bool${changed ? ' changed' : ''}">
      <label class="pf-switch-row">
        <span class="pf-name">${esc(s.label)}<i class="pf-help" title="${esc(s.help)}">${icon('help', 13)}</i></span>
        <span class="switch"><input type="checkbox" data-param="${k}" ${value ? 'checked' : ''}><i></i></span>
      </label>
      ${compact ? '' : `<small class="pf-desc">${esc(s.help)}</small>`}
    </div>`;
  }
  const unit = PARAM_UNIT[k] || '';
  return `<div class="pf${changed ? ' changed' : ''}${disabled ? ' is-disabled' : ''}" data-pf="${k}">
    <div class="pf-head">
      <label class="pf-name" for="pf_${k}">${esc(s.label)}<i class="pf-help" title="${esc(s.help)}（范围 ${s.min}～${s.max}）">${icon('help', 13)}</i></label>
      <span class="pf-def">默认 ${esc(def)}</span>
    </div>
    <div class="pf-input">
      <input id="pf_${k}" type="number" data-param="${k}" min="${s.min}" max="${s.max}" step="${s.step || 1}" value="${esc(value)}" ${disabled ? 'disabled' : ''}>
      ${unit ? `<span class="pf-unit">${unit}</span>` : ''}
    </div>
    <div class="param-err" data-param-err="${k}"></div>
    ${compact ? '' : `<small class="pf-desc">${esc(s.help)}（${s.min}～${s.max}）</small>`}
  </div>`;
}
function paramFields(strategy, values, { compact = false } = {}) {
  const def = rules.data.defaults[strategy];
  const keys = strategyOf(strategy).params;
  const common = keys.filter(k => rules.data.params[k].common);
  const adv = keys.filter(k => !rules.data.params[k].common);
  const rowOff = values.table_row_chunks === false;
  const changedAdv = adv.filter(k => values[k] !== def[k] && !(k === 'table_row_max_rows' && rowOff)).length;
  const singleCls = common.length === 1 ? ' single' : '';
  return `<div class="param-grid${compact ? ' compact' : ''}${singleCls}">${common.map(k => paramField(k, values[k], def[k], compact)).join('')}</div>
    ${adv.length ? `<details class="adv-params" ${changedAdv ? 'open' : ''}>
      <summary><span>高级参数</span><span class="adv-meta">${changedAdv ? `<b class="adv-changed">已改 ${changedAdv} 项</b>` : `${adv.length} 项默认`}</span></summary>
      <div class="param-grid${compact ? ' compact' : ''}">${adv.map(k => paramField(k, values[k], def[k], compact, k === 'table_row_max_rows' && rowOff)).join('')}</div>
    </details>` : ''}`;
}
function syncParamDeps(root) {
  const rowCb = $('[data-param="table_row_chunks"]', root);
  const maxEl = $('[data-param="table_row_max_rows"]', root);
  if (!rowCb || !maxEl) return;
  const off = !rowCb.checked;
  maxEl.disabled = off;
  const wrap = maxEl.closest('.pf');
  if (wrap) wrap.classList.toggle('is-disabled', off);
}
function readParams(root) {
  const out = {};
  $$('[data-param]', root).forEach(el => { out[el.dataset.param] = el.type === 'checkbox' ? el.checked : Number(el.value); });
  return out;
}
function paramErrors(root) {
  const errs = {};
  const val = {};
  $$('[data-param]', root).forEach(el => {
    const k = el.dataset.param;
    if (el.type === 'checkbox' || el.disabled) return;
    const s = rules.data.params[k];
    const raw = el.value.trim();
    const n = Number(raw);
    if (raw === '' || !Number.isInteger(n)) errs[k] = '请填写整数';
    else if (n < s.min || n > s.max) errs[k] = `需在 ${s.min}～${s.max} 之间`;
    else val[k] = n;
  });
  if (val.child_overlap !== undefined && val.child_size !== undefined && val.child_overlap * 2 > val.child_size) {
    errs.child_overlap = `不能超过检索小段的一半（最多 ${Math.floor(val.child_size / 2)}）`;
  }
  if (val.child_size !== undefined && val.parent_size !== undefined && val.child_size > val.parent_size) {
    errs.child_size = `不能大于上下文字数（${val.parent_size}）`;
  }
  return errs;
}
function showParamErrors(root) {
  syncParamDeps(root);
  const errs = paramErrors(root);
  $$('[data-param-err]', root).forEach(e => { e.textContent = errs[e.dataset.paramErr] || ''; });
  $$('[data-param]', root).forEach(el => {
    const inv = Boolean(errs[el.dataset.param]);
    el.classList.toggle('invalid', inv);
    const wrap = el.closest('.pf-input');
    if (wrap) wrap.classList.toggle('invalid', inv);
  });
  if (Object.keys(errs).some(k => !rules.data.params[k].common)) {
    const adv = $('.adv-params', root);
    if (adv) adv.open = true;
  }
  return errs;
}
function checkParams(root) {
  const errs = showParamErrors(root);
  const k = Object.keys(errs)[0];
  if (k) throw new Error(`「${rules.data.params[k].label}」${errs[k]}`);
}

function ruleEditorHtml(strategy, values, extra = '') {
  return `<div class="form rule-editor">
    <div class="field-title">切片方式</div>
    <div class="strategy-pick">${rules.data.strategies.map(s => {
      const m = STRATEGY_META[s.key] || {};
      return `<label class="${s.key === strategy ? 'on' : ''}">
        <input type="radio" name="strategy" value="${s.key}" ${s.key === strategy ? 'checked' : ''}>
        <span class="sp-top"><b>${esc(s.label)}</b><i class="sp-check">${icon('check', 12)}</i></span>
        <small>${esc(m.short || s.fit)}</small></label>`;
    }).join('')}</div>
    <div class="strategy-how" data-how>${strategyHow(strategy)}</div>
    <div class="field-title with-action"><span>参数配置</span><button type="button" class="link" data-reset-params>恢复默认参数</button></div>
    <div class="switch-note" data-switch-note></div>
    <div data-params>${paramFields(strategy, values)}</div>
    ${extra}</div>`;
}
function bindRuleEditor(root, rule) {
  const current = () => $('[name=strategy]:checked', root).value;
  root.onchange = e => {
    if (e.target.dataset.param === 'table_row_chunks') {
      showParamErrors(root);
      return;
    }
    if (e.target.name !== 'strategy') return;
    const key = e.target.value;
    $$('.strategy-pick label', root).forEach(l => l.classList.toggle('on', $('input', l).value === key));
    $('[data-how]', root).innerHTML = strategyHow(key);
    $('[data-params]', root).innerHTML = paramFields(key, paramsFor(key, rule));
    $('[data-switch-note]', root).textContent = rule && rule.strategy === key
      ? '已切回当前生效切法，参数恢复为当前设置。'
      : `已切换为「${strategyOf(key).label}」，参数已设为该切法默认值。`;
  };
  root.oninput = e => { if (e.target.dataset.param) showParamErrors(root); };
  root.onclick = e => {
    if (!e.target.closest('[data-reset-params]')) return;
    $('[data-params]', root).innerHTML = paramFields(current(), rules.data.defaults[current()]);
    $('[data-switch-note]', root).textContent = '参数已恢复为默认值，保存后生效。';
  };
}

// ---- 数据与顶栏概览 ----
function ruleKbName() {
  if (!rules.kbId) return '';
  const kb = state.kbs.find(k => k.id === rules.kbId);
  return kb ? kb.name : '';
}
async function loadRules() {
  if (rules.kbId && state.kbs.length && !state.kbs.some(k => k.id === rules.kbId)) rules.kbId = '';
  const qs = rules.kbId ? `?kb_id=${encodeURIComponent(rules.kbId)}` : '';
  rules.data = await api(`/api/chunk-rules${qs}`);
  renderRuleChrome();
  return rules.data;
}
function renderRuleChrome() {
  const d = rules.data;
  if (!d) return;
  const page = $('.rules-page');
  if (page) page.classList.toggle('is-preview', rules.tab === 'preview');
  const kbName = ruleKbName();
  const scopePrefix = kbName ? `「${kbName}」` : '';
  const ownCount = d.types.filter(t => t.own && t.own.enabled).length;
  const docTotal = d.types.reduce((n, t) => n + t.doc_count + t.active_count, 0);
  const staleTotal = d.types.reduce((n, t) => n + t.stale_count, 0);
  const logTotal = (d.fallback.log_count || 0) + d.types.reduce((n, t) => n + (t.log_count || 0), 0);

  const rebuildAll = $('#rulesRebuildAll');
  if (rebuildAll) {
    rebuildAll.classList.toggle('hidden', !staleTotal || Boolean(d.active_total));
    rebuildAll.innerHTML = `${ICON.refresh}重建${scopePrefix ? '当前库' : '全部'}待更新（${staleTotal}）`;
  }
  const bStale = $('#tabBadgeStale');
  if (bStale) {
    bStale.textContent = staleTotal || '';
    bStale.className = `tab-badge${staleTotal ? ' warn' : ' hidden'}`;
  }
  const bLogs = $('#tabBadgeLogs');
  if (bLogs) {
    bLogs.textContent = logTotal || '';
    bLogs.className = `tab-badge${logTotal ? '' : ' hidden'}`;
  }

  const statsEl = $('#rulesStats');
  if (!statsEl) return;
  const syncCard = d.active_total
    ? { ico: 'refresh', cls: 'brand spin', val: `${d.active_total} 份重建中`, label: '后台按新规则重切，自动刷新' }
    : staleTotal
      ? { ico: 'alert', cls: 'warn', val: `${staleTotal} 份待重建`, label: `${scopePrefix || '全部知识库'}有旧规则切片待重建` }
      : { ico: 'check', cls: 'ok', val: '全部已同步', label: docTotal ? `${scopePrefix || '全部知识库'}文件均为最新规则` : `${scopePrefix || '当前'}暂无已入库文件` };
  const fbLabel = strategyOf(d.fallback.strategy).label;
  statsEl.innerHTML = `
    <div class="stat"><span class="ico">${icon('sparkles', 18)}</span>
      <div><b>${esc(fbLabel)}</b><span>通用规则 · ${scopePrefix ? `${esc(scopePrefix)}覆盖` : '覆盖'} ${d.fallback.doc_count + d.fallback.active_count} 份</span></div></div>
    <div class="stat"><span class="ico">${icon('sliders', 18)}</span>
      <div><b>${ownCount} <small>/ ${d.types.length}</small></b><span>已单独配置文件类型</span></div></div>
    <div class="stat"><span class="ico">${icon('doc', 18)}</span>
      <div><b>${docTotal}</b><span title="${esc(kbName ? `${kbName}中的已入库文档数` : '全部知识库已纳管文档总数')}">${esc(kbName ? `${kbName} · 文档数` : '已纳管文档总数')}</span></div></div>
    <div class="stat"><span class="ico ${syncCard.cls}">${icon(syncCard.ico, 18)}</span>
      <div><b>${esc(syncCard.val)}</b><span title="${esc(syncCard.label)}">${esc(syncCard.label)}</span></div></div>`;
}

function scheduleRulePoll() {
  clearTimeout(rules.poll);
  if (!rules.data || !rules.data.active_total) {
    if (Object.keys(rules.jobs).length) {
      rules.jobs = {};
      toast('全部切片重建完成');
    }
    return;
  }
  rules.poll = setTimeout(async () => {
    if (state.view !== 'rules') return;
    try {
      await loadRules();
      if (rules.tab === 'list') renderRuleList($('#rulePanel'));
    } catch { /* 下一轮再试 */ }
    scheduleRulePoll();
  }, 2000);
}
async function refreshRules() {
  await loadRules();
  if (state.view === 'rules') renderRuleTab();
}
async function showRules(tab) {
  rules.tab = tab;
  $$('#ruleTabs button').forEach(b => b.classList.toggle('active', b.dataset.ruletab === tab));
  const box = $('#rulePanel');
  const page = $('.rules-page');
  if (page) page.classList.toggle('is-preview', tab === 'preview');
  if (!rules.data) box.innerHTML = '<div class="muted" style="padding:20px">加载中…</div>';
  try {
    await loadRules();
  } catch (e) {
    box.innerHTML = `<div class="err">加载失败：${esc(e.message)}</div>`;
    return;
  }
  if (state.view === 'rules' && rules.tab === tab) renderRuleTab();
}
function renderRuleTab() {
  const box = $('#rulePanel');
  box.className = `kb-panel${rules.tab === 'preview' ? ' pv-panel' : ''}`;
  box.onclick = box.onchange = box.oninput = box.onsubmit = box.onkeydown = null;
  renderRuleChrome();
  const run = { list: renderRuleList, preview: renderRulePreview, logs: renderRuleLogs, strategies: renderStrategies }[rules.tab];
  Promise.resolve(run(box)).catch(e => { box.innerHTML = `<div class="err">加载失败：${esc(e.message)}</div>`; });
  scheduleRulePoll();
}

// ---- 规则列表 ----
function docsCell(t, key) {
  const total = t.doc_count + t.active_count;
  if (!total) return '<span class="muted">0 份</span>';
  let status = '<span class="badge ok" title="都已按当前规则切好">最新</span>';
  if (t.active_count) {
    const job = rules.jobs[key];
    status = `<span class="badge brand">${job ? `重建中 ${Math.max(0, job - t.active_count)}/${job}` : `处理中 ${t.active_count}`}</span>`;
  } else if (t.stale_count) {
    status = `<button type="button" class="badge warn link" data-act="stale" data-type="${esc(key)}" title="点击查看待重建文件">${t.stale_count} 份待重建</button>`;
  }
  return `<span class="doc-num">${total} 份</span>${status}`;
}
function ruleRowHtml(t) {
  const s = strategyOf(t.strategy);
  const own = t.own;
  const key = t.doc_type;
  let ruleCell = `<span class="badge brand">${esc(s.label)}</span>`;
  let paramCell = paramDiffHtml(t.strategy, t.params);
  if (t.follows_fallback) {
    ruleCell = own && !own.enabled
      ? `<span class="badge warn">已停用</span><span class="muted" style="margin-left:6px;font-size:12px">暂用通用 · ${esc(s.label)}</span>`
      : `<span class="badge ghost">通用 · ${esc(s.label)}</span>`;
    paramCell = '<span class="muted">跟随通用规则</span>';
  }
  const when = own ? `第 ${own.version} 版 · ${fmtFull(own.updated_at)} 保存` : '未单独配置，跟随通用规则';
  const ver = `<span class="badge${t.is_default ? '' : ' custom'}" title="${esc(when)}">${t.is_default ? '系统默认' : `已自定义 v${own ? own.version : 1}`}</span>`;
  const ops = `
    <button type="button" class="icon-btn tip" data-act="preview" data-type="${esc(key)}" data-tip="试切预览" aria-label="试切预览">${ICON.eye}</button>
    <button type="button" class="icon-btn tip" data-act="edit" data-type="${esc(key)}" data-tip="${own ? '编辑规则' : '单独配置'}" aria-label="编辑">${ICON.edit}</button>
    <button type="button" class="icon-btn tip" data-act="more" data-menu="" data-type="${esc(key)}" data-tip="更多操作" aria-label="更多操作">${ICON.more}</button>`;
  return `<div class="rt-row${t.stale_count ? ' has-stale' : ''}">
    <div class="rt-name"><b>${esc(t.label)}</b><small class="mono">${esc(t.doc_type)}</small></div>
    <div>${ruleCell}</div>
    <div class="rt-params">${paramCell}</div>
    <div class="rt-ver">${ver}</div>
    <div class="rt-docs">${docsCell(t, key)}</div>
    <div class="rt-ops">${ops}</div>
  </div>`;
}
function fallbackCardHtml(fb) {
  const s = strategyOf(fb.strategy);
  const when = `第 ${fb.version} 版 · ${fmtFull(fb.updated_at)} 保存`;
  return `<div class="fallback-card">
    <div class="fb-left">
      <span class="fb-ico">${icon('sparkles', 18)}</span>
      <div class="fb-info">
        <div class="fb-title"><b>通用规则（兜底策略）</b>
          <span class="badge brand">${esc(s.label)}</span>
          <span class="badge${fb.is_default ? '' : ' custom'}" title="${esc(when)}">${fb.is_default ? '系统默认' : `已自定义 v${fb.version}`}</span>
        </div>
        <div class="fb-sub">所有未单独配置或规则已停用的文件类型均按此切法执行 · 参数：${paramDiffHtml(fb.strategy, fb.params)}</div>
      </div>
    </div>
    <div class="fb-right">
      <div class="rt-docs">${docsCell(fb, FALLBACK_RULE)}</div>
      <div class="fb-actions">
        <button type="button" class="btn small" data-act="preview" data-type="${FALLBACK_RULE}">${ICON.eye}试切</button>
        <button type="button" class="btn small primary" data-act="edit" data-type="${FALLBACK_RULE}">${ICON.edit}编辑</button>
        <button type="button" class="icon-btn tip" data-act="more" data-menu="" data-type="${FALLBACK_RULE}" data-tip="更多操作" aria-label="更多操作">${ICON.more}</button>
      </div>
    </div>
  </div>`;
}
function resetHint(t, fallback) {
  const def = t.system_default;
  if (!def) return '恢复成系统默认：这类文件用通用规则切';
  return `恢复成系统默认：${fallback ? '通用规则' : '这类文件'}用「${strategyOf(def.strategy).label}」，${paramSummary(def.strategy, def.params)}`;
}
function updateRuleListContent(box) {
  const d = rules.data;
  const rawQ = rules.q.trim();
  const q = rawQ.toLowerCase();
  const kbName = ruleKbName();
  const hasDocs = t => t.doc_count > 0 || t.active_count > 0;
  const matchQuery = t => !q || `${t.label} ${t.doc_type} ${strategyOf(t.strategy).label}`.toLowerCase().includes(q);
  const counts = {
    all: d.types.length,
    docs: d.types.filter(hasDocs).length,
    custom: d.types.filter(t => t.own && t.own.enabled).length,
    stale: d.types.filter(t => t.stale_count > 0).length,
  };
  if (rules.filter === 'stale' && !counts.stale) rules.filter = 'all';
  const rank = t => (t.stale_count || t.active_count ? 0 : (hasDocs(t) ? 1 : (t.own && t.own.enabled ? 2 : 3)));
  const types = d.types
    .filter(t => {
      if (rules.filter === 'docs' && !hasDocs(t)) return false;
      if (rules.filter === 'custom' && !(t.own && t.own.enabled)) return false;
      if (rules.filter === 'stale' && !t.stale_count) return false;
      return matchQuery(t);
    })
    .map((t, i) => [t, rank(t), i])
    .sort((a, b) => a[1] - b[1] || a[2] - b[2])
    .map(x => x[0]);

  const jobs = Object.keys(rules.jobs);
  const jobTotal = jobs.reduce((n, k) => n + rules.jobs[k], 0);
  const banner = d.active_total
    ? `<div class="rebuild-banner">${ICON.refresh}<span>${jobTotal ? `正在按新规则重建：已完成 ${Math.max(0, jobTotal - d.active_total)} / ${jobTotal} 份` : `有 ${d.active_total} 份文件正在后台处理`}，每 2 秒自动更新状态。</span></div>`
    : '';
  const segs = [
    ['all', '全部', counts.all, '显示全部文件类型（有文件或已单独配置的优先排在前面）'],
    ['docs', '已有文件', counts.docs, kbName ? `仅显示「${kbName}」中有已入库文件的类型` : '仅显示有已入库文件的类型'],
    ['custom', '已单独配置', counts.custom, '仅显示已单独配置切片规则的文件类型'],
    ...(counts.stale ? [['stale', '待重建', counts.stale, '仅显示存在待重建文件的文件类型']] : []),
  ];
  let emptyHtml = `<div class="empty-list muted">${rules.filter === 'docs' && kbName ? `「${esc(kbName)}」中暂无已入库文件` : '当前筛选下暂无文件类型'}</div>`;
  if (!types.length && q) {
    const allHits = rules.filter !== 'all' ? d.types.filter(matchQuery).length : 0;
    emptyHtml = allHits
      ? `<div class="empty-list muted">当前分组下没有匹配「${esc(rawQ)}」的文件类型 <button type="button" class="link" data-rf="all">在全部类型中查看（${allHits} 类）</button> · <button type="button" class="link" data-clear-rule-search>清除搜索</button></div>`
      : `<div class="empty-list muted">没有匹配「${esc(rawQ)}」的文件类型 <button type="button" class="link" data-clear-rule-search>清除搜索</button></div>`;
  }
  const searchHint = q && types.length
    ? `<div class="muted rule-foot">搜索「${esc(rawQ)}」匹配 ${types.length} 类。<button type="button" class="link" data-clear-rule-search>清除搜索</button></div>`
    : '';
  const kbOpts = `<option value="">全部知识库</option>` + state.kbs.map(k =>
    `<option value="${esc(k.id)}" ${k.id === rules.kbId ? 'selected' : ''}>${esc(k.name)}（${k.done_count ?? k.doc_count ?? 0}）</option>`).join('');
  const kbSel = $('#ruleKbSelect', box);
  if (kbSel) {
    setHtml(kbSel, kbOpts);
    kbSel.value = rules.kbId;
  }
  setHtml($('#ruleBanner', box), banner);
  setHtml($('#ruleFallback', box), fallbackCardHtml(d.fallback));
  setHtml($('#ruleFilterSeg', box), segs.map(([k, label, n, tip]) =>
    `<button type="button" data-rf="${k}" class="${rules.filter === k ? 'active' : ''}" title="${esc(tip)}">${label}<em>${n}</em></button>`).join(''));
  setHtml($('#ruleTableWrap', box), `<div class="rule-table">
      <div class="rt-row rt-head"><div>文件类型</div><div>使用切法</div><div>参数调整</div><div>规则状态</div><div>${esc(kbName ? `${kbName}文件` : '已入库文件')}</div><div>操作</div></div>
      ${types.length ? types.map(ruleRowHtml).join('') : emptyHtml}
    </div>${searchHint}`);
}
function renderRuleList(box) {
  if (!$('#ruleListShell', box)) {
    box.innerHTML = `<div id="ruleListShell">
      <div id="ruleBanner"></div>
      <div id="ruleFallback"></div>
      <div class="toolbar rules-toolbar">
        <div class="seg" id="ruleFilterSeg"></div>
        <div class="rules-toolbar-right">
          <label class="inline-select">知识库<select id="ruleKbSelect" title="按知识库统计已入库文件及限定重建范围"></select></label>
          <label class="search">${ICON.search}<input type="search" id="ruleSearch" placeholder="搜索文件类型或切法" value="${esc(rules.q)}"></label>
        </div>
      </div>
      <div id="ruleTableWrap"></div>
      <p class="muted rule-foot">规则对全部知识库生效；切换右上角「知识库」可按指定库查看文件分布并仅对该库执行重建。上传时自动识别文件类型（可在文件详情中修改类型）。</p>
    </div>`;
  }
  const kbSel = $('#ruleKbSelect', box);
  if (kbSel) {
    kbSel.onchange = async e => {
      rules.kbId = e.target.value;
      try {
        await loadRules();
        if (state.view === 'rules' && rules.tab === 'list') updateRuleListContent(box);
      } catch (err) {
        toast(`切换知识库失败：${err.message}`, 'error');
      }
    };
  }
  const inp = $('#ruleSearch', box);
  if (inp) {
    if (document.activeElement !== inp && inp.value !== rules.q) inp.value = rules.q;
    inp.oninput = e => {
      rules.q = e.target.value;
      updateRuleListContent(box);
    };
    inp.onkeydown = e => {
      if (e.key === 'Escape' && rules.q) {
        rules.q = '';
        inp.value = '';
        updateRuleListContent(box);
      }
    };
  }
  updateRuleListContent(box);
  box.onclick = e => {
    if (e.target.closest('[data-clear-rule-search]')) {
      rules.q = '';
      const search = $('#ruleSearch', box);
      if (search) search.value = '';
      return updateRuleListContent(box);
    }
    const rf = e.target.closest('[data-rf]');
    if (rf) { rules.filter = rf.dataset.rf; return updateRuleListContent(box); }
    const btn = e.target.closest('[data-act]');
    if (!btn) return;
    const type = btn.dataset.type;
    if (btn.dataset.act === 'more') return openRuleMenu(btn, type);
    const run = { edit: () => editRule(type), preview: () => previewRule(type), stale: () => showStale(type) }[btn.dataset.act];
    Promise.resolve(run()).catch(err => toast(`操作失败：${err.message}`, 'error'));
  };
}

function openRuleMenu(anchor, docType) {
  const t = ruleEntry(docType);
  const rebuildHint = !t.doc_count ? '暂无文件' : (t.active_count ? '正在处理' : (t.stale_count ? `${t.stale_count} 份待重建` : '已是最新'));
  openMenu(anchor, [
    { label: '试切预览', icon: 'eye', run: () => previewRule(docType) },
    { label: '按当前规则重建', icon: 'refresh', hint: rebuildHint, disabled: !t.doc_count || Boolean(t.active_count), run: () => rebuildRule(docType) },
    { label: '查看变更记录', icon: 'pages', hint: t.log_count ? `${t.log_count} 条` : '暂无记录', disabled: !t.log_count,
      run: () => { rules.logFilter = docType; go('#rules/logs'); } },
    '-',
    { label: '恢复系统默认', icon: 'undo', hint: t.is_default ? '已是默认' : '', disabled: t.is_default, run: () => resetRule(docType) },
  ]);
}

async function editRule(docType) {
  const fallback = docType === FALLBACK_RULE;
  const t = ruleEntry(docType);
  const own = fallback ? t : t.own;
  const start = own || rules.data.fallback;
  const extra = `${fallback ? '' : `<label class="chk" style="margin:6px 0 10px"><input type="checkbox" name="enabled" ${!own || own.enabled ? 'checked' : ''}>启用这条单独规则（取消勾选则暂用通用规则）</label>`}
    <label>修改说明（可选）<input name="note" maxlength="200" placeholder="例如：访谈记录改按问答切，避免问答被拆散"></label>
    <div class="dlg-side-actions">
      <button type="button" class="btn small" data-go-preview>${ICON.eye}去试切工作台验证</button>
      ${t.is_default ? '' : `<button type="button" class="btn small" data-go-reset title="${esc(resetHint(t, fallback))}">${ICON.undo}恢复系统默认</button>`}
    </div>`;
  const intro = fallback ? '通用规则用于所有未单独配置的文件类型，不能停用。'
    : `仅作用于识别为「${t.label}」的文件。${own ? '' : '当前跟随通用规则，保存后将启用此处独立配置。'}`;
  const body = $('#dlgBody');
  let next = null;
  const done = openDialog({
    title: fallback ? '编辑通用规则' : `${own ? '编辑' : '单独配置'}「${t.label}」的切片规则`,
    html: `<p class="dlg-msg hint">${esc(intro)}</p>${ruleEditorHtml(start.strategy, paramsFor(start.strategy, start), extra)}`,
    okText: '保存规则', wide: true,
    onOk: async root => {
      checkParams(root);
      const strategy = $('[name=strategy]:checked', root).value;
      const enabled = fallback ? true : $('[name=enabled]', root).checked;
      return api(`/api/chunk-rules/${encodeURIComponent(docType)}`, {
        method: 'PUT', json: { strategy, params: readParams(root), enabled, note: $('[name=note]', root).value.trim() },
      });
    },
  });
  bindRuleEditor(body, start);
  const editorClick = body.onclick;
  body.onclick = e => {
    if (e.target.closest('[data-go-preview]')) {
      if (Object.keys(showParamErrors(body)).length) return;
      next = { act: 'preview', strategy: $('[name=strategy]:checked', body).value, params: readParams(body) };
      $('#dlgCancel').click();
    } else if (e.target.closest('[data-go-reset]')) {
      next = { act: 'reset' };
      $('#dlgCancel').click();
    } else {
      editorClick(e);
    }
  };
  const saved = await done;
  if (next && next.act === 'preview') return previewRule(docType, next);
  if (next && next.act === 'reset') return resetRule(docType);
  if (!saved) return;
  await afterRuleSaved(docType);
}

async function afterRuleSaved(docType, message = '规则已保存') {
  await refreshRules();
  const now = ruleEntry(docType);
  if (now && now.stale_count) return rebuildRule(docType, { justSaved: true });
  toast(message);
}

async function rebuildAllStale() {
  const stale = rules.data.types.reduce((n, t) => n + t.stale_count, 0);
  if (!stale) return;
  const kbName = ruleKbName();
  const scopeText = kbName ? `「${kbName}」中` : '全部知识库中';
  const ok = await confirmBox(`重建${kbName ? `「${kbName}」` : '全部'}待更新文件？`,
    `${scopeText}共有 ${stale} 份已入库文件不是按最新规则切的。重建只重新切片和计算向量，不重新解析原文。`,
    { okText: `开始重建（${stale} 份）` });
  if (!ok) return;
  const res = await api('/api/chunk-rules/rebuild', { method: 'POST', json: { doc_type: 'all', scope: 'stale', kb_id: rules.kbId } });
  if (!res.queued) return toast('没有需要重建的文件');
  rules.jobs.all = (rules.jobs.all || 0) + res.queued;
  toast(`已提交 ${res.queued} 份文件按最新规则重建`);
  state.docsLoaded = false;
  if (rules.tab !== 'list') go('#rules');
  else await refreshRules();
}

async function rebuildRule(docType, { justSaved = false } = {}) {
  const fallback = docType === FALLBACK_RULE;
  const t = ruleEntry(docType);
  const kbName = ruleKbName();
  const kbTag = kbName ? `「${kbName}」中的` : '';
  const label = fallback ? `${kbTag}通用规则文件` : `${kbTag}「${t.label}」`;
  const ok = await openDialog({
    title: justSaved ? '规则已保存，是否立即重建旧文件？' : '按当前规则重建',
    html: `<p class="dlg-msg">${esc(label)}共有 <b>${t.doc_count}</b> 份已入库文件，其中 <b>${t.stale_count}</b> 份不是按当前规则切的。</p>
      <div class="rebuild-opts">
        <label class="rb-opt${t.stale_count ? '' : ' disabled'}"><input type="radio" name="scope" value="stale" ${t.stale_count ? 'checked' : 'disabled'}>
          <div><b>只重建待更新的 ${t.stale_count} 份</b><small>推荐：跳过已按当前规则切好的文档</small></div></label>
        <label class="rb-opt"><input type="radio" name="scope" value="all" ${t.stale_count ? '' : 'checked'}>
          <div><b>全部 ${t.doc_count} 份都重新切片</b><small>按当前规则全量重切并重建向量</small></div></label>
      </div>
      <p class="dlg-msg hint">重建仅重新切片与计算向量，不重新解析原文或图片。${justSaved ? '也可稍后在规则列表中重建。' : ''}</p>`,
    okText: '开始重建',
    cancelText: justSaved ? '稍后再说' : '取消',
    onOk: root => api('/api/chunk-rules/rebuild', {
      method: 'POST', json: { doc_type: docType, scope: $('[name=scope]:checked', root).value, kb_id: rules.kbId },
    }),
  });
  if (!ok) {
    if (justSaved) toast('已保存，可稍后再重建');
    return;
  }
  if (!ok.queued) return toast('没有需要重建的文件');
  rules.jobs[docType] = (rules.jobs[docType] || 0) + ok.queued;
  toast(`已开始重建 ${ok.queued} 份文件`);
  state.docsLoaded = false;
  if (rules.tab !== 'list') go('#rules');
  else await refreshRules();
}

async function resetRule(docType) {
  const fallback = docType === FALLBACK_RULE;
  const t = ruleEntry(docType);
  const ok = await confirmBox('恢复系统默认', `${resetHint(t, fallback)}。本次恢复会写入变更记录，之后仍可回退。`, { okText: '恢复默认' });
  if (!ok) return;
  await api(`/api/chunk-rules/${encodeURIComponent(docType)}/reset`, { method: 'POST' });
  await afterRuleSaved(docType, '已恢复系统默认');
}

async function showStale(docType) {
  const t = ruleEntry(docType);
  const kbName = ruleKbName();
  const qs = new URLSearchParams({ doc_type: docType, ...(rules.kbId ? { kb_id: rules.kbId } : {}) });
  const { items, total } = await api(`/api/chunk-rules/stale?${qs}`);
  const rows = items.map(x => `<div class="stale-row">
    <a href="#" data-doc="${esc(x.id)}" data-kb="${esc(x.kb_id || '')}" title="打开文件详情">${esc(x.filename)}</a>
    <span class="muted">${esc(x.kb_name || '未分库')}</span>
    <span>${x.used ? esc(ruleUsedTitle(x.used)) : '<span class="muted">策略上线前入库</span>'}</span>
    <span>${x.active ? '<span class="badge brand">处理中</span>' : '<span class="badge warn">待重建</span>'}</span></div>`).join('');
  const pending = items.filter(x => !x.active).length;
  let open = null;
  const done = openDialog({
    title: `${kbName ? `「${kbName}」` : ''}${docType === FALLBACK_RULE ? '通用规则' : `「${t.label}」`}待重建文件`,
    wide: true,
    html: `<p class="dlg-msg hint">当前生效版本：第 ${t.version} 版。以下文件使用旧版本切分${total > items.length ? `（共 ${total} 份，显示前 ${items.length} 份）` : ''}。</p>
      <div class="stale-list"><div class="stale-row head"><span>文件</span><span>知识库</span><span>入库时规则</span><span>状态</span></div>${rows || '<div class="empty-list muted">没有待重建的文件</div>'}</div>`,
    okText: pending ? `立即重建这 ${pending} 份` : '知道了',
    cancelText: '关闭',
    onOk: () => (pending ? api('/api/chunk-rules/rebuild', { method: 'POST', json: { doc_type: docType, scope: 'stale', kb_id: rules.kbId } }) : true),
  });
  $('#dlgBody').onclick = e => {
    const a = e.target.closest('[data-doc]');
    if (!a) return;
    e.preventDefault();
    open = a;
    $('#dlgCancel').click();
  };
  const res = await done;
  if (open) return openDoc(open.dataset.kb, open.dataset.doc, { tab: 'chunks' });
  if (res && res.queued) {
    rules.jobs[docType] = (rules.jobs[docType] || 0) + res.queued;
    toast(`已开始重建 ${res.queued} 份文件`);
    await refreshRules();
  }
}

// ---- 试切预览工作台（左配置 · 右预览） ----
function previewRule(docType, preset = null) {
  const p = rules.preview;
  const rule = effectiveRule(docType);
  p.source = 'kb';
  p.kbId = rules.kbId || '';
  p.docType = docType === FALLBACK_RULE ? '' : docType;
  p.strategy = preset ? preset.strategy : rule.strategy;
  p.params = preset ? preset.params : paramsFor(rule.strategy, rule);
  p.docId = '';
  p.q = '';
  p.result = null;
  p.dirty = false;
  p.error = '';
  p.saveType = docType === FALLBACK_RULE ? FALLBACK_RULE : '';
  p.chunkType = 'all';
  p.search = '';
  p.onlyFlagged = false;
  go('#rules/preview');
}

async function loadPreviewDocs() {
  const p = rules.preview;
  if (p.kbId && state.kbs.length && !state.kbs.some(k => k.id === p.kbId)) p.kbId = '';
  const qs = new URLSearchParams({ kb_id: p.kbId, doc_type: p.docType, q: p.q, limit: '100' });
  p.docs = (await api(`/api/chunk-rules/docs?${qs}`)).items;
  if (!p.docs.some(d => d.id === p.docId)) p.docId = p.docs.length ? p.docs[0].id : '';
}
function previewDocOptions() {
  const p = rules.preview;
  if (!p.docs.length) return `<option value="">${p.kbId || p.docType || p.q ? '没有符合条件的已入库文件' : '暂无已入库文件'}</option>`;
  return p.docs.map(d => {
    const suffix = p.kbId ? (d.doc_type_label || '其他文档') : (d.kb_name || '未分库');
    return `<option value="${esc(d.id)}" ${d.id === p.docId ? 'selected' : ''}>${esc(d.filename)} · ${esc(suffix)}</option>`;
  }).join('');
}
function previewSelectedDocMeta() {
  const p = rules.preview;
  const d = p.docs.find(x => x.id === p.docId);
  if (!d) return '';
  return `<div class="pv-doc-meta">
    <span class="badge">${esc(d.doc_type_label || '其他文档')}</span>
    <span class="muted">${esc(d.kb_name || '默认知识库')}</span>
    ${d.chunks ? `<span class="muted">· 当前 ${d.chunks} 片</span>` : ''}
  </div>`;
}
function previewBaseRule() {
  const p = rules.preview;
  const d = p.source === 'kb' ? p.docs.find(x => x.id === p.docId) : null;
  const type = p.result ? p.result.doc.doc_type
    : (p.source === 'upload' && p.sample && p.sample.meta ? p.sample.meta.doc_type : ((d && d.doc_type) || p.docType));
  return effectiveRule(type);
}
function sampleCardHtml(s) {
  if (!s) {
    return `<div class="pv-dropzone" data-drop data-pick tabindex="0" role="button">
      <span class="dz-ico">${icon('upload', 22)}</span>
      <b>点击选择或拖拽文件到此处</b>
      <small>支持 PDF、Word、Excel、图片等 · 仅解析不入库，24h 自动清理</small>
    </div>`;
  }
  if (s.status === 'parsing') {
    const pct = Math.round((s.progress || 0) * 100);
    return `<div class="pv-sample-card">
      <div class="sc-top"><b title="${esc(s.filename)}">${esc(s.filename)}</b><span class="badge brand">解析中 ${pct}%</span></div>
      <div class="progress"><div style="width:${pct}%"></div></div>
      <div class="sc-sub">${esc(s.message || '正在解析版面与文字…')}</div>
    </div>`;
  }
  if (s.status === 'failed') {
    return `<div class="pv-sample-card failed">
      <div class="sc-top"><b title="${esc(s.filename)}">${esc(s.filename)}</b><span class="badge danger">解析失败</span></div>
      <div class="sc-sub">${esc(s.message || '请更换文件重试')}</div>
      <button type="button" class="btn small" data-pick>${ICON.upload}重新选择</button>
    </div>`;
  }
  return `<div class="pv-sample-card ok">
    <div class="sc-top"><b title="${esc(s.filename)}">${esc(s.filename)}</b><button type="button" class="link" data-pick>更换样本</button></div>
    <div class="sc-sub"><span class="badge ok">已解析</span><span>识别为「${esc(s.doc_type_label || '其他文档')}」${s.pages ? ` · ${s.pages} 页` : ''}${s.seconds ? ` · ${s.seconds}s` : ''}</span></div>
  </div>`;
}
function strategyHintFor(key, features, params) {
  if (!features) return null;
  let rec = 'section';
  if (features.qa_hits >= 3) rec = 'qa';
  else if (features.article_chapters > 0 || features.clause_hits >= 5) rec = 'article';
  else if (features.body_chars > 0 && features.body_chars <= 3000 && features.table_blocks <= 1) rec = 'whole';
  if (key === rec) return { text: '推荐', cls: 'rec' };
  if (key === 'article' && features.clause_hits === 0) return { text: '未检出条款', cls: 'dim' };
  if (key === 'qa' && features.qa_hits === 0) return { text: '未检出问答', cls: 'dim' };
  if (key === 'whole') {
    const limit = (params && params.whole_max_chars)
      || (rules.data && rules.data.defaults && rules.data.defaults.whole && rules.data.defaults.whole.whole_max_chars) || 3000;
    if (features.body_chars > limit) return { text: '超字数回退', cls: 'dim' };
  }
  return null;
}
function strategyGridHtml(activeKey, features = null, params = null) {
  return `<div class="pv-strat-grid">${rules.data.strategies.map(s => {
    const m = STRATEGY_META[s.key] || {};
    const h = strategyHintFor(s.key, features, params);
    return `<label class="pv-strat${s.key === activeKey ? ' on' : ''}">
      <input type="radio" name="strategy" value="${s.key}" ${s.key === activeKey ? 'checked' : ''}>
      <span class="ps-head"><span class="ps-ico">${icon(m.icon || 'layers', 14)}</span><b>${esc(s.label)}</b><span class="ps-tag${h ? ` ${h.cls}` : ' hidden'}" data-strat-tag="${s.key}">${h ? esc(h.text) : ''}</span><i class="sp-check">${icon('check', 11)}</i></span>
      <small>${esc(m.short || s.fit)}</small>
    </label>`;
  }).join('')}</div>`;
}
function updateStrategyHints(box) {
  const p = rules.preview;
  const f = p.result && p.result.features;
  $$('[data-strat-tag]', box).forEach(el => {
    const h = strategyHintFor(el.dataset.stratTag, f, p.params);
    el.className = `ps-tag${h ? ` ${h.cls}` : ' hidden'}`;
    el.textContent = h ? h.text : '';
  });
}

async function renderRulePreview(box) {
  const p = rules.preview;
  if (!p.strategy) {
    p.strategy = rules.data.fallback.strategy;
    p.params = paramsFor(p.strategy, rules.data.fallback);
  }
  if (p.source === 'kb') {
    await loadPreviewDocs();
    if (rules.tab !== 'preview') return;
  }
  const kbOpts = state.kbs.map(k => `<option value="${esc(k.id)}" ${k.id === p.kbId ? 'selected' : ''}>${esc(k.name)} (${k.done_count ?? k.doc_count ?? 0})</option>`).join('');
  const typeOpts = rules.data.types.map(t => `<option value="${t.doc_type}" ${t.doc_type === p.docType ? 'selected' : ''}>${esc(t.label)}${t.doc_count ? ` (${t.doc_count})` : ''}</option>`).join('');
  const strat = strategyOf(p.strategy);
  box.innerHTML = `<div class="pv-workbench">
    <aside class="pv-sidebar">
      <div class="pv-config-body form">
        <div class="pv-sec">
          <div class="pv-sec-head">
            <span class="pv-step"><i>1</i>样本文件</span>
            <div class="seg seg-sm" data-source>
              <button type="button" data-src="kb" class="${p.source === 'kb' ? 'active' : ''}">知识库</button>
              <button type="button" data-src="upload" class="${p.source === 'upload' ? 'active' : ''}">上传样本</button>
            </div>
          </div>
          ${p.source === 'kb' ? `
            <div class="pv-filter-row">
              <select name="kbId" title="按知识库筛选"><option value="">全部知识库</option>${kbOpts}</select>
              <select name="docType" title="按文件类型筛选"><option value="">全部类型</option>${typeOpts}</select>
            </div>
            <label class="search pv-search-input">${ICON.search}<input name="q" type="search" maxlength="100" placeholder="按文件名搜索筛选" value="${esc(p.q)}"></label>
            <select name="docId" class="pv-doc-select">${previewDocOptions()}</select>
            <div data-doc-meta>${previewSelectedDocMeta()}</div>`
          : `<input type="file" data-file hidden><div data-sample-box>${sampleCardHtml(p.sample)}</div>`}
        </div>

        <div class="pv-sec">
          <div class="pv-sec-head">
            <span class="pv-step"><i>2</i>切片方式</span>
            <span class="muted" style="font-size:11px" data-strat-fit>${esc(strat.fit)}</span>
          </div>
          ${strategyGridHtml(p.strategy, p.result && p.result.features, p.params)}
          <div class="pv-strat-tip" data-how>
            <span>${esc(strat.how)}</span>
          </div>
        </div>

        <div class="pv-sec">
          <div class="pv-sec-head">
            <span class="pv-step"><i>3</i>参数配置</span>
            <button type="button" class="link" data-reset-params>恢复默认</button>
          </div>
          <div class="switch-note" data-switch-note></div>
          <div data-params-box>${paramFields(p.strategy, p.params, { compact: true })}</div>
        </div>
      </div>

      <div class="pv-config-foot">
        <div class="err" data-err>${esc(p.error)}</div>
        <div class="pv-dirty-tip${p.dirty ? '' : ' hidden'}" data-dirty>参数已修改，点击“运行试切”查看新结果</div>
        <div class="pv-foot-btns">
          <button type="button" class="btn primary pv-run-btn" data-run title="快捷键 Ctrl/Cmd + Enter">${ICON.play}<span>运行试切</span></button>
          <button type="button" class="btn pv-save-btn" data-save ${p.result ? '' : 'disabled'}>${ICON.save}保存为规则</button>
        </div>
      </div>
    </aside>

    <section class="pv-main" id="previewResult"></section>
  </div>`;

  bindPreviewWorkbench(box);
  renderPreviewResult();
  const ready = p.source === 'kb' ? p.docId : (p.sample && p.sample.status === 'done');
  if (ready && !p.result) runPreview(box);
}

function bindPreviewWorkbench(box) {
  const p = rules.preview;
  const paramsBox = $('[data-params-box]', box);
  const setDirty = on => {
    p.dirty = on;
    const d = $('[data-dirty]', box);
    if (d) d.classList.toggle('hidden', !on);
  };
  let timer;
  box.onkeydown = e => {
    if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
      e.preventDefault();
      runPreview(box, { manual: true });
    }
  };
  box.oninput = e => {
    if (e.target.name === 'q') {
      clearTimeout(timer);
      timer = setTimeout(async () => {
        p.q = e.target.value.trim();
        await loadPreviewDocs();
        const sel = $('[name=docId]', box);
        if (sel) sel.innerHTML = previewDocOptions();
        const meta = $('[data-doc-meta]', box);
        if (meta) meta.innerHTML = previewSelectedDocMeta();
      }, 280);
    } else if (e.target.dataset.param) {
      showParamErrors(paramsBox);
      p.params = readParams(paramsBox);
      if (e.target.dataset.param === 'whole_max_chars') updateStrategyHints(box);
      setDirty(Boolean(p.result));
    }
  };
  box.onchange = async e => {
    const t = e.target;
    if (t.dataset.param === 'table_row_chunks') {
      showParamErrors(paramsBox);
      p.params = readParams(paramsBox);
      setDirty(Boolean(p.result));
      return;
    }
    if (t.name === 'kbId') {
      p.kbId = t.value;
      p.docId = '';
      p.result = null;
      p.dirty = false;
      p.chunkType = 'all';
      p.search = '';
      return renderRulePreview(box);
    }
    if (t.name === 'docType') {
      p.docType = t.value;
      await loadPreviewDocs();
      resetToRuleOf(p.docType);
      return renderRulePreview(box);
    }
    if (t.name === 'docId') {
      p.docId = t.value;
      const picked = p.docs.find(x => x.id === p.docId);
      if (picked && !p.docType) {
        resetToRuleOf(picked.doc_type);
        return renderRulePreview(box);
      }
      const meta = $('[data-doc-meta]', box);
      if (meta) meta.innerHTML = previewSelectedDocMeta();
      p.result = null;
      p.chunkType = 'all';
      p.search = '';
      return runPreview(box);
    }
    if (t.name === 'strategy') {
      const key = t.value;
      const base = previewBaseRule();
      p.strategy = key;
      p.params = paramsFor(key, base);
      $$('.pv-strat', box).forEach(l => l.classList.toggle('on', $('input', l).value === key));
      const s = strategyOf(key);
      $('[data-how]', box).innerHTML = `<span>${esc(s.how)}</span>`;
      $('[data-strat-fit]', box).textContent = s.fit;
      paramsBox.innerHTML = paramFields(key, p.params, { compact: true });
      $('[data-switch-note]', box).textContent = base.strategy === key
        ? '已切回当前规则的切法与参数。' : `已切换为「${s.label}」并自动试切。`;
      setDirty(false);
      return runPreview(box);
    }
    if (t.matches('[data-file]') && t.files[0]) uploadSample(box, t.files[0]);
  };
  box.onclick = e => {
    const src = e.target.closest('[data-src]');
    if (src && src.dataset.src !== p.source) {
      p.source = src.dataset.src;
      p.result = null;
      p.dirty = false;
      p.error = '';
      return renderRulePreview(box);
    }
    if (e.target.closest('[data-pick]')) return $('[data-file]', box).click();
    if (e.target.closest('[data-reset-params]')) {
      p.params = { ...rules.data.defaults[p.strategy] };
      paramsBox.innerHTML = paramFields(p.strategy, p.params, { compact: true });
      $('[data-switch-note]', box).textContent = '已恢复默认值，点击“运行试切”查看变化。';
      setDirty(Boolean(p.result));
      return;
    }
    if (e.target.closest('[data-run]')) return runPreview(box, { manual: true });
    if (e.target.closest('[data-save]')) {
      savePreviewAsRule(box).catch(err => toast(`保存失败：${err.message}`, 'error'));
    }
  };
  const drop = $('[data-drop]', box);
  if (drop) {
    drop.ondragover = e => { e.preventDefault(); drop.classList.add('over'); };
    drop.ondragleave = () => drop.classList.remove('over');
    drop.ondrop = e => {
      e.preventDefault();
      drop.classList.remove('over');
      const file = e.dataTransfer.files[0];
      if (file) uploadSample(box, file);
    };
  }
}

function resetToRuleOf(docType) {
  const p = rules.preview;
  const rule = effectiveRule(docType);
  p.strategy = rule.strategy;
  p.params = paramsFor(rule.strategy, rule);
  p.result = null;
  p.dirty = false;
  p.chunkType = 'all';
  p.search = '';
}

// 上传试切样本，返回样本信息（含解析状态）
async function postSample(file) {
  const form = new FormData();
  form.append('file', file);
  const res = await fetch('/api/chunk-rules/samples', { method: 'POST', headers: authHeaders(), body: form });
  if (res.status === 401) {
    askToken();
    throw new Error('未授权');
  }
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.detail || `HTTP ${res.status}`);
  return body;
}

async function uploadSample(box, file) {
  const p = rules.preview;
  const limit = (state.health && state.health.max_upload_mb) || 200;
  if (file.size > limit * 1024 * 1024) {
    p.error = `文件超过 ${limit} MB 上限`;
    return renderRulePreview(box);
  }
  p.error = '';
  p.result = null;
  p.dirty = false;
  p.sample = { filename: file.name, status: 'parsing', progress: 0, message: '上传中…' };
  renderRulePreview(box);
  try {
    p.sample = await postSample(file);
  } catch (err) {
    p.sample = { filename: file.name, status: 'failed', message: err.message };
    return renderRulePreview(box);
  }
  pollSample(box);
}

function pollSample(box) {
  const p = rules.preview;
  clearTimeout(p.pollTimer);
  p.pollTimer = setTimeout(async () => {
    if (!p.sample || !p.sample.id) return;
    try {
      p.sample = await api(`/api/chunk-rules/samples/${p.sample.id}`);
    } catch (err) {
      p.sample = { ...p.sample, status: 'failed', message: err.message };
    }
    if (state.view !== 'rules' || rules.tab !== 'preview' || p.source !== 'upload') return;
    if (p.sample.status === 'parsing') {
      const el = $('[data-sample-box]');
      if (el) el.innerHTML = sampleCardHtml(p.sample);
      return pollSample(box);
    }
    if (p.sample.status === 'done') resetToRuleOf(p.sample.meta && p.sample.meta.doc_type);
    renderRulePreview($('#rulePanel'));
  }, 1000);
}

async function runPreview(box, { manual = false } = {}) {
  const p = rules.preview;
  const err = $('[data-err]', box);
  const paramsBox = $('[data-params-box]', box);
  if (err) err.textContent = '';
  try {
    checkParams(paramsBox);
  } catch (ex) {
    if (err) err.textContent = ex.message;
    return;
  }
  const checked = $('[name=strategy]:checked', box);
  if (checked) p.strategy = checked.value;
  p.params = readParams(paramsBox);
  const reqStrategy = p.strategy;
  const reqParams = { ...p.params };
  const target = p.source === 'kb' ? { doc_id: p.docId } : { sample_id: p.sample && p.sample.id };
  if (!target.doc_id && !target.sample_id) {
    if (err) err.textContent = p.source === 'kb' ? '请先选择一份文件' : '请先上传一份样本文件';
    return;
  }
  if (p.source === 'upload' && p.sample.status !== 'done') return;
  const reqId = (p.reqSeq = (p.reqSeq || 0) + 1);
  p.loading = true;
  p.dirty = false;
  const dirtyEl = $('[data-dirty]', box);
  if (dirtyEl) dirtyEl.classList.add('hidden');
  const runBtn = $('[data-run]', box);
  if (runBtn) runBtn.disabled = true;
  renderPreviewResult();
  const started = performance.now();
  let ok = false;
  try {
    const res = await api('/api/chunk-rules/preview', { method: 'POST', json: { ...target, strategy: reqStrategy, params: reqParams } });
    if (reqId !== p.reqSeq) return;
    p.result = res;
    p.result.strategy = reqStrategy;
    p.result.params = reqParams;
    p.result.elapsed_ms = p.result.elapsed_ms || Math.max(1, Math.round(performance.now() - started));
    p.result.fresh = true;
    p.open = new Set();
    p.error = '';
    if (p.result.doc.id !== p.lastDocId) {
      p.lastDocId = p.result.doc.id;
      if (p.saveType !== FALLBACK_RULE) p.saveType = p.result.doc.doc_type;
    }
    const availTypes = new Set(p.result.items.map(x => x.chunk_type));
    if (p.chunkType !== 'all' && !availTypes.has(p.chunkType)) p.chunkType = 'all';
    ok = true;
  } catch (ex) {
    if (reqId !== p.reqSeq) return;
    p.result = null;
    p.error = ex.message;
    if (err) err.textContent = ex.message;
  } finally {
    if (reqId === p.reqSeq) {
      p.loading = false;
      if (runBtn) runBtn.disabled = false;
      const saveBtn = $('[data-save]', box);
      if (saveBtn) saveBtn.disabled = !p.result;
    }
  }
  if (reqId !== p.reqSeq) return;
  updateStrategyHints(box);
  renderPreviewResult();
  if (ok && p.result) p.result.fresh = false;
  if (ok && manual && p.result) {
    const diffed = hasPreviewDiff(p.result.current, p.result.preview);
    toast(diffed ? `试切完成（${p.result.elapsed_ms}ms），已更新对照结果` : `试切完成（${p.result.elapsed_ms}ms），与现行切片结果一致`);
  }
}

function highlightText(text, q) {
  const safe = esc(text);
  if (!q) return safe;
  const re = new RegExp(q.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'gi');
  return safe.replace(re, m => `<mark>${m}</mark>`);
}
function previewSourceItems(r, side) {
  const p = rules.preview;
  if (side === 'c') return (p.onlyFlagged && r.current_flagged_items) ? r.current_flagged_items : r.current_items;
  return (p.onlyFlagged && r.flagged_items) ? r.flagged_items : r.items;
}
function chunkCard(c, i, side) {
  const p = rules.preview;
  const seq = c.seq || (i + 1);
  const key = `${side}-${seq}`;
  const isTable = c.chunk_type === 'table';
  const long = !isTable && c.content.length > 360;
  const open = p.open.has(key);
  const q = p.search.trim();
  const flags = c.flags.map(f => `<span class="badge warn">${esc(rules.data.flag_labels[f] || f)}</span>`).join('');
  const raw = long && !open ? `${c.content.slice(0, 360)}…` : c.content;
  const body = isTable ? `<div class="md table-chunk">${md(c.content)}</div>`
    : `<div class="bt">${highlightText(raw, q)}</div>`;
  return `<div class="chunk-card ct-${esc(c.chunk_type)}${c.flags.length ? ' flagged' : ''}" data-card="${key}">
    <div class="cc-head">
      <span class="cc-seq">#${seq}</span>
      <span class="badge ct-badge-${esc(c.chunk_type)}">${CHUNK_LABEL[c.chunk_type] || c.chunk_type}</span>
      ${flags}
      ${c.page_start ? `<span class="cc-page">${pageRange(c.page_start, c.page_end)}</span>` : ''}
      ${c.section_path ? `<span class="cc-path" title="${esc(c.section_path)}">${esc(c.section_path.slice(-46))}</span>` : ''}
      <span class="cc-len">${c.length} 字</span>
    </div>
    ${body}
    ${long ? `<button type="button" class="link cc-more" data-expand="${key}" data-side="${side}" data-idx="${i}">${open ? '收起' : `展开全文（共 ${c.length} 字）`}</button>` : ''}
  </div>`;
}
function filterChunkItems(items) {
  const p = rules.preview;
  const q = p.search.trim().toLowerCase();
  return items.map((c, i) => [c, i]).filter(([c]) => {
    if (p.chunkType !== 'all' && c.chunk_type !== p.chunkType) return false;
    if (p.onlyFlagged && !c.flags.length) return false;
    if (q && !(c.content || '').toLowerCase().includes(q) && !(c.section_path || '').toLowerCase().includes(q)) return false;
    return true;
  });
}
function chunkListHtml(items, side) {
  const shown = filterChunkItems(items);
  if (!shown.length) {
    const p = rules.preview;
    const r = p.result;
    let msg = p.onlyFlagged ? '当前筛选下没有发现异常切片'
      : (p.search.trim() ? `未找到包含「${esc(p.search.trim())}」的切片` : '没有符合条件的切片');
    if (!p.onlyFlagged && !p.search.trim() && p.chunkType !== 'all' && r) {
      const summary = side === 'c' ? r.current : r.preview;
      const totalOfType = (summary.by_type && summary.by_type[p.chunkType]) || 0;
      if (totalOfType > 0 && summary.total > items.length) {
        msg = `前 ${items.length} 片中没有「${esc(CHUNK_LABEL[p.chunkType] || p.chunkType)}」（全文共 ${totalOfType} 片，分布在更靠后的位置）`;
      }
    }
    return `<div class="empty-list muted">${msg}</div>`;
  }
  return shown.map(([c, i]) => chunkCard(c, i, side)).join('');
}
function flagTotal(side) {
  return Object.keys(rules.data.flag_labels).reduce((n, k) => n + (side.flags[k] || 0), 0);
}
function hasPreviewDiff(cur, pre) {
  if (cur.total !== pre.total || cur.text_count !== pre.text_count || cur.text_avg !== pre.text_avg
      || cur.text_max !== pre.text_max || flagTotal(cur) !== flagTotal(pre)) return true;
  const keys = new Set([...Object.keys(cur.by_type), ...Object.keys(pre.by_type)]);
  return [...keys].some(k => (cur.by_type[k] || 0) !== (pre.by_type[k] || 0));
}
function deltaHtml(a, b, { lowerBetter = false, unit = '' } = {}) {
  if (a === b) return '<span class="kpi-diff same">无变化</span>';
  const diff = b - a;
  const sign = diff > 0 ? `+${diff}` : String(diff);
  const cls = lowerBetter ? (diff < 0 ? 'better' : 'worse') : 'changed';
  return `<span class="kpi-diff ${cls}">原 ${a}${unit} (${sign})</span>`;
}

function previewNoticeHtml(r, diffed) {
  const f = r.features || {};
  const pre = r.preview || {};
  const bt = pre.by_type || {};
  const tableChunks = (bt.table || 0) + (bt.table_row || 0) + (bt.table_summary || 0);
  const tablePct = pre.total ? Math.round((tableChunks / pre.total) * 100) : 0;
  const tableTail = tablePct >= 60 ? `；且该文档表格切片占 ${tablePct}%，可展开左侧「高级参数」调整表格切分参数` : '';
  if (r.whole_fallback) {
    return `<div class="warn-box pv-notice">${icon('alert', 14)}<span>该文档正文共 ${r.doc.body_chars} 字，超过「整份存一片」上限（${r.params.whole_max_chars} 字），已自动回退为「自动识别」切分。</span></div>`;
  }
  if (r.strategy === 'article' && f.clause_hits === 0) {
    return `<div class="warn-box pv-notice">${icon('alert', 14)}<span>该文档未检测到「第X条」或「3.2」类条款编号，本次已自动按章节切分（与「按章节切」结果一致）${tableTail}。</span></div>`;
  }
  if (r.strategy === 'qa' && f.qa_hits === 0) {
    return `<div class="warn-box pv-notice">${icon('alert', 14)}<span>该文档未检测到「问：/问题1：/Q1：」类问答标记，本次已自动按章节切分（与「按章节切」结果一致）${tableTail}。</span></div>`;
  }
  if (f.text_blocks === 0 && pre.total > 0) {
    return `<div class="info-box pv-notice">${icon('help', 14)}<span>该文档无正文段落，全部由表格或图片构成；切换正文切法不会改变结果，可展开左侧「高级参数」调整表格切分参数。</span></div>`;
  }
  if (tablePct >= 60 && !diffed) {
    return `<div class="info-box pv-notice">${icon('help', 14)}<span>该文档以表格切片为主（占 ${tablePct}%），切换正文切法变化较小；如需对比差异，可调整左侧「检索小段字数」或展开「高级参数」调整表格切分参数。</span></div>`;
  }
  if (r.strategy === 'auto' && f.article_chapters === 0 && !diffed) {
    return `<div class="info-box pv-notice">${icon('help', 14)}<span>该文档未检测到连续条文章节，「自动识别」当前按章节切分（与「按章节切」一致）；调整左侧参数后再点「运行试切」即可查看差异。</span></div>`;
  }
  return '';
}

function renderPreviewResult() {
  const el = $('#previewResult');
  if (!el) return;
  const p = rules.preview;
  if (p.loading) {
    el.innerHTML = '<div class="pv-empty"><span class="spinner lg"></span><b>正在按配置试切…</b><span class="muted">仅在内存中模拟切片，不影响知识库数据</span></div>';
    return;
  }
  if (!p.result) {
    let title = '在左侧选择文件与切法，右侧实时预览切片';
    let desc = '支持切换不同切法、微调字数参数，并与现有切片逐片对照，确认满意后再保存规则。';
    if (p.source === 'upload' && p.sample && p.sample.status === 'parsing') {
      title = '样本文件解析中…';
      desc = '解析完成后将自动按对应文件类型的当前规则执行首次试切。';
    } else if (p.source === 'kb' && !p.docs.length) {
      title = p.docType ? `「${ruleTypeLabel(p.docType)}」暂无已入库文件` : '知识库中暂无已入库文件';
      desc = '可在左上角切换到「上传样本」，直接传一份文件试切（不入库）。';
    }
    el.innerHTML = `<div class="pv-empty">
      <span class="pv-empty-ico">${icon('columns', 28)}</span>
      <b>${esc(title)}</b>
      <p>${esc(desc)}</p>
      <div class="pv-steps-hint"><span>1. 选样本</span><i>→</i><span>2. 选切法调参</span><i>→</i><span>3. 对比效果并保存</span></div>
    </div>`;
    return;
  }

  const r = p.result;
  const cur = r.current;
  const pre = r.preview;
  const diffed = hasPreviewDiff(cur, pre);
  const nowLabel = r.doc.sample ? `现行规则（${r.rule_now.strategy_label}）` : '当前入库切片';
  const usedDesc = r.doc.sample ? `现行规则：${ruleUsedTitle(r.rule_now)}`
    : `现用：${r.doc.chunk_rule ? ruleUsedTitle(r.doc.chunk_rule) : '策略上线前默认方式'}`;
  if (!diffed && p.view === 'compare') p.view = 'after';

  const curFlags = flagTotal(cur);
  const preFlags = flagTotal(pre);
  const tableDiffs = [...new Set([...Object.keys(cur.by_type), ...Object.keys(pre.by_type)])]
    .filter(k => k !== 'text' && (cur.by_type[k] || 0) !== (pre.by_type[k] || 0));

  const typeCounts = pre.by_type || {};
  const typePills = [['all', '全部', pre.total],
    ...Object.keys(CHUNK_LABEL).filter(k => typeCounts[k]).map(k => [k, CHUNK_LABEL[k], typeCounts[k]])];
  const pItems = previewSourceItems(r, 'p');
  const cItems = previewSourceItems(r, 'c');
  const longItems = pItems.map((c, i) => [c, i]).filter(([c]) => c.chunk_type !== 'table' && c.content.length > 360);
  const anyLong = longItems.length > 0;
  const allOpen = anyLong && longItems.every(([c, i]) => p.open.has(`p-${c.seq || (i + 1)}`));

  el.innerHTML = `
    <div class="pv-res-head">
      <div class="pv-res-title">
        <div class="pv-res-name">
          <b title="${esc(r.doc.filename)}">${esc(r.doc.filename)}</b>
          <span class="badge brand">${esc(r.doc.doc_type_label || '其他文档')}</span>
          ${r.doc.sample ? '<span class="badge">临时样本</span>' : ''}
        </div>
        <div class="pv-res-sub">
          <span>${esc(usedDesc)}</span>
          <i>→</i>
          <span class="pv-trial-tag">试切：${esc(strategyOf(r.strategy).label)}</span>
          ${r.elapsed_ms ? `<span class="pv-run-stamp">已试切 · ${r.elapsed_ms}ms</span>` : ''}
        </div>
      </div>
      <div class="pv-res-actions">
        ${r.doc.sample ? '' : `<button type="button" class="btn small" data-open-doc>${ICON.doc}查看原切片</button>`}
      </div>
    </div>

    ${previewNoticeHtml(r, diffed)}

    <div class="pv-kpi-strip${r.fresh ? ' pv-fresh' : ''}">
      <div class="pv-kpi"><span>总切片数</span><div><b>${pre.total}</b>${deltaHtml(cur.total, pre.total)}</div></div>
      <div class="pv-kpi"><span>正文切片</span><div><b>${pre.text_count}</b>${deltaHtml(cur.text_count, pre.text_count)}</div></div>
      <div class="pv-kpi"><span>正文平均 / 最长</span><div><b>${pre.text_avg}<small>字</small></b><span class="kpi-diff same">最长 ${pre.text_max} 字</span></div></div>
      <div class="pv-kpi${preFlags ? ' warn' : ' ok'}">
        <span title="仅检查正文切片：超长（>小段字数×1.6）、过短（有效字数<15）、问答被拆开（问与答被切散）">异常切片 ${icon('help', 12)}</span>
        <div><b>${preFlags}</b>${deltaHtml(curFlags, preFlags, { lowerBetter: true })}</div>
      </div>
    </div>

    ${tableDiffs.length ? `<div class="pv-extra-diff">表格/图片变化：${tableDiffs.map(k =>
      `<span class="badge">${esc(CHUNK_LABEL[k] || k)} ${cur.by_type[k] || 0} → ${pre.by_type[k] || 0}</span>`).join('')}</div>` : ''}

    <div class="pv-res-bar">
      <div class="seg seg-sm">
        <button type="button" data-view="after" class="${p.view === 'after' ? 'active' : ''}">试切结果</button>
        <button type="button" data-view="compare" class="${p.view === 'compare' ? 'active' : ''}" ${diffed ? '' : 'disabled title="与现有切片无变化"'}>前后对照</button>
      </div>
      <div class="pv-type-pills">${typePills.map(([k, label, n]) =>
        `<button type="button" class="pill${p.chunkType === k ? ' active' : ''}" data-ct="${k}">${label}<em>${n}</em></button>`).join('')}</div>
      <div class="pv-bar-right">
        <label class="chk pv-flag-chk" title="只看存在超长、过短或问答被拆开等切分异常的正文切片"><input type="checkbox" data-only-flagged ${p.onlyFlagged ? 'checked' : ''}>仅异常切片 (${preFlags})</label>
        <label class="search search-sm">${ICON.search}<input type="search" data-pv-search placeholder="搜切片内容" value="${esc(p.search)}"></label>
        ${anyLong ? `<button type="button" class="link" data-expand-all>${allOpen ? '全部收起' : '全部展开'}</button>` : ''}
      </div>
    </div>

    <div class="pv-res-scroll" id="pvScroll">
      ${p.view === 'compare' ? `<div class="compare-cols">
        <div class="cmp-col"><div class="col-title">${esc(nowLabel)}<span>${cur.total} 片</span></div><div class="chunk-stream">${chunkListHtml(cItems, 'c')}</div></div>
        <div class="cmp-col"><div class="col-title is-new">试切结果<span>${pre.total} 片</span></div><div class="chunk-stream">${chunkListHtml(pItems, 'p')}</div></div>
      </div>` : `<div class="chunk-stream">${chunkListHtml(pItems, 'p')}</div>`}
      ${p.onlyFlagged
        ? (r.flagged_items && preFlags > r.flagged_items.length ? `<div class="muted pv-limit-note">仅展示前 ${r.flagged_items.length} 片异常切片（共 ${preFlags} 片）。</div>` : '')
        : (pre.total > r.items.length ? `<div class="muted pv-limit-note">为保证流畅预览，仅展示前 ${r.items.length} 片（共 ${pre.total} 片）。</div>` : '')}
      ${r.doc.sample ? '<div class="muted pv-limit-note">临时样本跳过表格摘要和图片描述，这两类切片不在预览中展示。</div>' : ''}
    </div>`;

  bindPreviewResultEvents(el);
}

function bindPreviewResultEvents(el) {
  const p = rules.preview;
  const r = p.result;
  el.onclick = e => {
    const view = e.target.closest('[data-view]');
    if (view && !view.disabled) { p.view = view.dataset.view; return renderPreviewResult(); }
    const ct = e.target.closest('[data-ct]');
    if (ct) { p.chunkType = ct.dataset.ct; return renderPreviewResult(); }
    if (e.target.closest('[data-open-doc]')) {
      return openDoc(r.doc.kb_id, r.doc.id, { tab: 'chunks' });
    }
    if (e.target.closest('[data-expand-all]')) {
      const longKeys = [];
      previewSourceItems(r, 'p').forEach((c, i) => { if (c.chunk_type !== 'table' && c.content.length > 360) longKeys.push(`p-${c.seq || (i + 1)}`); });
      if (p.view === 'compare') {
        previewSourceItems(r, 'c').forEach((c, i) => { if (c.chunk_type !== 'table' && c.content.length > 360) longKeys.push(`c-${c.seq || (i + 1)}`); });
      }
      const allOpen = longKeys.every(k => p.open.has(k));
      if (allOpen) longKeys.forEach(k => p.open.delete(k));
      else longKeys.forEach(k => p.open.add(k));
      return renderPreviewResult();
    }
    // 原地局部展开/收起，不刷新列表、不丢失滚动位置
    const exp = e.target.closest('[data-expand]');
    if (!exp) return;
    e.preventDefault();
    const key = exp.dataset.expand;
    const list = previewSourceItems(r, exp.dataset.side);
    const c = list[Number(exp.dataset.idx)];
    if (!c) return;
    const isOpen = !p.open.has(key);
    if (isOpen) p.open.add(key); else p.open.delete(key);
    const card = exp.closest('.chunk-card');
    const bt = $('.bt', card);
    if (bt) bt.innerHTML = highlightText(isOpen ? c.content : `${c.content.slice(0, 360)}…`, p.search.trim());
    exp.textContent = isOpen ? '收起' : `展开全文（共 ${c.length} 字）`;
  };
  el.onchange = e => {
    if (e.target.matches('[data-only-flagged]')) {
      p.onlyFlagged = e.target.checked;
      if (p.onlyFlagged && p.chunkType !== 'all' && p.chunkType !== 'text') p.chunkType = 'all';
      renderPreviewResult();
    }
  };
  el.oninput = e => {
    if (!e.target.matches('[data-pv-search]')) return;
    p.search = e.target.value;
    const scroll = $('#pvScroll', el);
    if (!scroll) return;
    if (p.view === 'compare') {
      const streams = $$('.chunk-stream', scroll);
      if (streams[0]) streams[0].innerHTML = chunkListHtml(previewSourceItems(r, 'c'), 'c');
      if (streams[1]) streams[1].innerHTML = chunkListHtml(previewSourceItems(r, 'p'), 'p');
    } else {
      const stream = $('.chunk-stream', scroll);
      if (stream) stream.innerHTML = chunkListHtml(previewSourceItems(r, 'p'), 'p');
    }
  };
}

async function savePreviewAsRule(box) {
  const p = rules.preview;
  if (p.dirty) {
    toast('参数有改动，请先点击“运行试切”确认效果后再保存', 'error');
    return;
  }
  const r = p.result;
  if (!r) return;
  const defaultType = p.saveType || r.doc.doc_type;
  const types = [[FALLBACK_RULE, '通用规则（兜底策略）'], ...rules.data.types.map(t => [t.doc_type, t.label])];
  const body = $('#dlgBody');
  const updateHint = () => {
    const sel = $('[name=saveType]', body);
    const hint = $('[data-save-hint]', body);
    if (!sel || !hint) return;
    const type = sel.value;
    const label = ruleTypeLabel(type);
    const t = ruleEntry(type);
    const own = type === FALLBACK_RULE ? t : t && t.own;
    const parts = [own ? `「${label}」当前为第 ${own.version} 版，保存后将生成新版本（可在变更记录中回退）。`
      : `「${label}」当前跟随通用规则，保存后将启用独立规则。`];
    if (type !== FALLBACK_RULE && type !== r.doc.doc_type) {
      parts.push(`提示：当前样本识别为「${r.doc.doc_type_label || '其他文档'}」，与保存目标不同。`);
    }
    hint.textContent = parts.join(' ');
  };
  const done = openDialog({
    title: '保存试切配置为正式规则',
    html: `<div class="save-summary">
        <div><span>切法</span><b>${esc(strategyOf(r.strategy).label)}</b></div>
        <div><span>参数</span><small>${esc(paramSummary(r.strategy, r.params))}</small></div>
      </div>
      <div class="form">
        <label>应用到文件类型
          <select name="saveType">${types.map(([k, label]) => `<option value="${esc(k)}" ${k === defaultType ? 'selected' : ''}>${esc(label)}</option>`).join('')}</select>
        </label>
        <div class="dlg-msg hint" data-save-hint></div>
        <label>修改说明（可选）<input name="note" maxlength="200" placeholder="例如：试切确认后调整"></label>
      </div>`,
    okText: '确认保存',
    onOk: async root => {
      const type = $('[name=saveType]', root).value;
      p.saveType = type;
      await api(`/api/chunk-rules/${encodeURIComponent(type)}`, {
        method: 'PUT', json: { strategy: r.strategy, params: r.params, enabled: true, note: $('[name=note]', root).value.trim() },
      });
      return type;
    },
  });
  updateHint();
  body.onchange = e => { if (e.target.name === 'saveType') updateHint(); };
  const saved = await done;
  body.onchange = null;
  if (!saved) return;
  await afterRuleSaved(saved);
}

// ---- 变更记录 ----
function ruleDiffChips(lg) {
  const b = lg.before;
  const a = lg.after;
  if (!a) return `<span class="diff-pill warn">删除单独规则（原：${esc(strategyOf(b.strategy).label)}），改回通用规则</span>`;
  if (!b) return `<span class="diff-pill brand">${esc(strategyOf(a.strategy).label)}</span> <span class="muted">${esc(paramSummary(a.strategy, a.params))}</span>`;
  const parts = [];
  if (b.strategy !== a.strategy) parts.push(`<span class="diff-pill brand">切法：${esc(strategyOf(b.strategy).label)} → ${esc(strategyOf(a.strategy).label)}</span>`);
  const keys = [...new Set([...Object.keys(b.params || {}), ...Object.keys(a.params || {})])];
  for (const k of keys) {
    if (b.params[k] !== a.params[k] && rules.data.params[k]) {
      parts.push(`<span class="diff-pill">${esc(rules.data.params[k].label)}：${esc(fmtParam(k, b.params[k]))} → <b>${esc(fmtParam(k, a.params[k]))}</b></span>`);
    }
  }
  if (b.enabled !== a.enabled) parts.push(`<span class="diff-pill warn">${a.enabled ? '启用规则' : '停用（暂用通用规则）'}</span>`);
  return parts.length ? `<div class="diff-pills">${parts.join('')}</div>` : '<span class="muted">无参数变化</span>';
}
function ruleDiffText(lg) {
  const b = lg.before;
  const a = lg.after;
  if (!a) return `删除单独规则（原：${strategyOf(b.strategy).label}）`;
  if (!b) return `${strategyOf(a.strategy).label}（${paramSummary(a.strategy, a.params)}）`;
  const parts = [];
  if (b.strategy !== a.strategy) parts.push(`切法：${strategyOf(b.strategy).label} → ${strategyOf(a.strategy).label}`);
  const keys = [...new Set([...Object.keys(b.params || {}), ...Object.keys(a.params || {})])];
  for (const k of keys) {
    if (b.params[k] !== a.params[k] && rules.data.params[k]) {
      parts.push(`${rules.data.params[k].label}：${fmtParam(k, b.params[k])} → ${fmtParam(k, a.params[k])}`);
    }
  }
  if (b.enabled !== a.enabled) parts.push(a.enabled ? '启用' : '停用');
  return parts.join('；') || '无变化';
}
async function renderRuleLogs(box) {
  box.innerHTML = '<div class="muted" style="padding:20px">加载中…</div>';
  const { items } = await api('/api/chunk-rules/logs');
  if (rules.tab !== 'logs') return;
  const types = [...new Set(items.map(x => x.doc_type))];
  const filter = rules.logFilter && types.includes(rules.logFilter) ? rules.logFilter : '';
  const latest = new Set();
  const current = new Set();
  items.forEach(lg => { if (!latest.has(lg.doc_type)) { latest.add(lg.doc_type); current.add(lg.id); } });
  const shown = items.filter(lg => !filter || lg.doc_type === filter);
  // 记录里带操作人（如接入投行平台后）才多显示一列
  const withOperator = items.some(lg => lg.operator);
  const rows = shown.map(lg => `<div class="lg-row">
    <div class="mono muted" style="font-size:12px">${esc(fmtFull(lg.created_at))}</div>
    ${withOperator ? `<div>${esc(lg.operator || '—')}</div>` : ''}
    <div><b>${esc(ruleTypeLabel(lg.doc_type))}</b></div>
    <div><span class="badge${lg.action === 'delete' ? ' warn' : ' brand'}">${RULE_ACTION[lg.action] || lg.action}</span>${lg.after ? ` <span class="muted">v${lg.version}</span>` : ''}</div>
    <div>${ruleDiffChips(lg)}</div>
    <div class="muted">${esc(lg.note || '—')}</div>
    <div style="text-align:right">${current.has(lg.id) ? '<span class="badge ok">当前生效</span>'
      : `<button type="button" class="btn small" data-restore="${lg.id}">${lg.after ? '恢复此版本' : '改回通用'}</button>`}</div>
  </div>`).join('');
  box.innerHTML = items.length ? `<div class="toolbar">
      <label class="inline-select">文件类型<select id="logFilter"><option value="">全部类型</option>${types.map(t => `<option value="${esc(t)}" ${t === filter ? 'selected' : ''}>${esc(ruleTypeLabel(t))}</option>`).join('')}</select></label>
      <span class="muted">显示 ${shown.length} / 共 ${items.length} 条变更</span>
    </div>
    <div class="rule-table logs${withOperator ? ' with-operator' : ''}">
      <div class="lg-row rt-head"><div>变更时间</div>${withOperator ? '<div>操作人</div>' : ''}<div>文件类型</div><div>动作</div><div>变更内容</div><div>说明</div><div style="text-align:right">操作</div></div>${rows}
    </div>
    <p class="muted rule-foot">「恢复此版本」会把规则回滚为当时保存的配置并记入新日志；已入库文件需重建后按新规则生效。</p>`
    : '<div class="empty"><span class="ico">' + icon('pages', 24) + '</span><b>暂无修改记录</b><span>当前全部规则均为系统默认配置，修改任意规则后将在此记录完整变更历史。</span></div>';
  const sel = $('#logFilter');
  if (sel) sel.onchange = e => { rules.logFilter = e.target.value; renderRuleLogs(box); };
  box.onclick = async e => {
    const btn = e.target.closest('[data-restore]');
    if (!btn) return;
    const lg = items.find(x => String(x.id) === btn.dataset.restore);
    const ok = await confirmBox(lg.after ? '恢复为此版本' : '改回通用规则',
      lg.after ? `将「${ruleTypeLabel(lg.doc_type)}」恢复为 ${fmtFull(lg.created_at)} 的配置：${ruleDiffText(lg)}`
        : `删除「${ruleTypeLabel(lg.doc_type)}」的单独规则，改用通用规则切分。`, { okText: '确认恢复' });
    if (!ok) return;
    try {
      await api(`/api/chunk-rules/logs/${lg.id}/restore`, { method: 'POST' });
      await afterRuleSaved(lg.doc_type, '已恢复为历史版本');
    } catch (err) {
      toast(`恢复失败：${err.message}`, 'error');
    }
  };
}

// ---- 切法说明 ----
function renderStrategies(box) {
  const d = rules.data;
  const rows = d.strategies.map(s => {
    const m = STRATEGY_META[s.key] || {};
    const users = [
      ...(d.fallback.strategy === s.key ? [[FALLBACK_RULE, '通用规则']] : []),
      ...d.types.filter(t => !t.follows_fallback && t.strategy === s.key).map(t => [t.doc_type, t.label]),
    ];
    return `<div class="st-row">
      <div class="st-name">
        <span class="st-ico">${icon(m.icon || 'layers', 16)}</span>
        <b>${esc(s.label)}</b>
      </div>
      <div class="st-fit">${esc(s.fit)}</div>
      <div class="st-how">${esc(s.how)}</div>
      <div class="st-users">${users.length
        ? users.map(([k, label]) => `<button type="button" class="badge brand clickable" data-try-type="${esc(k)}" title="点击去试切">${esc(label)}</button>`).join('')
        : '<span class="muted">暂无</span>'}</div>
    </div>`;
  }).join('');

  box.innerHTML = `<div class="strat-intro">
      <span class="si-ico">${icon('sliders', 15)}</span>
      <span>所有切法均共用<b>父子索引</b>（小段检索、父块提供上下文）及<b>表格/图片专项切分</b>，以下 5 种切法仅决定正文如何划分。</span>
    </div>
    <div class="strat-table">
      <div class="st-row st-head"><div>切片方式</div><div>适用文件</div><div>切分说明</div><div>当前使用</div></div>
      ${rows}
    </div>`;
  box.onclick = e => {
    const btn = e.target.closest('[data-try-type]');
    if (btn) previewRule(btn.dataset.tryType);
  };
}

function bindRules() {
  $$('#ruleTabs button').forEach(b => b.onclick = () => go(b.dataset.ruletab === 'list' ? '#rules' : `#rules/${b.dataset.ruletab}`));
  $('#rulesRefresh').onclick = () => refreshRules().then(() => toast('已刷新')).catch(e => toast(`刷新失败：${e.message}`, 'error'));
  $('#rulesRebuildAll').onclick = () => rebuildAllStale().catch(e => toast(`操作失败：${e.message}`, 'error'));
}

function bind() {
  $$('[data-icon]').forEach(el => el.insertAdjacentHTML('afterbegin', ICON[el.dataset.icon] || ''));
  window.addEventListener('hashchange', applyRoute);
  $$('#tabs button').forEach(b => b.onclick = () => go(`#${b.dataset.view}`));
  document.addEventListener('click', e => {
    if (!e.target.closest('.scope')) $('#scopeMenu').classList.add('hidden');
    if (!e.target.closest('#rowMenu, [data-menu], [data-kb-menu]')) closeMenu();
  });
  document.addEventListener('keydown', e => { if (e.key === 'Escape') closeMenu(); });
  document.addEventListener('scroll', closeMenu, true);
  window.addEventListener('resize', closeMenu);
  bindChat();
  bindKbHome();
  bindKbDetail();
  bindRules();
}

bind();
showView(parseRoute().view);
renderEmptyChat();
loadHealth();
loadKbs().then(applyRoute);
