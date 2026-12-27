/* ChatLM-2 web app — vanilla JS, no build step. */
'use strict';

// ---- helpers ----------------------------------------------------------------
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const uid = () => (crypto.randomUUID ? crypto.randomUUID() : 'id-' + Math.random().toString(36).slice(2));
const DEFAULT_SUGGESTIONS = [
  'Explain how a rainbow forms in simple terms',
  'Write a short poem about the ocean',
  'Give me a 3-day beginner workout plan',
  'Write a Python function that reverses a string',
];
// which icon a suggestion card gets, first match wins
const CARD_ICONS = [
  [/code|python|function|script|program|debug/i, 'i-code'],
  [/write|poem|draft|email|essay|story|rewrite|summar/i, 'i-pen'],
  [/plan|ideas?|workout|list|tips|steps|breakfast/i, 'i-bulb'],
];
const KEY = {
  chats: 'chatlm2.chats.v1', settings: 'chatlm2.settings.v1',
  current: 'chatlm2.current.v1', sidebar: 'chatlm2.sidebar.v1',
};
const SETTINGS_DEFAULTS = {
  v: 2,
  theme: 'system', accent: 'blue', fontSize: 'm', width: 'normal', sendKey: 'enter', showStats: false, lookAgain: true, thinking: false,
  temperature: null, top_p: null, repetition_penalty: null, max_new_tokens: null, systemPrompt: '',
};
// Response styles set temperature and top-p; null means the server's default (Balanced).
const PRESETS = {
  precise: { label: 'Precise', hint: 'Focused and factual', temperature: 0.2, top_p: 0.85 },
  balanced: { label: 'Balanced', hint: 'The default', temperature: null, top_p: null },
  creative: { label: 'Creative', hint: 'More varied', temperature: 0.95, top_p: 0.95 },
};
const store = {
  get(key, fallback) {
    try { const raw = localStorage.getItem(key); return raw === null ? fallback : JSON.parse(raw); }
    catch { return fallback; }
  },
  set(key, value) {
    try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* storage full or blocked */ }
  },
};
const shuffle = (arr) => arr.map(v => [Math.random(), v]).sort((a, b) => a[0] - b[0]).map(p => p[1]);
const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
const canHover = window.matchMedia('(hover: hover)');
// The keyboard pops up only where there is a pointer to type with, never by itself on a phone.
const focusInput = () => { if (canHover.matches) dom.input.focus(); };

marked.setOptions({ gfm: true, breaks: true });
DOMPurify.addHook('afterSanitizeAttributes', (node) => {
  if (node.tagName === 'A') { node.setAttribute('target', '_blank'); node.setAttribute('rel', 'noopener noreferrer'); }
});

function loadSettings() {
  const saved = store.get(KEY.settings, {});
  if (!saved.v || saved.v < 2) saved.showStats = false;  // version 2 hides the speed readout unless asked for
  return { ...SETTINGS_DEFAULTS, ...saved, v: 2 };
}

// ---- state ------------------------------------------------------------------
const state = {
  meta: null,
  chats: store.get(KEY.chats, []),
  currentId: store.get(KEY.current, null),
  settings: loadSettings(),
  tab: 'general',
  collapsed: store.get(KEY.sidebar, false),
  streaming: false,
  controller: null,
  stick: true,
  renderTimer: null,
  query: '',
  pending: [],  // images waiting in the composer: { id, src } (src is null while the file is being read)
};

const dom = {
  app: $('#app'), thread: $('#thread'), messages: $('#messages'), welcome: $('#welcome'),
  suggestions: $('#suggestions'), chatList: $('#chat-list'), search: $('#search-input'), input: $('#input'),
  send: $('#send-btn'), stop: $('#stop-btn'), modal: $('#modal'),
  composer: $('#composer'), attach: $('#attach-btn'), fileInput: $('#file-input'), attachments: $('#attachments'),
  lightbox: $('#lightbox'), main: $('#main'), picker: $('#model-picker'),
};

// ---- small builders ---------------------------------------------------------
function iconBtn(icon, label, handler, cls) {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = 'icon-btn' + (cls ? ' ' + cls : '');
  btn.title = label;
  btn.setAttribute('aria-label', label);
  btn.innerHTML = `<svg class="icon"><use href="#${icon}"/></svg>`;
  btn.addEventListener('click', handler);
  return btn;
}

function actionBtn(icon, label, handler) {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = 'act';
  btn.title = label;
  btn.setAttribute('aria-label', label);
  btn.innerHTML = `<svg class="icon"><use href="#${icon}"/></svg>`;
  btn.addEventListener('click', handler);
  return btn;
}

// ---- markdown ---------------------------------------------------------------
function markdown(text) {
  // No <img> in answers: the model can't make pictures, and an invented image link would be fetched from the web.
  const html = DOMPurify.sanitize(marked.parse(text || ''), { FORBID_TAGS: ['img'] });
  const tpl = document.createElement('template');
  tpl.innerHTML = html;
  enhanceCode(tpl.content);
  return tpl.innerHTML;
}

function enhanceCode(root) {
  root.querySelectorAll('pre > code').forEach((code) => {
    const pre = code.parentElement;
    // parentElement is null when <pre> sits directly in a template fragment: use parentNode
    const parent = pre && pre.parentNode;
    if (!parent || (parent.classList && parent.classList.contains('codeblock'))) return;
    const lang = (code.className.match(/language-([\w+-]+)/) || [])[1] || '';
    const wrap = document.createElement('div');
    wrap.className = 'codeblock';
    const head = document.createElement('div');
    head.className = 'codeblock-head';
    const name = document.createElement('span');
    name.textContent = lang || 'text';
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'copy-btn';
    btn.innerHTML = '<svg class="icon" style="width:14px;height:14px"><use href="#i-copy"/></svg><span>Copy</span>';
    btn.addEventListener('click', () => copyText(code.textContent, btn));
    head.append(name, btn);
    pre.replaceWith(wrap);
    wrap.append(head, pre);
    if (lang && hljs.getLanguage(lang)) {
      code.classList.remove('language-' + lang);
      hljs.highlightElement(code);
    }
  });
}

async function copyText(text, btn) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const ta = document.createElement('textarea');
    ta.value = text; document.body.append(ta); ta.select();
    document.execCommand('copy'); ta.remove();
  }
  flash(btn, 'Copied');
}

function flash(btn, label) {
  const use = btn.querySelector('use');
  const span = btn.querySelector('span');
  const oldIcon = use && use.getAttribute('href');
  const oldLabel = span && span.textContent;
  if (use) use.setAttribute('href', '#i-check');
  if (span) span.textContent = label;
  setTimeout(() => {
    if (use) use.setAttribute('href', oldIcon);
    if (span) span.textContent = oldLabel;
  }, 1400);
}

// ---- persistence ------------------------------------------------------------
function persist() {
  const chats = state.chats.slice(0, 100).map((c) => ({ ...c, messages: c.messages.slice(-200) }));
  store.set(KEY.chats, chats);
  store.set(KEY.current, state.currentId);
  updateTitle();
}

function saveSettings() { store.set(KEY.settings, state.settings); }

function currentChat() { return state.chats.find((c) => c.id === state.currentId) || null; }

function createChat() {
  const chat = { id: uid(), title: 'New chat', messages: [], createdAt: Date.now(), updatedAt: Date.now() };
  state.chats.unshift(chat);
  state.currentId = chat.id;
  return chat;
}

function updateTitle() {
  const chat = currentChat();
  document.title = chat && chat.messages.length ? `${chat.title} — ChatLM-2` : 'ChatLM-2';
}

const titleFrom = (text) => {
  const line = text.trim().split('\n')[0];
  return line.length > 60 ? line.slice(0, 60).trimEnd() + '…' : line;
};

// ---- sidebar ----------------------------------------------------------------
function dayLabel(ts) {
  const day = (t) => { const d = new Date(t); return new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime(); };
  const diff = Math.round((day(Date.now()) - day(ts)) / 86400000);
  if (diff <= 0) return 'Today';
  if (diff === 1) return 'Yesterday';
  if (diff < 7) return 'Previous 7 days';
  if (diff < 30) return 'Previous 30 days';
  return 'Older';
}

function matchesQuery(chat) {
  const q = state.query.trim().toLowerCase();
  if (!q) return true;
  return chat.title.toLowerCase().includes(q) || chat.messages.some((m) => m.content.toLowerCase().includes(q));
}

function renderChatList() {
  const list = dom.chatList;
  list.replaceChildren();
  const frag = document.createDocumentFragment();
  let label = null, shown = 0;
  const chats = [...state.chats].sort((a, b) => b.updatedAt - a.updatedAt).filter(matchesQuery);
  for (const chat of chats) {
    if (!chat.messages.length && chat.id !== state.currentId) continue;
    const l = dayLabel(chat.updatedAt);
    if (l !== label) {
      label = l;
      const h = document.createElement('div');
      h.className = 'history-label';
      h.textContent = l;
      frag.append(h);
    }
    frag.append(chatItem(chat));
    shown += 1;
  }
  if (!shown) {
    const note = document.createElement('div');
    note.className = 'empty-note';
    note.textContent = state.query.trim() ? 'No matching chats' : 'No chats yet';
    frag.append(note);
  }
  list.append(frag);
}

function chatItem(chat) {
  const item = document.createElement('div');
  item.className = 'chat-item' + (chat.id === state.currentId ? ' active' : '');
  item.dataset.id = chat.id;
  item.setAttribute('role', 'button');
  const title = document.createElement('span');
  title.className = 'title';
  title.textContent = chat.messages.length ? chat.title : 'New chat';
  const more = iconBtn('i-more', 'Options', (e) => {
    e.stopPropagation();
    if ($('#chat-menu') && item.classList.contains('menu-open')) { closeMenu(); return; }
    const r = more.getBoundingClientRect();
    openMenu(item, chat, r.left, r.bottom + 4);
  }, 'more');
  item.append(title, more);
  let held = false;  // a long press opened the menu, so the click that follows must not open the chat
  item.addEventListener('click', () => {
    if (held) { held = false; return; }
    if (!item.classList.contains('renaming')) openChat(chat.id);
  });
  // There is no hover on a touch screen, so a long press (or a right-click) opens the same actions in a menu.
  const press = watchPress(item, (x, y) => { held = true; openMenu(item, chat, x, y); });
  item.addEventListener('contextmenu', (e) => {
    e.preventDefault();
    press.cancel();
    held = true;
    openMenu(item, chat, e.clientX, e.clientY);
  });
  return item;
}

// Calls onHold once a pointer has stayed put on el for a moment; cancel() gives up early.
function watchPress(el, onHold) {
  let timer = null, origin = null;
  const cancel = () => { clearTimeout(timer); timer = null; };
  el.addEventListener('pointerdown', (e) => {
    if (e.button !== 0 || e.target.closest('.more')) return;
    origin = [e.clientX, e.clientY];
    timer = setTimeout(() => { timer = null; onHold(origin[0], origin[1]); }, 450);
  });
  el.addEventListener('pointermove', (e) => {
    if (timer && Math.hypot(e.clientX - origin[0], e.clientY - origin[1]) > 8) cancel();
  });
  for (const ev of ['pointerup', 'pointercancel', 'pointerleave']) el.addEventListener(ev, cancel);
  return { cancel };
}

function menuItem(icon, label, run, cls) {
  const b = document.createElement('button');
  b.type = 'button';
  b.className = cls || '';
  b.setAttribute('role', 'menuitem');
  b.innerHTML = (icon ? `<svg class="icon"><use href="#${icon}"/></svg>` : '') + `<span>${label}</span>`;
  b.addEventListener('click', run);
  return b;
}

// The menu opens beside the row, or at the finger, and stays inside the window.
function openMenu(item, chat, x, y) {
  const old = $('#chat-menu');
  if (old) old.remove();
  const menu = document.createElement('div');
  menu.className = 'menu';
  menu.id = 'chat-menu';
  menu.setAttribute('role', 'menu');
  menu.append(
    menuItem('i-pencil', 'Rename', () => { closeMenu(); startRename(item, chat); }),
    menuItem('i-trash', 'Delete', () => askDelete(menu, chat), 'danger'),
  );
  document.body.append(menu);
  item.classList.add('menu-open');
  const row = item.getBoundingClientRect();
  const box = menu.getBoundingClientRect();
  menu.style.left = Math.min(Math.max(8, x ?? row.right), innerWidth - box.width - 8) + 'px';
  menu.style.top = Math.min(Math.max(8, y ?? row.top + row.height / 2), innerHeight - box.height - 8) + 'px';
  menu.querySelector('button').focus({ preventScroll: true });
}

// Deleting needs a second, deliberate tap.
function askDelete(menu, chat) {
  menu.replaceChildren();
  const text = document.createElement('div');
  text.className = 'menu-text';
  text.textContent = 'Delete this chat? This cannot be undone.';
  const row = document.createElement('div');
  row.className = 'menu-row';
  row.append(
    menuItem('', 'Cancel', closeMenu),
    menuItem('i-trash', 'Delete', () => { closeMenu(); deleteChat(chat.id); }, 'danger'),
  );
  menu.append(text, row);
  menu.style.top = Math.max(8, Math.min(parseFloat(menu.style.top), innerHeight - menu.offsetHeight - 8)) + 'px';
}

function closeMenu() {
  const m = $('#chat-menu');
  if (m) m.remove();
  for (const el of $$('.chat-item.menu-open')) el.classList.remove('menu-open');
  dom.picker.setAttribute('aria-expanded', 'false');
}

function startRename(item, chat) {
  if (item.classList.contains('renaming')) return;
  item.classList.add('renaming');
  const title = item.querySelector('.title');
  const input = document.createElement('input');
  input.className = 'rename-input';
  input.value = chat.title;
  input.setAttribute('aria-label', 'Chat title');
  title.replaceWith(input);
  input.focus();
  input.select();
  const done = (save) => {
    if (!input.isConnected) return;
    const value = input.value.trim();
    input.replaceWith(title);
    item.classList.remove('renaming');
    if (save && value && value !== chat.title) { chat.title = value; persist(); renderChatList(); }
  };
  input.addEventListener('keydown', (e) => {
    e.stopPropagation();  // Enter and Esc belong to the field, not to the composer or the stream
    if (e.key === 'Enter') { e.preventDefault(); done(true); }
    else if (e.key === 'Escape') { e.preventDefault(); done(false); }
  });
  input.addEventListener('blur', () => done(true));
  input.addEventListener('click', (e) => e.stopPropagation());
}

function openChat(id) {
  if (state.streaming) stop();
  closeMenu();
  state.currentId = id;
  persist();
  renderChatList();
  renderThread();
  closeMobileSidebar();
  focusInput();
}

function newChat() {
  if (state.streaming) stop();
  closeMenu();
  state.currentId = null;
  persist();
  renderChatList();
  showWelcome();
  closeMobileSidebar();
  focusInput();
}

function deleteChat(id) {
  if (id === state.currentId) {
    if (state.streaming) stop();
    state.currentId = null;
  }
  state.chats = state.chats.filter((c) => c.id !== id);
  persist();
  renderChatList();
  if (!currentChat()) showWelcome();
}

function applySidebarState() {
  dom.app.classList.toggle('collapsed', state.collapsed);
  $('#expand-group').hidden = !state.collapsed;
}
const openMobileSidebar = () => dom.app.classList.add('sb-open');
const closeMobileSidebar = () => dom.app.classList.remove('sb-open');

// ---- thread -----------------------------------------------------------------
function showWelcome() {
  dom.messages.replaceChildren();
  dom.welcome.hidden = false;
  dom.main.classList.add('empty');
  state.stick = true;
  $('#jump-btn').hidden = true;
  const grid = dom.suggestions;
  grid.replaceChildren();
  const picks = shuffle((state.meta && state.meta.suggestions) || DEFAULT_SUGGESTIONS).slice(0, 4);
  for (const text of picks) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'suggestion';
    const rule = CARD_ICONS.find(([re]) => re.test(text));
    b.innerHTML = `<svg class="icon"><use href="#${rule ? rule[1] : 'i-sparkle'}"/></svg>`;
    const span = document.createElement('span');
    span.textContent = text;
    b.append(span);
    b.addEventListener('click', () => send(text));
    grid.append(b);
  }
}

// enterLast: how many of the newest messages should animate in (0 when redrawing a whole thread)
function renderThread(enterLast = 0) {
  const chat = currentChat();
  if (!chat || !chat.messages.length) { showWelcome(); return; }
  dom.welcome.hidden = true;
  dom.main.classList.remove('empty');
  dom.messages.replaceChildren();
  const total = chat.messages.length;
  chat.messages.forEach((m, i) => {
    let el;
    try {
      el = messageEl(m, i === total - 1);
    } catch (err) {  // never let one message blank the whole thread
      el = document.createElement('div');
      el.className = 'msg ' + m.role;
      const bubble = document.createElement('div');
      bubble.className = 'bubble';
      bubble.textContent = m.content;
      el.append(bubble);
      console.error('rendering a message failed, showing it as plain text:', err);
    }
    if (i >= total - enterLast) el.classList.add('enter');
    dom.messages.append(el);
  });
  scrollBottom(true);
}

function messageEl(msg, isLast) {
  if (msg.role === 'user') {
    const el = document.createElement('div');
    el.className = 'msg user';
    el.dataset.id = msg.id;
    const images = msg.images || [];
    if (images.length) {
      const grid = document.createElement('div');
      grid.className = 'user-images';
      for (const im of images) {
        const img = new Image();
        img.src = im.src;
        img.alt = 'Attached image';
        img.addEventListener('click', () => openLightbox(im.src));
        grid.append(img);
      }
      el.append(grid);
    }
    if (msg.content) {
      const bubble = document.createElement('div');
      bubble.className = 'bubble';
      bubble.textContent = msg.content;
      el.append(bubble);
    }
    const seen = images.filter((im) => im.description);
    if (seen.length) {  // what the vision model told ChatLM-2, one click away
      const box = document.createElement('details');
      box.className = 'saw';
      const summary = document.createElement('summary');
      summary.innerHTML = '<svg class="icon"><use href="#i-eye"/></svg>';
      summary.append('What ChatLM-2 saw');
      box.append(summary);
      seen.forEach((im, k) => {
        const p = document.createElement('p');
        p.textContent = (seen.length > 1 ? `Image ${k + 1}: ` : '') + im.description;
        box.append(p);
      });
      el.append(box);
    }
    if (!state.streaming) {
      const acts = document.createElement('div');
      acts.className = 'user-actions';
      if (msg.content) {
        const copy = actionBtn('i-copy', 'Copy', () => copyText(msg.content, copy));
        acts.append(copy);
      }
      acts.append(actionBtn('i-pencil', 'Edit', () => startEdit(msg)));
      el.append(acts);
    }
    return el;
  }
  const el = document.createElement('div');
  const live = state.streaming && isLast;  // only the answer being written streams; earlier ones stay as they are
  el.className = 'msg assistant' + (isLast ? ' last' : '') + (live ? ' stream' : '');
  el.dataset.id = msg.id;

  const body = document.createElement('div');
  body.className = 'body';
  if (msg.thought) body.append(thoughtEl(msg, live));
  const bubble = document.createElement('div');
  bubble.className = 'bubble md';
  if (live && !msg.content && msg.thought) bubble.innerHTML = '';
  else if (live && !msg.content) bubble.innerHTML = '<span class="thinking" aria-label="Thinking"></span>';
  else bubble.innerHTML = markdown(msg.content);
  body.append(bubble);

  if (!live) {
    const actions = document.createElement('div');
    actions.className = 'actions';
    const copy = actionBtn('i-copy', 'Copy', () => copyText(msg.content, copy));
    actions.append(copy);
    if (isLast && !msg.error) actions.append(actionBtn('i-redo', 'Regenerate', regenerate));
    if (msg.stats && state.settings.showStats) {
      const stats = document.createElement('span');
      stats.className = 'stats';
      stats.textContent = `${msg.stats.tokens_per_second} tok/s`;
      stats.title = `${msg.stats.new_tokens} tokens in ${msg.stats.seconds}s`;
      actions.append(stats);
    }
    body.append(actions);
    if (msg.error) {
      const notice = document.createElement('div');
      notice.className = 'notice error';
      notice.append(`Something went wrong: ${msg.error}`);
      const retry = document.createElement('button');
      retry.type = 'button';
      retry.className = 'retry';
      retry.textContent = 'Retry';
      retry.addEventListener('click', regenerate);
      notice.append(retry);
      body.append(notice);
    } else if (msg.cancelled) {
      const notice = document.createElement('div');
      notice.className = 'notice';
      notice.textContent = 'Generation stopped.';
      body.append(notice);
    }
  }
  el.append(body);
  return el;
}

function thoughtEl(msg, live) {
  const box = document.createElement('details');
  box.className = 'thought';
  const thinkingNow = live && !msg.content;
  if (thinkingNow) box.open = true;
  const summary = document.createElement('summary');
  summary.innerHTML = '<svg class="icon"><use href="#i-bulb"/></svg>';
  const label = document.createElement('span');
  label.className = thinkingNow ? 'seeing' : '';
  label.textContent = thinkingNow ? 'Thinking' : `Thought for ${msg.thinkSecs || 1}s`;
  summary.append(label);
  const text = document.createElement('div');
  text.className = 'thought-text';
  text.textContent = msg.thought.trim();
  box.append(summary, text);
  return box;
}

function scrollBottom(force) {
  if (force || state.stick) dom.thread.scrollTop = dom.thread.scrollHeight;
}

// Redraws the open chat (after a display setting changes) without moving the reader.
function rerenderKeepScroll() {
  const chat = currentChat();
  if (!chat || !chat.messages.length || state.streaming) return;
  const top = dom.thread.scrollTop;
  renderThread();
  dom.thread.scrollTop = top;
}

// ---- editing a sent message: the answers after it are replaced by a new one ----------
function startEdit(msg) {
  if (state.streaming) return;
  const el = dom.messages.querySelector(`.msg.user[data-id="${msg.id}"]`);
  if (!el || el.classList.contains('editing')) return;
  el.classList.add('editing');
  const editor = document.createElement('div');
  editor.className = 'editor';
  const ta = document.createElement('textarea');
  ta.value = msg.content;
  ta.rows = 1;
  ta.setAttribute('aria-label', 'Edit message');
  const bar = document.createElement('div');
  bar.className = 'editor-bar';
  const cancel = document.createElement('button');
  cancel.type = 'button';
  cancel.className = 'btn ghost sm';
  cancel.textContent = 'Cancel';
  const save = document.createElement('button');
  save.type = 'button';
  save.className = 'btn primary sm';
  save.textContent = 'Send';
  bar.append(cancel, save);
  editor.append(ta, bar);
  const bubble = el.querySelector('.bubble');
  if (bubble) bubble.replaceWith(editor);
  else el.querySelector('.user-images').after(editor);
  el.querySelector('.user-actions').hidden = true;
  const fit = () => { ta.style.height = 'auto'; ta.style.height = Math.min(ta.scrollHeight, 300) + 'px'; };
  const canSave = () => { save.disabled = !ta.value.trim() && !(msg.images && msg.images.length); };
  fit();
  canSave();
  ta.focus();
  ta.setSelectionRange(ta.value.length, ta.value.length);
  ta.addEventListener('input', () => { fit(); canSave(); });
  ta.addEventListener('keydown', (e) => {
    e.stopPropagation();  // Esc and Enter belong to the editor, not to the stream or the composer
    if (e.key === 'Escape') { e.preventDefault(); rerenderKeepScroll(); }
    else if (isSendKey(e)) { e.preventDefault(); if (!save.disabled) saveEdit(msg, ta.value); }
  });
  cancel.addEventListener('click', rerenderKeepScroll);
  save.addEventListener('click', () => saveEdit(msg, ta.value));
}

async function saveEdit(msg, text) {
  const chat = currentChat();
  if (!chat || state.streaming) return;
  const idx = chat.messages.indexOf(msg);
  if (idx < 0) return;
  msg.content = text.trim();
  chat.messages.splice(idx + 1);
  await respond(chat);
}

function scheduleStreamRender(asst) {
  if (state.renderTimer) return;
  state.renderTimer = setTimeout(() => {
    state.renderTimer = null;
    const bubble = dom.messages.querySelector(`[data-id="${asst.id}"] .bubble.md`);
    if (bubble) {
      if (asst.thought) {
        const body = bubble.parentElement;
        const old = body.querySelector('.thought');
        const fresh = thoughtEl(asst, true);
        if (old) {
          const t = old.querySelector('.thought-text');
          const stick = t && t.scrollTop + t.clientHeight >= t.scrollHeight - 4;
          old.replaceWith(fresh);
          const nt = fresh.querySelector('.thought-text');
          if (stick) nt.scrollTop = nt.scrollHeight;
        } else body.prepend(fresh);
      }
      if (!asst.content && asst.seeing) bubble.replaceChildren(seeingEl(asst.seeing));
      else if (asst.content || !asst.thought) bubble.innerHTML = markdown(asst.content);
      else bubble.replaceChildren();  // reasoning shows above; the answer hasn't started
    }
    scrollBottom(false);
  }, 60);
}

// While the vision model works: one short, shimmering status line.
function seeingEl(seeing) {
  const line = document.createElement('span');
  line.className = 'seeing';
  line.textContent = seeing.label;
  return line;
}

// ---- images -----------------------------------------------------------------
const IMAGE_MAX = 1280;  // longest side sent to the server
const THUMB_MAX = 512;   // longest side kept in the chat history once the image has been described

async function decodeImage(blob) {
  if (window.createImageBitmap) {
    try { return await createImageBitmap(blob, { imageOrientation: 'from-image' }); } catch { /* fall back below */ }
  }
  const url = URL.createObjectURL(blob);
  try {
    const img = new Image();
    img.src = url;
    await img.decode();
    return img;
  } finally {
    URL.revokeObjectURL(url);
  }
}

// Draws onto white (transparent PNGs would otherwise turn black) and re-encodes as a JPEG no larger than max.
function toJpeg(source, max, quality) {
  const scale = Math.min(1, max / Math.max(source.width, source.height));
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(1, Math.round(source.width * scale));
  canvas.height = Math.max(1, Math.round(source.height * scale));
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#fff';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL('image/jpeg', quality);
}

async function shrinkStored(im) {
  try {
    const img = new Image();
    img.src = im.src;
    await img.decode();
    if (Math.max(img.width, img.height) > THUMB_MAX) im.src = toJpeg(img, THUMB_MAX, 0.82);
  } catch { /* keep the original */ }
  persist();
}

const canAttach = () => !!(state.meta && state.meta.vision);

async function addFiles(files) {
  if (!canAttach()) return;
  const max = state.meta.max_images || 4;
  for (const file of files) {
    if (!file || !file.type || !file.type.startsWith('image/')) continue;
    if (state.pending.length >= max) break;
    const item = { id: uid(), src: null };
    state.pending.push(item);
    renderAttachments();
    try {
      const picture = await decodeImage(file);
      item.src = toJpeg(picture, IMAGE_MAX, 0.9);
      if (picture.close) picture.close();
    } catch {
      state.pending = state.pending.filter((p) => p !== item);
    }
    renderAttachments();
  }
  updateComposer();
}

function renderAttachments() {
  const tray = dom.attachments;
  tray.replaceChildren();
  for (const item of state.pending) {
    const box = document.createElement('div');
    box.className = 'att' + (item.src ? '' : ' busy');
    if (item.src) {
      const img = new Image();
      img.src = item.src;
      img.alt = 'Attached image';
      box.append(img);
    }
    const remove = document.createElement('button');
    remove.type = 'button';
    remove.title = 'Remove image';
    remove.setAttribute('aria-label', 'Remove image');
    remove.innerHTML = '<svg class="icon"><use href="#i-x"/></svg>';
    remove.addEventListener('click', () => {
      state.pending = state.pending.filter((p) => p !== item);
      renderAttachments();
      updateComposer();
      focusInput();
    });
    box.append(remove);
    tray.append(box);
  }
  tray.hidden = !state.pending.length;
}

function openLightbox(src) {
  dom.lightbox.querySelector('img').src = src;
  dom.lightbox.hidden = false;
}
const closeLightbox = () => { dom.lightbox.hidden = true; };

// What the server gets for a message: images it has not described yet, and descriptions it already made.
function toPayload(m) {
  const out = { role: m.role, content: m.content };
  if (m.role === 'user' && m.images && m.images.length) {
    out.images = m.images.map((im) => (im.description ? null : im.src));
    out.image_descriptions = m.images.map((im) => im.description || null);
  }
  return out;
}

// ---- generation -------------------------------------------------------------
function generationSettings() {
  return {
    temperature: state.settings.temperature ?? null,
    top_p: state.settings.top_p ?? null,
    thinking: !!state.settings.thinking,
    repetition_penalty: effective('repetition_penalty'),
    max_new_tokens: effective('max_new_tokens'),
  };
}

async function readSSE(res, onEvent) {
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let idx;
    while ((idx = buffer.indexOf('\n\n')) >= 0) {
      const chunk = buffer.slice(0, idx);
      buffer = buffer.slice(idx + 2);
      for (const line of chunk.split('\n')) {
        if (line.startsWith('data:')) onEvent(JSON.parse(line.slice(5).trim()));
      }
    }
  }
}

async function send(text) {
  text = (text || '').trim();
  const images = state.pending.filter((p) => p.src);
  if ((!text && !images.length) || state.streaming || state.pending.some((p) => !p.src)) return;
  const chat = currentChat() || createChat();
  if (!chat.messages.length) chat.title = titleFrom(text || 'Image');
  const msg = { id: uid(), role: 'user', content: text, ts: Date.now() };
  if (images.length) msg.images = images.map((p) => ({ src: p.src, description: null }));
  chat.messages.push(msg);
  state.pending = [];
  renderAttachments();
  dom.input.value = '';
  resizeInput();
  updateComposer();
  await respond(chat);
}

async function respond(chat) {
  const asst = { id: uid(), role: 'assistant', content: '', ts: Date.now() };
  chat.messages.push(asst);
  chat.updatedAt = Date.now();
  persist();
  renderChatList();
  setStreaming(true);  // before drawing, so the new answer opens as a streaming one: thinking dots, no actions yet
  renderThread(2);
  state.stick = true;
  scrollBottom(true);

  const controller = new AbortController();
  state.controller = controller;
  const history = chat.messages.filter((m) => m !== asst && (m.role === 'user' || (m.role === 'assistant' && m.content && !m.error)));
  const payload = {
    messages: history.map(toPayload),
    ...generationSettings(),
  };
  if (state.settings.systemPrompt) payload.system = state.settings.systemPrompt;
  // A question straight after an image: send that image so the vision model can look again.
  const last = history[history.length - 1];
  if (canAttach() && state.settings.lookAgain && last && last.role === 'user' && !(last.images && last.images.length)
      && /\?\s*$/.test(last.content)) {
    const earlier = history.slice(0, -1).reverse().find((m) => m.role === 'user');
    if (earlier && earlier.images && earlier.images.length) payload.followup_image = earlier.images[earlier.images.length - 1].src;
  }

  let failure = null;
  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });
    if (!res.ok) {
      let detail = `The server answered with ${res.status}.`;
      try { detail = (await res.json()).detail || detail; } catch { /* keep default */ }
      throw new Error(detail);
    }
    await readSSE(res, (ev) => {
      if (ev.type === 'thinking') {
        if (!asst.thought) { asst.thought = ''; asst.thinkStart = Date.now(); }
        asst.thought += ev.text;
        asst.seeing = null;
        scheduleStreamRender(asst);
      } else if (ev.type === 'token') {
        if (asst.thinkStart && !asst.thinkSecs) asst.thinkSecs = Math.max(1, Math.round((Date.now() - asst.thinkStart) / 1000));
        asst.content += ev.text;
        asst.seeing = null;
        scheduleStreamRender(asst);
      } else if (ev.type === 'vision_start') {
        const owner = history[ev.message];
        const many = owner && owner.images && owner.images.length > 1;
        const what = ev.image < 0 ? 'the image again' : many ? `image ${ev.image + 1} of ${owner.images.length}` : 'the image';
        asst.seeing = { label: ev.loading ? 'Starting vision' : `Looking at ${what}`, what, text: '' };
        scheduleStreamRender(asst);
      } else if (ev.type === 'vision') {
        if (asst.seeing) {
          asst.seeing.label = `Looking at ${asst.seeing.what}`;
          asst.seeing.text += ev.text;
          scheduleStreamRender(asst);
        }
      } else if (ev.type === 'vision_done') {
        const owner = history[ev.message];
        const im = owner && owner.images && owner.images[ev.image];
        if (im) {
          im.description = ev.description;
          shrinkStored(im);  // the description is what later turns need; keep only a small copy of the picture
        }
        if (asst.seeing) {
          asst.seeing.label = 'Thinking';
          scheduleStreamRender(asst);
        }
      } else if (ev.type === 'done') {
        asst.stats = { new_tokens: ev.new_tokens, tokens_per_second: ev.tokens_per_second, seconds: ev.seconds };
      } else if (ev.type === 'error') {
        failure = ev.message || 'Generation failed.';
      }
    });
  } catch (err) {
    if (err.name === 'AbortError') asst.cancelled = true;
    else failure = err.message || String(err);
  }
  if (failure) asst.error = failure;
  if (asst.thinkStart && !asst.thinkSecs) asst.thinkSecs = Math.max(1, Math.round((Date.now() - asst.thinkStart) / 1000));
  delete asst.thinkStart;
  delete asst.seeing;
  if (state.renderTimer) { clearTimeout(state.renderTimer); state.renderTimer = null; }
  chat.updatedAt = Date.now();
  setStreaming(false);
  state.controller = null;
  persist();
  renderChatList();
  renderThread();
  focusInput();
}

async function regenerate() {
  const chat = currentChat();
  if (!chat || state.streaming) return;
  const idx = chat.messages.map((m) => m.role).lastIndexOf('assistant');
  if (idx === -1) return;
  chat.messages.splice(idx, 1);
  await respond(chat);
}

function stop() { if (state.controller) state.controller.abort(); }

function setStreaming(on) {
  state.streaming = on;
  dom.send.hidden = on;
  dom.stop.hidden = !on;
  updateComposer();
}

// ---- composer ---------------------------------------------------------------
function resizeInput() {
  dom.input.style.height = 'auto';
  dom.input.style.height = Math.min(dom.input.scrollHeight, 220) + 'px';
}

function updateComposer() {
  const reading = state.pending.some((p) => !p.src);
  dom.send.disabled = state.streaming || reading || (!dom.input.value.trim() && !state.pending.length);
}

// ---- settings + theme -------------------------------------------------------
const colorScheme = window.matchMedia('(prefers-color-scheme: dark)');

function resolvedTheme() {
  return state.settings.theme === 'system' ? (colorScheme.matches ? 'dark' : 'light') : state.settings.theme;
}

const TABS = { general: 'General', responses: 'Responses', instructions: 'Instructions', data: 'Data', about: 'About' };
const ACCENTS = ['blue', 'violet', 'green', 'orange', 'pink'];
const SLIDERS = [  // setting, slider, readout, decimals
  ['temperature', '#s-temp', '#o-temp', 2],
  ['top_p', '#s-topp', '#o-topp', 2],
  ['repetition_penalty', '#s-rep', '#o-rep', 2],
  ['max_new_tokens', '#s-max', '#o-max', 0],
];

const defaults = () => (state.meta && state.meta.defaults) || { temperature: 0.6, top_p: 0.9, repetition_penalty: 1.1, max_new_tokens: 512 };
const effective = (key) => state.settings[key] ?? defaults()[key];
const isSendKey = (e) => e.key === 'Enter' && !e.isComposing
  && (state.settings.sendKey === 'ctrl' ? (e.ctrlKey || e.metaKey) : !e.shiftKey);

// Theme, accent color, text size and width all live as attributes on <html>.
function applyTheme() {
  const s = state.settings;
  const dark = resolvedTheme() === 'dark';
  const root = document.documentElement;
  root.dataset.theme = dark ? 'dark' : 'light';
  root.dataset.accent = ACCENTS.includes(s.accent) ? s.accent : 'blue';
  root.dataset.size = ['s', 'm', 'l'].includes(s.fontSize) ? s.fontSize : 'm';
  root.dataset.width = s.width === 'wide' ? 'wide' : 'normal';
  $('#hljs-dark').disabled = !dark;
  $('#hljs-light').disabled = dark;
  document.querySelector('meta[name="theme-color"]').content = dark ? '#171719' : '#ffffff';
  markOn('#s-theme button', s.theme);
}

// Marks the buttons whose data-value matches as chosen.
function markOn(selector, value) {
  for (const btn of $$(selector)) {
    const on = btn.dataset.value === String(value);
    btn.classList.toggle('on', on);
    btn.setAttribute('aria-pressed', on);
  }
}

function setSetting(key, value) {
  state.settings[key] = value;
  saveSettings();
  applyTheme();
  syncSettingsUI();
}

function setTheme(value) {
  if (['system', 'dark', 'light'].includes(value)) setSetting('theme', value);
}

function currentPreset() {
  const near = (a, b) => Math.abs(Number(a) - Number(b)) < 1e-6;
  for (const [key, p] of Object.entries(PRESETS)) {
    if (near(effective('temperature'), p.temperature ?? defaults().temperature)
        && near(effective('top_p'), p.top_p ?? defaults().top_p)) return key;
  }
  return 'custom';
}

function applyPreset(key) {
  const p = PRESETS[key];
  if (!p) return;
  state.settings.temperature = p.temperature;
  state.settings.top_p = p.top_p;
  saveSettings();
  syncSettingsUI();
}

function paintRange(el) {
  el.style.setProperty('--pct', ((el.value - el.min) / (el.max - el.min)) * 100 + '%');
}

// Every control and label that shows a setting, brought in line with state.settings.
function syncSettingsUI() {
  const s = state.settings;
  markOn('#s-accent .swatch', s.accent);
  markOn('#s-size button', s.fontSize);
  markOn('#s-width button', s.width);
  markOn('#s-send button', s.sendKey);
  $('#s-stats').setAttribute('aria-checked', String(!!s.showStats));
  $('#s-look').setAttribute('aria-checked', String(!!s.lookAgain));
  for (const [key, sel, out, digits] of SLIDERS) {
    const el = $(sel);
    el.value = effective(key);
    $(out).textContent = Number(el.value).toFixed(digits);
    paintRange(el);
    $(`.mini-reset[data-reset="${key}"]`).hidden = s[key] == null || Number(s[key]) === Number(defaults()[key]);
  }
  const preset = currentPreset();
  markOn('#s-preset button', preset);
  $('#custom-tag').hidden = preset !== 'custom';
  // the top bar names the style only when it isn't the default
  const label = $('#preset-label');
  label.textContent = preset === 'custom' ? 'Custom' : PRESETS[preset].label;
  label.hidden = preset === 'balanced';
  const sys = $('#s-system');
  if (document.activeElement !== sys) sys.value = s.systemPrompt;
  $('#s-count').textContent = s.systemPrompt ? `${s.systemPrompt.length.toLocaleString()} characters` : '';
  const ctrl = s.sendKey === 'ctrl';
  dom.input.setAttribute('enterkeyhint', ctrl ? 'enter' : 'send');
  dom.send.title = ctrl ? 'Send (Ctrl + Enter)' : 'Send (Enter)';
}

function syncDataPanel() {
  const count = state.chats.filter((c) => c.messages.length).length;
  const size = (localStorage.getItem(KEY.chats) || '').length;
  const kb = size / 1024;
  $('#d-usage').textContent = `${count} · ${kb >= 1024 ? `${(kb / 1024).toFixed(1)} MB` : `${Math.ceil(kb)} KB`}`;
}

// A settings row: a label on the left, a value (text or an element) on the right.
function infoRow(label, value) {
  const row = document.createElement('div');
  row.className = 'row';
  const l = document.createElement('span');
  l.className = 'label';
  l.textContent = label;
  const v = document.createElement('span');
  v.className = 'value';
  if (typeof value === 'string') v.textContent = value; else v.append(...value);
  row.append(l, v);
  return row;
}

function syncAbout() {
  const m = state.meta;
  $('#ab-name').textContent = m ? m.name : 'ChatLM-2';
  $('#ab-model').textContent = m
    ? (m.is_chatlm ? '' : 'Base model preview · ') + String(m.model).split(/[\\/]/).pop()
    : 'Not connected to the server';
  const specs = $('#ab-specs');
  specs.replaceChildren();
  if (m) {
    specs.append(
      infoRow('Parameters', `${(m.parameters / 1e6).toFixed(0)}M`),
      infoRow('Runs on', m.device === 'cpu' ? 'CPU' : 'GPU'),
      infoRow('Context', `${m.context_length.toLocaleString()} tokens`),
      infoRow('Vision', m.vision ? String(m.vision).split(/[\\/]/).pop() : 'Off'),
    );
  }
  const ctrl = state.settings.sendKey === 'ctrl';
  const keys = [
    ['Send', ctrl ? ['Ctrl', 'Enter'] : ['Enter']],
    ['New line', ctrl ? ['Enter'] : ['Shift', 'Enter']],
    ['New chat', ['Ctrl', 'K']],
    ['Settings', ['Ctrl', ',']],
    ['Stop', ['Esc']],
  ];
  const list = $('#ab-keys');
  list.replaceChildren();
  for (const [label, combo] of keys) {
    list.append(infoRow(label, combo.map((k) => { const kbd = document.createElement('kbd'); kbd.textContent = k; return kbd; })));
  }
}

function showTab(name) {
  if (!TABS[name]) name = 'general';
  state.tab = name;
  for (const b of $$('.s-nav [data-tab]')) b.setAttribute('aria-selected', String(b.dataset.tab === name));
  for (const p of $$('.panel')) p.hidden = p.dataset.panel !== name;
  $('#s-heading').textContent = TABS[name];
  $('#s-body').scrollTop = 0;
  if (name === 'data') syncDataPanel();
  if (name === 'about') syncAbout();
}

// ---- toasts -----------------------------------------------------------------
function toast(text, kind) {
  const t = document.createElement('div');
  t.className = 'toast' + (kind ? ' ' + kind : '');
  t.innerHTML = `<svg class="icon"><use href="#${kind === 'error' ? 'i-info' : 'i-check'}"/></svg>`;
  t.append(text);
  $('#toasts').append(t);
  setTimeout(() => { t.classList.add('out'); setTimeout(() => t.remove(), 300); }, 2400);
}

// ---- data: export, import, delete all -----------------------------------------
function exportChats() {
  const chats = state.chats.filter((c) => c.messages.length);
  if (!chats.length) { toast('No chats to export yet'); return; }
  const data = { app: 'ChatLM-2', version: 1, exportedAt: new Date().toISOString(), chats };
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }));
  const a = document.createElement('a');
  a.href = url;
  a.download = `chatlm-chats-${new Date().toISOString().slice(0, 10)}.json`;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
  toast(`Exported ${chats.length} ${chats.length === 1 ? 'chat' : 'chats'}`);
}

async function importChats(file) {
  let list;
  try {
    const data = JSON.parse(await file.text());
    list = Array.isArray(data) ? data : data.chats;
    if (!Array.isArray(list)) throw new Error('no chats');
  } catch {
    toast("That file isn't a ChatLM-2 export", 'error');
    return;
  }
  const known = new Set(state.chats.map((c) => c.id));
  let added = 0;
  for (const c of list) {
    if (!c || !Array.isArray(c.messages) || known.has(c.id)) continue;
    const messages = c.messages
      .filter((m) => m && (m.role === 'user' || m.role === 'assistant') && typeof m.content === 'string')
      .map((m) => {
        const out = { ...m, id: m.id || uid() };
        // only pictures carried inside the file: an image address would be fetched from the web
        if (Array.isArray(m.images)) out.images = m.images.filter((im) => im && typeof im.src === 'string' && im.src.startsWith('data:image/'));
        else delete out.images;
        return out;
      });
    if (!messages.length) continue;
    state.chats.push({
      id: typeof c.id === 'string' ? c.id : uid(), title: String(c.title || 'Imported chat').slice(0, 200), messages,
      createdAt: Number(c.createdAt) || Date.now(), updatedAt: Number(c.updatedAt) || Date.now(),
    });
    added += 1;
  }
  persist();
  renderChatList();
  syncDataPanel();
  toast(added ? `Imported ${added} ${added === 1 ? 'chat' : 'chats'}` : 'No new chats in that file');
}

let deleteArmed = null;
function disarmDelete() {
  clearTimeout(deleteArmed);
  deleteArmed = null;
  const btn = $('#delete-all-btn');
  btn.classList.remove('armed');
  btn.querySelector('span').textContent = 'Delete all';
}

function deleteAllChats() {
  const btn = $('#delete-all-btn');
  if (!deleteArmed) {  // the first click only arms the button
    btn.classList.add('armed');
    btn.querySelector('span').textContent = 'Click again to delete';
    deleteArmed = setTimeout(disarmDelete, 3000);
    return;
  }
  disarmDelete();
  if (state.streaming) stop();
  const count = state.chats.filter((c) => c.messages.length).length;
  state.chats = [];
  state.currentId = null;
  persist();
  renderChatList();
  showWelcome();
  syncDataPanel();
  toast(count ? `Deleted ${count} ${count === 1 ? 'chat' : 'chats'}` : 'There were no chats to delete');
}

// ---- the response style menu in the composer --------------------------------
function openStyleMenu(anchor) {
  if ($('#chat-menu')) { closeMenu(); return; }
  const menu = document.createElement('div');
  menu.className = 'menu style-menu';
  menu.id = 'chat-menu';
  menu.setAttribute('role', 'menu');
  const current = currentPreset();
  for (const [key, p] of Object.entries(PRESETS)) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'pi' + (current === key ? ' on' : '');
    b.setAttribute('role', 'menuitemradio');
    b.setAttribute('aria-checked', String(current === key));
    b.innerHTML = `<span><b>${p.label}</b><small>${p.hint}</small></span><svg class="icon tick"><use href="#i-check"/></svg>`;
    b.addEventListener('click', () => { applyPreset(key); closeMenu(); focusInput(); });
    menu.append(b);
  }
  const sep = document.createElement('div');
  sep.className = 'menu-sep';
  menu.append(sep, menuItem('i-settings', 'More settings', () => { closeMenu(); openModal('responses'); }));
  document.body.append(menu);
  anchor.setAttribute('aria-expanded', 'true');
  const r = anchor.getBoundingClientRect();
  const box = menu.getBoundingClientRect();
  menu.style.left = Math.min(Math.max(8, r.left), innerWidth - box.width - 8) + 'px';
  menu.style.top = Math.min(r.bottom + 6, innerHeight - box.height - 8) + 'px';
  (menu.querySelector('.pi.on') || menu.querySelector('button')).focus({ preventScroll: true });
}

function bindSettings() {
  for (const btn of $$('#s-theme button')) btn.addEventListener('click', () => setTheme(btn.dataset.value));
  $('#show-builtin-btn').addEventListener('click', (e) => {
    const box = $('#builtin');
    box.hidden = !box.hidden;
    e.currentTarget.textContent = box.hidden ? 'Show built-in' : 'Hide built-in';
  });
  const choose = (sel, key, after) => $$(sel).forEach((b) => b.addEventListener('click', () => {
    setSetting(key, b.dataset.value);
    if (after) after();
  }));
  choose('#s-accent .swatch', 'accent');
  choose('#s-size button', 'fontSize');
  choose('#s-width button', 'width');
  choose('#s-send button', 'sendKey', syncAbout);
  $('#s-stats').addEventListener('click', () => { setSetting('showStats', !state.settings.showStats); rerenderKeepScroll(); });
  $('#s-look').addEventListener('click', () => setSetting('lookAgain', !state.settings.lookAgain));
  for (const b of $$('#s-preset button')) b.addEventListener('click', () => applyPreset(b.dataset.value));
  for (const [key, sel] of SLIDERS) {
    $(sel).addEventListener('input', (e) => {
      state.settings[key] = parseFloat(e.target.value);
      saveSettings();
      syncSettingsUI();
    });
  }
  for (const b of $$('.mini-reset')) {
    b.addEventListener('click', () => { state.settings[b.dataset.reset] = null; saveSettings(); syncSettingsUI(); });
  }
  $('#s-system').addEventListener('input', (e) => {
    state.settings.systemPrompt = e.target.value.trim();
    saveSettings();
    syncSettingsUI();
  });
  $('#use-builtin-btn').addEventListener('click', () => {
    const box = $('#s-system');
    box.value = (state.meta && state.meta.default_system_prompt) || '';
    state.settings.systemPrompt = box.value.trim();
    saveSettings();
    syncSettingsUI();
    box.focus();
  });
  for (const b of $$('.s-nav [data-tab]')) b.addEventListener('click', () => showTab(b.dataset.tab));
  $('#export-btn').addEventListener('click', exportChats);
  $('#import-btn').addEventListener('click', () => $('#import-input').click());
  $('#import-input').addEventListener('change', (e) => {
    const file = e.target.files[0];
    e.target.value = '';
    if (file) importChats(file);
  });
  $('#reset-settings-btn').addEventListener('click', () => {
    state.settings = { ...SETTINGS_DEFAULTS };
    saveSettings();
    applyTheme();
    syncSettingsUI();
    syncAbout();
    rerenderKeepScroll();
    toast('Settings reset to defaults');
  });
  $('#delete-all-btn').addEventListener('click', deleteAllChats);
}

const openModal = (tab) => {
  closeMenu();
  syncSettingsUI();
  showTab(typeof tab === 'string' ? tab : state.tab);
  dom.modal.hidden = false;
  $(`.s-nav [data-tab="${state.tab}"]`).focus();
};
const closeModal = () => { dom.modal.hidden = true; disarmDelete(); focusInput(); };

// ---- events -----------------------------------------------------------------
function bindEvents() {
  $('#composer').addEventListener('submit', (e) => { e.preventDefault(); send(dom.input.value); });
  dom.input.addEventListener('input', () => { resizeInput(); updateComposer(); });
  dom.input.addEventListener('keydown', (e) => {
    if (isSendKey(e)) { e.preventDefault(); send(dom.input.value); }
  });
  dom.stop.addEventListener('click', stop);

  // images: the button, pasting, and dropping files anywhere on the chat
  dom.attach.addEventListener('click', () => dom.fileInput.click());
  const thinkBtn = $('#think-btn');
  const showThink = () => thinkBtn.setAttribute('aria-pressed', String(!!state.settings.thinking));
  showThink();
  thinkBtn.addEventListener('click', () => { setSetting('thinking', !state.settings.thinking); showThink(); dom.input.focus(); });
  dom.fileInput.addEventListener('change', () => { addFiles([...dom.fileInput.files]); dom.fileInput.value = ''; });
  dom.input.addEventListener('paste', (e) => {
    const files = [...(e.clipboardData ? e.clipboardData.files : [])].filter((f) => f.type.startsWith('image/'));
    if (files.length && canAttach()) { e.preventDefault(); addFiles(files); }
  });
  let dragDepth = 0;
  const hasFiles = (e) => e.dataTransfer && [...e.dataTransfer.types].includes('Files');
  $('#main').addEventListener('dragenter', (e) => {
    if (!hasFiles(e) || !canAttach()) return;
    dragDepth += 1;
    dom.composer.classList.add('dropping');
  });
  $('#main').addEventListener('dragover', (e) => { if (hasFiles(e) && canAttach()) e.preventDefault(); });
  $('#main').addEventListener('dragleave', () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (!dragDepth) dom.composer.classList.remove('dropping');
  });
  $('#main').addEventListener('drop', (e) => {
    dragDepth = 0;
    dom.composer.classList.remove('dropping');
    if (!hasFiles(e) || !canAttach()) return;
    e.preventDefault();
    addFiles([...e.dataTransfer.files]);
  });
  dom.lightbox.addEventListener('click', closeLightbox);

  $('#new-chat-btn').addEventListener('click', newChat);
  $('#brand').addEventListener('click', (e) => { e.preventDefault(); newChat(); });
  $('#collapse-btn').addEventListener('click', () => { state.collapsed = true; store.set(KEY.sidebar, true); applySidebarState(); });
  $('#expand-btn').addEventListener('click', () => { state.collapsed = false; store.set(KEY.sidebar, false); applySidebarState(); });
  $('#top-new-btn').addEventListener('click', newChat);
  $('#mobile-new-btn').addEventListener('click', newChat);
  $('#open-sidebar-btn').addEventListener('click', openMobileSidebar);
  $('#close-sidebar-btn').addEventListener('click', closeMobileSidebar);
  $('#backdrop').addEventListener('click', closeMobileSidebar);
  dom.search.addEventListener('input', () => { state.query = dom.search.value; renderChatList(); });

  $('#settings-btn').addEventListener('click', () => openModal());
  dom.picker.addEventListener('click', () => openStyleMenu(dom.picker));
  $('#close-modal-btn').addEventListener('click', closeModal);
  dom.modal.addEventListener('click', (e) => { if (e.target === dom.modal) closeModal(); });
  bindSettings();
  // a press anywhere outside closes an open menu (the style button toggles its own menu)
  document.addEventListener('pointerdown', (e) => {
    const menu = $('#chat-menu');
    if (!menu || menu.contains(e.target)) return;
    if (menu.classList.contains('style-menu') && e.target.closest('#model-picker')) return;
    if (e.target.closest('.chat-item.menu-open .more')) return;  // that button toggles its own menu
    closeMenu();
  }, true);

  let jumpUntil = 0;  // while a smooth jump to the bottom is in flight, the scroll position is not the user's
  $('#jump-btn').addEventListener('click', () => {
    jumpUntil = performance.now() + 1000;
    state.stick = true;
    $('#jump-btn').hidden = true;
    dom.thread.scrollTo({ top: dom.thread.scrollHeight, behavior: reduceMotion.matches ? 'auto' : 'smooth' });
  });
  dom.thread.addEventListener('scroll', () => {
    if (performance.now() < jumpUntil) return;
    state.stick = dom.thread.scrollHeight - dom.thread.scrollTop - dom.thread.clientHeight < 80;
    $('#jump-btn').hidden = state.stick;
  });
  dom.thread.addEventListener('scrollend', () => { jumpUntil = 0; });

  document.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); closeModal(); newChat(); return; }
    if ((e.ctrlKey || e.metaKey) && e.key === ',') { e.preventDefault(); if (dom.modal.hidden) openModal(); else closeModal(); return; }
    if (e.key === 'Escape') {
      if (!dom.lightbox.hidden) closeLightbox();
      else if ($('#chat-menu')) closeMenu();
      else if (!dom.modal.hidden) closeModal();
      else if (dom.app.classList.contains('sb-open')) closeMobileSidebar();
      else if (state.streaming) stop();
    }
  });

  colorScheme.addEventListener('change', applyTheme);
  window.addEventListener('storage', (e) => {
    if (state.streaming || !e.key || !Object.values(KEY).includes(e.key)) return;
    state.chats = store.get(KEY.chats, []);
    state.currentId = store.get(KEY.current, null);
    renderChatList();
    renderThread();
  });
}

// ---- boot -------------------------------------------------------------------
async function loadMeta() {
  try {
    const res = await fetch('/api/meta');
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    state.meta = await res.json();
  } catch (err) {
    state.meta = null;
    console.error('ChatLM-2 server unreachable:', err);
    const notice = document.createElement('div');
    notice.className = 'server-down';
    notice.innerHTML = '<b>Can\'t reach ChatLM-2</b>Start the server with <code>python chatlm2\\app\\server.py</code>, then reload.';
    dom.messages.replaceChildren(notice);
    dom.welcome.hidden = true;
    dom.main.classList.remove('empty');
    return;
  }
  $('#model-name').textContent = state.meta.name;
  dom.attach.hidden = !canAttach();
  dom.composer.classList.toggle('can-attach', canAttach());
  $('#vision-group').hidden = !canAttach();
  $('#s-builtin').textContent = state.meta.default_system_prompt || '';
  syncSettingsUI();
  if (!state.meta.is_chatlm) {
    const tag = $('#model-tag');
    tag.textContent = 'Base model';
    tag.hidden = false;
    tag.title = 'This is the untuned base model speaking with the ChatLM-2 template. Run the Kaggle training notebook to get ChatLM-2.';
  }
}

async function init() {
  applySidebarState();
  bindEvents();
  applyTheme();
  syncSettingsUI();
  await loadMeta();
  renderChatList();
  const chat = currentChat();
  // when the server is unreachable, loadMeta has already put its notice in the thread
  if (state.meta) { if (chat && chat.messages.length) renderThread(); else showWelcome(); }
  resizeInput();
  updateComposer();
  updateTitle();
  focusInput();
}

init();
