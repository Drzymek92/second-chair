// Second Chair workspace pages — shared helpers (D14: hand-written, no framework, no build step).
// Loaded in <head> (not deferred), after i18n.js, so the display prefs — and the interface
// language (#2062) — apply before first paint.
//
// Display prefs: the cockpit's ONE key (D14 amendment 11-20, note 11-25): font / theme / text
// size / interface language only, never job, candidate or session data. Every storage access is
// guarded; blocked storage = defaults (language: the browser's).
"use strict";
const t = window.scI18n.t;

window.scPrefs = (function () {
  const KEY = "recruiter-copilot.cockpit.prefs";
  const CHOICES = {
    font: ["sans", "serif", "mono"],
    theme: ["system", "light", "dark", "contrast"],
    size: ["s", "m", "l", "xl"],
    lang: window.scI18n.LANGS,               // #2062; absent = follow the browser's language
  };
  const DEFAULTS = { font: "sans", theme: "system", size: "m" };
  let raw = {};
  let storageOk = true;
  function clean(src) {
    const p = Object.assign({}, DEFAULTS);
    if (src && typeof src === "object") {
      Object.keys(CHOICES).forEach((k) => { if (CHOICES[k].includes(src[k])) p[k] = src[k]; });
    }
    return p;
  }
  function load() {
    try {
      raw = JSON.parse(window.localStorage.getItem(KEY) || "{}") || {};
      if (typeof raw !== "object") raw = {};
    } catch (e) {
      storageOk = false;
      raw = {};
    }
    return clean(raw);
  }
  function apply(p) {
    const root = document.documentElement;
    root.setAttribute("data-font", p.font);
    root.setAttribute("data-theme", p.theme);
    root.setAttribute("data-size", p.size);
    window.scI18n.setLang(p.lang);           // also sets <html lang>
  }
  let state = load();
  apply(state);
  return {
    CHOICES,
    get: () => Object.assign({}, state),
    set(patch) {
      state = clean(Object.assign({}, state, patch));
      apply(state);
      // keep the cockpit's own fields (its column split) — same key, display values only
      const merged = Object.assign({}, raw, state);
      try {
        window.localStorage.setItem(KEY, JSON.stringify(merged));
        raw = merged;
        storageOk = true;
      } catch (e) {
        storageOk = false;
      }
      return state;
    },
    storageOk: () => storageOk,
  };
})();

function escapeHtml(s) {
  return String(s == null ? "" : s).replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// fetch JSON; a non-2xx reply rejects with {status, message, raw, errors, messages}:
// message = the server's sentence in the interface language (#2062; X-UI-Lang), raw = its machine
// form (`error`, English), errors = the validator's machine form (to place each reason next to
// its field), messages[i] = errors[i] as a plain sentence for the recruiter (#2043).
async function api(method, url, body) {
  const opts = { method: method, headers: { "X-UI-Lang": window.scI18n.lang } };
  if (body !== undefined) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  let resp;
  try {
    resp = await fetch(url, opts);
  } catch (e) {
    throw { status: 0, message: t("api.unreachable"), raw: "", errors: [] };
  }
  let data = null;
  try { data = await resp.json(); } catch (e) { data = null; }
  if (!resp.ok) {
    throw {
      status: resp.status,
      message: (data && (data.message || data.error)) || t("api.failed", { status: resp.status }),
      raw: (data && data.error) || "",
      errors: (data && Array.isArray(data.errors)) ? data.errors : [],
      messages: (data && Array.isArray(data.messages)) ? data.messages : [],
    };
  }
  return data;
}

// the plain sentence for reason i (falls back to the machine form)
function plainAt(e, i) {
  return (e.messages && typeof e.messages[i] === "string" && e.messages[i]) || e.errors[i];
}

// one file as a raw request body (no multipart parser on the server); extraHeaders e.g. the
// start-interview form (X-Interview) sent together with its CV
async function uploadFile(url, file, maxMb, extraHeaders) {
  if (maxMb && file.size > maxMb * 1048576) {
    throw { status: 413, message: t("upload.too_large", { name: file.name, mb: maxMb }), raw: "", errors: [] };
  }
  const headers = Object.assign(
    { "X-Filename": encodeURIComponent(file.name), "Content-Type": "application/octet-stream",
      "X-UI-Lang": window.scI18n.lang },
    extraHeaders || {});
  let resp;
  try {
    resp = await fetch(url, { method: "PUT", body: file, headers: headers });
  } catch (e) {
    throw { status: 0, message: t("upload.unreachable"), raw: "", errors: [] };
  }
  let data = null;
  try { data = await resp.json(); } catch (e) { data = null; }
  if (!resp.ok) {
    throw { status: resp.status, message: (data && (data.message || data.error)) || t("upload.failed"),
      raw: (data && data.error) || "", errors: [], field: (data && data.field) || "" };
  }
  return data;
}

// #2052: several documents in ONE request — their bytes back to back in the body, the form (and
// each file's kind, name and size, in body order) in X-Interview. The server checks every document
// before it creates anything. A refusal names the field (e.field = the document's kind).
async function uploadBundle(url, parts, maxMb, form) {
  for (const p of parts) {
    if (maxMb && p.file.size > maxMb * 1048576) {
      throw { status: 413, message: t("upload.too_large", { name: p.file.name, mb: maxMb }), raw: "", errors: [], field: p.kind };
    }
  }
  const head = Object.assign({}, form, {
    files: parts.map((p) => ({ kind: p.kind, name: p.file.name, bytes: p.file.size })),
  });
  let resp;
  try {
    resp = await fetch(url, {
      method: "PUT",
      body: new Blob(parts.map((p) => p.file)),
      headers: { "X-Interview": encodeURIComponent(JSON.stringify(head)),
        "Content-Type": "application/octet-stream", "X-UI-Lang": window.scI18n.lang },
    });
  } catch (e) {
    throw { status: 0, message: t("upload.unreachable"), raw: "", errors: [] };
  }
  let data = null;
  try { data = await resp.json(); } catch (e) { data = null; }
  if (!resp.ok) {
    throw { status: resp.status, message: (data && (data.message || data.error)) || t("upload.failed"),
      raw: (data && data.error) || "", errors: [], field: (data && data.field) || "" };
  }
  return data;
}

function setStatus(el, kind, text) {
  if (!el) return;
  el.className = "status" + (kind ? " " + kind : "");
  el.textContent = text || "";
}

function errText(e) {
  return (e && e.message) ? e.message : String(e);
}

// A native modal <dialog>: focus is trapped, Esc cancels, focus returns to the opener.
// Resolves true only on the explicit confirm button.
function confirmDialog(title, bodyText, confirmLabel, pathText) {
  return new Promise((resolve) => {
    const opener = document.activeElement;
    const dlg = document.createElement("dialog");
    dlg.setAttribute("aria-labelledby", "cd-title");
    dlg.innerHTML =
      '<h2 id="cd-title">' + escapeHtml(title) + '</h2>' +
      '<p>' + escapeHtml(bodyText) + '</p>' +
      (pathText ? '<p class="path">' + escapeHtml(pathText) + '</p>' : '') +
      '<div class="actions"><button type="button" class="danger" data-act="yes">' +
      escapeHtml(confirmLabel || t("dialog.delete")) + '</button>' +
      '<button type="button" data-act="no" autofocus>' + escapeHtml(t("dialog.cancel")) + '</button></div>';
    document.body.appendChild(dlg);
    let answered = false;
    function done(v) {
      if (answered) return;
      answered = true;
      if (dlg.open) dlg.close();
      dlg.remove();
      if (opener && typeof opener.focus === "function") opener.focus();
      resolve(v);
    }
    dlg.addEventListener("click", (ev) => {
      const b = ev.target.closest("button[data-act]");
      if (b) done(b.dataset.act === "yes");
    });
    dlg.addEventListener("cancel", () => done(false));
    dlg.addEventListener("close", () => done(false));
    dlg.showModal();
    const no = dlg.querySelector('[data-act="no"]');
    if (no) no.focus();
  });
}

// W6a (#2371): one line of text in a native modal <dialog> (rename an interview). Resolves the
// trimmed text on the confirm button or Enter, null on Cancel / Esc; focus returns to the opener.
// `noteText` is shown under the field; `check(text)` may return a message that keeps it open.
function promptDialog(title, label, value, noteText, confirmLabel, check) {
  return new Promise((resolve) => {
    const opener = document.activeElement;
    const dlg = document.createElement("dialog");
    dlg.setAttribute("aria-labelledby", "pd-title");
    dlg.innerHTML =
      '<h2 id="pd-title">' + escapeHtml(title) + '</h2>' +
      '<form method="dialog" class="pd-form"><div class="field"><label for="pd-input">' + escapeHtml(label) + '</label>' +
      '<input type="text" id="pd-input" maxlength="200" autocomplete="off" aria-describedby="pd-note pd-err"></div>' +
      '<p class="muted" id="pd-note">' + escapeHtml(noteText || "") + '</p>' +
      '<p class="field-err" id="pd-err" role="alert"></p>' +
      '<div class="actions"><button type="submit" class="primary" data-act="yes">' + escapeHtml(confirmLabel) + '</button>' +
      '<button type="button" data-act="no">' + escapeHtml(t("dialog.cancel")) + '</button></div></form>';
    document.body.appendChild(dlg);
    const input = dlg.querySelector("#pd-input");
    input.value = value || "";
    let answered = false;
    function done(v) {
      if (answered) return;
      answered = true;
      if (dlg.open) dlg.close();
      dlg.remove();
      if (opener && typeof opener.focus === "function") opener.focus();
      resolve(v);
    }
    dlg.querySelector("form").addEventListener("submit", (ev) => {
      ev.preventDefault();
      const text = input.value.trim();
      const problem = check ? check(text) : "";
      if (problem) {
        dlg.querySelector("#pd-err").textContent = problem;
        input.setAttribute("aria-invalid", "true");
        input.focus();
        return;
      }
      done(text);
    });
    dlg.querySelector('[data-act="no"]').addEventListener("click", () => done(null));
    dlg.addEventListener("cancel", () => done(null));
    dlg.addEventListener("close", () => done(null));
    dlg.showModal();
    input.focus();
    input.select();
  });
}

// ── W6a (#2371): ONE top bar on every workspace page, and breadcrumbs ───────────────────────
// A page holds <div id="topbar" data-topbar="<item>"></div>; the bar is drawn here, never copied
// per page. The page's own item carries aria-current="page". At a phone width (CSS, ≤ 640 px)
// the items fold into a menu behind one toggle button (aria-expanded; Esc closes it).
const NAV_ITEMS = [
  { id: "home", href: "/", key: "nav.home" },
  { id: "interviews", href: "/interviews", key: "nav.interviews" },
  { id: "candidates", href: "/candidates", key: "nav.candidates" },
  { id: "templates", href: "/templates", key: "nav.templates" },
  { id: "settings", href: "/settings", key: "nav.settings" },
];
// W6b (#2382): the Interviews item carries a badge = the cockpits THIS home started that still
// run (GET /api/workspace/cockpits; the Interviews page lists them with Open / Stop). 0 → none.
let COCKPIT_COUNT = 0;
function cockpitBadgeHtml(n, id) {
  if (!n) return "";
  return ' <span class="badge" id="' + escapeHtml(id) + '" title="' + escapeHtml(t("nav.cockpits", { n: n })) + '">' +
    '<span aria-hidden="true">' + escapeHtml(String(n)) + '</span>' +
    '<span class="sr-only">' + escapeHtml(t("nav.cockpits", { n: n })) + '</span></span>';
}
function navItemHtml(it, active) {
  return '<li><a id="' + escapeHtml("nav-" + it.id) + '" href="' + escapeHtml(it.href) + '"' +
    (it.id === active ? ' aria-current="page"' : '') + '>' + escapeHtml(t(it.key)) +
    (it.id === "interviews" ? cockpitBadgeHtml(COCKPIT_COUNT, "nav-cockpits") : "") + '</a></li>';
}
// (W6b: the cockpit badge rides on the menu toggle too, so it is seen while the bar is folded)
function topBarHtml(active, open) {
  return '<nav class="topbar' + (open ? ' open' : '') + '" aria-label="' + escapeHtml(t("nav.aria")) + '">' +
    '<a class="brand" href="/">Second Chair</a>' +
    '<button type="button" class="menu-toggle" id="topbar-toggle" aria-controls="topbar-menu" aria-expanded="' +
    (open ? 'true' : 'false') + '">' + escapeHtml(t("nav.menu")) +
    cockpitBadgeHtml(COCKPIT_COUNT, "menu-cockpits") + '</button>' +
    '<ul class="menu" id="topbar-menu">' + NAV_ITEMS.map((it) => navItemHtml(it, active)).join("") + '</ul></nav>';
}
function mountTopBar() {
  const host = document.querySelector("[data-topbar]");
  if (!host || host.dataset.mounted) return;
  host.dataset.mounted = "1";
  const active = host.dataset.topbar;
  let open = false;
  function setOpen(v, focusToggle) {
    open = v;
    const bar = host.querySelector(".topbar");
    const toggle = host.querySelector("#topbar-toggle");
    bar.classList.toggle("open", open);
    toggle.setAttribute("aria-expanded", open ? "true" : "false");
    if (focusToggle) toggle.focus();
  }
  function draw() {
    const had = host.contains(document.activeElement) ? document.activeElement.id : "";
    host.innerHTML = topBarHtml(active, open);
    const again = had ? document.getElementById(had) : null;
    if (again) again.focus();
  }
  draw();
  host.addEventListener("click", (ev) => {
    if (ev.target.closest("#topbar-toggle")) {
      setOpen(!open, false);
      if (open) host.querySelector("#topbar-menu a").focus();
    }
  });
  host.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && open) setOpen(false, true);
  });
  window.scI18n.onChange(draw);
  TOPBAR_REDRAW = draw;
  // the badge: one GET per page load (a page that knows better calls scTopBar.setCockpits)
  api("GET", "/api/workspace/cockpits").then((d) => {
    if (d && Array.isArray(d.cockpits)) window.scTopBar.setCockpits(d.cockpits.length);
  }).catch(() => {});
}
let TOPBAR_REDRAW = null;
window.scTopBar = {
  setCockpits(n) {
    const v = Math.max(0, Number(n) || 0);
    if (v === COCKPIT_COUNT) return;
    COCKPIT_COUNT = v;
    if (TOPBAR_REDRAW) TOPBAR_REDRAW();
  },
  cockpits: () => COCKPIT_COUNT,
};
document.addEventListener("DOMContentLoaded", mountTopBar);

// Breadcrumbs: items = [{label, href}], the last one is this page (no link, aria-current).
function crumbItemHtml(it, last) {
  return last ? '<li aria-current="page">' + escapeHtml(it.label) + '</li>'
    : '<li><a href="' + escapeHtml(it.href) + '">' + escapeHtml(it.label) + '</a></li>';
}
function crumbsHtml(items) {
  return '<nav class="crumbs" aria-label="' + escapeHtml(t("nav.crumbs")) + '"><ol>' +
    items.map((it, i) => crumbItemHtml(it, i === items.length - 1)).join("") + '</ol></nav>';
}
function mountCrumbs(host, items) {
  if (host) host.innerHTML = crumbsHtml(items);
}

// W6a: the interview state (Interviews / Candidates pages), in the interface language
function ivStateLabel(state) { return labelOf("ivstate.", state); }

// W6a: rename one interview (display name + folder) — the job page row and the Interviews page.
// Resolves the server's reply, or null when the recruiter cancels.
async function renameInterview(job, iv) {
  const name = await promptDialog(t("rn.title"), t("rn.label"), iv.candidate, t("rn.note"),
    t("rn.confirm"), (text) => (text ? "" : t("rn.need_name")));
  if (name == null) return null;
  return api("POST", "/api/interviews/" + encodeURIComponent(job) + "/" + encodeURIComponent(iv.name) + "/rename",
    { candidate: name });
}

// Header "Display" control (theme / text size / font / language), the cockpit's key. A language
// change applies at once (no reload): the page's own scI18n.onChange handler re-renders.
function mountDisplayControl(host) {
  if (!host) return;
  function draw() {
    const p = window.scPrefs.get();
    const open = !!host.querySelector("details[open]");
    const optsHtml = (name, values, labels, current) => values.map((v, i) =>
      '<option value="' + escapeHtml(v) + '"' + (current === v ? " selected" : "") + '>' +
      escapeHtml(labels[i]) + '</option>').join("");
    const C = window.scPrefs.CHOICES;
    host.innerHTML =
      '<details class="display"' + (open ? " open" : "") + '><summary>' + escapeHtml(t("display.summary")) +
      '</summary><div class="seg" style="margin-top:6px">' +
      '<label class="inline">' + escapeHtml(t("display.language")) + ' <select data-pref="lang">' +
      optsHtml("lang", C.lang, C.lang.map((l) => t("ui_lang." + l)), window.scI18n.lang) +
      '</select></label>' +
      '<label class="inline">' + escapeHtml(t("display.theme")) + ' <select data-pref="theme">' +
      optsHtml("theme", C.theme, C.theme.map((v) => t("display.theme." + v)), p.theme) +
      '</select></label>' +
      '<label class="inline">' + escapeHtml(t("display.text")) + ' <select data-pref="size">' +
      optsHtml("size", C.size, C.size.map((v) => t("display.size." + v)), p.size) +
      '</select></label>' +
      '<label class="inline">' + escapeHtml(t("display.font")) + ' <select data-pref="font">' +
      optsHtml("font", C.font, C.font.map((v) => t("display.font." + v)), p.font) +
      '</select></label></div></details>';
  }
  draw();
  // #2372: the Settings page sets the same language pref from its own select — follow it here
  window.scI18n.onChange(() => {
    const own = host.contains(document.activeElement);
    draw();
    const again = own ? host.querySelector('select[data-pref="lang"]') : null;
    if (again) again.focus();
  });
  host.addEventListener("change", (ev) => {
    const sel = ev.target.closest("select[data-pref]");
    if (!sel) return;
    const patch = {};
    patch[sel.dataset.pref] = sel.value;
    window.scPrefs.set(patch);
    if (sel.dataset.pref === "lang") {
      draw();
      const again = host.querySelector('select[data-pref="lang"]');
      if (again) again.focus();
    }
  });
}

// #2043: a calm, dismissible list of notes (draft.warnings) — for the recruiter's judgement,
// never an error, never blocking Accept/Save. Every note is escaped. Dismiss = hide on this page
// (nothing is stored). `fallbackFocus` receives focus when the last note is dismissed.
function showNotes(host, list, heading, fallbackFocus) {
  if (!host) return;
  const items = (list || []).map(String);
  const hid = host.id ? host.id + "-h" : "";
  function draw(focusAt) {
    if (!items.length) {
      host.innerHTML = "";
      if (focusAt !== undefined && fallbackFocus) fallbackFocus.focus();
      return;
    }
    host.innerHTML =
      '<div class="notices" role="group"' + (hid ? ' aria-labelledby="' + escapeHtml(hid) + '"' : "") + '>' +
      '<div class="notices-top"><p class="notices-h"' + (hid ? ' id="' + escapeHtml(hid) + '"' : "") + '>' +
      escapeHtml(heading) + '</p>' +
      (items.length > 1 ? '<button type="button" class="small" data-note="all">' + escapeHtml(t("notes.dismiss_all")) + '</button>' : "") +
      '</div><ul>' +
      items.map((w, i) =>
        '<li><span class="note-text">' + escapeHtml(w) + '</span>' +
        '<button type="button" class="small" data-note="' + escapeHtml(i) + '" aria-label="' +
        escapeHtml(t("notes.dismiss_aria", { i: i + 1, n: items.length })) + '">' +
        escapeHtml(t("notes.dismiss")) + '</button></li>').join("") +
      '</ul></div>';
    if (focusAt !== undefined) {
      const btns = host.querySelectorAll('button[data-note]:not([data-note="all"])');
      const b = btns[Math.min(focusAt, btns.length - 1)];
      if (b) b.focus();
    }
  }
  host.onclick = (ev) => {
    const b = ev.target.closest("button[data-note]");
    if (!b) return;
    if (b.dataset.note === "all") items.length = 0;
    else items.splice(Number(b.dataset.note), 1);
    draw(b.dataset.note === "all" ? 0 : Number(b.dataset.note));
  };
  draw();
}

// ── #2061 languages: ONE list, from the server (languages.py via the page's API payload) ──────
let LANGUAGE_LIST = [];
function setLanguageList(list) {
  if (Array.isArray(list) && list.length) LANGUAGE_LIST = list;
}
// "<name> (pl)": the language's name in the interface language (from the API), then the code
function langLabel(code) {
  const hit = LANGUAGE_LIST.find((l) => l.code === code);
  const name = hit && hit.names ? (hit.names[window.scI18n.lang] || hit.names.en) : "";
  if (!name) return String(code || "");
  return name.charAt(0).toUpperCase() + name.slice(1) + " (" + code + ")";
}
// <option>s of every supported language; a code the list does not know (an older job) is kept
// as an extra option so it round-trips. noneLabel → a leading "" option ("none").
function languageOptionsHtml(selected, noneLabel) {
  const codes = LANGUAGE_LIST.map((l) => l.code);
  if (selected && !codes.includes(selected)) codes.push(selected);
  return (noneLabel != null
    ? '<option value=""' + (selected ? "" : " selected") + '>' + escapeHtml(noneLabel) + '</option>' : "") +
    codes.map((c) => '<option value="' + escapeHtml(c) + '"' + (c === selected ? " selected" : "") + '>' +
      escapeHtml(langLabel(c)) + '</option>').join("");
}
// The assessed language: none, or one of the chosen languages (never another).
function assessOptionsHtml(primary, secondary, selected) {
  const chosen = [primary, secondary].filter((c, i, a) => c && a.indexOf(c) === i);
  const cur = chosen.includes(selected) ? selected : "";
  return '<option value=""' + (cur ? "" : " selected") + '>' + escapeHtml(t("lang.none")) + '</option>' +
    chosen.map((c) => '<option value="' + escapeHtml(c) + '"' + (c === cur ? " selected" : "") + '>' +
      escapeHtml(langLabel(c)) + '</option>').join("");
}
// Wire one main/second/assessed trio of <select>s: the assessed list follows the chosen ones.
function bindLanguageSelects(primaryEl, secondaryEl, assessEl) {
  const sync = () => {
    assessEl.innerHTML = assessOptionsHtml(primaryEl.value, secondaryEl.value, assessEl.value);
  };
  primaryEl.addEventListener("change", sync);
  secondaryEl.addEventListener("change", sync);
  return sync;
}
function fillLanguageSelects(primaryEl, secondaryEl, assessEl, langs) {
  primaryEl.innerHTML = languageOptionsHtml(langs.primary || "", null);
  secondaryEl.innerHTML = languageOptionsHtml(langs.secondary || "", t("lang.none"));
  assessEl.innerHTML = assessOptionsHtml(primaryEl.value, secondaryEl.value, langs.assess_language || "");
}

// ── #2062 small label helpers: a machine value shown in the interface language ───────────────
function labelOf(prefix, value) {
  return window.scI18n.has(prefix + value) ? t(prefix + value) : String(value == null ? "" : value);
}
function sectionLabel(name) { return labelOf("section.", name); }
function statusLabel(status) { return labelOf("ivstatus.", status); }
function disclosureText(d) {
  // W3b: the run mode and exactly which features run in the cloud (prep included)
  if (d.mode && d.cloud_features && d.cloud_features.length) {
    return t("disclosure.cloud", { mode: t("sp.mode." + d.mode),
      features: d.cloud_features.map((f) => t("feature." + f)).join(", ") });
  }
  if (d.mode) return t("disclosure.local", { mode: t("sp.mode." + d.mode) });
  return t(d.data_left_machine ? "disclosure.leaves" : "disclosure.stays",
    { profile: d.profile, provider: d.chat_provider });
}
function si1Text(d) {
  return (d.lines && d.lines[window.scI18n.lang]) || d.line || "";
}
// D12 amendment 11-26: exactly what one prep run sends. ``p`` = the API's ``prep`` block,
// ``choice`` = {draft_with, send_candidate_docs}, ``run`` = {job, cv} (which parts it drafts).
function prepDisclosureText(p, choice, run) {
  const local = { model: p.local.model };
  if (choice.draft_with !== "api") return t("dw.line_local", local);
  const api = { provider: p.api.provider, model: p.api.model, local: p.local.model };
  if (run.cv && choice.send_candidate_docs) return t(run.job ? "dw.line_job_cv" : "dw.line_cv", api);
  if (run.cv) return t(run.job ? "dw.line_job_cvlocal" : "dw.line_cvlocal", api);
  return t("dw.line_job", api);
}
// Who drafted a draft (PrepStats.provider/model): "on this machine (…)" or "by <provider> (…)".
function draftedBy(st) {
  // W3b: drafts record their backend; an older draft has only the provider name
  return (st.backend ? st.backend === "local" : st.provider === "ollama")
    ? t("ed.by_local", { model: st.model })
    : t("ed.by_api", { provider: st.provider, model: st.model });
}

function todayIso() {
  const d = new Date();
  const pad = (n) => String(n).padStart(2, "0");
  return d.getFullYear() + "-" + pad(d.getMonth() + 1) + "-" + pad(d.getDate());
}
