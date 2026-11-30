// Second Chair interface language (#2062, D14 note 11-25): en or pl, for the PAGES only.
// The strings live in static/i18n/<lang>.json, served as /static/i18n/catalogues.js (loaded just
// before this file, in <head>, so the first paint is already in the chosen language). No build step.
//
// - t(key, vars): the string in the current language (English, then the key itself, as fallbacks);
//   "{name}" is replaced from vars; a plural entry {one, few, many, other} is picked with
//   Intl.PluralRules on vars.n (1 pytanie · 2 pytania · 5 pytań).
// - Static markup: data-i18n="key" (text), data-i18n-attr="placeholder=key;aria-label=key",
//   data-i18n-rich="key" (text with <code>/<em>/<strong> only, built as DOM nodes — no innerHTML).
// - Script-set text that must follow a switch: setText(el, key, vars) (data-tk / data-tv).
// - The language is a display pref under the ONE prefs key; this file never touches storage — the
//   page's prefs code calls setLang() (first default: the browser's language).
"use strict";
window.scI18n = (function () {
  const CATS = window.SC_I18N_CATALOGUES || { en: {} };
  const LANGS = Object.keys(CATS);
  const listeners = [];
  let lang = browserLang();

  function browserLang() {
    const list = (navigator.languages && navigator.languages.length)
      ? navigator.languages : [navigator.language || ""];
    for (const tag of list) {
      const code = String(tag || "").toLowerCase().split("-")[0];
      if (LANGS.includes(code)) return code;
    }
    return "en";
  }
  function has(key) {
    return Object.prototype.hasOwnProperty.call(CATS[lang] || {}, key) ||
      Object.prototype.hasOwnProperty.call(CATS.en || {}, key);
  }
  function pluralForm(n) {
    try { return new Intl.PluralRules(lang).select(Number(n)); } catch (e) { return Number(n) === 1 ? "one" : "other"; }
  }
  function t(key, vars) {
    const cat = CATS[lang] || {};
    let v = Object.prototype.hasOwnProperty.call(cat, key) ? cat[key] : (CATS.en || {})[key];
    if (v === undefined) return key;
    if (v && typeof v === "object") v = v[pluralForm(vars && vars.n)] || v.other || "";
    return String(v).replace(/\{(\w+)\}/g, (m, k) =>
      (vars && Object.prototype.hasOwnProperty.call(vars, k)) ? String(vars[k]) : m);
  }
  // text with <code>/<em>/<strong> → DOM nodes (anything else stays literal text)
  function fillRich(el, s) {
    el.textContent = "";
    const stack = [el];
    String(s).split(/(<\/?(?:code|em|strong)>)/).forEach((part) => {
      const m = /^<(\/?)(code|em|strong)>$/.exec(part);
      if (!m) { if (part) stack[stack.length - 1].appendChild(document.createTextNode(part)); return; }
      if (m[1]) { if (stack.length > 1) stack.pop(); return; }
      const child = document.createElement(m[2]);
      stack[stack.length - 1].appendChild(child);
      stack.push(child);
    });
  }
  function readVars(el) {
    try { return JSON.parse(el.dataset.tv || "{}"); } catch (e) { return {}; }
  }
  // Text a script sets and that must follow a language switch (a status pill, a counter): the
  // key and its values are kept on the element (data-tk / data-tv) and re-translated by apply().
  function setText(el, key, vars) {
    if (!el) return;
    el.dataset.tk = key;
    el.dataset.tv = JSON.stringify(vars || {});
    el.textContent = t(key, vars);
  }
  function apply(root) {
    const scope = root || document;
    scope.querySelectorAll("[data-i18n]").forEach((el) => { el.textContent = t(el.dataset.i18n); });
    scope.querySelectorAll("[data-i18n-rich]").forEach((el) => fillRich(el, t(el.dataset.i18nRich)));
    scope.querySelectorAll("[data-tk]").forEach((el) => { el.textContent = t(el.dataset.tk, readVars(el)); });
    scope.querySelectorAll("[data-i18n-attr]").forEach((el) => {
      el.dataset.i18nAttr.split(";").forEach((pair) => {
        const at = pair.indexOf("=");
        if (at > 0) el.setAttribute(pair.slice(0, at).trim(), t(pair.slice(at + 1).trim()));
      });
    });
  }
  function setLang(next) {
    const chosen = LANGS.includes(next) ? next : browserLang();
    const changed = chosen !== lang;
    lang = chosen;
    document.documentElement.lang = lang;
    if (document.readyState !== "loading") apply();
    if (changed) listeners.forEach((fn) => { try { fn(lang); } catch (e) { console.error(e); } });
    return lang;
  }
  document.documentElement.lang = lang;
  document.addEventListener("DOMContentLoaded", () => apply());
  return {
    LANGS, t, has, apply, setLang, setText, browserLang, pluralForm,
    get lang() { return lang; },
    onChange(fn) { listeners.push(fn); },
  };
})();
