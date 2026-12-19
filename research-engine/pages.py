"""The pages a person fills in: to approve tests, to score translations, and
to confirm planted mistakes. Each is a single local HTML file that sends nothing anywhere.
It keeps unfinished work in the browser and saves the result as a JSON file.
"""
import json

_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>__TITLE__</title><style>
:root{color-scheme:light dark}
body{font:16px/1.55 system-ui,"Nirmala UI",sans-serif;max-width:1100px;margin:0 auto;padding:1rem 1rem 6rem}
section{border:1px solid #8886;border-radius:8px;padding:1rem;margin:1rem 0}
.note{border:1px solid #b7791f;border-radius:6px;padding:.4rem .7rem}
section.done{border-left:5px solid #2a8f5b}
.pair{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:1.2rem}
.text{white-space:pre-wrap}.bn{font-size:1.15em}
label{display:inline-block;margin:.5rem 1.2rem .2rem 0}
textarea{width:100%;box-sizing:border-box;font:inherit}
select,button{font:inherit;padding:.3rem .5rem}
footer{position:fixed;bottom:0;left:0;right:0;padding:.7rem 1rem;background:Canvas;border-top:1px solid #8886}
</style></head><body><h1>__TITLE__</h1>
__INTRO__
<p>Your work is kept in this browser until you save it.</p>
<main></main><footer><span id="count"></span> <button id="save">Save</button></footer>
<script>
const D = __DATA__;
const main = document.querySelector("main"), count = document.getElementById("count");
const KEY = D.kind + "-" + D.sheet, saved = JSON.parse(localStorage.getItem(KEY) || "{}");
function el(name, text, cls) { const e = document.createElement(name); if (text) e.textContent = text; if (cls) e.className = cls; return e }
function tick(label, on) { const l = el("label"), x = el("input"); x.type = "checkbox"; x.checked = !!on; l.append(x, " " + label); return [l, x] }
function download(value, name) {
  const a = el("a"); a.href = URL.createObjectURL(new Blob([JSON.stringify(value, null, 1)], { type: "application/json" }));
  a.download = name; a.click();
}
__SCRIPT__
keep();
</script></body></html>"""

_REVIEW_INTRO = """<p>Read each English text with its facts and traps. Correct anything that is wrong, then tick
<b>Approve</b>. Put each fact and each trap on a line of its own.</p>"""

_REVIEW_SCRIPT = r"""
const lines = v => v.split("\n").map(x => x.trim()).filter(Boolean);
const forms = D.rows.map((t, i) => {
  const s = el("section"), k = saved[t.id] || {}, f = { s };
  s.append(el("h2", `${i + 1}. ${t.id}`));
  if (t.review_note) s.append(el("p", t.review_note, "note"));
  const area = (name, value, rows) => { const x = el("textarea"); x.rows = rows; x.value = value; x.ariaLabel = name; s.append(el("div", name), x); return x };
  f.source = area("English text", k.source ?? t.source, 9);
  f.facts = area("A correct translation must convey", k.facts ?? t.must_convey.join("\n"), 5);
  f.traps = area("Traps", k.traps ?? t.traps.join("\n"), 4);
  f.diff = el("select"); f.diff.ariaLabel = "Difficulty";
  for (const d of ["standard", "hard"]) f.diff.add(new Option(d, d));
  f.diff.value = k.diff ?? t.difficulty;
  const [label, box] = tick("Approve", k.ok); f.ok = box;
  s.append(f.diff, " ", label); main.append(s); s.addEventListener("input", keep);
  return f;
});
function keep() {
  const o = {};
  forms.forEach((f, i) => {
    o[D.rows[i].id] = { source: f.source.value, facts: f.facts.value, traps: f.traps.value, diff: f.diff.value, ok: f.ok.checked };
    f.s.className = f.ok.checked ? "done" : "";
  });
  localStorage.setItem(KEY, JSON.stringify(o));
  count.textContent = `${forms.filter(f => f.ok.checked).length} of ${forms.length} approved`;
}
document.getElementById("save").onclick = () => {
  const n = forms.filter(f => !f.ok.checked).length;
  if (n && !confirm(`${n} of the ${forms.length} tests are not approved yet, and all of them are needed. Save anyway?`)) return;
  download({ sheet: D.sheet, tests: forms.map((f, i) => ({
  id: D.rows[i].id, approved: f.ok.checked, difficulty: f.diff.value, source: f.source.value,
  must_convey: lines(f.facts.value), traps: lines(f.traps.value) })) }, "approved-tests.json");
};
"""

_SCORE_INTRO = """<p>Compare each Bangla translation with its English. Some texts appear more than once. Score each on
its own.</p>
<ul><li><b>Meaning</b>: does it say what the English says?</li>
<li><b>Natural Bangla</b>: does it read as a fluent writer in Bangladesh would put it?</li>
<li><b>Names, numbers and layout</b>: are they all right, with the same paragraphs?</li>
<li><b>Serious error</b>: a sentence is missing, added or left in English; a number, name or date is changed; or a
meaning is reversed or plainly different.</li></ul>"""

_SCORE_SCRIPT = r"""
const CHOICES = [["", "choose"], ["1", "1 - no faults"], ["0.75", "0.75 - small faults"], ["0.5", "0.5 - clear faults"], ["0.25", "0.25 - poor"], ["0", "0 - wrong"]];
const PARTS = [["meaning", "Meaning"], ["natural", "Natural Bangla"], ["details", "Names, numbers and layout"]];
const forms = D.rows.map((t, i) => {
  const s = el("section"), k = saved[t.id] || {}, f = { s }, pair = el("div", "", "pair");
  const english = el("div"), bangla = el("div"), text = el("div", t.translation, "text bn"); text.lang = "bn";
  english.append(el("h3", "English"), el("div", t.source, "text")); bangla.append(el("h3", "Bangla"), text);
  pair.append(english, bangla); s.append(el("h2", `${i + 1} of ${D.rows.length}`), pair);
  for (const [key, name] of PARTS) {
    const l = el("label", name + " "), x = el("select");
    for (const [v, n] of CHOICES) x.add(new Option(n, v));
    x.value = k[key] ?? ""; l.append(x); s.append(l); f[key] = x;
  }
  const [label, box] = tick("Serious error", k.serious); f.serious = box; s.append(label);
  main.append(s); s.addEventListener("input", keep);
  return f;
});
const complete = f => PARTS.every(([k]) => f[k].value !== "");
function scores() {
  const o = {};
  forms.forEach((f, i) => o[D.rows[i].id] = { meaning: f.meaning.value, natural: f.natural.value, details: f.details.value, serious: f.serious.checked });
  return o;
}
function keep() {
  localStorage.setItem(KEY, JSON.stringify(scores()));
  forms.forEach(f => f.s.className = complete(f) ? "done" : "");
  count.textContent = `${forms.filter(complete).length} of ${forms.length} scored`;
}
document.getElementById("save").onclick = () => {
  const n = forms.findIndex(f => !complete(f));
  if (n >= 0 && !confirm(`Translation ${n + 1} is not scored yet. Save anyway?`)) { forms[n].s.scrollIntoView(); return }
  download({ sheet: D.sheet, scores: scores() }, "translation-scores.json");
};
"""


_CONFIRM_INTRO = """<p>Each item shows part of a correct Bangla translation, and the same part after a mistake was put in on
purpose. Decide whether the change is a <b>real mistake</b>: would a reader now be told something wrong, or miss
something? If the new sentence still means the same, choose <b>Not a mistake</b>.</p>"""

_CONFIRM_SCRIPT = r"""
const forms = D.rows.map((t, i) => {
  const s = el("section"), f = { s, v: saved[t.id] ?? null }, pair = el("div", "", "pair");
  for (const [title, value] of [["Before", t.before], ["After", t.after]]) {
    const box = el("div"), text = el("div", value, "text bn"); text.lang = "bn"; box.append(el("h3", title), text); pair.append(box);
  }
  const more = el("details"); more.append(el("summary", "Show the whole English text"), el("div", t.source, "text"));
  s.append(el("h2", `${i + 1} of ${D.rows.length}: ${t.what}`), pair, more);
  for (const [value, name] of [[true, "Real mistake"], [false, "Not a mistake"]]) {
    const l = el("label"), x = el("input"); x.type = "radio"; x.name = t.id; x.checked = f.v === value;
    x.addEventListener("change", () => { f.v = value; keep() }); l.append(x, " " + name); s.append(l);
  }
  main.append(s);
  return f;
});
const answers = () => Object.fromEntries(forms.map((f, i) => [D.rows[i].id, f.v]));
function keep() {
  localStorage.setItem(KEY, JSON.stringify(answers()));
  forms.forEach(f => f.s.className = f.v === null ? "" : "done");
  count.textContent = `${forms.filter(f => f.v !== null).length} of ${forms.length} decided`;
}
document.getElementById("save").onclick = () => {
  const n = forms.findIndex(f => f.v === null);
  if (n >= 0) { alert(`Number ${n + 1} is not decided yet.`); forms[n].s.scrollIntoView(); return }
  download({ sheet: D.sheet, answers: answers() }, "confirmed-mistakes.json");
};
"""


def _page(title: str, intro: str, script: str, data: dict) -> str:
    # "<" is escaped so that no text in the data can end the script element. The data goes in last, so that no text
    # in it can be taken for one of the page's own placeholders.
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    page = _PAGE.replace("__TITLE__", title).replace("__INTRO__", intro).replace("__SCRIPT__", script)
    return page.replace("__DATA__", payload)


def review_page(sheet: str, tests: list[dict]) -> str:
    return _page("Approve the translation tests", _REVIEW_INTRO, _REVIEW_SCRIPT, {"kind": "review", "sheet": sheet, "rows": tests})


def scoring_page(sheet: str, items: list[dict]) -> str:
    """`items` hold only id, source and translation: never the model's name or whether an item was damaged."""
    return _page("Score the Bangla translations", _SCORE_INTRO, _SCORE_SCRIPT, {"kind": "score", "sheet": sheet, "rows": items})


def confirm_page(sheet: str, rows: list[dict]) -> str:
    """`rows` hold id, what, before, after and source."""
    return _page("Confirm the planted mistakes", _CONFIRM_INTRO, _CONFIRM_SCRIPT, {"kind": "confirm", "sheet": sheet, "rows": rows})
