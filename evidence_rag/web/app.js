"use strict";
// One page for both uses: with the local server, and with prepared examples (window.EXAMPLES) without it.
const $ = (id) => document.getElementById(id);
const prepared = window.EXAMPLES || null;
let library = null, shown = null, place = 0, strong = null, turn = 0;

function make(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) {
    if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else if (value !== null && value !== undefined && value !== false) node.setAttribute(name, value);
  }
  node.append(...children.filter((c) => c !== null && c !== undefined));
  return node;
}

function pressed(button, on) { button.setAttribute("aria-pressed", on ? "true" : "false"); }

function startLibraries(list) {
  library = list[0];
  if (list.length > 1) {
    $("libraries").replaceChildren(...list.map((l) => make("button", {
      type: "button", "aria-pressed": l === library,
      title: `${l.documents} documents, ${l.pages} pages`,
      onclick: (event) => {
        library = l;
        for (const b of $("libraries").children) pressed(b, b === event.currentTarget);
        turn += 1; $("go").disabled = false;            // a running question belongs to the other documents
        chips(); clear();
      }}, l.title)));
  } else {
    $("libraries").replaceChildren(make("span", { class: "small" },
      `${library.title}: ${library.documents} documents, ${library.pages.toLocaleString("en")} pages`));
  }
  chips();
}

function chips() {
  $("chips").classList.toggle("long", library.questions.length > 6);
  $("chips").replaceChildren(...library.questions.map((q) => make("button", {
    type: "button", onclick: (event) => {
      for (const b of $("chips").children) pressed(b, b === event.currentTarget);
      $("chips").scrollTop = event.currentTarget.offsetTop - $("chips").offsetTop - 60;
      $("question").value = q.text;
      if (prepared) show(prepared.replies[q.reply]); else ask(q.text);
    }}, make("i", {}, q.language.toUpperCase()), make("span", {}, q.text),
    q.end ? make("em", { class: q.end.replaceAll(" ", "-") }, q.end) : null)));
}

function clear() {
  shown = null; $("result").replaceChildren(); $("tabs").replaceChildren();
  $("figure").hidden = true; $("empty").hidden = false;
  $("why").textContent = "The page with the marked place appears here.";
}

async function ask(question) {
  if (question.trim().length < 3) return;
  const mine = ++turn;                             // only the last question may fill the page
  clear();
  $("go").disabled = true;
  $("result").replaceChildren(make("div", { class: "card wait" }, "Searching the pages and reading the best ones ..."));
  try {
    const answer = await fetch("api/ask", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, library: library.name }) });
    if (!answer.ok) throw new Error(`the server answered with code ${answer.status}`);
    const reply = await answer.json();
    if (mine === turn) show(reply);
  } catch (error) {
    if (mine === turn) $("result").replaceChildren(make("div", { class: "card" }, `That did not work: ${error.message}.`));
  } finally { if (mine === turn) $("go").disabled = false; }
}

function score(x) { return x.toFixed(2); }          // without %: on new documents it is higher than the truth

function show(reply) {
  shown = reply; place = 0; strong = null;
  const best = reply.places[0];
  const card = make("div", { class: `card ${reply.found ? "found" : "none"}` });
  card.append(make("p", { class: "asked" }, reply.question));
  $("why").textContent = reply.found ? "" : "No page is shown, because the confidence is below the limit.";
  card.append(make("p", { class: "state" }, make("span", {}, reply.found ? "Found" : "Not found"),
    reply.found ? `Page ${best.number}` : "in these documents"));
  card.append(make("p", { class: "where" }, reply.found ? best.document
    : "The confidence is below the limit, so there is no answer."));
  card.append(make("div", { class: "sure" },
    make("div", { class: "track" },
      make("div", { class: "fill", style: `width:${100 * reply.confidence}%` }),
      make("div", { class: "limit", style: `left:${100 * reply.limit}%` })),
    make("p", {}, make("span", {}, `Confidence ${score(reply.confidence)} (a score, not a probability)`),
      make("span", {}, `answers only from ${score(reply.limit)} on`))));
  if (reply.found) { card.append(...answer(reply), proof(reply)); }
  if (reply.note) card.append(make("p", { class: "note" }, reply.note));
  if (!reply.found && best) {
    card.append(make("button", { class: "plain", type: "button", onclick: (e) => { e.target.remove(); pages(true); } },
      "Show the closest page anyway"));
  }
  if (reply.language === "de") card.append(make("p", { class: "small" }, `Searched in English as: “${reply.english}”`));
  const times = Object.values(reply.seconds || {});
  if (times.length) {
    card.append(make("p", { class: "small", title: Object.entries(reply.seconds).map(([k, v]) => `${k}: ${v} s`).join("\n") },
      `${times.reduce((a, b) => a + b, 0).toFixed(1)} seconds on ${prepared ? "the laptop that made this example" : "this computer"}`));
  }
  $("result").replaceChildren(card);
  pages(reply.found);
}

function answer(reply) {
  const proven = reply.sentences.filter((s) => s.proven);
  if (!proven.length) {
    const why = reply.trouble || (reply.refused ? "The language model found no short answer in the marked text."
      : reply.sentences.length ? "No short answer: what the language model wrote did not pass the checks." : "");
    return why ? [make("p", { class: "quiet" }, `${why} Please read the marked text.`)] : [];
  }
  return [make("ul", { class: "answer" }, ...proven.map((s) => make("li", {}, s.text,
    ...s.cites.map((c) => cite(c, reply)),
    make("span", { class: "checks" }, make("b", {}, "numbers fit · the support model agrees")))))];
}

function cite(number, reply) {
  return make("button", { class: "cite", type: "button", "data-piece": number - 1, "aria-pressed": "false",
    title: "Show this place on the page", onclick: () => point(number - 1, reply) }, String(number));
}

function proof(reply) {
  const pieces = reply.pieces.length ? reply.pieces : reply.places[0].marks.map((_, m) => [0, m]);
  return make("div", { class: "proof" }, make("h2", {}, "Text of the marked places (rows of a table: also its title and first row)"),
    ...pieces.map(([p, m], i) => make("button", { type: "button", "data-piece": i, "aria-pressed": "false",
      onclick: () => point(i, reply) }, make("b", {}, `[${i + 1}]`),
      make("span", {}, reply.places[p].marks[m].text || "A picture without text"))));
}

function point(piece, reply) {
  const pieces = reply.pieces.length ? reply.pieces : reply.places[0].marks.map((_, m) => [0, m]);
  if (!pieces[piece]) return;
  [place, strong] = pieces[piece];
  for (const b of document.querySelectorAll("[data-piece]")) pressed(b, Number(b.dataset.piece) === piece);
  pages(true);
}

function pages(visible) {
  $("figure").hidden = !visible; $("empty").hidden = visible;
  $("tabs").replaceChildren();
  if (!visible) return;
  const some = shown.found ? shown.places.filter((p, i) => i === 0 || p.chance >= shown.limit) : shown.places.slice(0, 1);
  if (some.length > 1) {
    $("tabs").replaceChildren(...some.map((p) => {
      const number = shown.places.indexOf(p);
      return make("button", { type: "button", "aria-pressed": number === place ? "true" : "false",
        title: p.document, onclick: () => { place = number; strong = null; pages(true); } },
        `Page ${p.number}, ${score(p.chance)}`);
    }));
  }
  const now = shown.places[place];
  const boxes = now.marks.map((m, i) => box(m.box, `system${i === strong ? " strong" : ""}`));
  const people = (now.people || []).map((b) => box(b, "person"));
  const sheet = $("sheet");
  sheet.className = `sheet${shown.found ? "" : " dim"}`;
  sheet.replaceChildren(make("img", { src: now.image, width: now.width, height: now.height,
    alt: `Page ${now.number} of ${now.document}` }), ...boxes, ...people);
  $("caption").replaceChildren(
    make("span", { class: "key" }, shown.found ? "marked by the system" : "closest place, below the limit"),
    ...(people.length ? [make("span", { class: "key person" }, "marked by people")] : []),
    make("span", {}, `${now.document}, page ${now.number}. ${now.source}.`));
  if (strong !== null && boxes[strong] && boxes[strong].scrollIntoView) {
    boxes[strong].scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
}

function box([left, top, width, height], kind) {
  return make("div", { class: `box ${kind}`, style: `left:${left}%;top:${top}%;width:${width}%;height:${height}%` });
}

$("form").addEventListener("submit", (event) => {
  event.preventDefault();
  for (const b of $("chips").children) pressed(b, false);          // an own question, not one of the examples
  ask($("question").value);
});
if (prepared) {                                    // #7 in the address opens the seventh example
  $("form").hidden = true;
  $("notice").hidden = !prepared.notice; $("notice").textContent = prepared.notice || "";
  startLibraries(prepared.libraries);
  const number = Math.min(Math.max(parseInt(location.hash.slice(1), 10) || 1, 1), $("chips").children.length);
  $("chips").children[number - 1].click();
} else {
  fetch("api/libraries").then((r) => r.json()).then(startLibraries)
    .catch(() => { $("result").textContent = "The local server does not answer."; });
}
