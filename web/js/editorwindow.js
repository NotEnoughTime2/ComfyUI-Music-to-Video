/*
 * ComfyUI-Music-to-Video  -  Geekatplay Studio, Vladimir Chopine
 *
 * What the card editor and the clip editor share: the large window, asking the server for
 * a card or clip and changing it, and following a render that was started from a window.
 *
 * A render queues one node of its own with the models and settings of the workflow's render
 * node. Nothing else of the workflow runs, so it works while a STOP is paused.
 */
import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";
import { nodesOf, valueOf } from "./project.js";

export function viewURL(ref) {
  if (!ref || !ref.filename) return null;
  const query = new URLSearchParams({
    filename: ref.filename, subfolder: ref.subfolder || "", type: ref.type || "output",
    v: ref.version || "",
  });
  return api.apiURL(`/view?${query}`);
}

// Which clips sing or use reference pictures is only written in the workflow.
function clipBoxes() {
  const [node] = nodesOf("MiniMaxSegmentsRender");
  return { singing: valueOf(node, "singing_clips") || "",
    reference: valueOf(node, "reference_clips") || "" };
}

// `kind` is "card" or "clip"; `number` counts from 0.
export async function change(kind, project, number, action, value) {
  const resp = await api.fetchApi(`/music_video/${kind}`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ project, [kind]: number, action, value, boxes: clipBoxes() }),
  });
  const state = await resp.json().catch(() => ({ error: `ComfyUI answered ${resp.status}.` }));
  if (state?.error) throw new Error(state.error);
  changed();
  return state;
}

async function read(kind, project, number) {
  const resp = await api.fetchApi(`/music_video/${kind}?${new URLSearchParams({ project,
    [kind]: number, ...clipBoxes() })}`, { cache: "no-store" });
  const state = resp.ok ? await resp.json() : null;
  if (!state) throw new Error(`This ${kind} is not in a saved project.`);
  return state;
}

// CLIP TABLE redraws itself after a change.
let changed = () => {};
export const onEditsChanged = (then) => { changed = then; };
export const redrawTable = () => changed();

// ---- rendering --------------------------------------------------------------

const running = new Map();     // prompt id -> { kind, project, numbers, state }

const QUEUED = "waiting in the queue";

// "queued", "rendering" or "".
export function isRendering(kind, project, number) {
  const job = [...running.values()].find((one) => one.kind === kind && one.project === project
    && one.numbers.includes(number));
  return job ? (job.state === QUEUED ? "queued" : "rendering") : "";
}

/*
 * Queues the node `type` by itself. `inputsFrom` makes its inputs from the workflow's render
 * node (`source`, a class name); what those are linked to is queued with it.
 */
export async function renderAlone({ kind, project, numbers, type, source, inputsFrom, front }) {
  const { output, workflow } = await app.graphToPrompt();
  const from = Object.values(output).find((n) => n.class_type === source);
  if (!from) {
    throw new Error(`This workflow has no active ${source} node, and the new ${kind} needs its `
      + "models and settings.");
  }
  const inputs = inputsFrom(from.inputs, output);
  const needed = {};
  const take = (value) => {
    if (!Array.isArray(value) || !output[value[0]] || needed[value[0]]) return;
    needed[value[0]] = output[value[0]];
    Object.values(output[value[0]].inputs).forEach(take);
  };
  Object.values(inputs).forEach(take);
  needed[`gap_${kind}_redo`] = { class_type: type, inputs, _meta: { title: `Render ${kind}` } };

  // -1: before what is already waiting, such as the next batch of clips.
  const answer = await api.queuePrompt(front ? -1 : 0, { output: needed, workflow });
  const wrong = Object.values(answer?.node_errors || {})[0]?.errors?.[0];
  if (wrong) throw new Error(`${wrong.message} ${wrong.details || ""}`);
  running.set(answer.prompt_id, { kind, project, numbers, state: QUEUED });
  editor?.progress();
}

function jobChanged(event, state, failed = "") {
  const id = event.detail?.prompt_id;
  const job = running.get(id);
  if (!job) return;
  if (state) {
    job.state = state;
  } else {
    running.delete(id);
    changed();
  }
  editor?.progress(failed && { job, text: failed });
}

let lastJob = null;
api.addEventListener("execution_start", (event) => {
  lastJob = event.detail?.prompt_id;
  jobChanged(event, "loading the model");
});
api.addEventListener("progress", ({ detail }) => {
  jobChanged({ detail: { prompt_id: detail?.prompt_id || lastJob } },
    `rendering, step ${detail?.value} of ${detail?.max}`);
});
api.addEventListener("execution_success", (event) => jobChanged(event, ""));
api.addEventListener("execution_interrupted", (event) => jobChanged(event, "", "Stopped."));
api.addEventListener("execution_error", (event) =>
  jobChanged(event, "", event.detail?.exception_message || "The render failed."));
// A new version is ready, from here or from a card that was ticked.
api.addEventListener("executed", ({ detail }) => {
  for (const kind of ["card", "clip"]) {
    for (const text of [detail?.output?.[`gap_${kind}`] ?? []].flat()) {
      const news = JSON.parse(text);
      changed();
      editor?.arrived(kind, news.run, news[kind]);
    }
  }
});

// ---- the window -------------------------------------------------------------

export const DIM = "#93a0b1";
export const NEW = "#ffb44d";
const USED = "#7fd67f";

export function make(tag, style = {}, text = "") {
  const el = document.createElement(tag);
  Object.assign(el.style, style);
  if (text) el.textContent = text;
  return el;
}

export function button(text, press, main = false) {
  const el = make("button", {
    padding: "8px 14px", borderRadius: "5px", cursor: "pointer", font: "inherit",
    border: `1px solid ${main ? "#3f7fd0" : "#3a4556"}`,
    background: main ? "#2459a0" : "#1b222c", color: "#eef2f7",
  }, text);
  el.type = "button";
  el.addEventListener("click", press);
  return el;
}

let editor = null;

export async function open(Editor, project, number) {
  await editor?.leave();
  if (editor?.message) return;      // something typed there could not be saved
  editor?.close();
  editor = new Editor(project);
  editor.show(number);
}

/*
 * A kind of editor sets `kind` and `noun`, and has saveWords(), draw(), and media(version) and
 * small(version), which make the element that shows one version large and small.
 */
export class EditorWindow {
  constructor(project) {
    this.project = project;
    this.fields = new Map();     // what it is for -> its text box
    this.before = document.activeElement;
    this.shade = make("div", {
      position: "fixed", inset: "0", zIndex: "9000", background: "rgba(0,0,0,.65)",
      display: "flex", alignItems: "center", justifyContent: "center",
    });
    this.box = make("div", {
      width: "min(1500px, 94vw)", height: "92vh", boxSizing: "border-box", overflow: "auto",
      background: "#0e1116", border: "1px solid #3a4556", borderRadius: "8px",
      padding: "16px 20px", color: "#dbe2ea", font: "15px/1.45 system-ui, sans-serif",
    });
    this.box.className = "gap-card-editor";
    this.box.tabIndex = -1;
    this.box.setAttribute("role", "dialog");
    this.box.setAttribute("aria-modal", "true");
    this.shade.appendChild(this.box);
    this.shade.addEventListener("pointerdown", (e) => { if (e.target === this.shade) this.leave(); });
    // ComfyUI's own shortcuts must not see what is typed here (Ctrl+Enter queues).
    for (const type of ["keydown", "keyup", "keypress", "paste", "copy", "cut"]) {
      this.shade.addEventListener(type, (e) => {
        e.stopPropagation();
        if (type === "keydown" && e.key === "Escape") this.leave();
      });
    }
    document.body.appendChild(this.shade);
  }

  get number() { return this.state?.[this.kind]; }

  close() {
    this.shade.remove();
    if (editor === this) editor = null;
    this.before?.focus?.();
  }

  // Runs one press of a button; what goes wrong is said in the window.
  async run(work) {
    this.message = "";
    this.saved = false;
    try {
      await work();
    } catch (err) {
      this.message = err.message || String(err);
    }
    if (editor === this) this.progress();
  }

  // Draws the window again without losing what was typed and not saved yet.
  redraw() {
    const typed = [...this.fields].map(([name, box]) => [name, box.value]);
    this.draw();
    for (const [name, value] of typed) {
      if (this.fields.has(name)) this.fields.get(name).value = value;
    }
  }

  // Typed words are never lost: they are saved when the window closes or turns the page.
  leave() { return this.run(async () => { await this.saveWords(); this.close(); }); }

  show(number) {
    return this.run(async () => {
      await this.saveWords();
      const state = await read(this.kind, this.project, number);
      if (editor !== this) return;
      this.state = state;
      this.look = null;
      this.fields.clear();
      this.draw();
      this.box.scrollTop = 0;
      this.box.focus();
    });
  }

  async send(action, value) {
    this.state = await change(this.kind, this.project, this.number, action, value);
  }

  change(action, value) {
    return this.run(async () => {
      await this.saveWords();
      await this.send(action, value);
      this.look = null;
      this.draw();
    });
  }

  arrived(kind, run, number) {
    if (kind !== this.kind || this.state?.run !== run || this.number !== number) return;
    this.run(async () => {
      const state = await read(kind, this.project, number);
      if (this.number !== number) return;
      this.state = state;
      this.look = null;
      this.redraw();
    });
  }

  // The line under the buttons: what is rendering, or what went wrong.
  progress(failed) {
    const mine = (job) => job.kind === this.kind && job.project === this.project
      && job.numbers.includes(this.number);
    if (failed && mine(failed.job)) this.message = failed.text;
    if (!this.line) {
      if (this.message) this.box.replaceChildren(make("div", {}, this.message),
        button("Close", () => this.close()));
      return;
    }
    const job = [...running.values()].find(mine);
    const name = this.kind[0].toUpperCase() + this.kind.slice(1);
    this.line.textContent = job
      ? `${name} ${job.numbers.map((n) => n + 1).join(", ")}: ${job.state}...`
      : this.message || (this.saved ? "Saved." : "");
    this.line.style.color = job ? NEW : this.message ? "#ff8f8f" : USED;
    this.renderButton.disabled = !!job;
    this.renderButton.style.opacity = job ? ".5" : "1";
  }

  // ---- parts of the window

  // The version in use, and the one to compare it with.
  get shown() {
    const { tries, chosen, waiting } = this.state;
    return { used: tries.find((t) => t.n === chosen),
      other: tries.find((t) => t.n === (this.look ?? waiting) && t.n !== chosen) };
  }

  heading(subtitle) {
    const s = this.state;
    const name = this.kind[0].toUpperCase() + this.kind.slice(1);
    const head = make("div", { display: "flex", gap: "10px", alignItems: "center",
      marginBottom: "12px" });
    head.appendChild(make("div", { fontSize: "20px", fontWeight: "600", whiteSpace: "nowrap" },
      `${name} ${this.number + 1} of ${s.total}`));
    head.appendChild(make("div", { color: DIM, flex: "1", overflow: "hidden",
      textOverflow: "ellipsis" }, subtitle));
    const previous = button(`Previous ${this.kind}`, () => this.show(this.number - 1));
    const next = button(`Next ${this.kind}`, () => this.show(this.number + 1));
    previous.disabled = this.number === 0;
    next.disabled = this.number === s.total - 1;
    for (const b of [previous, next]) if (b.disabled) b.style.opacity = ".4";
    head.append(previous, next, button("Close", () => this.leave()));
    this.box.setAttribute("aria-label", `${name} ${this.number + 1}`);
    return head;
  }

  version(one, title, colour, press, label) {
    const box = make("div", { flex: "1 1 0", minWidth: "0" });
    box.appendChild(make("div", { color: colour, marginBottom: "6px", fontWeight: "600" }, title));
    if (one.model) box.lastChild.appendChild(make("span", { color: DIM, fontWeight: "400" },
      `   ${one.model}`));
    const media = this.media(one, title);
    // Low enough that the prompt is in view too.
    Object.assign(media.style, { maxWidth: "100%", maxHeight: "46vh", display: "block",
      borderRadius: "5px", border: `2px solid ${colour}`, boxSizing: "border-box" });
    box.appendChild(media);
    if (press) {
      const row = make("div", { marginTop: "8px" });
      row.appendChild(button(label, press, true));
      box.appendChild(row);
    }
    return box;
  }

  versions(nothing) {
    const s = this.state, { used, other } = this.shown;
    const pair = make("div", { display: "flex", gap: "16px", alignItems: "flex-start" });
    if (used) {
      pair.appendChild(this.version(used, other ? `In use (${this.noun} ${used.n})` : "In use",
        USED, other && s.waiting && (() => this.change("keep", used.n)), "Keep this one"));
    } else {
      pair.appendChild(make("div", { color: DIM }, nothing));
    }
    if (other) {
      const name = `${this.noun} ${other.n}`;
      pair.appendChild(this.version(other, other.n === s.waiting ? `New (${name})`
        : name[0].toUpperCase() + name.slice(1), NEW,
      () => this.change("keep", other.n), "Use this one"));
    }
    return pair;
  }

  // Every try, small.
  strip() {
    const s = this.state, { other } = this.shown;
    const strip = make("div", { display: "flex", gap: "8px", flexWrap: "wrap", margin: "12px 0" });
    for (const one of s.tries.length > 1 ? s.tries : []) {
      const cell = make("button", { width: "132px", padding: "3px", borderRadius: "4px",
        background: "#151a21", color: DIM, font: "inherit", fontSize: "12px",
        cursor: "pointer", border: "1px solid "
          + (one.n === s.chosen ? USED : one === other ? NEW : "#2b3340") });
      cell.type = "button";
      cell.title = `${one.words ?? "(words not noted)"}\n\nseed: ${one.seed ?? "the workflow's"}`
        + (one.model ? `\nmodel: ${one.model}` : "");
      const small = this.small(one);
      Object.assign(small.style, { width: "100%", display: "block", borderRadius: "2px" });
      cell.append(small, `${this.noun} ${one.n}${one.n === s.chosen ? ", in use" : ""}`);
      cell.addEventListener("click", () => {
        this.look = one.n;
        this.redraw();
      });
      strip.appendChild(cell);
    }
    return strip;
  }

  // The reference sheet with a tick under every picture. `choose` gets the new numbers.
  sheet(most, choose) {
    const s = this.state;
    const sheet = make("div", { display: "flex", gap: "8px", flexWrap: "wrap" });
    for (const one of s.sheet) {
      const ticked = s.pictures.includes(one.number);
      const cell = make("label", { width: "150px", padding: "3px", borderRadius: "4px",
        background: "#151a21", fontSize: "12px", cursor: "pointer", boxSizing: "border-box",
        border: `2px solid ${ticked ? "#3f7fd0" : "#2b3340"}` });
      const img = make("img", { width: "100%", display: "block", borderRadius: "2px" });
      img.src = viewURL(one.picture) || "";
      img.alt = "";
      const tick = make("input", { margin: "4px 5px 0 0", verticalAlign: "middle" });
      tick.type = "checkbox";
      tick.checked = ticked;
      tick.disabled = !ticked && s.pictures.length >= most;
      tick.addEventListener("change", () => choose(tick.checked
        ? [...s.pictures, one.number].sort((a, b) => a - b)
        : s.pictures.filter((n) => n !== one.number)));
      cell.append(img, tick, `${one.number}. ${one.name}, ${one.view}`);
      sheet.appendChild(cell);
    }
    return sheet;
  }

  // A large text box that keeps what is typed when the window is drawn again.
  field(name, title, value, height) {
    const label = make("label", { display: "block", fontWeight: "600", marginBottom: "5px" }, title);
    const text = make("textarea", { width: "100%", height, boxSizing: "border-box",
      background: "#151a21", color: "#eef2f7", border: "1px solid #3a4556", borderRadius: "5px",
      padding: "10px", marginTop: "5px", font: "15px/1.5 system-ui, sans-serif",
      resize: "vertical" });
    text.value = value;
    label.appendChild(text);
    this.fields.set(name, text);
    return label;
  }

  // The render button and the ones that change the words. `extra` goes at the end.
  footer(render, title, ...extra) {
    const s = this.state, { used, other } = this.shown;
    const words = this.fields.get("words");
    const actions = make("div", { display: "flex", gap: "10px", alignItems: "center",
      flexWrap: "wrap" });
    this.renderButton = button(`Render ${this.kind}`, () => this.run(async () => {
      await this.saveWords();
      await render();
    }), true);
    this.renderButton.title = title;
    if (!used) this.renderButton.style.display = "none";
    actions.append(this.renderButton, button("Save the words", () => this.run(async () => {
      await this.saveWords();
      this.redraw();
      this.saved = true;
    })));
    const shown = other || used;
    if (shown?.words != null && s.tries.length > 1) {
      const take = button(`Words of ${this.noun} ${shown.n}`, () => { words.value = shown.words; });
      take.title = `Puts the prompt this ${this.noun} was rendered with in the box.`;
      actions.appendChild(take);
    }
    actions.append(button("Words as first written", () => { words.value = s.written; }), ...extra);

    this.line = make("div", { minHeight: "22px" });
    this.line.setAttribute("role", "status");
    // Always in view, however long the prompt or small the screen.
    const foot = make("div", { position: "sticky", bottom: "-16px", background: "#0e1116",
      padding: "10px 0 8px" });
    foot.append(actions, this.line);
    return foot;
  }
}
