/*
 * ComfyUI-Music-to-Video  -  Geekatplay Studio, Vladimir Chopine
 *
 * The card editor: a large window that opens when a card in CLIP TABLE is clicked.
 * It shows the picture and the words it is rendered from, renders new pictures of that
 * one card, and keeps every try. The motion prompts of the clips beside the card can be
 * changed there too; they are used when those clips are rendered.
 *
 * "Render card" queues one node of its own (StoryboardCardRedo) with the models and
 * settings of RENDER ALL CARDS. Nothing else of the workflow runs, so it works while a
 * STOP is paused and never starts a video.
 */
import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";
import { nodesOf, valueOf } from "./project.js";

const RENDER_ALL = "StoryboardCardsRender";
const ROUTE = "/music_video/card";
// Settings the new picture shares with the deck. The rest is read from the project.
const SHARED = ["model", "clip", "vae", "steps", "cfg", "sampler_name", "scheduler", "seed",
  "negative_prompt", "reference_strength"];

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

export async function changeCard(project, card, action, value) {
  const resp = await api.fetchApi(ROUTE, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ project, card, action, value, boxes: clipBoxes() }),
  });
  const state = await resp.json().catch(() => ({ error: `ComfyUI answered ${resp.status}.` }));
  if (state?.error) throw new Error(state.error);
  changed();
  return state;
}

async function readCard(project, card) {
  const resp = await api.fetchApi(`${ROUTE}?${new URLSearchParams({ project, card,
    ...clipBoxes() })}`, { cache: "no-store" });
  const state = resp.ok ? await resp.json() : null;
  if (!state) throw new Error("This card is not in a saved project.");
  return state;
}

// CLIP TABLE redraws itself after a change.
let changed = () => {};
export const onCardsChanged = (then) => { changed = then; };

// ---- rendering --------------------------------------------------------------

const running = new Map();     // prompt id -> { project, cards, state }

export const isRendering = (project, card) =>
  [...running.values()].some((job) => job.project === project && job.cards.includes(card));

const cardsOf = (job) => job.cards.map((c) => c + 1).join(", ");

export async function renderCards(project, cards, words = "") {
  const { output, workflow } = await app.graphToPrompt();
  const source = Object.values(output).find((n) => n.class_type === RENDER_ALL);
  if (!source) {
    throw new Error("This workflow has no active RENDER ALL CARDS node, and the new picture "
      + "needs its models and settings.");
  }
  const needed = {};
  const take = (value) => {
    if (!Array.isArray(value) || !output[value[0]] || needed[value[0]]) return;
    needed[value[0]] = output[value[0]];
    Object.values(output[value[0]].inputs).forEach(take);
  };
  const inputs = { project, cards: cards.map((c) => c + 1).join(", "), words,
    use_references: Array.isArray(source.inputs.reference_images) };
  for (const name of SHARED) if (name in source.inputs) inputs[name] = source.inputs[name];
  Object.values(inputs).forEach(take);
  needed.gap_card_redo = { class_type: "StoryboardCardRedo", inputs,
    _meta: { title: "Render card" } };

  // -1: before what is already waiting, such as the next batch of clips.
  const answer = await api.queuePrompt(-1, { output: needed, workflow });
  const wrong = Object.values(answer?.node_errors || {})[0]?.errors?.[0];
  if (wrong) throw new Error(`${wrong.message} ${wrong.details || ""}`);
  running.set(answer.prompt_id, { project, cards, state: "waiting in the queue" });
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
  jobChanged(event, "loading the image model");
});
api.addEventListener("progress", ({ detail }) => {
  jobChanged({ detail: { prompt_id: detail?.prompt_id || lastJob } },
    `rendering, step ${detail?.value} of ${detail?.max}`);
});
api.addEventListener("execution_success", (event) => jobChanged(event, ""));
api.addEventListener("execution_interrupted", (event) => jobChanged(event, "", "Stopped."));
api.addEventListener("execution_error", (event) =>
  jobChanged(event, "", event.detail?.exception_message || "The render failed."));
// A new picture is ready, from here or from a card that was ticked.
api.addEventListener("executed", ({ detail }) => {
  for (const news of [detail?.output?.gap_card ?? []].flat()) {
    const { run, card } = JSON.parse(news);
    changed();
    editor?.arrived(run, card);
  }
});

// ---- the window -------------------------------------------------------------

function make(tag, style = {}, text = "") {
  const el = document.createElement(tag);
  Object.assign(el.style, style);
  if (text) el.textContent = text;
  return el;
}

function button(text, press, main = false) {
  const el = make("button", {
    padding: "8px 14px", borderRadius: "5px", cursor: "pointer", font: "inherit",
    border: `1px solid ${main ? "#3f7fd0" : "#3a4556"}`,
    background: main ? "#2459a0" : "#1b222c", color: "#eef2f7",
  }, text);
  el.type = "button";
  el.addEventListener("click", press);
  return el;
}

const DIM = "#93a0b1";
let editor = null;

export function openCard(project, card) {
  editor?.close();
  editor = new CardEditor(project);
  editor.show(card);
}

class CardEditor {
  constructor(project) {
    this.project = project;
    this.motion = new Map();     // clip number -> its box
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

  async saveWords() {
    if (!this.state || !this.text) return;
    const { card, words, clips } = this.state;
    if (this.text.value !== words) {
      this.state = await changeCard(this.project, card, "words", this.text.value);
    }
    for (const clip of clips) {
      const box = this.motion.get(clip.number);
      if (box && box.value !== clip.prompt) {
        this.state = await changeCard(this.project, card, "motion",
          { clip: clip.number, words: box.value });
      }
    }
  }

  // Draws the window again without losing what was typed and not saved yet.
  redraw() {
    const typed = [this.text?.value, new Map([...this.motion].map(([n, box]) => [n, box.value]))];
    this.draw();
    if (typed[0] !== undefined) this.text.value = typed[0];
    for (const [n, value] of typed[1]) if (this.motion.has(n)) this.motion.get(n).value = value;
  }

  // Typed words are never lost: they are saved when the window closes or turns the page.
  leave() { return this.run(async () => { await this.saveWords(); this.close(); }); }

  show(card) {
    return this.run(async () => {
      await this.saveWords();
      const state = await readCard(this.project, card);
      if (editor !== this) return;
      this.state = state;
      this.look = null;
      this.draw();
      this.box.scrollTop = 0;
      this.box.focus();
    });
  }

  change(action, value) {
    return this.run(async () => {
      await this.saveWords();
      this.state = await changeCard(this.project, this.state.card, action, value);
      this.look = null;
      this.draw();
    });
  }

  arrived(run, card) {
    if (this.state?.run !== run || this.state.card !== card) return;
    this.run(async () => {
      const state = await readCard(this.project, card);
      if (this.state?.card !== card) return;
      this.state = state;
      this.look = null;
      this.redraw();
    });
  }

  // The line under the buttons: what is rendering, or what went wrong.
  progress(failed) {
    const mine = (job) => job.project === this.project && job.cards.includes(this.state?.card);
    if (failed && mine(failed.job)) this.message = failed.text;
    if (!this.line) {
      if (this.message) this.box.replaceChildren(make("div", {}, this.message),
        button("Close", () => this.close()));
      return;
    }
    const job = [...running.values()].find(mine);
    this.line.textContent = job ? `Card ${cardsOf(job)}: ${job.state}...`
      : this.message || (this.saved ? "Saved." : "");
    this.line.style.color = job ? "#ffb44d" : this.message ? "#ff8f8f" : "#7fd67f";
    this.renderButton.disabled = !!job;
    this.renderButton.style.opacity = job ? ".5" : "1";
  }

  picture(one, title, colour, press, label) {
    const box = make("div", { flex: "1 1 0", minWidth: "0" });
    box.appendChild(make("div", { color: colour, marginBottom: "6px", fontWeight: "600" }, title));
    // Low enough that the prompt is in view too.
    const img = make("img", { maxWidth: "100%", maxHeight: "46vh", display: "block",
      borderRadius: "5px", border: `2px solid ${colour}`, boxSizing: "border-box" });
    img.src = viewURL(one.picture) || "";
    img.alt = title;
    box.appendChild(img);
    if (press) {
      const row = make("div", { marginTop: "8px" });
      row.appendChild(button(label, press, true));
      box.appendChild(row);
    }
    return box;
  }

  draw() {
    const s = this.state;
    const used = s.tries.find((t) => t.n === s.chosen);
    const other = s.tries.find((t) => t.n === (this.look ?? s.waiting) && t.n !== s.chosen);

    const head = make("div", { display: "flex", gap: "10px", alignItems: "center",
      marginBottom: "12px" });
    head.appendChild(make("div", { fontSize: "20px", fontWeight: "600" },
      `Card ${s.card + 1} of ${s.total}`));
    head.appendChild(make("div", { color: DIM, flex: "1", overflow: "hidden",
      textOverflow: "ellipsis" }, s.reference ? `built on the reference "${s.reference}"` : ""));
    const previous = button("Previous card", () => this.show(s.card - 1));
    const next = button("Next card", () => this.show(s.card + 1));
    previous.disabled = s.card === 0;
    next.disabled = s.card === s.total - 1;
    for (const b of [previous, next]) if (b.disabled) b.style.opacity = ".4";
    head.append(previous, next, button("Close", () => this.leave()));

    const pictures = make("div", { display: "flex", gap: "16px", alignItems: "flex-start" });
    if (used) {
      pictures.appendChild(this.picture(used, other ? `In use (picture ${used.n})` : "In use",
        "#7fd67f", other && s.waiting && (() => this.change("keep", used.n)), "Keep this one"));
    } else {
      pictures.appendChild(make("div", { color: DIM }, "This card has no picture yet. Queue the "
        + "workflow to render the deck first."));
    }
    if (other) {
      pictures.appendChild(this.picture(other,
        other.n === s.waiting ? `New (picture ${other.n})` : `Picture ${other.n}`, "#ffb44d",
        () => this.change("keep", other.n), "Use this one"));
    }

    const strip = make("div", { display: "flex", gap: "8px", flexWrap: "wrap", margin: "12px 0" });
    if (s.tries.length > 1) {
      for (const one of s.tries) {
        const cell = make("button", { width: "132px", padding: "3px", borderRadius: "4px",
          background: "#151a21", color: DIM, font: "inherit", fontSize: "12px",
          cursor: "pointer", border: "1px solid "
            + (one.n === s.chosen ? "#7fd67f" : one === other ? "#ffb44d" : "#2b3340") });
        cell.type = "button";
        cell.title = `${one.words}\n\nseed: ${one.seed ?? "the deck's"}`;
        const img = make("img", { width: "100%", display: "block", borderRadius: "2px" });
        img.src = viewURL(one.picture) || "";
        img.alt = "";
        cell.append(img, `picture ${one.n}${one.n === s.chosen ? ", in use" : ""}`);
        cell.addEventListener("click", () => {
          this.look = one.n;
          this.redraw();
        });
        strip.appendChild(cell);
      }
    }

    const label = make("label", { display: "block", fontWeight: "600", marginBottom: "5px" },
      "Prompt for the next picture of this card");
    this.text = make("textarea", { width: "100%", height: "170px", boxSizing: "border-box",
      background: "#151a21", color: "#eef2f7", border: "1px solid #3a4556", borderRadius: "5px",
      padding: "10px", font: "15px/1.5 system-ui, sans-serif", resize: "vertical" });
    this.text.value = s.words;
    label.appendChild(this.text);

    const actions = make("div", { display: "flex", gap: "10px", alignItems: "center",
      flexWrap: "wrap" });
    this.renderButton = button("Render card", () => this.run(async () => {
      await this.saveWords();
      await renderCards(this.project, [s.card], this.text.value);
    }), true);
    this.renderButton.title = "Renders this card only, with a new seed. The picture in use stays.";
    actions.appendChild(this.renderButton);
    actions.appendChild(button("Save the words", () => this.run(async () => {
      await this.saveWords();
      this.redraw();
      this.saved = true;
    })));
    const shown = other || used;
    if (shown && s.tries.length > 1) {
      const take = button(`Words of picture ${shown.n}`, () => { this.text.value = shown.words; });
      take.title = "Puts the prompt this picture was rendered with in the box.";
      actions.appendChild(take);
    }
    actions.appendChild(button("Words as first written", () => { this.text.value = s.written; }));
    const tick = make("label", { display: "flex", gap: "6px", alignItems: "center",
      cursor: "pointer", color: DIM });
    const box = make("input");
    box.type = "checkbox";
    box.checked = s.redo;
    box.addEventListener("change", () => this.change("redo", box.checked));
    tick.append(box, "redo this card with the others that are ticked");
    actions.appendChild(tick);
    if (!used) {
      for (const el of [this.renderButton, box]) el.style.display = "none";
      tick.style.display = "none";
    }

    this.line = make("div", { minHeight: "22px" });
    this.line.setAttribute("role", "status");
    // Always in view, however long the prompt or small the screen.
    const foot = make("div", { position: "sticky", bottom: "-16px", background: "#0e1116",
      padding: "10px 0 8px" });
    foot.append(actions, this.line);

    const clips = make("div", { borderTop: "1px solid #2b3340", marginTop: "8px",
      paddingTop: "10px", display: "flex", gap: "16px", flexWrap: "wrap" });
    this.motion.clear();
    for (const clip of s.clips) {
      const row = make("div", { flex: "1 1 420px", minWidth: "0" });
      row.appendChild(make("div", { color: "#8fb6ff" }, `Clip ${clip.number} `
        + `${clip.role === "starts" ? "starts" : "ends"} with this card   ${clip.time}`
        + (clip.rendered ? "   (rendered)" : "")));
      if (clip.changed) {
        row.appendChild(make("div", { color: "#ffb44d" },
          "This clip was made before the card changed. It stays as it is."));
      }
      if (clip.lyric && clip.lyric !== "(instrumental)") {
        row.appendChild(make("div", {}, `Lyric: ${clip.lyric}`));
      }
      if (clip.written) {
        const name = make("label", { display: "block", fontWeight: "600", margin: "6px 0" },
          `Motion prompt of clip ${clip.number}`);
        const motion = make("textarea", { width: "100%", height: "260px", boxSizing: "border-box",
          background: "#151a21", color: "#eef2f7", border: "1px solid #3a4556",
          borderRadius: "5px", padding: "10px", marginTop: "5px", resize: "vertical",
          font: "14px/1.5 system-ui, sans-serif" });
        motion.value = clip.prompt;
        this.motion.set(clip.number, motion);
        name.appendChild(motion);
        row.appendChild(name);
        const notes = [];
        if (clip.action) {
          notes.push("The action for this clip in singing_clips replaces the description here: "
            + `"${clip.action}". Change it there.`);
        }
        if (clip.promptNewer) {
          notes.push("This clip was rendered with an earlier motion prompt. It stays as it is.");
        }
        for (const note of notes) row.appendChild(make("div", { color: "#ffb44d" }, note));
        row.appendChild(make("div", { color: DIM, margin: "2px 0 8px" }, "Used when the clip is "
          + "rendered. A queue that is already running keeps the words it started with."));
        row.appendChild(button(`Clip ${clip.number} as first written`,
          () => { motion.value = clip.written; }));
      }
      clips.appendChild(row);
    }

    this.box.setAttribute("aria-label", `Card ${s.card + 1}`);
    this.box.replaceChildren(head, pictures, strip, label, foot, clips);
    this.progress();
  }
}
