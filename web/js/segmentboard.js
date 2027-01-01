/*
 * ComfyUI-Music-to-Video  -  Geekatplay Studio, Vladimir Chopine
 *
 * Step 3 progress board.
 *
 * The console prints one banner per segment and it scrolls away, so while a
 * song renders you cannot see how many segments there are, which are already
 * on disk, or which pair of cards is being animated right now. This draws the
 * WHOLE timeline as rows: the two cards LTX is interpolating between, the
 * prompt driving them, and the finished clip appearing in the same row the
 * moment it is written.
 *
 * It lives on the CLIP TABLE node. That node reads the run folder when a queue
 * starts; what other nodes report after that (each card that is rendered, the render
 * plan, each clip that starts, each clip that is saved) is drawn in the same table, so it follows the render.
 *
 * Clicking a card opens it in a large window, see cardeditor.js; the button under a clip does
 * the same for the clip, see clipeditor.js. The box under a card
 * marks it to be rendered again together with the other marked ones.
 */
import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";
import { openCard, renderCards } from "./cardeditor.js";
import { openClip } from "./clipeditor.js";
import { change, isRendering, onEditsChanged, viewURL } from "./editorwindow.js";
import { chosenProject, nodesOf, onProjectPicked } from "./project.js";

const TABLE = "SegmentTable";
const SOURCES = {
  StoryboardCardsRender: 1, StoryboardCardSaver: 1,
  LTXSegmentsRender: 1, MiniMaxSegmentsRender: 1, SegmentTable: 1,
};

const STATUS_STYLE = {
  done:    { label: "done",      color: "#7fd67f", border: "#2f6b34" },
  now:     { label: "rendering", color: "#ffb44d", border: "#8a5a12" },
  queued:  { label: "queued",    color: "#8fb6ff", border: "#2b4a80" },
  pending: { label: "later",     color: "#7c8798", border: "#2b3340" },
};

function boardState(node) {
  if (!node.__gapBoard) node.__gapBoard = { rows: [], meta: {} };
  return node.__gapBoard;
}

function boardElement(node) {
  if (node.__gapBoardEl) return node.__gapBoardEl;

  const el = document.createElement("div");
  Object.assign(el.style, {
    overflow: "auto", width: "100%", height: "100%", boxSizing: "border-box",
    background: "#0e1116", border: "1px solid #2b3340", borderRadius: "4px",
    padding: "6px", fontFamily: "ui-monospace, Consolas, monospace",
    fontSize: "10px", color: "#c8d0da",
  });

  // The least height; ComfyUI adds what the node has left. See videoclipmaker.js.
  const widget = node.addDOMWidget("gap_board", "gap_board", el, { getMinHeight: () => 220 });
  // Node.serialize() skips a widget only on the DIRECT `serialize` property;
  // options.serialize alone is read by nothing and the widget would then claim
  // a widgets_values slot and shift every real widget on reload.
  widget.serialize = false;
  widget.serializeValue = () => undefined;
  widget.options = widget.options || {};
  widget.options.serialize = false;

  node.__gapBoardEl = el;
  return el;
}

// What went wrong with a press in the table is said in its header.
async function press(node, work) {
  const { meta } = boardState(node);
  meta.problem = "";
  try {
    await work();
  } catch (err) {
    meta.problem = err.message || String(err);
  }
  drawBoard(node);
}

const tickedCards = (rows) => [...new Set(rows.flatMap((row) => [
  ...(row.firstMarks?.redo ? [row.cardA] : []), ...(row.lastMarks?.redo ? [row.cardB] : [])]))];

function thumb(node, row, which) {
  const box = document.createElement("div");
  // Rows hold positions from 0; people count from 1.
  const number = (which === "first" ? row.cardA : row.cardB) + 1;
  const card = number - 1;
  const marks = row[`${which}Marks`] || {};
  const run = boardState(node).meta.run;
  const url = viewURL(row[which]);
  if (url) {
    const img = document.createElement("img");
    img.src = url;
    img.loading = "lazy";
    img.title = `card ${number}: click to see it large, change its prompt or redo it`;
    Object.assign(img.style, { width: "72px", borderRadius: "2px", display: "block",
      cursor: "pointer", outline: marks.waiting ? "2px solid #ffb44d" : "" });
    if (run) img.addEventListener("click", () => openCard(run, card));
    box.appendChild(img);
  } else {
    const empty = document.createElement("div");
    Object.assign(empty.style, {
      width: "72px", height: "40px", background: "#181d25",
      border: "1px dashed #2b3340", borderRadius: "2px",
    });
    empty.title = "card not rendered yet";
    box.appendChild(empty);
  }
  const caption = document.createElement("div");
  caption.style.color = "#6b7686";
  caption.textContent = `card ${number}${which === "first" ? " (first)" : " (last)"}`;
  box.appendChild(caption);
  if (url && run) {
    const label = document.createElement("label");
    Object.assign(label.style, { display: "flex", alignItems: "center", gap: "3px",
      cursor: "pointer", color: marks.redo ? "#ffb44d" : "#6b7686" });
    const tick = document.createElement("input");
    tick.type = "checkbox";
    tick.checked = !!marks.redo;
    tick.style.margin = "0";
    tick.title = `Render card ${number} again with the other ticked cards`;
    tick.addEventListener("change", () =>
      press(node, () => change("card", run, card, "redo", tick.checked)));
    label.append(tick, "redo");
    box.appendChild(label);
  }
  if (marks.waiting) {
    const news = document.createElement("div");
    Object.assign(news.style, { color: "#ffb44d", cursor: "pointer" });
    news.textContent = "new: choose";
    news.addEventListener("click", () => openCard(run, card));
    box.appendChild(news);
  }
  return box;
}

function drawBoard(node) {
  const state = boardState(node);
  const el = boardElement(node);
  const rows = state.rows;

  if (!rows.length) {
    el.replaceChildren();
    const hint = document.createElement("div");
    hint.style.color = "#7c8798";
    hint.textContent = "Every clip of the song is listed here once STOP 1 is approved and the run is saved.";
    el.appendChild(hint);
    return;
  }

  const done = rows.filter((r) => r.status === "done").length;
  const header = document.createElement("div");
  Object.assign(header.style, {
    position: "sticky", top: "0", zIndex: "2", background: "#0e1116",
    paddingBottom: "4px", marginBottom: "6px",
    borderBottom: "1px solid #2b3340", color: "#e0d080",
  });
  header.textContent =
    `${state.meta.engine || "render"}   ${done}/${rows.length} clips rendered` +
    (state.meta.run ? `   run ${state.meta.run}` : "");
  const ticked = tickedCards(rows);
  if (ticked.length) {
    const go = document.createElement("button");
    go.type = "button";
    const busy = ticked.every((card) => isRendering("card", state.meta.run, card));
    go.textContent = busy ? "Rendering ticked cards..." : `Render ticked cards (${ticked.length})`;
    go.disabled = busy;
    go.title = "Renders these cards only. The pictures in use stay until you choose.";
    Object.assign(go.style, { marginLeft: "10px", font: "inherit", cursor: "pointer",
      background: "#2459a0", color: "#eef2f7", border: "1px solid #3f7fd0", borderRadius: "3px" });
    go.addEventListener("click", () => press(node, async () => {
      go.disabled = true;
      await renderCards(state.meta.run, ticked);
    }));
    header.appendChild(go);
  }
  if (state.meta.problem) {
    const problem = document.createElement("div");
    problem.style.color = "#ff8f8f";
    problem.textContent = state.meta.problem;
    header.appendChild(problem);
  }
  const scrolled = el.scrollTop;
  el.replaceChildren(header);

  for (const row of rows) {
    const style = STATUS_STYLE[row.status] || STATUS_STYLE.pending;

    const line = document.createElement("div");
    Object.assign(line.style, {
      display: "grid",
      gridTemplateColumns: "58px 72px 72px minmax(0, 1fr) 128px",
      gap: "6px", alignItems: "start", padding: "5px",
      marginBottom: "4px", borderRadius: "3px",
      border: `1px solid ${style.border}`,
      background: row.status === "now" ? "#1a1710" : "#12161c",
    });

    const label = document.createElement("div");
    label.style.color = style.color;
    label.style.whiteSpace = "pre";
    label.textContent = `clip ${row.i + 1}\n${style.label}`;
    line.appendChild(label);

    line.appendChild(thumb(node, row, "first"));
    line.appendChild(thumb(node, row, "last"));

    const text = document.createElement("div");
    text.style.lineHeight = "1.35";
    const when = document.createElement("div");
    when.style.color = "#8fb6ff";
    when.textContent = `${row.time}    ${row.dur}s -> ${row.frames} frames`;
    const prompt = document.createElement("div");
    prompt.style.color = "#c8d0da";
    // H3's prompts are long: scroll them, so that the clips stay close together.
    Object.assign(prompt.style, { whiteSpace: "pre-wrap", maxHeight: "96px", overflow: "auto",
                                 overflowWrap: "anywhere" });
    prompt.textContent = row.prompt || "(no prompt)";
    text.append(when, prompt);
    const marks = [
      row.changed?.length && `made before card ${row.changed.join(" and ")} changed`,
      row.promptNewer && "rendered with an earlier motion prompt",
      row.startsFromOld && `starts from the clip ${row.i} that you replaced`,
    ];
    for (const mark of marks.filter(Boolean)) {
      const old = document.createElement("div");
      old.style.color = "#ffb44d";
      old.textContent = mark;
      text.appendChild(old);
    }
    if (row.lyric && row.lyric !== "(instrumental)") {
      const lyric = document.createElement("div");
      lyric.style.color = "#7c8798";
      lyric.textContent = `lyric: ${row.lyric}`;
      text.appendChild(lyric);
    }
    line.appendChild(text);

    const clipBox = document.createElement("div");
    const clipURL = viewURL(row.clip);
    if (clipURL) {
      const video = document.createElement("video");
      video.src = clipURL;
      video.controls = true;
      video.loop = true;
      video.muted = true;
      video.preload = "metadata";
      Object.assign(video.style, { width: "128px", borderRadius: "2px", display: "block" });
      clipBox.appendChild(video);
    } else {
      Object.assign(clipBox.style, {
        width: "128px", height: "72px", background: "#181d25",
        border: "1px dashed #2b3340", borderRadius: "2px", color: "#6b7686",
        display: "flex", alignItems: "center", justifyContent: "center",
      });
      clipBox.textContent = row.status === "now" ? "animating..." : "not rendered";
    }
    const clipSide = document.createElement("div");
    clipSide.appendChild(clipBox);
    if (state.meta.run && usesH3()) {
      const edit = document.createElement("button");
      edit.type = "button";
      edit.textContent = row.clipWaiting ? "new: choose" : isRendering("clip", state.meta.run, row.i)
        ? "rendering..." : `open clip ${row.i + 1}`;
      edit.title = "See the clip large, change its motion prompt and pictures, or render it again";
      Object.assign(edit.style, { width: "128px", marginTop: "3px", font: "inherit",
        cursor: "pointer", background: "#1b222c", border: "1px solid #3a4556",
        borderRadius: "3px", color: row.clipWaiting ? "#ffb44d" : "#c8d0da" });
      edit.addEventListener("click", () => openClip(state.meta.run, row.i));
      clipSide.appendChild(edit);
    }
    line.appendChild(clipSide);

    el.appendChild(line);
    if (row.status === "now") {
      // Keep the segment being rendered in view without yanking the page.
      requestAnimationFrame(() => line.scrollIntoView({ block: "nearest" }));
    }
  }
  el.scrollTop = scrolled;
}

function applyBoard(node, raw) {
  let message;
  try {
    message = JSON.parse(raw);
  } catch (err) {
    return;
  }

  const state = boardState(node);
  if (message.kind === "plan") {
    state.rows = message.rows || [];
    state.meta = message;
  } else if (message.kind === "now") {
    // A row left mid-render by an interrupted queue must not stay "rendering".
    for (const row of state.rows) if (row.status === "now") row.status = "queued";
    const row = state.rows.find((r) => r.i === message.i);
    if (row) row.status = "now";
  } else if (message.kind === "done") {
    const row = state.rows.find((r) => r.segment_index === message.i)
             || state.rows.find((r) => r.i === message.i);
    if (row) {
      row.status = "done";
      if (message.clip) row.clip = message.clip;
    }
  } else if (message.kind === "cards") {
    for (const row of state.rows) {
      row.first = message.cards[row.cardA] || row.first;
      row.last = message.cards[row.cardB] || row.last;
    }
  } else {
    return;
  }
  drawBoard(node);
}

// Stored messages are handed out again and again. Drawing an old plan a second time
// would undo the clips finished since, so a stored one only counts when it is new.
function receive(source, message, stored = false) {
  const raw = message?.gap_board;
  if (!raw || !SOURCES[source?.comfyClass]) return;
  // Several messages of one queue can be stored as one list.
  const all = [raw].flat();
  const text = all.join("");
  if (stored && source.__gapBoardSeen === text) return;
  source.__gapBoardSeen = text;
  if (!stored) fetches++;      // news from a running queue beats a fetch under way
  const tables = source.comfyClass === TABLE ? [source]
    : (app.graph?.nodes || []).filter((n) => n.comfyClass === TABLE);
  for (const table of tables) for (const one of all) applyBoard(table, one);
}

/*
 * A saved project does not need a queue to be shown: its table is fetched when a
 * workflow is opened (or the page reloaded) and when another project is picked.
 */
const usesH3 = () =>
  nodesOf("MiniMaxSegmentsRender").length > 0 && !nodesOf("LTXSegmentsRender").length;

let fetches = 0;
async function showSaved() {
  const tables = nodesOf(TABLE);
  if (!tables.length) return;
  const mine = ++fetches;
  const project = chosenProject();
  let plan = null;
  if (project) {
    try {
      const query = new URLSearchParams({ project, h3: usesH3() ? "1" : "0" });
      const resp = await api.fetchApi(`/music_video/clip_table?${query}`, { cache: "no-store" });
      plan = resp.ok ? await resp.json() : null;
    } catch (err) {
      console.error("[VideoClipMaker] could not read the saved clip table:", err);
    }
  }
  if (mine !== fetches) return;     // something newer was asked or drawn meanwhile
  for (const table of tables) applyBoard(table, JSON.stringify(plan || { kind: "plan", rows: [] }));
}

// After a change to a card or clip: its picture and marks, without touching the state of the
// clips, which a running queue may have moved on.
async function refreshRows() {
  for (const node of nodesOf(TABLE)) {
    const state = boardState(node);
    const project = state.meta.run;
    if (!project) continue;
    const query = new URLSearchParams({ project, h3: usesH3() ? "1" : "0" });
    const resp = await api.fetchApi(`/music_video/clip_table?${query}`, { cache: "no-store" });
    const plan = resp.ok ? await resp.json() : null;
    if (!plan || state.meta.run !== project) continue;
    for (const row of state.rows) {
      const now = plan.rows[row.i];
      if (!now) continue;
      for (const name of ["first", "last", "firstMarks", "lastMarks", "changed", "promptNewer",
        "clipWaiting", "startsFromOld"]) {
        row[name] = now[name];
      }
      // A queue that is running keeps the words it started with.
      if (row.status !== "queued" && row.status !== "now") row.prompt = now.prompt;
      if (row.clip && now.clip) row.clip = now.clip;
    }
    drawBoard(node);
  }
}

app.registerExtension({
  name: "Geekatplay.VideoClipMaker.SegmentBoard",

  afterConfigureGraph() {
    showSaved();
  },

  setup() {
    onEditsChanged(refreshRows);
  },

  nodeCreated(node) {
    onProjectPicked(node, showSaved);
  },

  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (!SOURCES[nodeData.name]) return;

    const onCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const created = onCreated?.apply(this, arguments);
      if (nodeData.name !== TABLE) return created;
      boardElement(this);
      drawBoard(this);
      if ((this.size?.[1] || 0) < 460) this.size[1] = 460;
      return created;
    };

    const onExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (message) {
      const result = onExecuted?.apply(this, arguments);
      receive(this, message);
      return result;
    };
  },

  onNodeOutputsUpdated(outputs) {
    for (const [id, message] of Object.entries(outputs || {})) {
      if (!message?.gap_board) continue;
      const node = app.graph?.getNodeById?.(Number(id)) ?? app.graph?.getNodeById?.(id);
      receive(node, message, true);
    }
  },
});
