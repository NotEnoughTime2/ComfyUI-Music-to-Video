/*
 * ComfyUI-Music-to-Video  -  Geekatplay Studio, Vladimir Chopine
 *
 * STOP 1 finds settings that contradict each other (conflicts.py) and says which one
 * wins. This gives each of them a list on the node: the first answer agrees, the others
 * let another setting win. The answers are kept in conflict_answers, an ordinary text
 * widget, so they are saved with the workflow and nothing else has to be.
 */
import { app } from "../../../scripts/app.js";

const NODE = "SongTimelineReview";
const BOX = "conflict_answers";
const AGREE = "agree: ";
const OTHER = "instead: ";

const find = (node, name) => (node.widgets || []).find((w) => w.name === name);
const parse = (text) =>
  Object.fromEntries([...String(text ?? "").matchAll(/(\w+)\s*=\s*(\w+)/g)].map((m) => [m[1], m[2]]));

function answer(node, key, name, isDefault) {
  const box = find(node, BOX);
  const answers = parse(box.value);
  if (isDefault) delete answers[key];
  else answers[key] = name;
  box.value = Object.entries(answers).map(([k, v]) => `${k}=${v}`).join("; ");
}

// The explanation, as text on the node.
function addText(node, text) {
  const el = document.createElement("pre");
  Object.assign(el.style, {
    margin: "0", padding: "6px 8px", overflow: "auto", whiteSpace: "pre-wrap",
    fontFamily: "ui-monospace, SFMono-Regular, Consolas, monospace", fontSize: "11px",
    lineHeight: "1.35", color: "#ffb44d", background: "#0e1116",
    border: "1px solid #ffb44d", borderRadius: "4px", boxSizing: "border-box",
    width: "100%", height: "100%",
  });
  el.textContent = text;
  const height = Math.min(320, 24 + 15 * text.split("\n").length);
  return node.addDOMWidget("gap_conflict_text", "gap_conflict_text", el, {
    serialize: false, getMinHeight: () => height, getMaxHeight: () => height + 60,
  });
}

function show(node, { conflicts, text }) {
  const shape = JSON.stringify([text, conflicts.map((c) => [c.key, c.title, c.options])]);
  if (!find(node, BOX) || node.__gapConflicts === shape) return;
  node.__gapConflicts = shape;
  for (const old of (node.widgets || []).filter((w) => w.__gapConflict)) {
    old.onRemove?.();
    node.widgets.splice(node.widgets.indexOf(old), 1);
  }

  const chosen = parse(find(node, BOX).value);
  const readout = node.widgets.findIndex((w) => w.name === "gap_readout");
  let at = readout < 0 ? node.widgets.length : readout;
  const place = (widget) => {
    // The direct property too: see the readout widget in videoclipmaker.js.
    widget.serialize = false;
    widget.serializeValue = () => undefined;
    widget.__gapConflict = true;
    node.widgets.splice(node.widgets.indexOf(widget), 1);
    node.widgets.splice(at++, 0, widget);
  };
  if (text) place(addText(node, text));
  conflicts.forEach((conflict, i) => {
    const labels = conflict.options.map((o, k) => (k ? OTHER : AGREE) + o.label);
    const now = Math.max(0, conflict.options.findIndex((o) => o.name === chosen[conflict.key]));
    const widget = node.addWidget("combo", `conflict_${conflict.key}`, labels[now], (value) => {
      const k = Math.max(0, labels.indexOf(value));
      answer(node, conflict.key, conflict.options[k].name, k === 0);
    }, { values: labels, serialize: false });
    widget.label = `${i + 1}. ${conflict.title}`;
    widget.tooltip = `${conflict.title}\n${conflict.now}`;
    place(widget);
  });
  // Grow when the new lines need it; never shrink a node someone made larger.
  const need = node.computeSize?.();
  if (need && node.size[1] < need[1]) node.setSize([node.size[0], need[1]]);
  node.setDirtyCanvas?.(true, true);
}

function receive(node, message) {
  const text = [message?.gap_conflicts ?? []].flat()[0];
  if (node?.comfyClass !== NODE || typeof text !== "string") return;
  try {
    show(node, JSON.parse(text));
  } catch (err) {
    console.error("[VideoClipMaker] could not show the conflicts:", err);
  }
}

app.registerExtension({
  name: "Geekatplay.VideoClipMaker.Conflicts",

  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE) return;

    const onCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function (...args) {
      const result = onCreated?.apply(this, args);
      const box = find(this, BOX);
      if (box) box.hidden = true;
      return result;
    };

    const onExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (message, ...rest) {
      const result = onExecuted?.call(this, message, ...rest);
      receive(this, message);
      return result;
    };
  },

  // Also fires when a finished run is restored after a page reload.
  onNodeOutputsUpdated(outputs) {
    for (const [id, message] of Object.entries(outputs || {})) {
      receive(app.graph?.getNodeById?.(Number(id)) ?? app.graph?.getNodeById?.(id), message);
    }
  },
});
