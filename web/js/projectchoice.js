/*
 * ComfyUI-Music-to-Video  -  Geekatplay Studio, Vladimir Chopine
 *
 * The "project" list on "Save the run": start a new project or continue one.
 *
 * The all-in-one workflow queues several times for one project, so "new project"
 * has to mean the same project for all of them. Just before the first queue is sent,
 * a folder name is reserved, and every queue carries that name. The list itself only
 * shows it once the folder exists: nothing is saved while STOP 1 is paused, and a name
 * shown before that looks like a project that went missing.
 */
import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

const NODE = "StoryboardProjectSave";
const NEW_PROJECT = "<< new project >>";
const RUN_MODE_NEW = "new run every queue";
const RUN_MODE_PROJECT = "use the project chosen below";

const find = (node, name) => (node.widgets || []).find((w) => w.name === name);

// Same rules as _safe_name() and _new_run_dir() in nodes.py.
const safeName = (text) =>
  String(text ?? "").trim().replace(/[^A-Za-z0-9._-]+/g, "_").replace(/^_+|_+$/g, "") ||
  "music_video";

function newFolderName(projectName) {
  const now = new Date();
  const two = (n) => String(n).padStart(2, "0");
  const day = `${now.getFullYear()}${two(now.getMonth() + 1)}${two(now.getDate())}`;
  const time = `${two(now.getHours())}${two(now.getMinutes())}${two(now.getSeconds())}`;
  const id = Array.from(crypto.getRandomValues(new Uint8Array(3)), (b) =>
    b.toString(16).padStart(2, "0")).join("");
  return `${safeName(projectName)}__${day}-${time}__${id}`;
}

// ComfyUI falls back to the first entry when a value is missing from the list,
// which here would silently start a new project. So the value is always in it.
function setChoices(widget, values) {
  const list = [NEW_PROJECT, ...values.filter((v) => v !== NEW_PROJECT)];
  if (widget.value && !list.includes(widget.value)) list.splice(1, 0, widget.value);
  widget.options = widget.options || {};
  widget.options.values = list;
}

function choose(node, widget, value) {
  widget.value = value;
  setChoices(widget, widget.options?.values || []);
  node.setDirtyCanvas?.(true, true);
}

// Boxes that name clips or pictures of ONE project by number, and their defaults. In
// another project the same numbers mean other clips, or pictures that do not exist.
// Render settings, and what belongs to the song (lyrics, clip durations), are kept.
const PROJECT_BOXES = {
  MiniMaxSegmentsRender: {
    singing_clips: "", reference_clips: "", reference_pictures: "", max_segments: 999,
  },
  LTXSegmentsRender: { max_segments: 999 },
};

function clearProjectBoxes() {
  const cleared = [];
  for (const node of app.graph?.nodes || []) {
    for (const [name, standard] of Object.entries(PROJECT_BOXES[node.comfyClass] || {})) {
      const widget = find(node, name);
      if (!widget || widget.value === standard) continue;
      if (String(widget.value ?? "").trim()) cleared.push(`${widget.label || name}: ${widget.value}`);
      widget.value = standard;
      node.setDirtyCanvas?.(true, true);
    }
  }
  if (!cleared.length) return;
  // Say what was there, so it can be typed again if it was still wanted.
  app.extensionManager?.toast?.add?.({
    severity: "info", life: 15000, summary: "New project: boxes back to default",
    detail: cleared.join("\n"),
  });
}

// Only when someone switches from a project to a new one. A workflow that opens on "new
// project" keeps its boxes, and so does everything typed after switching.
function picked(node, widget) {
  const before = node.__gapProject;
  node.__gapProject = widget.value;
  if (widget.value !== NEW_PROJECT || before === NEW_PROJECT) return;
  reserve(node, "");
  clearProjectBoxes();
}

// The reserved name lives in the node's properties, so it survives a page reload.
const RESERVED = "gap_new_project";
const reserved = (node) => node.properties?.[RESERVED] || "";
function reserve(node, name) {
  node.properties = node.properties || {};
  if (name) node.properties[RESERVED] = name;
  else delete node.properties[RESERVED];
}

// The folder exists now: show it, unless something else was picked meanwhile.
function showCreated(node, widget) {
  const name = reserved(node);
  reserve(node, "");
  if (name && widget.value === NEW_PROJECT) choose(node, widget, name);
  node.__gapProject = widget.value;
}

async function refreshChoices() {
  const nodes = (app.graph?.nodes || []).filter((n) => n.comfyClass === NODE);
  if (!nodes.length) return;
  try {
    const resp = await api.fetchApi(`/object_info/${NODE}`, { cache: "no-store" });
    const spec = (await resp.json())?.[NODE]?.input?.optional?.project;
    const values = Array.isArray(spec?.[0]) ? spec[0] : spec?.[1]?.options;
    if (!Array.isArray(values)) return;
    for (const node of nodes) {
      const widget = find(node, "project");
      if (!widget) continue;
      setChoices(widget, values);
      if (values.includes(reserved(node))) showCreated(node, widget);
    }
  } catch (err) {
    console.error("[VideoClipMaker] could not refresh the project list:", err);
  }
}

let pending = null;
function schedule() {
  clearTimeout(pending);
  pending = setTimeout(refreshChoices, 400);
}

app.registerExtension({
  name: "Geekatplay.VideoClipMaker.ProjectChoice",

  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE) return;

    const onCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function (...args) {
      const result = onCreated?.apply(this, args);
      const node = this;
      const project = find(node, "project");
      if (!project) return result;
      node.__gapProject = project.value;
      const onPick = project.callback;
      project.callback = function (...rest) {
        const out = onPick?.apply(this, rest);
        picked(node, project);
        return out;
      };
      schedule();   // the list ComfyUI hands out dates from when the page was loaded

      project.beforeQueued = () => {
        if (project.value !== NEW_PROJECT) return;
        if (find(node, "run_mode")?.value === RUN_MODE_NEW) return;
        if (!reserved(node)) reserve(node, newFolderName(find(node, "project_name")?.value));
      };
      project.serializeValue = () =>
        (project.value === NEW_PROJECT && find(node, "run_mode")?.value !== RUN_MODE_NEW &&
          reserved(node)) || project.value;

      // A new name has always meant a new project, so typing one still does that.
      const name = find(node, "project_name");
      if (name) {
        const callback = name.callback;
        name.callback = function (value, ...rest) {
          const out = callback?.call(this, value, ...rest);
          const current = String(project.value).replace(/__\d{8}-\d{6}__[0-9a-f]{6}$/, "");
          if (safeName(value) !== current) {
            reserve(node, "");
            choose(node, project, NEW_PROJECT);
            picked(node, project);
          }
          return out;
        };
      }
      return result;
    };

    const onExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (message, ...rest) {
      const result = onExecuted?.call(this, message, ...rest);
      const project = find(this, "project");
      const text = [message?.text ?? ""].flat().join("");
      if (project && reserved(this) && text.includes(reserved(this))) showCreated(this, project);
      return result;
    };

    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function (info, ...rest) {
      const result = onConfigure?.call(this, info, ...rest);
      const mode = find(this, "run_mode");
      // Saved before "project" existed, when the folder followed from the song.
      if (mode && mode.value !== RUN_MODE_NEW) mode.value = RUN_MODE_PROJECT;
      const project = find(this, "project");
      if (project) {
        if (!project.value) project.value = NEW_PROJECT;
        setChoices(project, project.options?.values || []);
        this.__gapProject = project.value;
      }
      return result;
    };
  },

  setup() {
    api.addEventListener("execution_success", schedule);
    api.addEventListener("execution_error", schedule);
  },
});
