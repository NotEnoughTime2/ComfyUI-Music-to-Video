/*
 * ComfyUI-Music-to-Video  -  Geekatplay Studio, Vladimir Chopine
 *
 * The "project" list on "Save the run": start a new project or continue one.
 *
 * The all-in-one workflow queues several times for one project, so "new project"
 * can only hold for the first of those queues. Just before a queue is sent, it is
 * swapped for the name of the folder that queue will create. Every later queue,
 * and every further one of a batch, then carries that same name.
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
      if (widget) setChoices(widget, values);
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
      schedule();   // the list ComfyUI hands out dates from when the page was loaded

      project.beforeQueued = () => {
        if (project.value !== NEW_PROJECT) return;
        if (find(node, "run_mode")?.value === RUN_MODE_NEW) return;
        choose(node, project, newFolderName(find(node, "project_name")?.value));
      };

      // A new name has always meant a new project, so typing one still does that.
      const name = find(node, "project_name");
      if (name) {
        const callback = name.callback;
        name.callback = function (value, ...rest) {
          const out = callback?.call(this, value, ...rest);
          const current = String(project.value).replace(/__\d{8}-\d{6}__[0-9a-f]{6}$/, "");
          if (safeName(value) !== current) choose(node, project, NEW_PROJECT);
          return out;
        };
      }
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
      }
      return result;
    };
  },

  setup() {
    api.addEventListener("execution_success", schedule);
    api.addEventListener("execution_error", schedule);
  },
});
