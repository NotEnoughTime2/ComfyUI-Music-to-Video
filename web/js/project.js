/*
 * ComfyUI-Music-to-Video  -  Geekatplay Studio, Vladimir Chopine
 *
 * Which project the open workflow works on. Shared by the panels that show a saved
 * project without a queue.
 */
import { app } from "../../../scripts/app.js";

const NEW_PROJECT = "<< new project >>";
const PICKERS = { StoryboardProjectSave: "project", StoryboardProjectLoad: "run" };

export const nodesOf = (type) => (app.graph?.nodes || []).filter((n) => n.comfyClass === type);
export const valueOf = (node, name) => (node?.widgets || []).find((w) => w.name === name)?.value;

// "" is a new project; null means that every queue makes its own, so none can be named.
export function chosenProject() {
  const [save] = nodesOf("StoryboardProjectSave");
  if (save) {
    if (valueOf(save, "run_mode") === "new run every queue") return null;
    const project = valueOf(save, "project");
    // A new project's name is reserved at its first queue, see projectchoice.js.
    return project === NEW_PROJECT ? save.properties?.gap_new_project || "" : project || "";
  }
  return valueOf(nodesOf("StoryboardProjectLoad")[0], "run") || "";
}

// Runs `then` after someone changes this box of the node.
export function onChange(node, name, then) {
  const widget = (node.widgets || []).find((w) => w.name === name);
  if (!widget) return;
  const callback = widget.callback;
  widget.callback = function (...args) {
    const result = callback?.apply(this, args);
    then();
    return result;
  };
}

export const onProjectPicked = (node, then) => onChange(node, PICKERS[node.comfyClass], then);
