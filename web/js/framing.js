/*
 * ComfyUI-Music-to-Video  -  Geekatplay Studio, Vladimir Chopine
 *
 * vary_shots on the prompt builder used to be an on/off switch and is now a list
 * of three. Older workflows still hold true / false in that place. ComfyUI resets
 * a value missing from the list to the first choice right after this hook, which
 * would turn a saved "same framing" into "vary", so they are translated here.
 */
import { app } from "../../../scripts/app.js";

const NAMES = { true: "vary camera per card", false: "same framing" };

app.registerExtension({
  name: "Geekatplay.VideoClipMaker.Framing",
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "StoryboardPromptGenerator") return;
    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function (...args) {
      const result = onConfigure?.apply(this, args);
      const widget = (this.widgets || []).find((w) => w.name === "vary_shots");
      if (typeof widget?.value === "boolean") widget.value = NAMES[widget.value];
      return result;
    };
  },
});
