/*
 * ComfyUI-Music-to-Video  -  Geekatplay Studio, Vladimir Chopine
 *
 * 'choose model' on the prompt builder: lists the models a local server has
 * (Unsloth Studio, Ollama...) and the folders the node can load itself, so
 * nobody has to type a model name. llm_model stays an ordinary text field, so
 * saved workflows keep loading and any name can still be typed.
 */
// Served from /extensions/<pack>/js/, so ComfyUI's own scripts are three levels up.
import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

const NODE = "StoryboardPromptGenerator";
const LABEL = "choose model...";

const widgetOf = (node, name) => (node.widgets || []).find((w) => w.name === name);

function setWidget(node, name, value) {
  const widget = widgetOf(node, name);
  if (!widget) return;
  widget.value = value;
  widget.callback?.(value, app.canvas, node);
}

function choose(node, model, writerPrefix) {
  // The choices come from the node itself, so a reworded one still matches.
  const values = widgetOf(node, "prompt_writer")?.options?.values || [];
  const writer = values.find((v) => String(v).startsWith(writerPrefix));
  if (writer) setWidget(node, "prompt_writer", writer);
  setWidget(node, "llm_model", model);
  app.graph?.setDirtyCanvas?.(true, true);
}

function menuItems(node, found) {
  const items = [{ content: `Model server - ${found.server}`, disabled: true }];
  for (const model of found.models) {
    items.push({
      content: `${model.id}${model.loaded ? "  (loaded)" : ""}`,
      callback: () => choose(node, model.id, "model server"),
    });
  }
  if (!found.models.length) {
    items.push({ content: found.error || "No chat models on this server.", disabled: true });
  }
  items.push(null, { content: "Loaded by this node, full precision", disabled: true });
  for (const model of found.local) {
    items.push({
      content: `${model.id}  (${model.gb} GB)`,
      callback: () => choose(node, model.id, "local LLM"),
    });
  }
  if (!found.local.length) {
    items.push({ content: "None in models/LLM or the Hugging Face cache.", disabled: true });
  }
  // Model names and server messages are outside text, and some frontend versions
  // render menu entries as HTML.
  const plain = (text) => text.replace(/</g, "\u2039").replace(/>/g, "\u203a");
  return items.map((item) => item && { ...item, content: plain(item.content) });
}

app.registerExtension({
  name: "Geekatplay.VideoClipMaker.ModelPicker",

  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE) return;

    const onCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const result = onCreated?.apply(this, arguments);
      const node = this;
      const button = this.addWidget("button", "choose_model", null, async (...args) => {
        const event = args.find((a) => a instanceof Event) || app.canvas?.last_mouse_event;
        button.label = "looking for models...";
        app.graph?.setDirtyCanvas?.(true, true);
        let found;
        try {
          const server = widgetOf(node, "llm_server")?.value || "";
          const reply = await api.fetchApi(
            `/music_video/llm_models?server=${encodeURIComponent(server)}`);
          if (!reply.ok) throw new Error(`ComfyUI answered ${reply.status}`);
          found = await reply.json();
        } catch (error) {
          found = { server: "", models: [], local: [], error: String(error) };
        }
        button.label = LABEL;
        app.graph?.setDirtyCanvas?.(true, true);
        new LiteGraph.ContextMenu(menuItems(node, found), { event, title: "Prompt model" });
      });
      button.label = LABEL;
      // No value worth saving, and a serialising button would shift the others.
      button.serialize = false;
      button.serializeValue = () => undefined;
      button.options = button.options || {};
      button.options.serialize = false;
      return result;
    };
  },
});
