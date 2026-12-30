/*
 * ComfyUI-Music-to-Video  -  Geekatplay Studio, Vladimir Chopine
 *
 * The rerun toggle on STOP 1 redoes everything that leads up to it. By itself that
 * node only draws the timeline; what a person wants again at a stop is what it shows:
 * the lyrics and the prompts. So while STOP 1 is paused with the toggle on, each queue
 * listens to the song again and gets a new llm_seed.
 *
 * Once approved the toggle does nothing, so what was read at the stop is what renders.
 */
import { app } from "../../../scripts/app.js";

const STOP = "SongTimelineReview";
const ANALYSE = "AudioLyricsSegmenter";
const PROMPTS = "StoryboardPromptGenerator";

const find = (node, name) => (node.widgets || []).find((w) => w.name === name);
const nodesOf = (type) => (app.graph?.nodes || []).filter((n) => n.comfyClass === type);
const ACTIVE = 0;

const redoing = () =>
  nodesOf(STOP).some((n) => (n.mode ?? ACTIVE) === ACTIVE &&
    find(n, "force_rerun")?.value && !find(n, "approve_timeline")?.value);

app.registerExtension({
  name: "Geekatplay.VideoClipMaker.RedoUpToStop1",

  beforeRegisterNodeDef(nodeType, nodeData) {
    if (![STOP, ANALYSE].includes(nodeData.name)) return;

    const onCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function (...args) {
      const result = onCreated?.apply(this, args);
      const toggle = find(this, "force_rerun");
      if (!toggle) return result;

      if (nodeData.name === ANALYSE) {
        // Only what is sent changes; the node's own toggle stays as it was set.
        toggle.serializeValue = () => Boolean(toggle.value) || redoing();
      } else {
        // The new seed is written into the box, so approving finds these same prompts.
        toggle.beforeQueued = () => {
          if (!redoing()) return;
          for (const node of nodesOf(PROMPTS)) {
            const seed = find(node, "llm_seed");
            if (seed) seed.value = 1 + Math.floor(Math.random() * 0xffffffff);
            node.setDirtyCanvas?.(true, true);
          }
        };
      }
      return result;
    };
  },
});
