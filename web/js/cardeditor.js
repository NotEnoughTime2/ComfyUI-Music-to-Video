/*
 * ComfyUI-Music-to-Video  -  Geekatplay Studio, Vladimir Chopine
 *
 * The card editor: a large window that opens when a card in CLIP TABLE is clicked.
 * It shows the picture and the words it is rendered from, renders new pictures of that
 * one card, and keeps every try. The motion prompts of the clips beside the card can be
 * changed there too; they are used when those clips are rendered.
 *
 * "Render card" queues StoryboardCardRedo with the models and settings of RENDER ALL CARDS.
 * It never starts a video. The window itself is in editorwindow.js.
 */
import { DIM, EditorWindow, NEW, button, make, open, renderAlone, viewURL } from "./editorwindow.js";
import { openClip } from "./clipeditor.js";

// Settings the new picture shares with the deck. The rest is read from the project.
const SHARED = ["model", "clip", "vae", "steps", "cfg", "sampler_name", "scheduler", "seed",
  "negative_prompt", "reference_strength"];

export const openCard = (project, card) => open(CardEditor, project, card);

export const renderCards = (project, cards, words = "") => renderAlone({
  kind: "card", project, numbers: cards, type: "StoryboardCardRedo",
  source: "StoryboardCardsRender", front: true,
  inputsFrom: (given) => ({
    project, cards: cards.map((c) => c + 1).join(", "), words,
    use_references: Array.isArray(given.reference_images),
    ...Object.fromEntries(SHARED.filter((name) => name in given).map((name) => [name, given[name]])),
  }),
});

class CardEditor extends EditorWindow {
  kind = "card";
  noun = "picture";

  async saveWords() {
    if (!this.state) return;
    const { words, clips } = this.state;
    const text = this.fields.get("words");
    if (text && text.value !== words) await this.send("words", text.value);
    for (const clip of clips) {
      const box = this.fields.get(clip.number);
      if (box && box.value !== clip.prompt) {
        await this.send("motion", { clip: clip.number, words: box.value });
      }
    }
  }

  media(one, title) {
    const img = make("img");
    img.src = viewURL(one.picture) || "";
    img.alt = title;
    return img;
  }

  small(one) { return this.media(one, ""); }

  draw() {
    const s = this.state;
    this.fields.clear();
    const head = this.heading(s.reference ? `built on the reference "${s.reference}"` : "");
    const pictures = this.versions("This card has no picture yet. Queue the workflow to render "
      + "the deck first.");
    const words = this.field("words", "Prompt for the next picture of this card", s.words, "170px");

    const tick = make("label", { display: this.shown.used ? "flex" : "none", gap: "6px",
      alignItems: "center", cursor: "pointer", color: DIM });
    const box = make("input");
    box.type = "checkbox";
    box.checked = s.redo;
    box.addEventListener("change", () => this.change("redo", box.checked));
    tick.append(box, "redo this card with the others that are ticked");

    const foot = this.footer(
      () => renderCards(this.project, [s.card], this.fields.get("words").value),
      "Renders this card only, with a new seed. The picture in use stays.", tick);

    const clips = make("div", { borderTop: "1px solid #2b3340", marginTop: "8px",
      paddingTop: "10px", display: "flex", gap: "16px", flexWrap: "wrap" });
    for (const clip of s.clips) clips.appendChild(this.clip(clip));

    this.box.replaceChildren(head, pictures, this.strip(), words, foot, clips);
    this.progress();
  }

  // One of the clips that start or end with this card.
  clip(clip) {
    const row = make("div", { flex: "1 1 420px", minWidth: "0" });
    row.appendChild(make("div", { color: "#8fb6ff" }, `Clip ${clip.number} `
      + `${clip.role === "starts" ? "starts" : "ends"} with this card   ${clip.time}`
      + (clip.rendered ? "   (rendered)" : "")));
    if (clip.changed) {
      row.appendChild(make("div", { color: NEW },
        "This clip was made before the card changed. It stays as it is."));
    }
    if (clip.lyric && clip.lyric !== "(instrumental)") {
      row.appendChild(make("div", {}, `Lyric: ${clip.lyric}`));
    }
    if (!clip.written) return row;

    row.appendChild(this.field(clip.number, `Motion prompt of clip ${clip.number}`, clip.prompt,
      "260px"));
    if (clip.action) {
      row.appendChild(make("div", { color: NEW }, "The action for this clip in singing_clips "
        + `replaces the description here: "${clip.action}". Change it there.`));
    }
    if (clip.promptNewer) {
      row.appendChild(make("div", { color: NEW },
        "This clip was rendered with an earlier motion prompt. It stays as it is."));
    }
    row.appendChild(make("div", { color: DIM, margin: "2px 0 8px" }, "Used when the clip is "
      + "rendered. A queue that is already running keeps the words it started with."));
    const buttons = make("div", { display: "flex", gap: "10px", flexWrap: "wrap" });
    buttons.append(
      button(`Clip ${clip.number} as first written`,
        () => { this.fields.get(clip.number).value = clip.written; }),
      button(`Open clip ${clip.number}`, () => openClip(this.project, clip.number - 1)));
    row.appendChild(buttons);
    return row;
  }
}
