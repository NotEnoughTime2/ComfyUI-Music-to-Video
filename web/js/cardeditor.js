/*
 * ComfyUI-Music-to-Video  -  Geekatplay Studio, Vladimir Chopine
 *
 * The card editor: a large window that opens when a card in CLIP TABLE is clicked.
 * It shows the picture and the words it is rendered from, renders new pictures of that
 * one card, and keeps every try. The motion prompts of the clips beside the card can be
 * changed there too; they are used when those clips are rendered.
 *
 * "Render card" queues StoryboardCardRedo with the models and settings of RENDER ALL CARDS.
 * The model and the reference pictures can be chosen for one card, next to the button.
 * It never starts a video. The window itself is in editorwindow.js.
 */
import { DIM, EditorWindow, NEW, button, make, open, renderAlone, viewURL } from "./editorwindow.js";
import { openClip } from "./clipeditor.js";
import { nodesOf, valueOf } from "./project.js";

// Settings the new picture shares with the deck. The rest is read from the project.
const SHARED = ["model", "clip", "vae", "steps", "cfg", "sampler_name", "scheduler", "seed",
  "negative_prompt", "reference_strength", "card_model", "h3_image_model",
  "h3_image_text_encoder", "h3_image_vae", "h3_image_megapixels"];
const H3_IMAGE = "MiniMax H3 Image";
const MAX_PICTURES = 16;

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
    await this.sending;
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

  // What the next picture is rendered with: chosen here, or else on RENDER ALL CARDS.
  model() {
    return this.state.model || valueOf(nodesOf("StoryboardCardsRender")[0], "card_model")
      || this.state.models[0];
  }

  // Saves the choice at once. Words that were typed stay in their boxes.
  choose(model, pictures) {
    Object.assign(this.state, { model, pictures });
    this.drawModel();
    const number = this.number;
    this.sending = (this.sending || Promise.resolve()).then(() => this.run(async () => {
      if (this.number === number) await this.send("look", { model, pictures });
    }));
  }

  drawModel() {
    const s = this.state, h3 = this.model() === H3_IMAGE;
    const label = make("label", { display: "flex", gap: "8px", alignItems: "center" }, "Render with");
    const select = make("select", { font: "inherit", background: "#151a21", color: "#eef2f7",
      border: "1px solid #3a4556", borderRadius: "5px", padding: "6px" });
    for (const name of s.models) select.add(new Option(name, name));
    select.value = this.model();
    select.addEventListener("change", () => {
      this.choose(select.value, s.pictures);
      this.modelBox.querySelector("select").focus();
    });
    label.appendChild(select);
    const gets = s.pictures.length ? `${s.pictures.length} ticked reference `
      + `picture${s.pictures.length > 1 ? "s" : ""}` : s.automatic.join(", ") || "no pictures";
    this.modelBox.replaceChildren(label, make("div", { color: DIM }, h3 ? `Gets: ${gets}.`
      : s.reference ? `Painted over the reference "${s.reference}".` : ""));
    this.pictures.replaceChildren(...(h3 ? [
      make("div", { fontWeight: "600", marginTop: "10px" }, "Reference pictures"),
      make("div", { color: DIM, margin: "4px 0 8px" }, s.sheet.length
        ? "Tick who and what has to look the same. With none ticked, the card gets the main picture "
          + "of its own reference and of every person and object named in its prompt."
        : "This project has no reference sheet."),
      this.sheet(MAX_PICTURES, (pictures) => this.choose(this.model(), pictures))] : []));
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
    const head = this.heading(s.reference ? `reference: ${s.reference}` : "");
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

    this.modelBox = make("div", { display: this.shown.used ? "flex" : "none", gap: "10px",
      alignItems: "center", flexWrap: "wrap", marginBottom: "10px" });
    this.pictures = make("div", { display: this.shown.used ? "block" : "none" });
    this.drawModel();
    foot.prepend(this.modelBox);

    const clips = make("div", { borderTop: "1px solid #2b3340", marginTop: "8px",
      paddingTop: "10px", display: "flex", gap: "16px", flexWrap: "wrap" });
    for (const clip of s.clips) clips.appendChild(this.clip(clip));

    this.box.replaceChildren(head, pictures, this.strip(), words, this.pictures, foot, clips);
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
