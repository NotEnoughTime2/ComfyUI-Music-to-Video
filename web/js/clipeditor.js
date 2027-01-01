/*
 * ComfyUI-Music-to-Video  -  Geekatplay Studio, Vladimir Chopine
 *
 * The clip editor: a large window that opens from a clip in CLIP TABLE. It renders new
 * versions of that one clip, with other words and with pictures of the reference sheet if
 * wanted, and keeps every try. The clip in use stays until another one is chosen.
 *
 * "Render clip" queues StoryboardClipRedo with the models and settings of the MiniMax H3
 * render node. The window itself is in editorwindow.js.
 */
import { DIM, EditorWindow, NEW, button, make, open, redrawTable, renderAlone, viewURL,
} from "./editorwindow.js";
import { openCard } from "./cardeditor.js";

const SHARED = ["clip", "video_vae", "audio_vae", "width", "height", "fps", "steps",
  "sampler_name", "scheduler", "seamless_chain", "save_untrimmed", "singing_clips",
  "reference_clips", "reference_pictures"];
const MAX_PICTURES = 8;

export const openClip = (project, clip) => open(ClipEditor, project, clip);

// True when this link leads back to a step that makes the video plan. Those must not run
// again for one clip, and their pictures are on the reference sheet anyway.
function fromPipeline(link, output, seen = new Set()) {
  const node = Array.isArray(link) && !seen.has(link[0]) ? output[link[0]] : null;
  if (!node) return false;
  seen.add(link[0]);
  return ["AudioLyricsSegmenter", "StoryboardPromptGenerator", "StoryboardProjectSave"]
    .includes(node.class_type)
    || Object.values(node.inputs).some((value) => fromPipeline(value, output, seen));
}

const renderClip = (project, clip, end, reference) => renderAlone({
  kind: "clip", project, numbers: [clip], type: "StoryboardClipRedo",
  source: "MiniMaxSegmentsRender",
  inputsFrom: (given, output) => {
    const model = reference ? given.ref_model : given.model;
    if (!model) {
      throw new Error(reference ? "Connect the ref2va model to ref_model on the clip render node: "
        + "a clip with reference pictures needs it." : "The clip render node has no model.");
    }
    const inputs = { project, clip_number: clip + 1, end_on: end, model };
    for (const name of SHARED) if (name in given) inputs[name] = given[name];
    for (const name of ["singer_image", "place_image"]) {
      if (given[name] && !fromPipeline(given[name], output)) inputs[name] = given[name];
    }
    return inputs;
  },
});

class ClipEditor extends EditorWindow {
  kind = "clip";
  noun = "version";

  async saveWords() {
    const text = this.fields.get("words");
    if (this.state && text && text.value !== this.state.words) await this.send("words", text.value);
    await this.sending;
  }

  // Windows can't replace a video that the page still reads.
  async send(action, value) {
    if (action !== "keep") return super.send(action, value);
    const name = `clip_${String(this.number + 1).padStart(3, "0")}`;
    for (const video of document.querySelectorAll("video")) {
      if (video.src.includes(name) || this.box.contains(video)) {
        video.removeAttribute("src");
        video.load();
      }
    }
    try {
      await super.send(action, value);
    } catch (err) {
      redrawTable();
      this.redraw();
      throw err;
    }
  }

  show(number) {
    this.end = null;
    return super.show(number);
  }

  media(one) {
    const video = make("video");
    video.src = viewURL(one.video) || "";
    video.controls = true;
    video.loop = true;
    video.muted = true;
    video.preload = "metadata";
    return video;
  }

  // Versions often start and end on the same frames, so this shows the middle.
  small(one) {
    const video = this.media(one);
    video.controls = false;
    video.addEventListener("loadedmetadata", () => { video.currentTime = video.duration / 2; });
    return video;
  }

  draw() {
    const s = this.state, number = s.clip + 1;
    this.fields.clear();
    const lyric = s.lyric && s.lyric !== "(instrumental)" ? `   "${s.lyric}"` : "";
    const head = this.heading(`${s.time}${lyric}`);
    const videos = this.versions("This clip is not rendered yet. Queue the workflow for that; "
      + "it uses the words and pictures chosen here.");

    const notes = make("div", { color: NEW });
    const note = (text) => notes.appendChild(make("div", {}, text));
    if (s.changed.length) note(`The clip in use was made before card ${s.changed.join(" and ")} changed.`);
    if (s.promptNewer) note("The clip in use was rendered with an earlier motion prompt.");
    if (s.startsFromOld) {
      note(`Clip ${number - 1} was replaced after this clip was made, so the two may not join well. `
        + "Render this clip again if the cut jumps.");
    }
    if (s.action) {
      note(`The action for this clip in singing_clips replaces the description: "${s.action}". `
        + "Change it there.");
    }

    const words = this.field("words", `Motion prompt of clip ${number}`, s.words, "240px");
    this.pictures = make("div", { marginTop: "10px" });
    this.drawPictures();

    const cards = [number, number + 1].map((card) =>
      button(`Open card ${card}`, () => openCard(this.project, card - 1)));
    const foot = this.footer(
      () => renderClip(this.project, s.clip, this.endOn(), this.state.reference),
      "Renders this clip only, with a new seed. The clip in use stays.", ...cards);
    const after = make("div", { color: DIM }, "When you have chosen your clips, queue the workflow "
      + "once to join the whole video again. Finished clips are not rendered again.");

    this.box.replaceChildren(head, videos, this.strip(), notes, words, this.pictures, foot,
      after);
    this.progress();
  }

  ends() {
    const s = this.state, next = s.clip + 2;
    return [
      ...(s.nextStart ? [["next", `the frame clip ${next} starts from, so the cut still fits`]] : []),
      ["card", `card ${next}`],
      ...(s.reference ? [["free", "whatever the prompt leads to"]] : []),
    ];
  }

  // Without a next clip to fit, a reference clip ends as it does in a normal queue.
  endOn() {
    const ends = this.ends().map(([name]) => name);
    if (ends.includes(this.end)) return this.end;
    return ends[0] === "next" ? "next" : ends.at(-1);
  }

  // Saves the choice of pictures at once; the videos keep playing.
  choose(reference, pictures) {
    Object.assign(this.state, { reference, pictures });
    this.drawPictures();
    const number = this.number;
    this.sending = (this.sending || Promise.resolve()).then(() => this.run(async () => {
      if (this.number === number) await super.send("look", { reference, pictures });
    }));
  }

  drawPictures() {
    const s = this.state;
    const label = make("label", { display: "flex", gap: "8px", alignItems: "center",
      fontWeight: "600", cursor: "pointer" });
    const use = make("input");
    use.type = "checkbox";
    use.checked = s.reference;
    use.disabled = s.sings;
    use.addEventListener("change", () => this.choose(use.checked, s.pictures));
    label.append(use, s.sings ? "Uses reference pictures, because this clip sings"
      : "Use reference pictures");
    const parts = [label];

    if (s.reference) {
      parts.push(make("div", { color: DIM, margin: "4px 0 8px" }, s.sheet.length
        ? "Tick who and what has to stay the same: three to six pictures is a good number. With "
          + "none ticked, the clip render node chooses."
        : "This project has no reference sheet."));
      const sheet = make("div", { display: "flex", gap: "8px", flexWrap: "wrap" });
      for (const one of s.sheet) {
        const ticked = s.pictures.includes(one.number);
        const cell = make("label", { width: "150px", padding: "3px", borderRadius: "4px",
          background: "#151a21", fontSize: "12px", cursor: "pointer", boxSizing: "border-box",
          border: `2px solid ${ticked ? "#3f7fd0" : "#2b3340"}` });
        const img = make("img", { width: "100%", display: "block", borderRadius: "2px" });
        img.src = viewURL(one.picture) || "";
        img.alt = "";
        const tick = make("input", { margin: "4px 5px 0 0", verticalAlign: "middle" });
        tick.type = "checkbox";
        tick.checked = ticked;
        tick.disabled = !ticked && s.pictures.length >= MAX_PICTURES;
        tick.addEventListener("change", () => this.choose(true, tick.checked
          ? [...s.pictures, one.number].sort((a, b) => a - b)
          : s.pictures.filter((n) => n !== one.number)));
        cell.append(img, tick, `${one.number}. ${one.name}, ${one.view}`);
        sheet.appendChild(cell);
      }
      parts.push(sheet);
    }

    const row = make("label", { display: "flex", gap: "8px", alignItems: "center",
      marginTop: "10px", flexWrap: "wrap" }, "End on");
    const select = make("select", { font: "inherit", background: "#151a21", color: "#eef2f7",
      border: "1px solid #3a4556", borderRadius: "5px", padding: "6px" });
    for (const [name, text] of this.ends()) select.add(new Option(text, name));
    select.value = this.endOn();
    select.addEventListener("change", () => { this.end = select.value; });
    row.appendChild(select);
    if (this.shown.used) parts.push(row);
    this.pictures.replaceChildren(...parts);
  }
}
