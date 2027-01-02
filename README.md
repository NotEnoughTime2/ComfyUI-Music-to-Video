<div align="center">

# ComfyUI-Music-to-Video

### Geekatplay Studio &mdash; Vladimir Chopine

**Turn a song into an AI music video, inside ComfyUI**

</div>

---

## Thank you for your support!

If this node pack is useful to you, please **give the project a star on GitHub** &mdash;
it genuinely helps other people find it.

[**Star on GitHub**](https://github.com/GeekatplayStudio/ComfyUI-Music-to-Video)

And please subscribe on YouTube for tutorials, breakdowns and new tools:

| Channel | |
| :--- | :--- |
| [**youtube.com/@geekatplay**](https://www.youtube.com/@geekatplay) | English |
| [**youtube.com/@geekatplay-ru**](https://www.youtube.com/@geekatplay-ru) | Russian |
| [**youtube.com/@v-code-studio**](https://www.youtube.com/@v-code-studio) | **V-Code Studio** &mdash; my new channel |

---

## What's changed in this fork

This is a fork of [GeekatplayStudio/ComfyUI-Music-to-Video](https://github.com/GeekatplayStudio/ComfyUI-Music-to-Video),
adapted to run on AMD GPUs with ROCm.

- **[ROCm](#amd-rocm):** the CUDA packages moved to `requirements-cuda.txt`, and
  `install.bat` skips them when torch is not an NVIDIA build.
- **[Resume](#re-queueing-continues-where-you-left-off):** the song analysis, prompts,
  references and cards are saved to disk and reused when you queue again.
- **MiniMax H3 Turbo:** `music_video_ALL_IN_ONE_MINIMAX.json` uses the 8-step Turbo LoRA,
  and `part3_cards_to_video_minimax_turbo.json` is new.
  `util_merge_h3_turbo_lora.json` saves H3 with the LoRA inside it, which frees about 38 GB
  of GPU memory when ComfyUI runs with `--highvram`. `util_merge_h3_ref2va_turbo_lora.json`
  does the same for the ref2va model.
- **[H3 loads once](#7-video--resumable-memory-safe-batches):** with `--cache-none`, MiniMax H3
  renders the whole song in one queue, and models a queue does not use are no longer loaded.
  Jobs waiting in the queue no longer hold two copies of H3 while one job follows another.
- **[Cuts stay on the song](#8-final-cut):** every clip fills exactly its part of the song.
  Before, H3 clips came out 1-3 frames short and a 172 s song ended 3.8 s early.
- **[Spare footage](#7-video--resumable-memory-safe-batches):** every H3 clip is also saved
  untrimmed, so you can move a cut by hand.
- **[Singing clips](#singing-clips-minimax-h3):** choose clips where the singer sings on camera.
  They render with H3's ref2va model, lip-synced to the song and with the pictures you choose from
  the reference sheet, so the singer and the stage stay the same.
- **[Prompts from a model server](#model-server):** a larger LLM running in Unsloth Studio
  or Ollama can write the prompts. Pick it with the **choose model** button.
- **[Audio models in ComfyUI's folders](#where-the-audio-models-live):** Whisper, the genre model
  and the vocal separator are looked for in ComfyUI's `models` folder first.
- **Framing that follows the song:** a third choice for `vary_shots` on the prompt node.
- **Named text boxes:** each large text box shows its name above it, also once you have typed in it.
- **[MiniMax's prompt format for H3](#prompts-for-minimax-h3):** motion prompts for MiniMax H3
  follow MiniMax's prompt guide and its camera terms. LTX prompts are unchanged.
- **Camera position in every card:** the LLM now says where the camera and the person are, so
  fewer cards show the person on the wrong side of a window.
- **[A second look at the cards](#a-second-look-at-the-cards):** the LLM reads its finished cards
  again, beside their neighbours, and corrects the ones that contradict themselves.
- **[The same person in every card](#what-the-people-look-like):** the LLM describes each person
  once, down to the eyes and ears, and those words go into every card and the reference sheet, with
  a short form in the MiniMax H3 prompts. You can change them at STOP 1 without rewriting the shots.
- **Your own instructions:** the new `llm_instructions` box, and the other text boxes on the
  prompt node, now reach the LLM.

**Unsloth API:** the node talks to Unsloth Studio on your own computer, at
`http://127.0.0.1:8888` by default. If yours uses another port, change `llm_server` on the
node. The [Unsloth API guide](https://unsloth.ai/docs/basics/api) covers creating a key, and
[Model server](#model-server) covers where to save it.

To install this fork, clone it instead of the original. ComfyUI Manager may install the original.

```bash
git clone https://github.com/NotEnoughTime2/ComfyUI-Music-to-Video.git
```

---

## What it does

Give it a song. It transcribes the lyrics, maps them to a timeline **cut on the beat**,
works out who and where the song is about, renders reference sheets so the cast and the
world stay consistent, renders a storyboard card for every cut, animates each pair of
cards with **LTX 2.5 or MiniMax H3**, and joins everything back together with your
original soundtrack.

**Every creative decision is derived from your song.** The subject, the setting, the
mood, the palette, the camera movement and the pacing all come from the lyrics and the
music analysis. Nothing is templated in &mdash; the fields where you *can* type your own
direction are optional overrides, and they ship empty.

```
song ──► lyrics + beat-aware timeline ──► reference sheets ──► storyboard cards ──► LTX 2.5 clips ──► final video
              ⏸ STOP 1                                            ⏸ STOP 2
```

---

## Quick start

1. **Install** (see below), then restart ComfyUI.
2. Open **`example_workflows/music_video_ALL_IN_ONE.json`**.
3. Load your song in the **Your song** node and press **Queue**.
4. Read the panels &mdash; timeline, full lyrics, references, every card prompt. Adjust
   `style_preset` / `prompt_approach` / clip timings if you want. Nothing has been
   written yet and no model has loaded.
5. Flip **`approve_timeline`** &rarr; Queue. References and **all cards** render.
6. Flip **`approve_cards`** &rarr; Queue. Video renders in memory-safe batches of four
   clips by default. Queue again until the status reports that every clip is present;
   completed clips are skipped and the final cut is rebuilt from the available clips.

Two stops, followed by as many video batches as the song needs. Finished work stays on
disk, so each video queue continues where the previous one ended. You can also set
ComfyUI's Queue batch count to the number reported by the status panel and queue once.

---

> **Clip or segment?** A *clip* is one piece of the song and the video rendered for it. Node
> class names, the run's `segments/` folder and saved workflow files still say `segment`
> inside, so older workflows keep working. ComfyUI shows the boxes with the names used here:
> `clips_per_queue` is `segments_per_queue` in a workflow file, `clip_durations` is
> `segment_durations`, `max_clips` is `max_segments`. An older ComfyUI may still show the
> `segment` names.

---

## Workflows Included (`example_workflows/`)

Two axes: where the **song** comes from (a file you load, or MiniMax Music 3
generating one from a caption), and which **video** backend renders the clips.

### All-In-One Workflows
| Workflow File | Song source | Video | Best For |
| :--- | :--- | :--- | :--- |
| **`music_video_ALL_IN_ONE.json`** | audio file | LTX 2.5 | **Start here.** Everything in one graph: two stops, then resumable video batches. |
| **`music_video_ALL_IN_ONE_LTX.json`** | audio file | LTX 2.5 | The LTX-named copy of the flagship, for keeping an LTX-only set together. |
| **`music_video_ALL_IN_ONE_MINIMAX.json`** | audio file | **MiniMax H3** | Same pipeline, clips rendered by MiniMax H3 instead of LTX. |
| **`music_video_MINIMAX_AUDIO_TO_LTX_VIDEO.json`** | MiniMax Music 3 | LTX 2.5 | Generating custom music *and* video from prompts, rendered by LTX. |
| **`music_video_MINIMAX_AUDIO_TO_MINIMAX_VIDEO.json`** | MiniMax Music 3 | **MiniMax H3** | End-to-end MiniMax: caption in, song and video out. |

### Modular Step Workflows (Parts 1, 2, 3)
| Workflow File | Backend | Description |
| :--- | :--- | :--- |
| **`part1_song_to_timeline.json`** | audio file | Step 1 &mdash; load song, audio analysis, lyrics, timeline, subject mode, card prompts. |
| **`part1_song_to_timeline_ltx.json`** | audio file | Step 1, LTX-named copy. |
| **`part1_song_to_timeline_minimax.json`** | MiniMax Music 3 | Step 1 &mdash; type caption & lyrics, generate the song, then analyse and plan it. |
| **`part2_storyboard_cards.json`** | image model | Step 2 &mdash; turnaround reference sheets and keyframe cards. |
| **`part2_storyboard_cards_ltx.json`** | image model | Step 2, LTX-named copy. |
| **`part2_storyboard_cards_minimax.json`** | image model | Step 2, MiniMax-named copy. |
| **`part3_cards_to_video.json`** | LTX 2.5 | Step 3 &mdash; card deck assembly, video clips, audio stitching. |
| **`part3_cards_to_video_ltx.json`** | LTX 2.5 | Step 3, LTX-named copy. |
| **`part3_cards_to_video_minimax.json`** | **MiniMax H3** | Step 3 rendered by MiniMax H3. |

> **Note on the two video backends.** Part 2 is backend-agnostic &mdash; it renders cards
> with the image model, so the `_ltx` and `_minimax` copies of Part 2 are the same graph
> and exist so each set is complete. Part 3 and the All-In-One files differ for real:
> the LTX files use `LTXSegmentsRender`, the MiniMax files use `MiniMaxSegmentsRender`,
> each wired to its own transformer, text encoder and VAEs.

| | LTX 2.5 | MiniMax H3 |
| :--- | :--- | :--- |
| Render node | `LTXSegmentsRender` | `MiniMaxSegmentsRender` |
| Transformer | `ltx-2.5-22b-distilled-transformer-*` | `minimax_h3_fl2va_*` |
| Text encoder | Gemma 3 12B (`type: ltxv`) | Qwen3-VL 32B (`type: minimax`) |
| VAEs | `ltx-2.5-video-vae`, `ltx-2.5-audio-vae` | `minimax_h3_video_vae`, `minimax_h3_audio_vae` |
| Guidance | Dual-CFG, positive + negative | Guidance-free &mdash; **no negative prompt** |
| Clip length | frames&nbsp;&minus;&nbsp;1 divisible by 8 (&plusmn;0.17s at 24 fps) | 5&nbsp;+&nbsp;17k frames, rounded up and trimmed to its part of the song before saving |

Both render up to `clips_per_queue` clips per execution, save each clip into the run as
it finishes, and skip completed clips on the next queue. LTX defaults to 4, which keeps peak
memory bounded for long songs. MiniMax H3 defaults to 0 (automatic): the whole song in one
queue with ComfyUI's `--cache-none`, otherwise 4. Set ComfyUI's Queue batch count from the status panel to
run the remaining batches without manually pressing Queue each time.

### Standalone
| Workflow File | Description |
| :--- | :--- |
| **`audio_minimax_music_3.json`** | Text-to-Music with MiniMax Music 3 on its own &mdash; caption & lyrics in, song out. No storyboard or video. |

---

## Installation

### Option A &mdash; ComfyUI Manager
Search for **"Geekatplay VideoClipMaker"** and click Install.

### Option B &mdash; Manual
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/GeekatplayStudio/ComfyUI-Music-to-Video.git
```
Then install the dependencies:

- **Windows portable ComfyUI** &mdash; double-click `install.bat` (finds the embedded Python).
- **Linux / macOS** &mdash; `bash install.sh` with your ComfyUI Python active.
- **Manually** &mdash; `pip install -r requirements.txt` in your ComfyUI environment.

Restart ComfyUI. The nodes appear under **Geekatplay/VideoClipMaker**.

### AMD (ROCm)

- `install.bat` skips the CUDA packages when torch is not an NVIDIA build. If it picks the
  wrong Python, pass yours: `install.bat D:\path\to\python.exe`.
- Lyric transcription runs on the CPU, because `faster-whisper` has no ROCm support. Vocal
  separation, the genre model, the prompt writer and all rendering use the GPU.

### Re-queueing continues where you left off

The song analysis, the LLM-written prompts, the reference sheets and every card are saved in
`output/storyboard_projects/_resume_cache` and reused when nothing that decides them changed.
This also works after a restart and with ComfyUI's `--cache-none`. Two things to know:

- Keep the seed of the card node on **fixed**. On *increment* every queue asks for new cards.
- **REGENERATE everything up to this stop** on STOP 1 transcribes the song again and writes new
  prompts under a new `llm_seed`, on every queue while STOP 1 is paused. It has no effect once
  you approve, so what you read is what renders.
- **RERUN this step** on a node ignores its saved result. Deleting the folder resets everything.

### Where the audio models live

Each model is looked for in ComfyUI's `models` folder, then in the Hugging Face cache, and
downloaded into the `models` folder only when neither has it. The log names the folder used.
A copy found on disk is loaded without going online.

| Model | Folder |
| :--- | :--- |
| Whisper for `faster-whisper` | `models/stt/whisper/faster-whisper-large-v3/` (`model.bin`, `config.json`, `tokenizer.json`, `vocabulary.json`) |
| Whisper for `openai-whisper` | `models/stt/whisper/large-v3.pt` |
| Whisper for transformers | `models/stt/whisper/whisper-large-v3/` |
| Genre model | `models/audio_classification/music_genres_classification/` |
| Vocal separator | `models/demucs/HTDemucs/` |

The three Whisper formats are not interchangeable. If the folder only has the wrong one for the
installed backend, the log says so before downloading. To keep these models elsewhere, add
`stt`, `audio_classification` or `demucs` to ComfyUI's `extra_model_paths.yaml`. `stt` is the
folder that contains `whisper`.

### Requirements

| | |
| :--- | :--- |
| **ComfyUI** | v0.30+ (core `LoadAudio`, `ResolutionSelector`, `PreviewAny`, `PreviewImage`) |
| **ffmpeg + ffprobe** | **required** &mdash; on PATH. Joins clips, muxes your song, measures songs given by path. |
| **librosa** | installed by the installer. Drives tempo/key/energy analysis and beat detection. Without it the pipeline still runs, minus music-based styling and beat-cutting. |
| **Lyric transcription** | optional. Uses the first backend found: `faster-whisper`, `openai-whisper`, then **transformers** (already shipped with ComfyUI) &mdash; so it usually works with no extra install. With none, set `whisper_mode` to `none` and paste lyrics into `custom_lyrics`. |
| **Image model** | any. The workflows ship wired for **Z-Image Turbo** (UNet + Qwen3-4B text encoder + 16-channel VAE) at 8 steps / cfg 1.0. |
| **Video model** | **LTX 2.5** (distilled transformer, Gemma 3 text encoder, video + audio VAE) **or MiniMax H3** (`minimax_h3_fl2va_*`, Qwen3-VL text encoder, video + audio VAE). Pick the matching workflow; both render the song in resumable, memory-safe batches. |
| **LLM prompt writer** | optional. Set `prompt_writer` to **local LLM** and the card and motion prompts are written by a small instruct model that has read the song, instead of by the keyword tables. Needs `transformers` + `accelerate` (both ship with ComfyUI) and an instruct checkpoint in `ComfyUI/models/LLM` or named as a HF repo id. Falls back to the tables if it cannot load, so it is never required. For a bigger model, use the **model server** writer with Unsloth Studio or Ollama. |

---

## The workflows

| File | Use it for |
| :--- | :--- |
| **`music_video_ALL_IN_ONE.json`** | **Start here.** Everything in one graph: two stops, then resumable video batches. |
| `part1_song_to_timeline.json` | Plan only &mdash; song &rarr; lyrics &rarr; timeline &rarr; prompts &rarr; saved project. No GPU model loads, so it's fast to iterate on. |
| `part2_storyboard_cards.json` | Render references and cards for a saved project. |
| `part3_cards_to_video.json` | Render video clips and the final cut for a saved project. |

The three parts read and write the same run folder, so you can mix them: plan in Part 1,
render cards in Part 2, come back tomorrow and render video in Part 3.

---

## How it works

### 1. Song &rarr; timeline, cut on the beat

`AudioLyricsSegmenter` measures the song, transcribes the lyrics with timestamps, and
splits the track into clips of **5&ndash;10 seconds**, placing every word in the clip
it is sung in. It also analyses tempo, key, energy, brightness and percussiveness.

Clip boundaries are then **moved onto detected beats** wherever that keeps both
neighbours inside the 5&ndash;10s rule. Because each clip has exactly the length planned here, **every cut in the finished video lands on a beat of the song.** The video model
cannot hear your track &mdash; this is where the sense of rhythm actually comes from.

**N clips &rarr; N+1 cards.** A 3-minute song at 6s per clip gives 30 clips and 31
cards.

### 2. Stop 1 &mdash; review the plan

`SongTimelineReview` prints the whole mapping and holds the workflow there. You can:

- retime clips &mdash; type per-clip seconds into `clip_durations` (values are
  clamped to 5&ndash;10s and the timeline is rebuilt to span the song exactly)
- pick a **`style_preset`** &mdash; *Auto (match the music)* listens to the track and picks
  the look and palette from how it sounds, or force Photorealistic, Pencil drawing,
  Oil painting, Rococo, Abstract, Anime, Comic book, Film noir, Claymation, Action
  blockbuster&hellip;
- add a **`style_description`** in your own words &mdash; merged into every prompt

### 3. Prompts, derived from the song and music theme

`StoryboardPromptGenerator` builds every card prompt, every motion prompt, and the
reference plan dynamically driven by music analysis (tempo, energy, percussive beat grid, brightness, mode) and lyrics.

Before any prompt is written, the generator composes a **story**: one reading of
the song as a journey through several locations, with a light arc that travels
across the whole video (a minor-key song moves from deep night toward first
light; a major-key one burns from morning down to dusk) and a concrete action
per clip that advances the arc &mdash; opening, journey, rising, peak, turn,
resolution &mdash; mapped from each clip's detected musical section. Every card
is then a *different scene from that story*, the scene references are the
story's actual locations, and the review sheet opens with the full synopsis so
you can read the story before rendering a single image. The telling is seeded:
the same song and the same `llm_seed` retell the same story; change `llm_seed`
to get a different one.

> **Prompts are frozen into the run.** Parts 2 and 3 read the `prompt_list`
> stored in the run's `project.json`, written when Part 1 saved. After changing
> prompt settings (or updating this pack), re-run Part 1 so a new run carries
> the new prompts &mdash; re-queueing Part 2 alone renders the old ones.

**`prompt_writer`** chooses who actually writes them:

| Writer | What you get |
| :--- | :--- |
| **local LLM** *(what the shipped workflows use)* | A small instruct model reads the whole song **once** &mdash; lyrics, timeline, and the measured audio analysis including tempo, key, energy, percussive ratio, arousal/valence and the genre's implied visual world &mdash; then decides a **visual style from how the song sounds** (a cinematography school, film stock or art movement), who it is about, where it happens and what recurs, and writes every card and motion prompt against that one reading. Imagery comes from *this* song rather than from a list, the style reaches every card so the deck reads as one film, and the framing is varied deliberately from card to card. |
| **model server** | The same job, done by a model running in **Unsloth Studio**, **Ollama** or another OpenAI-style server. Use this for models too large to load at full precision, such as a quantised 35B. See [Model server](#model-server) below. |
| **rule tables** | Instant, offline, nothing to download, and the automatic fallback if the model cannot load. Imagery is matched from built-in keyword lists, but the music still drives the genre world, the wardrobe, the light arc and the story beats. Reliable; less specific to an unusual song than the LLM. |

Press **choose model** at the bottom of the node to pick from the models your server
has and the folders this node can load itself. Picking one also sets `prompt_writer`.

The local LLM writer needs an instruct checkpoint: put a folder under `ComfyUI/models/LLM`
or type a Hugging Face repo id into `llm_model`. A local folder always wins, so an
offline install never reaches for the network.

**If you already run LTX 2.5 you do not need a new download.** LTX ships
**Gemma 3 12B Instruct**, which is a full instruct model with a chat template &mdash;
point `llm_model` at `Lightricks/gemma-3-12b-it-qat-q4_0-unquantized` and the writer
uses the weights already in your Hugging Face cache. Qwen-VL checkpoints kept for
captioning work the same way. Otherwise about 4B is plenty and downloads quickly
(`Qwen/Qwen3-4B-Instruct-2507` is the default). Anything larger than your card
holds is split across GPU and system RAM automatically rather than failing.

`llm_seed` makes a run reproducible &mdash; same song and seed give the same
storyboard, a new seed gives a different reading of the same song.

It runs in Part 1, before any renderer loads, and unloads itself when it is done.
Budget roughly a minute per eight clips. **If the model cannot be loaded, or
replies with something unusable, the node says so in the log and falls back to the
rule tables** &mdash; the fallback is whole-deck on purpose, because mixing model prose
and table prose in one storyboard reads worse than either on its own.

**Where the camera is.** The model opens every card prompt by saying where the camera is, what
it looks through and where the person is, because the image model guesses whatever is left out.
Projects that already have prompts keep them. To write new ones, turn on *RERUN this step* or
change `llm_seed`.

#### A second look at the cards

When all cards are written, the model reads them once more, six at a time and with the cards on
either side. It asks three things: is there one camera position, can everything in the text be seen
from there, and do clothes, seats and the direction of travel agree with the cards around it? Only
cards that fail are corrected. This takes one more model call per six cards, and a second one if the
answer is unusable.

The card sheet lists each correction under SECOND LOOK while STOP 1 is paused: the card, what was
wrong and the text it replaced. The model can be wrong here too, so read the list before you
continue. If the check fails, the cards stay as first written and the list says so. The Abstract
approach is not checked, and projects that already have prompts keep them.

#### What the people look like

The image model draws each card without seeing the others, so the model that writes the prompts
first describes each person once: face shape, eyes, ears, facial hair, hair, build and clothes. The
same words then go into every card that shows them and the character's reference sheet. MiniMax H3
already sees the person in the clip's first picture, so its prompts get one short line from the same
words: who, hair and what they wear on top. The face is added only when the first picture hides it
and the last one shows it. A card only gets what its viewpoint shows, so a shot from behind does
not mention the eyes. The clothes change only when the story changes them, from one card on.

The CHARACTERS list at the top of the card sheet shows all of it while STOP 1 is paused. To change
it, type into `character_look`, the last box on the prompt node, and queue again. The shots are not
rewritten, and lines you leave out stay as they are:

```
face: long oval face, grey-green eyes set wide apart, ears that stick out slightly, clean-shaven
upper from card 15: light grey henley shirt
the bartender
hair: short white hair
```

Lines before a name are about the main person. Text without a label, such as *a scar on the chin*,
is added to the face. You can also fill the box before the first queue, in your own words, and the
model builds on it. Say what is there rather than what is not: *clean-shaven* works better than
*no beard*. Empty the box for a song about somebody else.

This needs one of the LLM writers, and does not apply to SDXL, the Abstract approach, Crowd or No
People. Projects that already have prompts keep them, and there the box does nothing until you turn
on *RERUN this step* or change `llm_seed`. In a project with clips, new card prompts are refused:
set `project` on the save node to `<< new project >>` first.

#### Telling the model what to do

Type free instructions into `llm_instructions`
on the node: *one clear viewpoint per shot*, *no rain*, *she never smiles*. Whatever you
type into `subject`, `setting`, `visual_style`, `motion_style` or `global_prompt_override`
also reaches the model, as do `subject_mode`, `vary_shots` and a style preset or description
chosen at STOP 1 (with the *Auto* preset the model picks the look from the sound). They
override the model's own ideas. Changing any of them writes a new set of prompts; leaving
them all empty keeps the set you have. If the current project already has clips, set
`project` on the save node to `<< new project >>` first.

**Settings that contradict each other.** STOP 1 compares what you typed there with the boxes of
the prompt builder, the song node and the render nodes. After a queue the node shows each
conflict, says which setting wins, and gets a list for it. The first answer, *agree*, is what happens
if you do nothing. Pick an *instead* answer to let the other setting win, or to use both, and
queue again while paused to read the new prompts. For conflicts outside the prompts, such as
`audio_path` against the connected song, the text names the box to change.
It compares boxes, not meaning: for a preset plus your own description it says that both are
used, and you judge whether they fit.

**Camera framing.** `vary_shots` has three choices. Changing it writes a new set of prompts.

| `vary_shots` | What the cards do |
| :--- | :--- |
| **vary camera per card** *(default)* | Neighbouring cards never share a shot size. |
| **same framing** | One shot size and angle for the whole video. |
| **follow the song** | Quiet passages hold a similar framing for two or three cards, loud passages cut between very different framings, and extreme close-ups and very wide shots are kept for the biggest moments. |

*Follow the song* works with every writer. A model is given the loudness of the whole song and
decides for itself; the rule tables work it out from each clip's energy. Anything about
framing in `llm_instructions` is added to it.

#### Prompts for MiniMax H3

MiniMax publishes a [prompt guide](https://github.com/MiniMax-AI/MiniMax-H3/blob/main/skills/h3-prompt-writing/references/base-en.txt)
for H3. This pack gives H3 a first and a last frame, so it follows the part called FL2VA:

- a first line that ties both pictures to the clip's real length, added by the render node;
- `integrated_multimodal_description`, one continuous shot that leads from Picture 1 to Picture 2;
- `overall_soundscape`, the sounds of the scene, which you can use as foley;
- `non_diegetic_music`, always `N/A`, the guide's value for no music: your song is the music.

People and objects are named by a short visible description that stays the same, such as *the
young woman with long black curls*. The `<Subject 1>` tags from MiniMax's other guide are for its
reference-image mode, which only [singing and reference clips](#singing-clips-minimax-h3) use.

Camera moves use MiniMax's terms: type, amplitude and speed, as in *the camera pushes in with
small amplitude at slow speed*. With an LLM writer these prompts are an extra pass, in which the
model sees the cards at both ends of each clip. The rule tables pick the move that leads from one
framing to the next.

`video_model` on the prompt node decides: **auto** writes for H3 when the workflow has the MiniMax
render node, otherwise for LTX. In a Part 1 workflow, which has no render node, choose it yourself.
Switching it keeps the cards. A run saved with plain motion prompts still renders; the
render node puts them into the three fields as they are.

#### Model server

Set `prompt_writer` to **model server** to have the prompts written by a model running
in another program on this computer. `llm_server` is its address: Unsloth Studio
`http://127.0.0.1:8888` (the default), Ollama `http://127.0.0.1:11434`.

1. Start the server.
2. Unsloth Studio needs an API key: create one with **full access** under
   *Settings > API* ([Unsloth API guide](https://unsloth.ai/docs/basics/api)). An inference-only key cannot load or unload models. Save the key as
   the only line of `music_to_video_llm_key.txt` in ComfyUI's `user` folder, or set the
   `MUSIC_VIDEO_LLM_KEY` environment variable. **Never type it into a node** &mdash; it would
   be saved in the workflow. The key is only ever sent to this computer.
3. Press **choose model** on the node and pick one.

The node asks for thinking to be off, loads the model if Unsloth has not, and unloads it
when the prompts are written so the image and video models get the memory back &mdash; also
when you had loaded it yourself. Any other chat model loaded in Unsloth is unloaded first, so
two never sit in memory together; the log names each one. If one is busy, the queue stops
instead of cutting it off. With servers other than Unsloth Studio and Ollama you
have to unload it there. If the server fails, the queue **stops** with the reason
instead of falling back to the rule tables.

**`subject_mode`** selects how human figures or subjects appear in the video:

| Mode | Behavior & Reference Plan |
| :--- | :--- |
| **Auto** *(default)* | Smart auto-detection from lyrics & music theme &mdash; picks Singer, Band, Single Person, Crowd, or No People based on track analysis. |
| **Singer / Performer** | Focuses on a lead vocalist/performer with microphone, stage lighting sync, and expressive performance actions. |
| **Single Person / Main Character** | Focuses on a single protagonist whose narrative journey is visually tracked across cards. |
| **Band / Group** | Focuses on a multi-member band (vocalist, guitarist, bassist, drummer) performing in rhythm. |
| **Crowd / Atmospheric People** | Focuses on atmospheric crowds, dancers, or partygoers reacting to the music beat. |
| **No People (Pure Scenery)** | Eliminates human subjects &mdash; prompts focus on architecture, nature, environmental motion physics, and prop objects. **Character turnaround sheets are omitted**. |

With the **Stage performance** approach there is always one singer, and `subject_mode` decides who
joins them:

| Mode | On the stage |
| :--- | :--- |
| **Auto**, **Singer**, **Single Person** | The singer alone. |
| **Band** | The singer with a band behind them, kept wide or out of focus: H3 and LTX do not hear the song, so close views of drumming or strumming miss the beat. |
| **Crowd** | The singer with an audience, seen from within the crowd too. The reference sheet gets pictures of the stage with its crowd. |
| **No People** | Still the singer. STOP 1 lists it as a conflict. |

Its `subject` / `setting` / `visual_style` / `motion_style` fields are
**optional overrides that ship empty** &mdash; left alone, the song decides.

**`prompt_approach`** chooses how the lyrics are read:

| Approach | What you get |
| :--- | :--- |
| **Creative** *(default)* | Reads the whole song first &mdash; dominant mood, recurring imagery &mdash; then each clip mixes its own imagery with an idea borrowed from another verse, plus a cinematic idea (colour shifts, particles, surreal touches, travelling light). Feels like a music video. |
| **Lyrics-focused** | Closely follows what is sung in that clip: its actions, objects, emotions, places. |
| **Abstract** | A real abstract PAINTING, not a blur: the music chooses one art movement &mdash; analytic cubism (Picasso, Braque) for fractured driving rhythm, Kandinsky for kinetic brightness, Rothko colour-fields for slow ache, Pollock action painting for aggression, Mir&oacute; for pop, Malevich suprematism, Klee, Frankenthaler &mdash; and the whole deck stays inside that movement, each card a different composition within it. Loud clips render dense and saturated, quiet ones sparse. Change `llm_seed` to get a different movement from the same look's candidates. No people, no places, no photographic realism. |
| **Stage performance** | The singer performs the whole song on one stage: same face, haircut and outfit in every card, while the light and the framing follow the song. `subject_mode` adds a band or an audience; your own text can ask for an audience too, for example `fans at the barrier` in `setting`. Called *Concert* and *Solo performance* before; workflows saved with those names still run and keep their saved prompts. |

Camera movement, dynamic lighting, and song structure dynamics are driven by **adaptive NLP & parametric audio signal analysis**:
- **Adaptive NLP Lyric Analysis**: Dynamically extracts action verbs, visual nouns, sensory descriptors, and emotional tone for ANY lyric line without relying on rigid static word tables.
- **Multi-Feature Signal Analysis**: Extracts Tempo (BPM), Beat Grid, Peak-Normalised Energy, Harmonic vs Percussive Ratio (HPSS), Spectral Centroid (Brightness), Spectral Flatness, Spectral Contrast (dB), Spectral Rolloff, and Zero Crossing Rate (ZCR).
- **Continuous Parametric Audio Feature Synthesis**: Dynamically calculates lighting contrast, specular rim intensity, color palette, camera velocity, and motion physics as continuous functions of audio metrics.
- **Emotion & Affect Mapping (Arousal & Valence)**: Maps audio features to emotional dimensions (*Triumphant/Euphoric*, *Intense/Aggressive*, *Peaceful/Intimate*, *Melancholic/Aching*, *Driving/Kinetic*).
- **Song Structure Annotation**: Analyzes time-varying energy curves to automatically identify structural song sections (*Intro*, *Verse*, *Build-up*, *Chorus / Climax*, *Bridge*, *Outro*) and adjust visual intensity accordingly.
  - **Chorus / Climax**: peak visual contrast, explosive rim lighting, expansive framing.
  - **Build-up**: rising volumetric light beams, accelerating particle motion.
  - **Intro / Outro**: gentle diffused light, wide establishing framing, resolving slow camera pull-back.

### 4. References &mdash; decided by the lyrics

Consistency is the hard part: the same person must be the same person in card 3 and card
30, and the guitar in the chorus must be the guitar from the first verse.

| Kind | Created when | Angles rendered |
| :--- | :--- | :--- |
| **character** | when a subject is present (`subject_mode` != No People) | front &middot; three-quarter &middot; profile &middot; back &middot; portrait &middot; wardrobe detail |
| **scene** | every location the lyrics keep returning to, plus the song's own setting | wide &middot; reverse &middot; high &middot; eye level &middot; detail &middot; empty |
| **prop** | an object named in **two or more clips** &mdash; a letter, a clock, a guitar, a car | front &middot; three-quarter &middot; side &middot; back &middot; macro &middot; in hands |

A song naming one place and no objects gets 2 references; one that travels and carries
objects gets as many as it needs. **A reference no card uses is dropped** rather than
rendered for nothing. One picture only pins down the angle it happens to show &mdash; a
turnaround describes the whole design, so the cards stop re-inventing what that one view
never showed.

### 5. Cards &mdash; all of them, in one queue

`StoryboardCardsRender` expands itself into one sampler chain per card at execution time,
each built on the reference assigned to it (close shots on the character, wide shots on
the location, tight shots on the prop). Ten cards means ten renders from one queue.

`reference_strength` controls how tightly: 0 ignores the reference, 1 hugs it. 0.5 is a
good start.

### 6. Stop 2 &mdash; review the deck

`StoryboardCardReview` checks the deck against the card count the timeline requires and
holds there until you flip `approve_cards`.

**Redo a single card.** Click a card in **CLIP TABLE** (`SegmentTable`). A large window shows the
picture, the prompt it is rendered from and the clips that use it.

* **Render card** renders that one card with the words in the box and a new seed. No other step
  runs, so it also works while a stop is paused, and in a project you opened again.
* The new picture appears beside the old one. The old one stays in use until you press
  **Use this one**. Every try is kept in `<run>/card_tries/`, and you can go back to any of them.
* **redo**, under each card in the table, marks a card. **Render ticked cards** renders all marked
  ones, and so does a normal queue. STOP 2 lets no clip start while a new picture waits for your
  choice, also when it is approved.
* Clips are never rendered again by this. A clip that was made before one of its cards changed says
  so in the table. Redo the ones you want in the clip editor, see step 7.

**Change a motion prompt.** The same window has the motion prompts of the two clips beside the
card, because they often have to change with it. They are used when those clips are rendered; a
queue that is already running keeps the words it started with. A finished clip is left alone, and
the table says when its motion prompt is newer than the clip. An action typed in `singing_clips`
still takes the place of the description, and the window says so.

The prompts in `project.json` stay as they were written; changes are in `<run>/card_edits.json`.
Another seed or size on RENDER ALL CARDS, or new prompts, still make a whole new deck.

### 7. Video &mdash; resumable, memory-safe batches

`LTXSegmentsRender` expands into one complete LTX 2.5 first/last-frame chain **per
clip**. It renders `clips_per_queue` unfinished clips per execution (default 4),
saves each clip immediately, and skips saved clips next time. `MiniMaxSegmentsRender`
uses the same resume behavior with the MiniMax H3 graph.

**Redo a single clip (MiniMax H3).** Press **open clip** under a clip in **CLIP TABLE**. A large
window plays the clip and shows its motion prompt.

* **Render clip** renders that one clip with the words in the box and a new seed, with the models
  and settings of `MiniMaxSegmentsRender`. No other step runs. It waits its turn behind what is
  already queued.
* The new version plays beside the old one. The old one stays in use until you press
  **Use this one**. Every try is kept in `<run>/clip_tries/`, and you can go back to any of them.
* **Use reference pictures** renders the clip with the ref2va model (`ref_model`) and the pictures
  you tick from the reference sheet, up to 8, so that a face, clothes or a place stay the same.
  This choice belongs to the clip and wins over `reference_clips` and `reference_pictures`; a
  normal queue uses it too. A clip in `singing_clips` always uses pictures.
* **Start on** is the last frame of the clip before it, in the version that is in use, and not the
  clip's card (see `seamless_chain` below). The window warns while the clip before is in the queue,
  rendering, or has a new version that waits for **Use this one**. Choose the clip's own card for a
  clean cut, for example when the camera position changes.
* **End on** says where the clip has to arrive. The frame the next clip starts from keeps the cut
  after it intact, so the next clip doesn't have to be rendered again. When the card between the
  two changed after the next clip was made, the new card is preset instead. Redo the clips in
  order then, and choose each one before you render the next. **Whatever the prompt leads to** gives
  H3 no end picture. Use it before a clean cut: H3 otherwise spends the last seconds of the clip on
  the next card. If you let the clip end
  elsewhere, the table says that the next clip starts from the one you replaced.
* When you have chosen, queue the workflow once to join the video again. Finished clips are
  skipped.

**Loading H3 once.** The video models are loaded again for every queue. ComfyUI's
`--cache-none` releases each decoded clip once it is saved, so `MiniMaxSegmentsRender` then
renders all unfinished clips in one queue. In the other cache modes decoded clips can stay
in memory until the queue ends, so it renders 4. Set `clips_per_queue` to choose yourself.
The image models and H3 are only loaded by a queue that renders something with them.

**Seamless chaining &mdash; `seamless_chain` (on by default).** Cards alone are not enough
to make clips join. A clip is only *pulled toward* its last card (guide strength 0.7,
never a pin) and the stitcher then trims the final frames, so a clip that starts
exactly **on** its card jumps at every boundary. With chaining on, **each clip starts
on the real last frame of the previous clip**, while its card stays the target the clip
moves toward:

```
clip1: card1 ──────────► card2        clip2 starts on clip1's ACTUAL last frame ──► card3
                    └── handoff ─────┘                                 └── handoff ──► ...
```

The handoff frame is saved as `handoff_NNN.png` beside each clip, so chaining survives
the batching &mdash; clip 9 rendered in a later queue still begins on clip 8's real
final frame. It is also the last frame that *survives the stitcher's trim*, so continuity
holds in the final cut, not just in the raw clips. Clip 1 starts on card 1; turn the
switch off to go back to card-to-card starts.

> Clips rendered before this feature have no handoff frames, so a part-rendered song keeps
> its old boundaries. For a fully seamless result, delete the run's `clips/` folder (or
> start a new run) and render step 3 again.

**Stops at the cuts &mdash; `later_end_card` and `carry_motion` (MiniMax H3, off by default).**
H3 often reaches the end card early and then holds it, so everything stands still until the cut, and
the next clip sets off again. Two boxes on `MiniMaxSegmentsRender` work against that:

* **later_end_card** places the end card 17 or 34 frames further past the cut, so the cut comes while
  things still move. The clip ends short of its card, and every 17 frames take about 20% more render
  time. The last clip of the song still ends on its card.
* **carry_motion** starts a clip from the last 5 frames of the clip before instead of one still, so H3
  sees the speed. Those frames are cut off again. If the clip before ends standing still, the
  standstill is carried over too, so use the two together. It needs `seamless_chain`.

Singing and reference clips use neither. The clip editor follows both boxes, but a clip that has to end
on the frame the next clip starts from keeps its usual length: to see `later_end_card` there, set
**End on** to the card and render the next clip again afterwards.

**Untrimmed copies &mdash; `save_untrimmed` (MiniMax H3, on by default).** H3 only renders
certain lengths, so most clips come out longer than their part of the song and are cut to fit the
song. The whole clip, with H3's own sound, is also saved as
`clips_untrimmed/clip_NNN_full.mp4`. The final video never uses these; they are there for
editing by hand. A chained clip starts on a repeat of the previous clip's last frame, so in
the untrimmed copy skip frame 1 (the first 5 with `carry_motion`). The next clip continues from the frame at the cut, not from
the end of the untrimmed copy.

#### Singing clips (MiniMax H3)

Normal clips move from one card to the next with H3's fl2va model. On `MiniMaxSegmentsRender` you
can give single clips to the **ref2va** model instead, by their number in the clip table:

| Box | What those clips do |
|---|---|
| `singing_clips` | The singer sings the clip's words. Its part of the song is locked into the render, so the lips follow it. |
| `reference_clips` | No singing. The reference pictures keep the character and the place the same. |

Write `4, 7-9` or `all`. The words come from the timeline, and a clip without words
there renders as a reference clip. To correct them, give the clip a line
of its own, and describe the shot yourself after a `|` if you like:

```
4, 8-9
7: Your children have their own front doors. | She lifts her eyes while the camera pushes in slowly.
```

- **Prompt:** the six sections of MiniMax's
  [reference guide](https://github.com/MiniMax-AI/MiniMax-H3/blob/main/skills/h3-prompt-writing/references/ref-en.txt).
  The words are written as `<d>[English] ...</d>`, sung by `<Subject 1> (S1)`, with the song as
  `<Audio 1>`. The language is the one Whisper heard. To choose it yourself, put it in front:
  `7: [Spanish] Adiós, amor`.
- **Models:** connect the ref2va transformer, with its own Turbo LoRA, to `ref_model`.
  `music_video_ALL_IN_ONE_MINIMAX.json` has both loaders. If you don't have the files and leave the
  boxes empty, delete the two loaders. With a merged file from
  `util_merge_h3_ref2va_turbo_lora.json`, bypass the **ref2va Turbo LoRA** node.
- **Pictures:** choose three to six from **THE REFERENCE SHEET** and write their numbers in
  `reference_pictures`, for example `1, 5, 13`. They go to H3 with the start frame, which keeps the
  singer, the stage and objects such as the microphone the same. They count from 1, left to right,
  and the **SAVE the reference sheet** node lists them. Eight is the most.
  - With the **Stage performance** approach the sheet holds the singer and the empty stage. If
    `subject_mode` or your own text asks for an audience, it also holds the stage with its crowd. No card is built on the crowd
    pictures; they are there for you to choose here.
  - All places you choose are described to H3 as one place, seen from different positions. In a song
    with several places, give clips their own pictures on a line of their own: `7-9: 2, 6`.
  - H3 is told in a short line what each picture shows, such as "an unpopulated set reference". To use
    your own words, write `5 = the empty stage seen from the front`. For pictures you connected, write
    `singer 2 = the clothing worn by the singer` or `place 1 = the bar`.
  - In an action you write in `singing_clips`, call the singer `<Subject 1>`. The place is `<Subject 2>`,
    objects come after it, and `start frame` stands for the picture the clip begins on.
  - Each picture adds render time. Clips that are already rendered stay as they are; delete a
    `clip_NNN.mp4` to render it again with other pictures.
  - Empty: one picture of the singer, and one of the place when one of the clip's two cards is set
    there.
  - Your own pictures: connect them to `singer_image` and `place_image`, one or a batch (ComfyUI's
    batch images node). They replace the automatic choice and are added to the numbers you wrote.
- **Joins:** the clip starts on the previous clip's last frame and its colours are matched to it.
  It does not aim for the next card. The clip after it continues from wherever it ended.
- **Queues:** each queue loads only one of the two H3 models to save memory, so it stops where the
  kind of clip changes. The plan shows how many queues are left; set the Queue batch count to that.
  Fewer switches between the two kinds means less loading.
- **Settings:** these clips use the node's `steps` and `scheduler`, always with the `euler` sampler,
  and render at least 124 frames, the shortest length the model was trained on.

While it runs you see, per clip: **NOW RENDERING** (which clip, its timecode, its
cards, its seed, the **full motion prompt sent to LTX**), the two frames being fed in, a
live **VRAM / commit / RAM** reading, and **CLIP SAVED** as each clip lands. All of the
queue's first/last frames are loaded and previewed *before* the first frame is sampled,
so you can confirm the pairs while stopping still costs nothing.

**`end_guide_strength`** (default `0.7`) matches the official LTX 2.5 first/last-frame
workflow, which pins **both** ends at 0.7. Lowering it lets a clip drift away from the card
it should land on; raise toward 1.0 only if you want a dissolve between cards.

### 8. Final cut

`VideoSegmentStitcher` joins **only this run's clips**, gives each clip its own slice
of the song, and muxes the full original soundtrack. Any clip not yet rendered is named
in the report rather than silently skipped.

Each clip has to fill exactly the frames its part of the song has. New H3 clips do. LTX clips, and
clips rendered before this fix, can be a few frames off, so the stitcher slows or cuts them to
fit and says so in the report. To repair a finished run, queue it again: no clip is rendered,
only the final cut is redone.

---

## Where your work is saved

Everything a run produces stays inside that run's own folder &mdash; nothing is written to
the shared `output/video` folder, so clips from one project can never be mistaken for
another's.

```
output/storyboard_projects/<project>__<date-time>__<id>/
├── project.json            timeline, lyrics, style, prompts, reference plan
├── song.wav                a copy of your song, so the final mux always finds it
├── references/             every reference angle + references.txt
├── cards/                  card_0001.png ...
├── card_tries/             every picture of a card you redid
├── clip_tries/             every version of a clip you redid
├── card_edits.json         what you changed in the card and clip editors
├── clips/                  clip_001.mp4 ... straight from the video model
├── clips_untrimmed/        clip_001_full.mp4 ... H3 clips before trimming
├── segments/               segment_001.mp4 ... each with its own slice of the song
└── final_music_video.mp4   the whole video with the full original soundtrack
```

Cards and clips count from 1 everywhere: on screen, in the boxes you type in, and in the
file names. Clip 4 starts on card 4 and ends on card 5, and there is always one more card
than there are clips. A run started before file names counted from 1 keeps its old names
(`card_0000.png`, `clip_000.mp4`), so its finished clips are still found; its reports say so.

The short `id` is what makes a run an identity: a timestamp alone is not enough, since two
queues in the same second or two projects sharing a name would collide. **Nothing is ever
overwritten** &mdash; delete the runs you don't want.

**`run_mode`** on the project-save node:

- **`new run every queue`** *(Part 1 default)* &mdash; each queue writes its own project.
- **`use the project chosen below`** *(all-in-one default)* &mdash; the `project` list decides.

**`project`**, new or existing, on the same node:

- **`<< new project >>`** starts a fresh folder, even for the same song. The folder is made once
  STOP 1 is approved; the list then changes to its name, so the following queues (cards, clips)
  continue in it.
- **An existing folder** continues that project. Finished clips are skipped as usual.
- **To start over**, set it back to `<< new project >>`. Typing a new `project_name` does that too.
- **Switching to a new project** puts the boxes that name one project's clips or pictures back to
  default: `singing_clips`, `reference_clips`, `reference_pictures` and the clip limit. A message
  shows what was in them. What you type after switching stays, and a workflow that opens on
  `<< new project >>` keeps its boxes.
- A project that has clips does not accept another song, other clip timing, or different cards
  or references. The queue stops and says so, and the old files stay as they are. Cards that
  were just rendered are not lost: a new project reuses them.
- A project with cards but no clips yet takes the new cards in place of the old ones.

---

## Node reference

All nodes live under **`Geekatplay/VideoClipMaker`**, numbered in pipeline order.

| Node | What it does |
| :--- | :--- |
| **`MusicVideoStatus`** | Live dashboard: which step you're stopped on, progress for cards and clips, and the exact next action. Follows the project chosen on "Save the run", also without queueing. |
| **`AudioLyricsSegmenter`** | Song &rarr; duration, tempo/key/energy, beat grid, timed lyrics, beat-snapped clips, card count. |
| ⏸ **`SongTimelineReview`** | **Stop 1.** Timeline table, retiming, style preset + description. |
| **`StoryboardPromptGenerator`** | Every card prompt, every motion prompt, the reference plan, the review sheet. |
| **`StoryboardProjectSave`** | Writes the run folder, copies the song into it, stores the whole plan. |
| **`StoryboardProjectLoad`** | Opens a saved run for the standalone Part 2 / Part 3 workflows. |
| **`StoryboardReferencesRender`** | Renders every reference as a turnaround sheet in one queue. |
| **`StoryboardReferenceSaver`** | Writes the sheet to `<run>/references/` with `references.txt`. |
| **`StoryboardCardsRender`** | Renders **all** N+1 cards in one queue, each on its reference. |
| **`StoryboardCardSaver`** | Writes the deck into `<run>/cards/`. |
| ⏸ **`StoryboardCardReview`** | **Stop 2.** Validates the deck against the required count. |
| **`StoryboardCardLoader`** | Gathers a deck from disk (standalone Part 3). |
| **`StageMemoryCleaner`** | Unloads models from VRAM between stages. |
| **`LTXSegmentsRender`** | Renders LTX 2.5 clips in resumable batches and reports the live feed. |
| **`MiniMaxSegmentsRender`** | Renders MiniMax H3 clips with the same batching and resume behavior. Can render chosen clips as singing or reference clips. |
| **`SegmentTable`** | Every clip in one table on the canvas: its first and last card as images, the motion prompt, and the finished clip playable in the same row. Queue it any time &mdash; it only reads the run folder. Cards and clips appear as they are rendered, and the table fills by itself when a project is opened. Click a card to change its prompt and render it again. |
| **`SegmentVideoSaver`** | Writes each clip to `<run>/clips/` under its number, plus the handoff frame the next clip starts from. |
| **`VideoSegmentStitcher`** | Joins the clips, slices the song per clip, muxes the final cut. |
| **`KeyframePairBatcher`** | *Utility.* Manual per-clip mode. |
| **`DynamicCardBatchPrompter`** | *Utility.* One card prompt per queue. |
| **`StoryboardCardSelector`** | *Utility.* Inspect one card's prompt, lyrics and timing. |

---

## Troubleshooting

| Symptom | Cause / fix |
| :--- | :--- |
| Nothing happens when you queue | You're at a stop. Check the **STOP** node's panel &mdash; it says what to flip. |
| Panels are blank on the canvas | Hard-refresh the browser (**Ctrl+F5**). The pack ships a JS extension that draws these panels and the browser caches it. |
| Node changes don't take effect | Restart ComfyUI. Python does not reload edited node modules. |
| `No saved runs yet` | Run Part 1 first, or use the all-in-one workflow. |
| Part 2's `run` dropdown doesn't list the run you just made | The list is built when the page loads. Press **`refresh run list`** on the Project Load node &mdash; it also refreshes itself whenever a queue finishes. `<< newest run >>` always resolves correctly regardless. |
| Final video is shorter than the song | Some clips haven't rendered. The stitcher names them in its report. |
| Video cross-fades instead of moving | Raise `end_guide_strength` toward 1.0 only if you want a dissolve; to get *more motion* change the prompt, not this value. |
| Clips **cut** instead of flowing into each other | `end_guide_strength` is too low. The official LTX 2.5 first/last-frame workflow pins **both** ends at **0.7**, and that is the default here. Below it, a clip drifts away from the card it should land on while the next clip starts exactly on that card &mdash; so every boundary jumps. Note a small residual remains regardless: the stitcher trims each clip to its part of the song, which drops the last frame or two. |
| Prompts don't match the song | Leave `subject` / `setting` empty so they're derived; check the review sheet, which prints `derived from the lyrics` or `typed by you`. |
| `ffprobe was not found` | Install ffmpeg and put it on PATH, or feed the song through a `Load Audio` node instead of a path. |
| No music-based styling, 0 BPM | `librosa` is missing &mdash; `pip install librosa`. |
| `hostbuf_file_reader_read failed` / `HostBuffer.read_file_slice failed` / `The paging file is too small` | Windows **commit memory** (RAM + page file) ran out while dynamic VRAM streamed model weights through pinned host buffers. It does not fail as a clean OOM: the host read fails, CUDA then reports `out of memory`, and the **prompt worker thread dies** &mdash; the server stays up but can no longer run anything, and its VRAM stays allocated until you restart it. **Fix: launch with `--disable-dynamic-vram`** (use `run_nvidia_gpu_stable_memory.bat`), and/or raise the Windows page file. Check free commit with `Get-CimInstance Win32_OperatingSystem` &rarr; `FreeVirtualMemory`; if it is near zero, this is your error. |

Every workflow routes its data through a **Stage Memory Cleaner** at each stage
boundary (after transcription/music generation, before the card render, before
the video render). The cleaner unloads all models and empties the CUDA cache,
so whisper, the music model, the image model and the video model are never held
at the same time. It caches with its input on purpose: queueing Part 2 eighty
times for a card batch cleans once at the start, not between every card.

---

## Package contents

```
ComfyUI-Music-to-Video/
├── README.md                   this file
├── LICENSE                     MIT
├── nodes.py                    node implementations
├── __init__.py                 node registration
├── llm_writer.py               optional local-LLM prompt writer (see prompt_writer)
├── requirements.txt            Python dependencies
├── pyproject.toml              ComfyUI Registry / Manager metadata
├── model_files.py              finds or downloads Whisper, the genre model and demucs
├── resume_cache.py            On-disk results, so a re-queue continues
├── requirements-cuda.txt      NVIDIA-only packages
├── install.bat                 Windows installer (portable-ComfyUI aware)
├── install.sh                  Linux / macOS installer
├── llm_server.py                prompt writing through Unsloth Studio, Ollama...
├── web/js/                      model picker; status, review, and clip-progress panels
├── tools/
│   ├── check_workflows.py      widget-slot guard - run after any INPUT_TYPES change
│   └── audit.py                85 structural checks (render wiring, guides, seamless
│                               chaining, resume, boards, prompt quality)
└── example_workflows/
    ├── music_video_ALL_IN_ONE.json                  start here
    ├── music_video_MINIMAX_AUDIO_TO_LTX_VIDEO.json  same, song generated not loaded
    ├── part1_song_to_timeline.json
    ├── part1_song_to_timeline_minimax.json          Part 1 with a generated song
    ├── part2_storyboard_cards.json
    ├── part3_cards_to_video.json
    └── audio_minimax_music_3.json                   text-to-music on its own
```

---

## Developing this pack

ComfyUI matches a saved workflow's `widgets_values` to a node's widgets **by position,
not by name**. Insert a widget anywhere but the end of `INPUT_TYPES` and every value after
it lands on the wrong input &mdash; the JSON stays valid and the graph still opens, so it
only fails when someone presses Queue. Two gates catch that, and everything else:

```bash
python tools/check_workflows.py   # widget slots + combo values, all shipped workflows
python tools/audit.py             # 85 structural checks, exit code gates a release
```

`audit.py` covers node registration, the LTX and MiniMax expansions (first/last frame
flow, both guides at 0.7, one-pass text encoding, seamless chaining, render order,
resume), the clip board against a real run, and the prompt engine (approach
distinctness, abstract-as-art, music-driven visuals, no hardcoded personas). Run both
after any change to a node's inputs.

---

<div align="center">

### Geekatplay Studio &mdash; Vladimir Chopine

**Thank you for your support!**

[GitHub](https://github.com/GeekatplayStudio/ComfyUI-Music-to-Video) &middot;
[@geekatplay](https://www.youtube.com/@geekatplay) &middot;
[@geekatplay-ru](https://www.youtube.com/@geekatplay-ru) &middot;
[@v-code-studio](https://www.youtube.com/@v-code-studio)

*Released under the MIT License.*

</div>
