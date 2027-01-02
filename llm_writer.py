"""
Local-LLM storyboard writer for ComfyUI-Music-to-Video.

Geekatplay Studio - Vladimir Chopine

The keyword tables in nodes.py can only say what someone already wrote down:
24 imagery rules, 12 locations, 16 props. A song about grief, chess or a
harvest matches none of them and falls through to a generic default, and the
cinematography is picked by `index % len(table)`, so card 1 and card 15 are
framed identically. This module hands the same job to a small instruct model
that has actually read the song.

Two stages, because a 4B model cannot hold eighty prompts in one JSON object
without drifting or truncating:

  A. one call  - read the whole song: who it is about, where it happens,
                 what recurs, what the palette is. Small output.
  B. k calls   - card + motion prompt per segment, in batches, each batch given
                 stage A as context so the deck stays coherent across the song.
                 Then the finished cards are read once more for contradictions.

Every failure path raises LLMUnavailable. A missing model, an out-of-memory
card or a reply that will not parse must never kill a queue - the caller drops
back to the rule tables instead. The fallback is whole-deck on purpose: mixing
model prose and table prose in one storyboard reads worse than either alone.
"""

import gc
import json
import os
import re
import sys

import torch

from . import characters, h3_prompt

try:
    import folder_paths
except ImportError:
    folder_paths = None


class LLMUnavailable(RuntimeError):
    """The local model could not be loaded, or would not produce usable JSON."""


def _safe_print(text):
    """Console-safe print - lyrics carry characters cp1252 cannot encode."""
    try:
        print(text)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
        print(str(text).encode(encoding, errors="replace").decode(encoding, errors="replace"))


# Reference kinds the render nodes know how to shoot. REFERENCE_VIEWS in
# nodes.py only has sheets for these three; anything else has no view list.
REF_KINDS = ("character", "scene", "prop")

# Segments per stage B call. Eight keeps the reply short enough that a 4B model
# finishes the JSON, while still giving it neighbouring lyrics for continuity.
BATCH_SIZE = 8


def resolve_model_path(name):
    """
    Accept either a folder under ComfyUI/models/LLM or a Hugging Face repo id.

    A local folder wins, so an air-gapped install never silently reaches for
    the network when the user meant the copy already on disk.
    """
    name = str(name or "").strip()
    if not name:
        raise LLMUnavailable("No LLM model name given.")

    if os.path.isdir(name):
        return name

    if folder_paths is not None:
        root = os.path.join(folder_paths.models_dir, "LLM")
        candidate = os.path.join(root, name)
        if os.path.isdir(candidate):
            return candidate

    # Not on disk - treat it as a repo id and let transformers resolve it from
    # the HF cache (or download it, if the user has network).
    return name


class LocalWriter:
    """
    Loads an instruct model, answers a handful of chat turns, unloads.

    Used as a context manager so the weights are gone before Part 2 loads the
    image model. The prompt stage runs before any renderer in every shipped
    workflow, so it has the card to itself - but only if it gives it back.
    """

    def __init__(self, model_name, max_new_tokens=1600, seed=0, temperature=0.85):
        self.model_name = model_name
        self.max_new_tokens = int(max_new_tokens)
        self.seed = int(seed)
        self.temperature = float(temperature)
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def __enter__(self):
        self._load()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.unload()
        return False

    def _load(self):
        try:
            from transformers import AutoTokenizer
        except ImportError:
            raise LLMUnavailable(
                "transformers is not installed. It normally ships with ComfyUI; "
                "install it with:  python -m pip install transformers accelerate"
            )

        path = resolve_model_path(self.model_name)
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32

        _safe_print(f"[LLMWriter] Loading '{path}' on {self.device} ({dtype})...")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
        except Exception as exc:
            raise LLMUnavailable(f"Could not load the tokenizer for '{path}': {exc}")

        if self.tokenizer.chat_template is None:
            raise LLMUnavailable(
                f"'{path}' has no chat template, so it is a base model rather than an "
                "instruct model. Point llm_model at an -Instruct / -it checkpoint."
            )

        self.model = self._load_weights(path, dtype)
        self.model.eval()
        _safe_print(f"[LLMWriter] Ready: {path}")

    def _load_weights(self, path, dtype):
        """
        Try a text-only causal LM first, then a vision-language one.

        Users already have Gemma 3 and Qwen-VL checkpoints on disk for LTX and
        for captioning; those load through a different auto class but generate
        text perfectly well, so accepting them saves a redundant download.
        """
        from transformers import AutoModelForCausalLM

        auto_classes = [AutoModelForCausalLM]
        try:
            from transformers import AutoModelForImageTextToText
            auto_classes.append(AutoModelForImageTextToText)
        except ImportError:
            pass

        # "auto" rather than "cuda": accelerate places what fits on the card and
        # spills the rest to system RAM. Pinning to cuda would OOM on an 8-12GB
        # card - which is most of the user base - and drop them back to the rule
        # tables permanently, with only a log line to say why.
        device_map = "auto" if self.device == "cuda" else self.device

        errors = []
        for auto in auto_classes:
            for dtype_kwarg in ("dtype", "torch_dtype"):   # renamed in transformers 5
                try:
                    return auto.from_pretrained(
                        path,
                        device_map=device_map,
                        trust_remote_code=False,
                        **{dtype_kwarg: dtype},
                    )
                except TypeError as exc:
                    if dtype_kwarg == "dtype" and "dtype" in str(exc):
                        continue        # old transformers - retry as torch_dtype
                    errors.append(f"{auto.__name__}: {exc}")
                    break
                except Exception as exc:
                    errors.append(f"{auto.__name__}: {type(exc).__name__}: {exc}")
                    break

        raise LLMUnavailable(
            f"Could not load '{path}' as an instruct model.\n  " + "\n  ".join(errors)
        )

    def unload(self):
        self.model = None
        self.tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def chat(self, system, user, max_new_tokens=None, seed_offset=0):
        """One system+user turn in, the assistant's text out."""
        if self.model is None:
            raise LLMUnavailable("chat() called before the model was loaded.")

        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        try:
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            # A few templates reject a system role; fold it into the user turn.
            text = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": system + "\n\n" + user}],
                tokenize=False, add_generation_prompt=True)

        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        torch.manual_seed(self.seed + seed_offset)

        with torch.inference_mode():
            out = self.model.generate(
                **inputs,
                max_new_tokens=int(max_new_tokens or self.max_new_tokens),
                do_sample=self.temperature > 0,
                temperature=max(self.temperature, 1e-5),
                top_p=0.9,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )
        generated = out[0][inputs["input_ids"].shape[-1]:]
        return self.tokenizer.decode(generated, skip_special_tokens=True)


# --------------------------------------------------------------------------
# Reading JSON back out of a small model's reply.

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)


def extract_json(text):
    """
    Pull the first JSON object or array out of a reply.

    Small models wrap JSON in fences, introduce it with a sentence, or append
    an explanation afterwards. All three are recoverable and none of them are
    worth failing a four-minute song over.
    """
    if text is None:
        raise ValueError("empty reply")

    candidates = []
    fenced = _FENCE_RE.search(text)
    if fenced:
        candidates.append(fenced.group(1))
    candidates.append(text)

    for chunk in candidates:
        chunk = chunk.strip()
        if not chunk:
            continue
        # Whichever bracket opens first wins. Trying "{" first would read a
        # stage B array of shot objects as only its first object, quietly
        # throwing away the rest of the batch.
        pairs = sorted((("{", "}"), ("[", "]")),
                       key=lambda p: chunk.find(p[0]) if p[0] in chunk else len(chunk) + 1)
        for opener, closer in pairs:
            start = chunk.find(opener)
            end = chunk.rfind(closer)
            if start == -1 or end <= start:
                continue
            blob = chunk[start:end + 1]
            for attempt in (blob, re.sub(r",(\s*[}\]])", r"\1", blob)):
                try:
                    return json.loads(attempt)
                except json.JSONDecodeError:
                    continue

    raise ValueError("no JSON object found in the reply")


def _clean(value, limit=900):
    """One-line, length-capped string - prompts must not carry newlines."""
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    return text[:limit].strip()


# --------------------------------------------------------------------------
# Stage A - read the whole song once.

_STAGE_A_SYSTEM = """You are a music video director planning a shoot.

You will be given a song: its lyrics laid out on a timeline, and a measured
analysis of how it sounds. Decide what the video is about and reply with a
single JSON object, nothing else.

Required shape:
{
  "subject": "the recurring person or figure the video follows, described so an
              artist could draw the same one twice: age, build, face, hair,
              wardrobe, colours. One sentence.",
  "setting": "the world every shot lives in: place, era, time of day, weather.
              One sentence.",
  "style": "the visual STYLE of the whole video, derived from how the song
            SOUNDS - its genre, tempo, energy and mode - not from the lyrics.
            Name something concrete: a cinematography school, film stock, art
            movement or named aesthetic (e.g. 'neon-noir anamorphic', 'grainy
            16mm folk documentary', 'baroque oil-painting chiaroscuro'). One
            sentence.",
  "palette": "the colour and light treatment for the whole video. One phrase.",
  "mood": "one or two words",
  "recurring_imagery": ["3 to 5 concrete visual motifs drawn from the lyrics"],
  "references": [
    {"id": "snake_case_id",
     "kind": "character" | "scene" | "prop",
     "name": "short human-readable name",
     "prompt": "a standalone visual description of this exact thing, detailed
                enough that two different renders match: shape, colour,
                material, wear, distinguishing marks"}
  ]
}

Rules for references:
- Exactly one "character" reference, and it must describe the subject above.
- Add a "scene" reference for each distinct location the song actually visits
  (at most 3), and a "prop" reference for each object the lyrics return to and
  that must look identical every time (at most 3).
- Never write a camera angle, view or shot type into a reference prompt. The
  angles are added later; a reference that names one will be rendered wrong.
- Take everything from this song. Do not invent a stock music-video character.
"""


_CAST_RULES = """
The JSON object also needs "cast", the people the video follows:

"cast": [
  {"name": "what every shot calls this person: 'the driver', 'the young woman'. A role or
            age, never clothes or hair",
   "who": "sex, age and skin: 'a fair-skinned man in his early forties'",
   "face": "face shape; eyes: colour, shape, and set wide apart or close together;
            eyebrows; nose; mouth; ears: small, large, close to the head or sticking out;
            clean-shaven or the exact beard; one mark such as a scar, freckles or a dimple",
   "hair": "colour and length, then the word hair, then cut, texture and parting",
   "build": "height, frame and posture",
   "upper": "everything worn above the waist, with colour, material, cut and wear; also
             hats, glasses and jewellery, never trousers or a skirt",
   "lower": "trousers or skirt, and shoes",
   "changes": [{"from_card": <number>, "upper": "...", "lower": "..."}]}
]

Rules for the cast:
- The main figure comes first and is the subject. Add others only when they return in
  several shots, four people at most. A crowd does not belong here.
- These words are copied into every picture. Another artist must draw the same face from
  them alone, so choose definite, visible features: "a long oval face, grey-green eyes set
  wide apart, a slightly crooked nose, ears that stick out a little, clean-shaven". Never
  "handsome", "expressive" or "ordinary".
- Write noun phrases without a full stop, and not the name.
- Say what is there, not what is missing: "clean-shaven", not "no beard".
- "changes" is normally []. The clothes stay the same for the whole video. Add a change
  only when the story itself makes the person change clothes, with the first card that
  shows it. Taking a jacket off is a change too.
"""


def _approach_note(approach):
    """The user's chosen prompt approach, as a directive both stages obey."""
    a = str(approach or "")
    if a.startswith("Abstract"):
        return ("APPROACH: Abstract - as a real abstract PAINTING, not a vague blur. "
                "First choose ONE art movement that matches how this song sounds - "
                "e.g. analytic cubism (Picasso, Braque) for fractured driving rhythm, "
                "Kandinsky's dynamic abstraction for bright kinetic energy, Rothko "
                "colour-fields for slow ache, Pollock action painting for aggression, "
                "Miro's playful biomorphs for pop, Malevich suprematism for cold "
                "minimalism. Name that movement and its painters IN EVERY card prompt "
                "and keep the whole video inside it. Each card is a non-figurative "
                "composition in that movement: its forms, its palette logic, its "
                "surface (impasto, stained canvas, flat planes). No people, no faces, "
                "no recognisable places or objects, no photographic realism; a lyric "
                "may only surface as a shape half-hidden in the abstraction. Loud "
                "segments = dense saturated full-frame compositions; quiet ones = "
                "sparse and breathing. The character reference describes the "
                "recurring FORM or colour motif, not a person.")
    if a.startswith("Lyrics"):
        return ("APPROACH: Lyrics-focused. Each shot literally shows what that "
                "segment's own words are about - stay close to the sung line, "
                "and do not import imagery from other verses.")
    if a.startswith(("Stage performance", "Solo performance", "Concert")):    # two old names
        return ("APPROACH: Stage performance. The entire video is the singer "
                "performing this song on ONE stage. The character reference "
                "is the singer: face, haircut and one stage outfit, kept "
                "absolutely identical in every card. The scene references are "
                "views of that single stage (wide from the front, front "
                "at the microphone, from the wings) - the location NEVER changes. "
                "Every card shows the singer mid-performance - singing into the "
                "microphone, moving with the music, hitting the chorus - matched to "
                "that segment's lyric and energy; only the lighting rig and "
                "the framing move with the song. The singer is alone, unless the "
                "DIRECTOR'S DECISIONS ask for a band, an audience, a crowd or fans. "
                "Without that, leave them out of every prompt, do not even write that "
                "there are none. The scene references always show the stage empty of people.")
    if a.startswith("Creative"):
        return ("APPROACH: Creative. Read the whole song as one story; let mood, "
                "symbolism and imagery leak between verses, favour symbolic and "
                "surreal touches over literal illustration of the line.")
    return ""


# What each subject_mode asks of the model. Auto asks nothing: it decides.
_SUBJECT_MODE_NOTES = {
    "Singer": "The recurring subject is the singer, seen performing.",
    "Single Person": "The video follows ONE person. Nobody else is a main figure.",
    "Band": "The recurring subject is the whole band: several musicians, the same ones in "
            "every card.",
    "Crowd": "The recurring subject is a crowd, not one person.",
    "No People": "NO PEOPLE anywhere: no faces, bodies or silhouettes. 'subject' is the "
                 "recurring place, object or motif instead, and there is no \"character\" "
                 "reference - use only \"scene\" and \"prop\".",
}


# Who joins the singer of a stage performance.
_BAND_NOTE = (
    "The singer, with a small band behind them on the same stage: the same musicians, "
    "instruments and places in every card, described in the same few words. The singer stays the "
    "subject of every card. Show the band only wide, or soft and out of focus behind the singer. "
    "Never frame a musician alone, and never bring hands or drumsticks on an instrument close.")
_AUDIENCE_NOTE = (
    "The singer, with an audience in front of the stage. Use it for viewpoints and camera "
    "movement as well: wide from within the audience over heads and raised hands, from behind "
    "the singer out over the crowd, along the stage edge as the singer works the front row. The "
    "crowd's energy follows the song. The singer stays the subject of every card.")


def _wants_no_people(subject_mode):
    return str(subject_mode).startswith("No People")


# Framing choice "follow the song". It replaces the "never the same shot size
# twice" rules below: those make the camera predictable in their own way.
FOLLOW_SONG = "song"
_FOLLOW_SONG_NOTE = (
    "Choose every shot size and angle from the song, not from a rotation. In quiet or steady "
    "passages hold a similar framing for two or three cards in a row. In choruses and other loud "
    "passages cut between very different framings. Save extreme close-ups and very wide shots for "
    "the biggest moments. Do not repeat any sequence of shot sizes.")


def build_direction(subject="", setting="", style="", visual_style="", motion_style="",
                    subject_mode="", vary_shots=True, instructions="", band=False,
                    audience=False):
    """
    Everything the user decided on the node, as one block for the model.

    Empty when nothing was typed or changed, so the model is left to read the
    song freely. The text is also part of the saved result's name.
    `band` and `audience` say who joins the singer of a stage performance.
    """
    def line(label, text):
        text = str(text or "").strip()
        return f"- {label}: {text}" if text else ""

    mode = next((note for start, note in _SUBJECT_MODE_NOTES.items()
                 if str(subject_mode).startswith(start)), "")
    rows = [
        line("Subject (keep every detail given here, add only what is missing)", subject),
        line("Setting (every shot lives in this world)", setting),
        line("Who appears", mode),
        line("Who is on the stage", _BAND_NOTE) if band else "",
        line("Who is at the stage", _AUDIENCE_NOTE) if audience else "",
        line("Style of the whole video", style),
        line("Extra look for the still images", visual_style),
        line("Movement and camera in the motion prompts", motion_style),
        line("Framing", _FOLLOW_SONG_NOTE) if vary_shots == FOLLOW_SONG else
        "" if vary_shots else ("- Framing: use the SAME shot size and camera angle in every card. "
                               "This replaces any rule about varying them."),
        line("Instructions", instructions),
    ]
    rows = [row for row in rows if row]
    if not rows:
        return ""
    return ("DIRECTOR'S DECISIONS\n"
            "The director has already decided the following. It overrides your own ideas and any "
            "rule above that it conflicts with. Only the JSON format stays as described.\n"
            + "\n".join(rows))


def _song_brief(data, max_segments=60):
    """The song as the model sees it: timeline, words, and what it sounds like."""
    segments = data.get("segments") or []
    music = data.get("music") or {}
    lines = []

    if music:
        lines.append(
            "SOUND: {tempo} BPM, {key} {mode}, energy {energy}, "
            "brightness {bright} Hz, percussive {perc}, mood '{emo}' "
            "(arousal {ar}, valence {va}){look}.".format(
                tempo=music.get("tempo", "?"), key=music.get("key", "?"),
                mode=music.get("mode", "?"), energy=music.get("energy", "?"),
                bright=music.get("brightness_hz", "?"),
                perc=music.get("percussive_ratio", "?"),
                ar=music.get("arousal", "?"), va=music.get("valence", "?"),
                emo=str(music.get("emotional_tone", "")).replace("_", " "),
                look="" if music.get("no_world") else ", suggested look '{}'".format(
                    str(music.get("look", "")).replace("_", " "))))
        if music.get("palette") and not music.get("no_world"):
            lines.append(f"PALETTE the sound suggests: {music['palette']}")
        # The genre's visual world, as measured from the audio - the model
        # grounds its style choice in this instead of free-associating.
        try:
            from .nodes import MUSIC_WORLDS
            world = None if music.get("no_world") else MUSIC_WORLDS.get(music.get("look", ""))
            if world:
                lines.append(f"GENRE WORLD the sound implies: {world}")
        except Exception:
            pass
        lines.append("")

    lines.append(f"TIMELINE: {len(segments)} segments. "
                 "(energy 0..1 is that segment's loudness relative to the song's peak)")
    for seg in segments[:max_segments]:
        lyric = seg.get("lyrics") or "(instrumental)"
        lines.append(
            "  [{idx:03d}] {start:6.2f}-{end:6.2f}s  {section:<18} e={energy:<5} {lyric}".format(
                idx=int(seg.get("segment_index", 0)) + 1,
                start=float(seg.get("start_time", 0.0)),
                end=float(seg.get("end_time", 0.0)),
                section=str(seg.get("section_label", "") or "-")[:18],
                energy=str(seg.get("local_energy", "-")),
                lyric=_clean(lyric, 160)))
    if len(segments) > max_segments:
        lines.append(f"  ... {len(segments) - max_segments} more segments")
    return "\n".join(lines)


def _validate_stage_a(obj, no_people=False, card_count=0, strict_cast=False):
    """`card_count` is given when the writer was also asked for a cast."""
    if not isinstance(obj, dict):
        raise ValueError("stage A did not return an object")

    subject = _clean(obj.get("subject"), 400)
    setting = _clean(obj.get("setting"), 400)
    if not subject or not setting:
        raise ValueError("stage A returned no subject or no setting")

    cast = characters.read_cast(obj.get("cast"), card_count, strict_cast) if card_count else []

    references = []
    seen = set()
    for raw in (obj.get("references") or []):
        if not isinstance(raw, dict):
            continue
        kind = str(raw.get("kind", "")).strip().lower()
        if kind not in REF_KINDS or (no_people and kind == "character"):
            continue
        ref_id = re.sub(r"[^a-z0-9_]+", "_", str(raw.get("id", "")).strip().lower()).strip("_")
        if not ref_id or ref_id in seen:
            continue
        prompt = _clean(raw.get("prompt"), 700)
        if not prompt:
            continue
        seen.add(ref_id)
        references.append({
            "id": ref_id,
            "kind": kind,
            # The card prompts write "The {name} is ...": "The Car" would double it.
            "name": re.sub(r"^(?:the|an?)\s+(?=\S)", "", _clean(raw.get("name"), 80), flags=re.I)
                    or ref_id.replace("_", " "),
            "prompt": prompt,
        })

    # The card deck always leans on a character reference; without one the
    # per-card assignment has nothing to fall back to.
    if no_people:
        if not references:
            references.append({"id": "setting", "kind": "scene",
                               "name": "main setting", "prompt": setting})
    elif not any(r["kind"] == "character" for r in references):
        references.insert(0, {"id": "character", "kind": "character",
                              "name": "main character", "prompt": subject})

    return {
        "cast": cast,
        "subject": subject,
        "setting": setting,
        "style": _clean(obj.get("style"), 300),
        "palette": _clean(obj.get("palette"), 300),
        "mood": _clean(obj.get("mood"), 80),
        "recurring_imagery": [_clean(x, 120) for x in (obj.get("recurring_imagery") or [])
                              if _clean(x, 120)][:5],
        "references": references,
    }


# --------------------------------------------------------------------------
# Stage B - one card and one motion prompt per segment.

_STAGE_B_SYSTEM = """You are writing shot prompts for a music video that has
already been planned. You will be given the plan, then a batch of segments.

For each segment write two prompts and reply with a single JSON array, nothing
else. One array entry per segment, in the order given:

[
  {"segment_index": <the number you were given>,
   "view": "the first sentence of the still image prompt for the keyframe that
            opens this segment: the shot size and angle, where the camera is,
            what it looks through or past, and where the subject is.
            Vary the framing from the segment before -
            never two identical shot sizes in a row.",
   "card": "the rest of that image prompt: what the subject is doing, what is
            visible around and behind them from this viewpoint, and the light.
            It follows straight on from the view and does not repeat it.",
   "motion": "how that still moves over the next few seconds: subject motion
              first, then camera motion. Present tense, concrete, one shot, no
              cuts.",
   "reference_id": "the id of the reference this shot must match"}
]

Rules:
- Write what is visible. No lyrics quoted, no song titles, no text in frame.
- The subject must be recognisably the same person in every card.
- Draw the imagery from this segment's own words. If a segment is instrumental,
  carry the mood and the recurring motifs instead.
- The motion prompt describes ONE continuous shot. Never write a cut, an edit,
  a transition or a montage.
- reference_id must be one of the ids listed in the plan.

Rules for the view (the image model draws exactly what it says and guesses the rest):
- Say where the camera is as a place in the scene: inside or outside, in front of,
  behind, beside or above what. "Low angle" alone is not a place.
- Say where the subject is, in or on what: a seat, a room, a doorway, a stage. Do
  this in every card, also when the card before already did. Each picture is drawn
  without seeing the others.
- When glass, a door or a wall is near, say which side the camera is on, which side
  the subject is on, and what the camera looks through.
- Never name only an object the camera is at. "From the dashboard looking at the
  man's face" put the man outside, in front of the car. "From in front of the car,
  through the windshield, looking inside at the man in the driver's seat" is clear.
  So is "From the hallway, through the open door, looking into the kitchen at the
  woman sitting at the table".
- One camera position per card. Choose it first, then write only what can be seen from
  there. Somebody seen from behind has no visible face; hands at the edge of a close-up
  have no face either.
- No mirror, reflection or screen that shows what the camera cannot see directly: that is
  a second camera position in one picture. Only when the reflection itself is the shot,
  say where the mirror is, and describe the person in the mirror and nowhere else.
- The card is one frozen moment. No camera movement ("then tilting up"), no "before" and
  "after". Movement belongs in the motion prompt.
- With nobody in the frame, say where the main object or place is instead. For
  abstract art, say how the composition fills the frame instead.
"""


_VARY_RULE = """Vary the framing from the segment before -
            never two identical shot sizes in a row."""
_FOLLOW_SONG_RULE = """Choose the framing from the
            song, as the director's Framing decision says."""


_SAME_PERSON_RULE = "- The subject must be recognisably the same person in every card.\n"
_PEOPLE_RULES = """- Every entry also has "people": who from PEOPLE is in the picture, and how they are
  seen, e.g. {"the driver": "face"}. Use {} when nobody is. The choices are:
    "face"  : close, the face is visible, the legs are not
    "body"  : the face and most of the body are visible
    "back"  : seen from behind or as a silhouette, the face is hidden
    "hands" : only hands, arms or another small part
- Call each person exactly by their name in PEOPLE, in the view and in the card. Never
  describe their face, hair, build or clothes: that description is added for you, the same
  every time. Write their pose, action and expression.
- A garment somebody is wearing cannot also lie or hang somewhere in the picture.
"""


def _stage_b_system(follow_song=False, cast=None):
    text = _STAGE_B_SYSTEM.replace(_VARY_RULE, _FOLLOW_SONG_RULE) if follow_song else _STAGE_B_SYSTEM
    return text.replace(_SAME_PERSON_RULE, _PEOPLE_RULES) if cast else text


def _song_shape(segments):
    """The whole song's loudness in a few lines. Shots are written in batches, and
    a batch alone does not show where the song's biggest moments are."""
    return ("SONG SHAPE (segment: section, energy; 1.0 is the loudest)\n" + "\n".join(
        f"  {int(seg.get('segment_index', n)) + 1}: {seg.get('section_label') or '-'}, "
        f"{seg.get('local_energy', '-')}" for n, seg in enumerate(segments)))


def _cards_before(shots, first_index, count=3):
    """The cards just before a batch, so held framing carries across batches."""
    rows = [f"  {i + 1}: {shots[i]['card'][:260]}"
            for i in range(first_index - count, first_index) if i in shots]
    return ("CARDS JUST BEFORE THESE (already written, for framing only)\n" + "\n".join(rows)
            if rows else "")


def _plan_summary(plan, follow_song=False):
    ref_lines = "\n".join(
        f'  - id "{r["id"]}" ({r["kind"]}): {r["name"]} - {r["prompt"][:180]}'
        for r in plan["references"])
    imagery = ", ".join(plan["recurring_imagery"]) or "(none)"
    return (f"PLAN\n"
            f"  subject : {plan['subject']}\n"
            f"  setting : {plan['setting']}\n"
            f"  style   : {plan.get('style') or '(director then picks per shot)'}\n"
            f"  palette : {plan['palette']}\n"
            f"  mood    : {plan['mood']}\n"
            f"  motifs  : {imagery}\n"
            f"REFERENCES\n{ref_lines}\n"
            + (characters.brief(plan["cast"]) + "\n" if plan.get("cast") else "") +
            f"Write the plan's style into EVERY card prompt so the whole deck "
            f"renders as one film"
            + (", and let the song decide the framing." if follow_song else
               ", and vary the shot size and angle from card "
               "to card so no two neighbouring cards are framed alike."))


def _batch_brief(segments):
    lines = ["SEGMENTS (counted as the director counts: number 5 is clip 5 and opens on card 5)"]
    for seg in segments:
        lines.append(
            "  segment_index {idx}: {start:.2f}-{end:.2f}s ({dur:.1f}s), {section}, "
            "energy {energy}\n    lyrics: {lyric}".format(
                idx=int(seg.get("segment_index", 0)) + 1,
                start=float(seg.get("start_time", 0.0)),
                end=float(seg.get("end_time", 0.0)),
                dur=float(seg.get("duration", 0.0)),
                section=str(seg.get("section_label", "") or "-"),
                energy=seg.get("local_energy", "-"),
                lyric=_clean(seg.get("lyrics") or "(instrumental)", 240)))
    return "\n".join(lines)


def _join_view(view, card):
    """The camera position opens the prompt, unless the model wrote it there itself."""
    if not view or card.lower().startswith(view.rstrip(".").lower()):
        return card
    return _clean(view + ("" if view[-1] in ".!?" else ".") + " " + card, 1100)


# --------------------------------------------------------------------------
# The second look - the finished cards once more, with one narrow question.
#
# A writer that invents a card also has to keep its viewpoint straight, and it cannot
# see the next card yet. Checking a finished card beside its neighbours is easier.

CHECK_BATCH_SIZE = 6

_CHECK_SYSTEM = """You check the picture prompts of a music video before they are drawn.

Every picture is drawn on its own from its text alone, and the clip between two pictures
moves from one to the next. Read each card beside the cards around it and ask:

1. Is there exactly one camera position, with the camera either inside or outside, on one
   side, and not moving?
2. Can everything in the text be seen from there? A face that is turned away, hidden or
   outside the frame cannot. Nor can a second view in a mirror, in glass or on a screen:
   "from the dashboard, looking at his hands on the wheel, his face in the rearview
   mirror" needs two cameras.
3. Does it agree with the cards just before and after it: what each person wears, where
   they sit or stand, which side of a vehicle or room we see, and which way things travel
   across the picture? A change that the story shows is no mistake, and neither is a new
   shot size, camera angle or place.

Reply with a single JSON array, nothing else. One entry for each card that FAILS, and no
entry for a card that is fine. When every card is fine, reply [].

[
  {"number": <the number of the card>,
   "problem": "what was wrong, in one short plain sentence",
   "view": "the corrected first sentence: shot size and angle, where the camera is, what
            it looks through or past, and where the subject is",
   "card": "the corrected rest of the prompt",
   "motion": "the movement, corrected only where it no longer fits the new picture"}
]

When you correct a card:
- Keep its idea, its moment, its light and its style words. Keep the camera position that
  serves the idea best and remove what cannot be seen from it.
- Keep everything that was right, word for word. Do not make a card prettier or shorter.
- When two neighbours disagree, correct only one of them, so that it fits the others.
- Correct only the cards listed under CARDS TO CHECK.
"""


def _check_system(cast=None):
    rules = _STAGE_B_SYSTEM[_STAGE_B_SYSTEM.index("Rules for the view"):]
    return _CHECK_SYSTEM + "\n" + rules + (_PEOPLE_RULES if cast else "")


def _check_brief(shots, indices):
    def card(i, full=True):
        shot = shots[i]
        row = f"  card {i + 1}: {shot['card']}"
        if full and shot.get("people") is not None:
            row += f"\n    people: {json.dumps(shot['people'])}"
        return row + (f"\n    motion: {shot['motion']}" if full else "")

    rows = []
    if indices[0] - 1 in shots:
        rows += ["THE CARD BEFORE THESE (only to compare)", card(indices[0] - 1, False)]
    rows += ["CARDS TO CHECK"] + [card(i) for i in indices]
    if indices[-1] + 1 in shots:
        rows += ["THE CARD AFTER THESE (only to compare)", card(indices[-1] + 1, False)]
    return "\n".join(rows)


def _read_corrections(obj, indices, shots, cast=None):
    """{index: (problem, corrected shot)}. What is not clearly a correction is left out."""
    if isinstance(obj, dict):
        obj = next((v for v in obj.values() if isinstance(v, list)), [obj] if obj else [])
    if not isinstance(obj, list):
        raise ValueError("the check did not return an array")
    out = {}
    for raw in obj:
        if not isinstance(raw, dict):
            continue
        problem = _clean(raw.get("problem"), 300)
        view, text = _clean(raw.get("view"), 400), _clean(raw.get("card"))
        try:
            idx = int(raw.get("number")) - 1
        except (TypeError, ValueError):
            continue            # a guess could overwrite the wrong card
        if idx not in indices or idx in out or not (problem and view and text):
            continue
        old = shots[idx]
        card = _join_view(view, text)
        if card == old["card"]:
            continue
        new = dict(old, card=card, motion=_clean(raw.get("motion")) or old["motion"])
        if cast:
            people = characters.read_people(raw.get("people"), cast)
            new.update(view="" if card == text else view, text=text,
                       people=old["people"] if people is None else people)
        out[idx] = (problem, new)
    return out


def check_cards(writer, shots, context="", direction="", cast=None):
    """
    Let the model read the finished cards once more and correct those that contradict
    themselves or their neighbours. Changes `shots` and returns what it did:
    {"fixed": [{"card", "problem", "before"}], "unchecked": [card numbers]}.

    A check that fails leaves the cards as they were written. They are usable, so it
    never stops the run.
    """
    done = {"fixed": [], "unchecked": []}
    order = sorted(shots)
    for start in range(0, len(order), CHECK_BATCH_SIZE):
        indices = order[start:start + CHECK_BATCH_SIZE]
        # The card before these is the corrected one.
        user = "\n\n".join(filter(None, (context, _check_brief(shots, indices), direction)))
        found = None
        for attempt in range(2):
            try:
                reply = writer.chat(_check_system(cast), user,
                                    max_new_tokens=400 * len(indices) + 200,
                                    seed_offset=9000 + start + attempt)
            except RuntimeError as exc:         # the next call would fail as well
                _safe_print(f"[LLMWriter] The check of the cards stopped: {exc}")
                done["unchecked"] += [i + 1 for i in order[start:]]
                return done
            try:
                found = _read_corrections(extract_json(reply), indices, shots, cast)
                break
            except (ValueError, TypeError) as exc:
                _safe_print(f"[LLMWriter] Checking cards {indices[0] + 1}-{indices[-1] + 1}, "
                            f"attempt {attempt + 1} unusable ({exc}).")
        if found is None:
            done["unchecked"] += [i + 1 for i in indices]
            continue
        for idx in sorted(found):
            problem, new = found[idx]
            done["fixed"].append({"card": idx + 1, "problem": problem,
                                  "before": shots[idx]["card"]})
            shots[idx] = new
        _safe_print(f"[LLMWriter] Checked cards {indices[0] + 1}-{indices[-1] + 1}: "
                    + (f"corrected {', '.join(str(i + 1) for i in sorted(found))}." if found
                       else "no contradictions found."))
    return done


def _validate_stage_b(obj, expected_indices, valid_ref_ids, strict=False, cast=None):
    """Map the reply back onto segment indices, keeping only usable entries.
    `strict` also asks for the camera position of every card."""
    if isinstance(obj, dict):
        obj = obj.get("segments") or obj.get("shots") or [obj]
    if not isinstance(obj, list):
        raise ValueError("stage B did not return an array")

    out = {}
    for position, raw in enumerate(obj):
        if not isinstance(raw, dict):
            continue
        card = _clean(raw.get("card"))
        motion = _clean(raw.get("motion"))
        if not card or not motion:
            continue
        view = _clean(raw.get("view"), 400)
        if strict and not view:
            raise ValueError("a card does not say where the camera is")
        people = characters.read_people(raw.get("people"), cast, strict) if cast else None
        text, card = card, _join_view(view, card)

        # Trust the stated number when it is one we asked for; small models
        # sometimes renumber the batch, so fall back to arrival order.
        try:
            idx = int(raw.get("segment_index")) - 1
        except (TypeError, ValueError):
            idx = None
        if idx not in expected_indices:
            idx = expected_indices[position] if position < len(expected_indices) else None
        if idx is None or idx in out:
            continue

        ref_id = str(raw.get("reference_id", "")).strip().lower()
        if ref_id not in valid_ref_ids:
            ref_id = None
        out[idx] = {"card": card, "motion": motion, "reference_id": ref_id}
        if cast:
            repeated = card == text         # the model wrote the view into the card itself
            out[idx].update(view="" if repeated else view, text=text, people=people)

    missing = [i for i in expected_indices if i not in out]
    if missing:
        raise ValueError(f"no usable entry for clip(s) {[i + 1 for i in missing]}")
    return out


def cards_with_people(shots, cast):
    """Every card prompt: the view, then who is in it, then what happens."""
    cards = []
    for i, shot in enumerate(shots):
        view = shot["view"]
        if view and view[-1] not in ".!?":
            view += "."
        cards.append(" ".join(filter(None, (
            view, characters.card_people(shot, cast, i + 1), shot["text"]))))
    return cards


def motions_with_people(motions, shots, cast):
    """Stage C's prompts with the words the cards use for the same people."""
    return [characters.into_clip(motion, characters.clip_people(
                shots[i], shots[min(i + 1, len(shots) - 1)], cast, i + 1))
            for i, motion in enumerate(motions)]


# --------------------------------------------------------------------------
# Stage C - MiniMax H3 only: the motion prompts again, in MiniMax's own format.
#
# H3 animates from one card to the next, so its prompt has to describe the way
# from the first picture to the second. Stage B writes a segment's motion before
# the next card exists; here both cards are known.

H3_BATCH_SIZE = 4

_STAGE_C_SYSTEM = """You write video prompts for MiniMax H3, in the format its makers recommend.

Each clip of a music video starts on a still picture (Picture 1) and ends on the
next one (Picture 2). You are given the prompts both pictures were made from, the
clip's length, the lyric, and a rough idea for the movement. Reply with a single
JSON array, nothing else. One entry per clip, in the order given:

[
  {"segment_index": <the number you were given>,
   "description": "the clip as one continuous shot, 80 to 150 words",
   "soundscape": "1 or 2 sentences: ambient sound, physical action sounds and
                  non-verbal human sounds that belong to what is seen"}
]

How to write "description":
- Start with the visual style of the pictures, then the opening composition, e.g.
  "Live-action, cinematic, a medium-wide shot begins in the position and framing
  established by Picture 1, with ...".
- Then the path between the pictures: how the subject moves, how the pose changes,
  what happens to objects, how the light and the composition change. Small, visible,
  physical steps that fit the clip's length. Do not describe the two still pictures
  one after the other.
- End by arriving: the subject and the camera settle into the pose, spacing and
  composition established by Picture 2 at the end of the shot.
- One shot only. No cut, no dissolve, no second shot, no timestamps.
- If the place or the subject differs between the pictures, give a visible way to get
  there within the shot: the camera passes a wall, the subject walks through a door,
  the light goes out and returns.
- Write camera movement as a sentence that says type, then amplitude, then speed, e.g.
  "The camera pushes in with small amplitude at slow speed toward the letter in her
  hands." Choose the move that leads from the first framing to the second. Use only
  these terms:
""" + "\n".join("    " + row for row in h3_prompt.CAMERA_GUIDE.split("\n")) + """
- Say where a larger move ends: "... arcs left with large amplitude at slow
  speed around the singer until she faces the camera".
- Introduce each person with a short phrase that identifies them on sight, then their
  hair, clothes and position: "the young woman with long black curls, in a patterned
  shirt and brown corduroy trousers, stands left of the microphone". Take the details
  from SUBJECTS and the picture prompts, and use the same phrase for that person in
  every clip. After that write "the young woman" or "she", never "the subject".
  What is not named can change during the clip. Do the same for key objects.
- No tags such as <Subject 1> or (S1). They belong to other H3 modes.
- Give every move both: amplitude is "with small amplitude" or "with large amplitude",
  speed is "at slow speed" or "at fast speed". Only a static shot, a POV and a shake go
  without.
- One camera move per clip. Two directions in one shot cancel each other out, so pick
  the one that leads to Picture 2 and let the subject and the light do the rest.
- Concrete things a camera can see. No mood words, no lyrics quoted, no dialogue.
- Present tense. Write "Picture 1" and "Picture 2" exactly like that.
"""


_INTRODUCE_RULE = _STAGE_C_SYSTEM[_STAGE_C_SYSTEM.index("- Introduce each person"):
                                  _STAGE_C_SYSTEM.index("- No tags such as")]
_NAME_RULE = """- Call each person exactly by their name in PEOPLE, already in the first sentence, never
  "the subject". Do not describe their face, hair, build or clothes: that description is
  added for you. Only when somebody's clothes change between the two pictures, say what
  they wear at the start and show the change.
- What is not named can change during the clip, so name the key objects with their details.
"""


def _stage_c_system(cast=None):
    return _STAGE_C_SYSTEM.replace(_INTRODUCE_RULE, _NAME_RULE) if cast else _STAGE_C_SYSTEM


def _h3_brief(positions, segments, cards, references=None, cast=None):
    lines = []
    if cast:
        # The cast says it better than the picture their reference sheet is made from.
        references = [ref for ref in references or [] if ref["kind"] != "character"]
    if references:
        lines = ["SUBJECTS (they look the same in every clip)"] + [
            f"  {ref['kind']}: {ref['name']} - {_clean(ref['prompt'], 400)}" for ref in references]
    if cast:
        lines.append(characters.brief(cast))
    lines.append("CLIPS")
    for i in positions:
        seg = segments[i]
        lines.append(
            "  segment_index {idx}: {dur:.1f}s, {section}, energy {energy}\n"
            "    Picture 1: {first}\n    Picture 2: {last}\n"
            "    lyric: {lyric}\n    rough idea: {idea}".format(
                idx=i + 1, dur=float(seg.get("duration", 0.0)),
                section=str(seg.get("section_label", "") or "-"),
                energy=seg.get("local_energy", "-"),
                first=_clean(cards[i]), last=_clean(cards[min(i + 1, len(cards) - 1)]),
                lyric=_clean(seg.get("lyrics") or "(instrumental)", 240),
                idea=_clean(seg.get("_idea"), 500) or "-"))
    return "\n".join(lines)


def _validate_stage_c(obj, positions, strict):
    """Descriptions by clip. `strict` also asks for what the guide asks for."""
    if isinstance(obj, dict):
        obj = next((v for v in obj.values() if isinstance(v, list)), [obj])
    if not isinstance(obj, list):
        raise ValueError("stage C did not return an array")
    entries = [raw for raw in obj if isinstance(raw, dict)]
    out = {}
    for position, raw in enumerate(entries):
        text = h3_prompt.use_guide_terms(_clean(raw.get("description"), 1800))
        if len(text) == 1800 and ". " in text:
            text = text[:text.rfind(". ") + 1]
        if not text:
            continue
        try:
            idx = int(raw.get("segment_index")) - 1
        except (TypeError, ValueError):
            idx = None
        if idx not in positions:
            idx = positions[position] if position < len(positions) else None
        if idx is None or idx in out:
            continue
        if strict and not h3_prompt.names_camera_move(text):
            raise ValueError(f"clip {idx + 1} names no camera movement from MiniMax's list")
        if strict and re.search(r"<Subject|\(S\d", text):
            raise ValueError(f"clip {idx + 1} uses a tag from another H3 mode")
        if strict and re.search(r"\b(cuts to|\[Shot 2\])", text, re.I):
            raise ValueError(f"clip {idx + 1} contains a cut")
        out[idx] = (text, _clean(raw.get("soundscape"), 400))
    missing = [i for i in positions if i not in out]
    if missing:
        raise ValueError(f"no usable entry for clip(s) {[i + 1 for i in missing]}")
    return out


def write_h3_motions(writer, segments, cards, ideas, music=None, direction="",
                     references=None, cast=None):
    """One MiniMax H3 prompt per segment, from a writer that is already loaded."""
    segments = [dict(seg, _idea=ideas[i] if i < len(ideas) else "")
                for i, seg in enumerate(segments)]
    prompts = []
    for start in range(0, len(segments), H3_BATCH_SIZE):
        positions = list(range(start, min(start + H3_BATCH_SIZE, len(segments))))
        user = _h3_brief(positions, segments, cards, references, cast)
        if direction:
            user += "\n\n" + direction
        got = None
        for attempt in range(2):
            reply = writer.chat(_stage_c_system(cast), user,
                                max_new_tokens=450 * len(positions) + 200,
                                seed_offset=5000 + start + attempt)
            try:
                got = _validate_stage_c(extract_json(reply), positions, strict=attempt == 0)
                break
            except Exception as exc:
                _safe_print(f"[LLMWriter] H3 clips {positions[0] + 1}-{positions[-1] + 1}: {exc}. "
                            + ("Asking the model once more." if attempt == 0 else "Giving up."))
        if got is None:
            raise LLMUnavailable("The model could not write the MiniMax H3 prompts for clips "
                                 f"{positions[0] + 1}-{positions[-1] + 1}.")
        for i in positions:
            description, soundscape = got[i]
            prompts.append(h3_prompt.build(description, soundscape))
        _safe_print(f"[LLMWriter] Wrote MiniMax H3 prompts {len(prompts)}/{len(segments)}.")
    return prompts


def _open_writer(model_name, seed, temperature, max_new_tokens=1600, server=None):
    if server:
        from .llm_server import ServerWriter
        return ServerWriter(server, model_name, seed=seed, temperature=temperature)
    return LocalWriter(model_name, max_new_tokens=max_new_tokens, seed=seed,
                       temperature=temperature)


def rewrite_motions_for_h3(storyboard_data, cards, ideas, model_name, seed=0,
                           temperature=0.85, server=None, direction="", references=None,
                           cast=None):
    """Stage C on its own, for cards that were written earlier."""
    data = json.loads(storyboard_data)
    with _open_writer(model_name, seed, temperature, server=server) as writer:
        return write_h3_motions(writer, data.get("segments") or [], cards, ideas,
                                data.get("music"), direction, references, cast)


# --------------------------------------------------------------------------

def write_storyboard(storyboard_data, model_name, seed=0, temperature=0.85,
                     max_new_tokens=1600, batch_size=BATCH_SIZE, approach="", server=None,
                     direction="", no_people=False, follow_song=False, h3=False,
                     fixed_looks=False, character_look=""):
    """
    Plan a whole music video with a local instruct model.

    Returns (card_prompts, animation_prompts, reference_plan, plan) with the
    same shapes the rule engine produces, so the render nodes downstream do not
    know or care which writer produced them.

    With `server` set, the model runs there instead of in this process.
    `direction` (see build_direction) goes last in every message, where a model
    weighs it most. `follow_song` lets the song pick each card's framing instead
    of the rule that neighbouring cards must differ. `h3` also writes the motion
    prompts for MiniMax H3, into plan["h3_motions"]; that is None when they failed,
    so the cards are not lost with them.

    With `fixed_looks` the model describes each person once, in plan["cast"], and the
    shots only name them. plan["shots"] then has the parts cards_with_people() and
    motions_with_people() put together; the returned cards and the H3 motions are still
    without the descriptions. `character_look` is what the user wants them to look like.
    plan["checks"] says which cards the second look corrected (see check_cards).
    """
    data = json.loads(storyboard_data) if isinstance(storyboard_data, str) else dict(storyboard_data)
    segments = data.get("segments") or []
    if not segments:
        raise LLMUnavailable("The timeline has no segments to write prompts for.")
    card_count = int(data.get("card_count") or (len(segments) + 1))

    with _open_writer(model_name, seed, temperature, max_new_tokens, server) as writer:

        # --- stage A -------------------------------------------------------
        brief = _song_brief(data)
        note = _approach_note(approach)
        if note:
            brief = note + "\n\n" + brief
        if direction:
            brief += "\n\n" + direction
            _safe_print(f"[LLMWriter] Following {direction}")
        if fixed_looks and character_look.strip():
            brief += ("\n\nTHE DIRECTOR DESCRIBED THE CAST\nUse every detail below in the "
                      "\"cast\" and add only what is missing. Lines without a name are about "
                      "the main figure.\n" + character_look.strip())
        plan = None
        for attempt in range(2):
            reply = writer.chat(_STAGE_A_SYSTEM + (_CAST_RULES if fixed_looks else ""), brief,
                                max_new_tokens=2000 if fixed_looks else 1200,
                                seed_offset=attempt)
            try:
                plan = _validate_stage_a(extract_json(reply), no_people,
                                         card_count if fixed_looks else 0,
                                         strict_cast=fixed_looks and attempt == 0)
                break
            except Exception as exc:
                _safe_print(f"[LLMWriter] Stage A attempt {attempt + 1} unusable ({exc}).")
        if plan is None:
            raise LLMUnavailable("The model never returned a usable song plan.")

        _safe_print(f"[LLMWriter] Subject : {plan['subject'][:110]}")
        _safe_print(f"[LLMWriter] Setting : {plan['setting'][:110]}")
        _safe_print(f"[LLMWriter] {len(plan['references'])} reference(s): "
                    + ", ".join(f"{r['id']}({r['kind']})" for r in plan["references"]))

        cast = plan["cast"]
        for person in cast:
            _safe_print(f"[LLMWriter] {characters.describe(person)}")

        # --- stage B -------------------------------------------------------
        plan_text = _plan_summary(plan, follow_song)
        if follow_song:
            plan_text += "\n\n" + _song_shape(segments)
        if note:
            plan_text = note + "\n\n" + plan_text
        valid_ref_ids = {r["id"] for r in plan["references"]}
        shots = {}
        batch_size = max(1, int(batch_size))

        # The deck is one card longer than the timeline: the extra card is the
        # frame the final segment animates into. Ask for it as its own shot -
        # reusing the last segment's card renders the same image twice.
        work = list(segments)
        if card_count > len(segments):
            finale = dict(segments[-1])
            finale["segment_index"] = len(segments)
            finale["lyrics"] = (_clean(segments[-1].get("lyrics"), 200)
                                + "  >> THIS IS THE CLOSING FRAME the video ends on. "
                                "Resolve the story; do not repeat the previous shot.")
            finale["section_label"] = "Closing frame"
            work.append(finale)

        for start in range(0, len(work), batch_size):
            batch = work[start:start + batch_size]
            indices = [int(s.get("segment_index", start + n)) for n, s in enumerate(batch)]
            user = plan_text + "\n\n" + _batch_brief(batch)
            before = _cards_before(shots, indices[0]) if follow_song else ""
            if before:
                user += "\n\n" + before
            if direction:
                user += "\n\n" + direction

            got = None
            for attempt in range(2):
                reply = writer.chat(_stage_b_system(follow_song, cast), user,
                                    max_new_tokens=320 * len(batch) + 200,
                                    seed_offset=1000 + start + attempt)
                try:
                    got = _validate_stage_b(extract_json(reply), indices, valid_ref_ids,
                                            strict=attempt == 0, cast=cast)
                    break
                except Exception as exc:
                    _safe_print(f"[LLMWriter] Cards {indices[0] + 1}-{indices[-1] + 1} "
                                f"attempt {attempt + 1} unusable ({exc}).")
            if got is None:
                raise LLMUnavailable(
                    f"The model could not write cards {indices[0] + 1}-{indices[-1] + 1}. "
                    "Try a larger model, or switch prompt_writer back to the rule tables.")
            shots.update(got)
            _safe_print(f"[LLMWriter] Wrote cards {indices[0] + 1}-{indices[-1] + 1} "
                        f"({len(shots)}/{len(work)}).")

        # An abstract card has no camera position or clothes to contradict.
        # The plan goes along without its last line, which asks to write, not to check.
        facts = _plan_summary(plan, follow_song).split("Write the plan's style")[0].rstrip()
        plan["checks"] = (None if str(approach).startswith("Abstract") else
                          check_cards(writer, shots, "\n\n".join(filter(None, (note, facts))),
                                      direction, cast))

        if h3:
            try:
                plan["h3_motions"] = write_h3_motions(
                    writer, segments, [shots[i]["card"] for i in range(card_count)],
                    [shots[i]["motion"] for i in range(len(segments))],
                    data.get("music"), direction, plan["references"], cast)
            except (RuntimeError, KeyError) as exc:
                plan["h3_motions"] = None
                _safe_print(f"[LLMWriter] The MiniMax H3 prompts were not written: {exc}")

    # --- assemble the same outputs the rule engine returns ------------------
    character_id = next((r["id"] for r in plan["references"] if r["kind"] == "character"),
                        plan["references"][0]["id"])
    card_prompts, animation_prompts, assignment = [], [], {}

    for i in range(card_count):
        source = shots.get(i, {})
        card = source.get("card") or ""
        if not card:
            raise LLMUnavailable(f"No card prompt was produced for card {i + 1}.")
        card_prompts.append(card)
        assignment[str(i)] = source.get("reference_id") or character_id

    if cast:
        plan["shots"] = [{k: shots[i][k] for k in ("view", "text", "card", "people")}
                         for i in range(card_count)]
    for seg in segments:
        idx = int(seg.get("segment_index", 0))
        animation_prompts.append(shots[idx]["motion"])

    # The singer stays on the sheet even when no card was built on them: singing and
    # reference clips take their picture from there.
    used = {*assignment.values(), *(r["id"] for r in plan["references"] if r["kind"] == "character")}
    references = [r for r in plan["references"] if r["id"] in used]
    return (card_prompts,
            animation_prompts,
            {"references": references, "assignment": assignment},
            plan)
