"""
Video prompts for MiniMax H3, in the format MiniMax recommends.

https://github.com/MiniMax-AI/MiniMax-H3/blob/main/skills/h3-prompt-writing/references/base-en.txt

This pack gives H3 a first and a last frame, which that guide calls FL2VA. Such a
prompt is one line that ties the two pictures to the clip's length, then three
named fields:

    How the reference pictures align with the target video - ...

    integrated_multimodal_description: [Shot 1] ...

    overall_soundscape: ...

    non_diegetic_music: ...

The writers store the three fields. The render node adds the first line, because
only it knows how long the clip really is once H3 has rounded the frame count.
"""

import re

DESCRIPTION, SOUNDSCAPE, MUSIC = (
    "integrated_multimodal_description:", "overall_soundscape:", "non_diegetic_music:")

# Section 4.3 of the guide, as the verbs it uses in sentences.
CAMERA_GUIDE = """zooms in / zooms out: the focal length changes, the camera body stays
pushes in / pulls out: the camera moves forward / backward
pans left / pans right: the camera stays in place and pivots horizontally
trucks left / trucks right: the camera moves sideways
tilts up / tilts down: the camera stays in place and pivots vertically
pedestals up / pedestals down: the whole camera moves up / down
arcs left / arcs right: the camera moves in a curve around the subject
follows in a tracking shot: the camera follows a moving subject
holds a static shot: nothing about the camera moves
shakes slightly / shakes strongly: slight / strong camera shake
shows the subject's POV: the subject's own point of view
rolls clockwise / rolls counterclockwise: the camera turns around the lens axis"""

_CAMERA_RE = re.compile(
    r"\b(zoom(s|ing)? (in|out)|push(es|ing)? in|pull(s|ing)? out|"
    r"pan(s|ning)? (left|right)|truck(s|ing)? (left|right)|tilt(s|ing)? (up|down)|"
    r"pedestal(s|ing)? (up|down)|arc shot|(arc|orbit)(s|ing)?|tracking shot|static shot|"
    r"shak(es|ing) (slightly|strongly)|pov|roll(s|ing)? (clockwise|counterclockwise))\b", re.I)

_LANDING = ("By the end of the shot the pose, spacing and composition settle into those "
            "established by Picture 2.")


# Film-set words a writer falls back to, and the guide's term for the same move.
_ADVERB = r"((?:\s+(?:slowly|slightly|gently|steadily|smoothly|quickly|then))?)"
_SYNONYMS = [(re.compile(r"\b(camera" + _ADVERB + r"\s+)" + verb, re.I), r"\1" + term)
             for verb, term in (
    (r"(?:cranes|lowers|sinks|pushes)" + _ADVERB + r"\s+down(?:wards?)?\b", r"pedestals down\3"),
    (r"(?:cranes|rises|lifts)" + _ADVERB + r"\s+up(?:wards?)?\b", r"pedestals up\3"),
    (r"(?:pushes|moves|glides|dollies|cranes|trucks)" + _ADVERB + r"\s+(?:forwards?|in)\b(?! an?\b)",
     r"pushes in\3"),
    (r"(?:pulls|moves|glides|dollies|cranes|trucks)" + _ADVERB + r"\s+(?:back(?:wards?)?|out)\b",
     r"pulls out\3"),
    (r"retreats\b", "pulls out"),
    (r"orbits" + _ADVERB + r"\s+(left|right)\b", r"arcs \4\3"),
    (r"tilts" + _ADVERB + r"\s+up(?:wards?)?\b", r"tilts up\3"),
    (r"tilts" + _ADVERB + r"\s+down(?:wards?)?\b", r"tilts down\3"),
)]


def use_guide_terms(text):
    """The same camera move in MiniMax's words: "cranes downward" -> "pedestals down"."""
    for pattern, term in _SYNONYMS:
        text = pattern.sub(term, text)
    # The guide leaves medium amplitude and speed out.
    return re.sub(r"\s+(?:with medium amplitude|at (?:medium|normal) speed)\b", "", text)


def names_camera_move(text):
    """True when the text uses one of the guide's camera terms."""
    return bool(_CAMERA_RE.search(text or ""))


def subject_phrase(who):
    """
    "a lone driver, eyes on the horizon" -> "the lone driver".

    With a first and last frame, MiniMax's guide keeps calling a subject by a short
    visible description. <Subject 1> tags belong to its reference-image mode, and
    (S1) to someone who speaks or sings.
    """
    text = re.split(r",|\.|;| - |\b(?:with|wearing|in|on|at|who|moving|performing|carrying|holding)\b",
                    _one_line(who), maxsplit=1)[0]
    # Without an article it may be a name or a sentence, which "the" would break.
    noun = re.match(r"(?:an?|the|one)\s+(\S.*)", text.strip(), flags=re.I)
    return f"the {noun[1]}" if noun and len(noun[1].split()) <= 6 else "the subject"


def is_h3_prompt(text):
    return str(text or "").lstrip().startswith(DESCRIPTION)


def _one_line(text):
    return " ".join(str(text or "").split())


def build(description, soundscape="", music=""):
    """The three fields, from a description with or without its shot label."""
    text = re.sub(r"^\W*(integrated_multimodal_description:)?\s*(\[Shot 1\])?\s*", "",
                  _one_line(description), flags=re.I)
    text = use_guide_terms(text)
    text = re.sub(r"<(Picture \d+)>", r"\1", text)      # the guide's spelling for two frames
    if "Picture 2" not in text:
        text = f"{text.rstrip()} {_LANDING}"
    return (f"{DESCRIPTION} [Shot 1] {text}\n\n"
            f"{SOUNDSCAPE} {_one_line(soundscape) or 'Low ambient sound of the location continues throughout.'}\n\n"
            f"{MUSIC} {_one_line(music) or 'N/A'}")


def finish(prompt, seconds):
    """What H3 is sent. A prompt from an older run gets the fields here."""
    prompt = use_guide_terms(str(prompt or "").strip())
    if not is_h3_prompt(prompt):
        prompt = build(prompt)
    return ("How the reference pictures align with the target video \u2014 Picture 1 (from Shot 1) "
            "aligns with the 0.00-second mark of the target video; Picture 2 (from Shot 1) aligns "
            f"with the {float(seconds):.2f}-second mark of the target video.\n\n{prompt}")


def build_reference(prompt, pictures, words="", action=""):
    """
    A prompt for H3's ref2va model, from a stored first/last-frame prompt.

    `pictures` names the reference pictures in order ("singer", "place"); the start
    frame follows them. With `words` the clip is sung. The sections and their wording
    are the ones that gave steady lip-sync in tests: a bare description leaves the
    lips still. There is no end card here, so the text may not point at one.
    """
    prompt = use_guide_terms(str(prompt or "").strip())
    if not is_h3_prompt(prompt):
        prompt = build(prompt)
    text, _, rest = prompt[len(DESCRIPTION):].partition(SOUNDSCAPE)
    soundscape, _, music = rest.partition(MUSIC)
    text = _one_line(action) or _one_line(text).replace(_LANDING, "")
    text = re.sub(r"^\s*\[Shot 1\]\s*", "", text).strip()

    tag = {kind: f"<Picture {n}>" for n, kind in enumerate([*pictures, "start"], 1)}
    who = "<Subject 1>"
    text = re.sub(r"<?\bPicture 1\b>?", tag["start"], text)
    text = re.sub(r"<?\bPicture 2\b>?", "the end of the shot", text)
    text = re.sub(r"\bthe subject\b", who, text, flags=re.I)
    if words:
        words = _one_line(words).replace('"', "'")
        # Lips that cannot be seen cannot follow the song; an own action decides for itself.
        sings = "sings" if _one_line(action) else "keeps the face in view and sings"
        text += f' {who} {sings} <Audio 1> "{words}"'

    defs = [f"{who} is the person {'speaking' if words else 'shown'} in this scene."]
    summary = [f"The target video is one continuous shot of {who}."]
    keep = [f"{who} (appears in [Shot 1]): fully_preserved - {who} retains the same face, skin, "
            "hair and clothes, and stays in the same place under the same lighting and colour "
            "temperature."]
    if "singer" in tag:
        defs.append(f"{tag['singer']} is a reference photograph of {who}.")
        summary.append(f"{tag['singer']} supplies the appearance of {who}.")
    if "place" in tag:
        defs.append(f"{tag['place']} is a reference photograph of the place, with no people in it.")
        summary.append(f"{tag['place']} supplies the place.")
        keep.append(f"{tag['place']}: reference - the place keeps the layout, furnishings and "
                    f"materials of {tag['place']}.")
    defs.append(f"{tag['start']} is the first frame of [Shot 1], carried over from the previous "
                "shot of this same continuous scene.")
    summary.append(f"{tag['start']} is the frame this shot continues from.")
    keep.append(f"{tag['start']} ([Shot 1] continuation anchor): fully_preserved - the shot "
                f"continues from {tag['start']}, keeping its place, framing, colour temperature "
                "and light.")
    if words:
        defs.append(f"<Audio 1> is a recording of {who}'s speaking voice.")
        summary.append(f"<Audio 1> supplies {who}'s voice timbre.")
        keep.append(f"<Audio 1>: reference - the target audio references the voice timbre in "
                    f"<Audio 1> so {who} speaks with the same voice.")
    task = "[reference generation + audio reference]" if words else "[reference generation]"
    ending = (f"{MUSIC} N/A" if words else
              f"{SOUNDSCAPE} {_one_line(soundscape)}\n\n{MUSIC} {_one_line(music) or 'N/A'}")
    return ("subject_definitions:\n" + "\n".join(defs)
            + f"\n\nsummary:\n{task} " + " ".join(summary)
            + "\n\nretention_analysis:\n" + "\n".join(keep)
            + f"\n\ndetailed_description:\n[Shot 1] {text}\n\n{ending}")


# --------------------------------------------------------------------------
# non_diegetic_music: instruments, speed and loudness, never mood words.

_INSTRUMENTS = {
    "dark_electronic": "Synthesizer bass, sequenced arpeggios and electronic drums",
    "driving_rock": "Distorted electric guitars, bass guitar and a full drum kit",
    "upbeat_pop": "Bright synthesizers, plucked bass and a crisp pop drum beat",
    "romantic_ballad": "Piano, sustained strings and light percussion",
    "melancholic": "Sparse piano notes and sustained low strings",
    "acoustic_intimate": "Fingerpicked acoustic guitar with light hand percussion",
    "ambient_dreamy": "Sustained synthesizer pads with widely spaced soft tones",
    "orchestral_classical": "Orchestral strings, woodwinds and brass",
    "roots_americana": "Acoustic guitar, upright bass and brushed drums",
}


def describe_music(music, energy=None):
    """The song in this clip, from the measured analysis."""
    if not music:
        return "N/A"
    tempo = float(music.get("tempo") or 0)
    text = _INSTRUMENTS.get(music.get("look"), "Guitar, bass, keyboards and drums")
    if tempo:
        pace = "slow" if tempo < 85 else "moderate" if tempo <= 115 else "fast"
        text += f" at a {pace} tempo of about {tempo:.0f} BPM"
    try:
        level = float(energy)
    except (TypeError, ValueError):
        return text + "."
    return text + (", played at full volume." if level >= 0.7 else
                   ", played quietly." if level <= 0.35 else ", at a steady medium volume.")


# --------------------------------------------------------------------------
# The rule tables' version of a motion prompt.

# When the framing barely changes between the two cards, the camera is free.
_LEVEL_MOVES = ("trucks right", "arcs left around {subject}", "trucks left",
                "holds a static shot on {subject}", "follows {subject} in a tracking shot",
                "arcs right around {subject}", "pedestals up", "pans left")
# Without anyone in frame there is nobody to circle or follow.
_EMPTY_MOVES = ("trucks right", "pedestals up", "pans left", "holds a static shot",
                "trucks left", "tilts up", "pans right", "pedestals down")

_STYLE_OPENERS = (
    ("clay", "Claymation"), ("anime", "2D-animated"), ("cel ", "2D-animated"),
    ("3d render", "3D CG"), ("watercolour", "Watercolor"), ("watercolor", "Watercolor"),
    ("pencil", "Animated pencil drawing"), ("oil painting", "Animated oil painting"),
    ("rococo", "Animated rococo painting"), ("art nouveau", "2D-animated art nouveau"),
    ("comic", "2D-animated comic book art"), ("abstract", "Abstract animation"),
    ("film noir", "Live-action, black-and-white film noir"),
    ("1970s", "Live-action, vintage film"),
)


def style_opener(style):
    text = str(style or "").lower()
    return next((name for key, name in _STYLE_OPENERS if key in text), "Live-action, cinematic")


def camera_move(tight_a, tight_b, idx, music=None, energy=None, subject="the subject"):
    """
    The guide's motion type + amplitude + speed. The two cards decide the type:
    H3 has to arrive on the second one, so a move that leads elsewhere ends in a
    jump. `tight_a` / `tight_b` run from 0 (very wide) to 6 (extreme close-up).
    """
    change = tight_b - tight_a
    if abs(change) >= 2:
        move = "pushes in" if change > 0 else "pulls out"
        amplitude = " with large amplitude" if abs(change) >= 4 else ""
    else:
        moves = _LEVEL_MOVES if subject else _EMPTY_MOVES
        move = moves[(idx * 3) % len(moves)].format(subject=subject)
        amplitude = " with small amplitude"
    if "static" in move:
        return f"The camera {move}"
    tempo = float((music or {}).get("tempo") or 100)
    level = 0.5 if energy in (None, "") else float(energy)
    speed = (" at fast speed" if tempo > 115 and level >= 0.5 else
             " at slow speed" if tempo < 85 or level <= 0.35 else "")
    return f"The camera {move}{amplitude}{speed}"
