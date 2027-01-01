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
import unicodedata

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


def _without_ending(text):
    """A motion prompt for a clip that gets no end picture: nothing may point to one."""
    text = re.sub(r"[^.\n]*\bpose, spacing and composition\b[^.\n]*\bPicture 2\b[^.\n]*\.", "", text)
    text = re.sub(r",?\s*(?:as\s+)?(?:established by|per|of)\s+<?Picture 2\b>?", "", text)
    text = re.sub(r"<?\bPicture 2\b>?", "the final framing", text)
    return re.sub(r" {2,}", " ", re.sub(r" +(?=\n|$)", "", text))


def finish(prompt, seconds, ends=True):
    """What H3 is sent. A prompt from an older run gets the fields here. Without `ends` the
    clip has a first frame only, which MiniMax's guide calls I2VA."""
    prompt = use_guide_terms(str(prompt or "").strip())
    if not is_h3_prompt(prompt):
        prompt = build(prompt)
    if not ends:
        prompt = re.sub(r"<?\bPicture 1\b>?", "<Picture 1>", _without_ending(prompt))
        return ("For the target video, at 0.00 seconds into the target video, <Picture 1> (from "
                f"[Shot 1]) is fully referenced.\n\n{prompt}")
    return ("How the reference pictures align with the target video \u2014 Picture 1 (from Shot 1) "
            "aligns with the 0.00-second mark of the target video; Picture 2 (from Shot 1) aligns "
            f"with the {float(seconds):.2f}-second mark of the target video.\n\n{prompt}")


# <d>[Language] words</d> is how both of MiniMax's guides write speech and song, and <d>
# is a token of its own to H3. Whisper names the language with a code.
_LANGUAGES = {
    "ar": "Arabic", "cs": "Czech", "da": "Danish", "de": "German", "el": "Greek", "en": "English",
    "es": "Spanish", "fi": "Finnish", "fr": "French", "he": "Hebrew", "hi": "Hindi",
    "hu": "Hungarian", "id": "Indonesian", "it": "Italian", "ja": "Japanese", "ko": "Korean",
    "nl": "Dutch", "no": "Norwegian", "pl": "Polish", "pt": "Portuguese", "ro": "Romanian",
    "ru": "Russian", "sv": "Swedish", "th": "Thai", "tl": "Tagalog", "tr": "Turkish",
    "uk": "Ukrainian", "vi": "Vietnamese", "yue": "Cantonese", "zh": "Chinese",
}
# For typed lyrics, which nobody detected a language for.
_SCRIPTS = {"HIRAGANA": "ja", "KATAKANA": "ja", "HANGUL": "ko", "CJK": "zh", "CYRILLIC": "ru",
            "ARABIC": "ar", "DEVANAGARI": "hi", "GREEK": "el", "HEBREW": "he", "THAI": "th"}


def sung_words(words, language=""):
    """'no way around it' -> '<d>[English] no way around it</d>'."""
    words = _one_line(words)
    own = re.match(r"\[(?!unclear\b)([A-Z][A-Za-z ]+)\]\s*", words)
    if own:
        words = words[own.end():]
    # The words stay exactly as sung; only decoration goes, as the guide asks.
    words = re.sub(r"</?d>|[\"\u201c\u201d~*_\u2022\u2669-\u266f]", " ", words)
    words = re.sub(r"\.{2,}|\u2026", ".", words)
    words = re.sub(r"([,.?!])\1+", r"\1", words)
    words = re.sub(r"\s+([,.?!])", r"\1", _one_line(words))
    name = own[1] if own else _LANGUAGES.get(str(language or "").lower())
    if not name:
        scripts = {unicodedata.name(c, "").split(" ")[0].split("-")[0] for c in words if c.isalpha()}
        name = _LANGUAGES[next((code for key, code in _SCRIPTS.items() if key in scripts), "en")]
    return f"<d>[{name}] {words}</d>"


_PERSON_RE = re.compile(r"\b(?:the|a|an) (?:[a-z-]+ ){0,2}?(?:singer|vocalist|frontman|performer|musician|"
                        r"man|woman|boy|girl|figure)\b(?!-)(['\u2019]s\b)?", re.I)


def _split_style(text):
    """("Live-action, cinematic", "a wide shot begins ...") - the style may be empty."""
    match = re.match(r"([^<]{3,160}?)[,.]\s+(?=(?:an?|the)\s)", text, flags=re.I)
    if not match or re.search(r"\b(?:shot|close-up|camera|Picture|begins)\b", match[1], re.I):
        return "", text
    return match[1], text[match.end():]


def _and(items):
    """["a", "b", "c"] -> "a, b and c"."""
    return " and ".join(filter(None, [", ".join(items[:-1]), items[-1]]))


def _object_phrase(name):
    """"Chrome Microphone on Black Stand" -> "the chrome microphone on black stand"."""
    name = re.sub(r"^(?:an?|the)\s+", "", _one_line(name), flags=re.I).lower()
    return f"the {name or 'object'}"


_CLOTHING = (r"(?:clothing|clothes|outfit|wardrobe|costume|jacket|coat|shirt|t-shirt|blouse|sweater|"
             r"hoodie|vest|suit|dress|gown|skirt|jeans|trousers|pants|boots|shoes|hat|cap|scarf|gloves)")


def is_clothing(text):
    """True for "Worn Leather Jacket" and "the clothing worn by her", not "Jacket Pocket Contents"."""
    head = re.split(r"\b(?:on|with|in|of|worn|for|from|above|under|behind|near|at)\b|[,.;:(]", re.sub(
        r"^(?:(?:an?|the|same)\s+|worn\s+)+", "", _one_line(text), flags=re.I), maxsplit=1)[0]
    return bool(re.search(rf"\b{_CLOTHING}(?: reference)?$", head.strip(), flags=re.I))


_VIEWS = {"front": "front view", "three_quarter": "three-quarter view", "profile": "side profile",
          "side": "side view", "back": "view from behind", "portrait": "head and shoulders",
          "detail": "close detail", "in_hand": "held in a pair of hands", "wide": "wide view",
          "reverse": "wide view from another side", "high": "view from above",
          "eye_level": "eye-level view", "empty": "empty view"}


def _picture_line(tag, kind, name, view, note, subject, nth):
    """What one reference picture shows, so H3 can tell it from the others."""
    if note:
        return f"{tag} shows {note.rstrip('.')}."
    view = "seen from the stage" if (kind, view) == ("crowd", "reverse") else _VIEWS.get(view, "")
    more = f", {view}" if view else ""
    if kind == "clothes":
        return f"{tag} provides the clothing worn by {subject}: {_object_phrase(name)}{more}."
    if kind == "place":
        which = "another" if nth else "an"
        return (f"{tag} is {which} unpopulated set reference"
                + (f": {_object_phrase(name)}{more}." if name else f" of {subject}."))
    if kind == "crowd":
        return f"{tag} is a set reference with the audience in it, and no performer{more}."
    if kind == "singer" and not view:
        return f"{tag} is {'another' if nth else 'a'} picture of {subject}."
    return f"{tag} shows {subject}{more}."


def build_reference(prompt, pictures, words="", action="", language=""):
    """
    A prompt for H3's ref2va model, from a stored first/last-frame prompt, in the six
    sections of MiniMax's guide for it (ref-en.txt, next to the guide named above).

    `pictures` lists the reference pictures in order as (kind, name, view, note), with
    "singer", "clothes", "place", "crowd" (the place with its audience) or "prop" as the
    kind; the start frame follows them. A note is the user's own description of the
    picture. With `words` the clip is sung.
    There is no end card here, so the text may not point at one.
    """
    prompt = use_guide_terms(str(prompt or "").strip())
    if not is_h3_prompt(prompt):
        prompt = build(prompt)
    text, _, rest = prompt[len(DESCRIPTION):].partition(SOUNDSCAPE)
    soundscape, _, music = rest.partition(MUSIC)
    text = re.sub(r"^\s*\[Shot 1\]\s*", "", _one_line(text).replace(_LANDING, "")).strip()
    # This mode wants the style before [Shot 1].
    style, text = _split_style(text)
    text = _one_line(action) or text[:1].upper() + text[1:]

    # Several pictures of one thing define one subject, as the guide asks. A clip is a
    # single shot in a single place, so all its places are one.
    tags, props = {"singer": [], "clothes": [], "place": [], "crowd": []}, {}
    for n, (kind, name, _view, _note) in enumerate(pictures, 1):
        shown = tags[kind] if kind in tags else props.setdefault(_object_phrase(name), [])
        shown.append(f"<Picture {n}>")
    start, who, voice = f"<Picture {len(pictures) + 1}>", "<Subject 1>", "<Subject 1> (S1)"
    places = tags["place"] + tags["crowd"]
    place = "<Subject 2>" if places else ""
    objects = [(f"<Subject {n}>", name, shown)
               for n, (name, shown) in enumerate(props.items(), 3 if place else 2)]
    # The guide keeps these pictures inside the subject they define; each still gets its
    # own sentence there, or H3 mixes them up.
    about = {}
    for n, (kind, name, view, note) in enumerate(pictures, 1):
        subject = {"singer": who, "clothes": who, "place": place, "crowd": place}.get(kind) or next(
            tag for tag, _name, shown in objects if f"<Picture {n}>" in shown)
        rows = about.setdefault(subject, [])
        nth = tags[kind].index(f"<Picture {n}>") if kind in tags else 0
        rows.append(" " + _picture_line(f"<Picture {n}>", kind, name, view, _one_line(note),
                                        subject, nth))
    about = {subject: "".join(rows) for subject, rows in about.items()}
    # An action may name the pictures by the numbers H3 gets, so only stored text is mapped.
    if _one_line(action):
        text = re.sub(r"\bstart frame\b", start, text, flags=re.I)
    else:
        text = re.sub(r"<?\bPicture 1\b>?", start, text)
        text = re.sub(r"<?\bPicture 2\b>?", "the end of the shot", text)
    text = re.sub(r"\bthe subject\b", who, text, flags=re.I)
    if who not in text:     # tie the person in the text to the one in the pictures
        text = _PERSON_RE.sub(lambda m: who + m[1] if m[1] else f"{who}, {m[0].lower()},",
                               text, count=1)
        text = text.replace(",,", ",").replace(",.", ".")
    if place and (objects or tags["crowd"] or len(places) > 1):
        text += f" The whole shot takes place in {place}."
    if tags["crowd"]:
        text += (f" The audience in {_and(tags['crowd'])} stands in front of the stage and is "
                 "visible whenever the framing includes it.")
    for tag, name, _shown in objects:
        text += (f" {tag}, {name}, belongs to the scene and is visible whenever the framing "
                 "is wide enough to include it.")
    if words:
        # Lips that cannot be seen cannot follow the song; an own action decides for itself.
        sings = "sings" if _one_line(action) else "keeps the face in view and sings"
        text += f" {voice} {sings} <Audio 1>: {sung_words(words, language)}"

    # A picture that only shows a person or a place is named inside that subject; only the
    # start frame is a picture in its own right.
    defs = [f"{who} is the {'singer' if words else 'person'} in "
            f"{_and(tags['singer'] or [start])}, with the "
            "same face, skin, hair and clothes." + about.get(who, "")]
    summary = [f"The target video is one continuous shot of {who}"
               + (f" in {place}" if place else "")
               + (" with " + _and([tag for tag, _name, _shown in objects]) if objects else "")
               + f" that begins on {start}."]
    keep = [f"{who} (appears in [Shot 1]): fully_preserved - the face, skin, hair and clothes "
            "stay the same."]
    if place:
        seen = ", seen from different positions" if len(places) > 1 else ""
        defs.append(f"{place} is the place in {_and(places)}{seen}, with its layout, "
                    "furnishings and materials." + about[place])
        keep.append(f"{place} (appears in [Shot 1]): fully_preserved - the layout, "
                    "furnishings and materials stay the same.")
    for tag, name, shown in objects:
        defs.append(f"{tag} is {name} in {_and(shown)}, with its shape, materials and colours."
                    + about[tag])
        keep.append(f"{tag} (appears in [Shot 1]): fully_preserved - the shape, materials and "
                    "colours stay the same.")
    defs.append(f"{start} is the continuity reference and the first frame of [Shot 1], carried over from the previous shot of "
                "this same continuous scene.")
    keep.append(f"{start} ([Shot 1] first frame): fully_preserved - the shot continues from "
                f"{start}, keeping its place, framing, colour temperature and light.")
    task = "keyframe completion + reference generation"
    if words:
        # The song itself is locked into the clip, so it is reused, not imitated.
        task += " + audio reuse"
        defs.append(f"<Audio 1> is the song in this clip: the singing voice of {voice} and the "
                    "instruments behind it.")
        summary.append(f"{who} sings along with <Audio 1>, which is reused as the soundtrack.")
        keep.append("<Audio 1>: fully_copy - <Audio 1> is reused 1:1 as the target video's "
                    "complete final audio track.")
        soundscape = "No ambience or physical sounds are added to <Audio 1>."
        music = "The instruments in <Audio 1> are directly reused as the audience-only score."
    opening = f"The target video style is {style[0].lower() + style[1:]}.\n" if style else ""
    return ("subject_definitions:\n" + "\n".join(defs)
            + f"\n\nsummary:\n[{task}] " + " ".join(summary)
            + "\n\nretention_analysis:\n" + "\n".join(keep)
            + f"\n\ndetailed_description:\n{opening}[Shot 1] {text}"
            + f"\n\n{SOUNDSCAPE}\n{_one_line(soundscape) or 'Low ambient sound continues throughout.'}"
            + f"\n\n{MUSIC}\n{_one_line(music) or 'N/A'}")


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
