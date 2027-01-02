"""
Changes made to single storyboard cards and clips of a project, from the editors in
CLIP TABLE.

Kept in <run>/card_edits.json, next to the pictures in <run>/card_tries/ and the videos in
<run>/clip_tries/. The prompts in project.json stay as they were written, so nothing else
has to know that something was redone: <run>/cards/ and <run>/clips/ always hold what is
in use.

A new picture or clip never replaces the old one by itself. It waits until one is chosen, and
every try is kept.

Card and clip numbers in this file are positions from 0; the names of tries and
everything on screen count from 1.
"""

import contextlib
import json
import os
import random
import re
import shutil
import threading
import time

import numpy as np

FILE = "card_edits.json"
TRIES = "card_tries"
CLIP_TRIES = "clip_tries"

_lock = threading.RLock()
# Part of the cards node's cache key: ComfyUI must not reuse a deck from before a change.
version = 0


def load(run_dir):
    try:
        with open(os.path.join(run_dir or "", FILE), encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        data = {}
    data.setdefault("cards", {})
    data.setdefault("clips", {})
    data.setdefault("clip_edits", {})
    return data


@contextlib.contextmanager
def _change(run_dir):
    """The edits, saved when the block ends without an error."""
    global version
    with _lock:
        data = load(run_dir)
        yield data
        path = os.path.join(run_dir, FILE)
        with open(path + ".tmp", "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, ensure_ascii=False)
        os.replace(path + ".tmp", path)
        version += 1


def card(data, index):
    return data["cards"].get(str(index)) or {}


def words(entry, written):
    """What the next picture is rendered with. Edits of a prompt that was since
    written again belong to another card, so they are not used."""
    return entry["words"] if entry.get("words") and entry.get("words_for") == written else written


def card_model(entry, otherwise):
    """What the next picture of this card is rendered with: the editor's choice for it, or
    the one on the cards node."""
    return (entry.get("look") or {}).get("model") or otherwise


def _set_words(entry, text, written):
    entry.pop("words", None)
    entry.pop("words_for", None)
    if text.strip() and text != written:
        entry.update(words=text, words_for=written)


def motion_prompts(data, written):
    """The motion prompt of every clip, with the edited ones in place."""
    edits = data.get("motion", {})
    return [words(edits.get(str(i)) or {}, text) for i, text in enumerate(written)]


def motion_key(run_dir):
    data = load(run_dir)
    return json.dumps([data.get("motion", {}), {
        i: entry.get("look") for i, entry in data["clip_edits"].items()}], sort_keys=True)


def _rendered_with(data, clip, file, written):
    """The motion prompt the clip in clips/ was made from; None when nobody noted it."""
    entry = data.get("motion", {}).get(str(clip)) or {}
    return entry.get("used") if motion_is_newer(data, clip, file) else words(entry, written)


def motion_is_newer(data, clip, file):
    """True when the motion prompt was changed after this clip was rendered."""
    made = (data.get("motion", {}).get(str(clip)) or {}).get("made")
    try:
        return made is not None and made == os.path.getmtime(file)
    except OSError:
        return False


def ticked(data):
    return sorted(int(i) for i, entry in data["cards"].items() if entry.get("redo"))


def waiting(data):
    """Cards with a new picture that nobody has chosen or turned down yet."""
    return sorted(int(i) for i, entry in data["cards"].items() if entry.get("waiting"))


def new_seed():
    return random.randrange(2 ** 48)


def _try(entry, number):
    return next((one for one in entry.get("tries", []) if one["n"] == number), {})


def try_path(run_dir, entry, number, folder=TRIES):
    one = _try(entry, number)
    return os.path.join(run_dir, folder, one["file"]) if one else ""


def pinned(run_dir, entry, base):
    """
    The picture someone chose for this card, or "" to render it like any other.
    It counts for the deck it was chosen for: another prompt, seed or size on
    RENDER ALL CARDS asks for new cards.
    """
    if not entry.get("chosen") or entry.get("base") != base:
        return ""
    path = try_path(run_dir, entry, entry["chosen"])
    return path if os.path.isfile(path) else ""


def base(written, seed, width, height):
    return {"prompt": written, "seed": int(seed), "width": int(width), "height": int(height)}


def _put(source, target):
    """Copy a try over the file in use. Windows refuses that while the page is reading the
    old one, which takes a moment."""
    os.makedirs(os.path.dirname(target), exist_ok=True)
    shutil.copyfile(source, target + ".tmp")
    for wait in (0.1, 0.3, 0.6, 1, 2, None):
        try:
            return os.replace(target + ".tmp", target)
        except PermissionError:
            if wait is None:
                raise
            time.sleep(wait)


def _in_use(entry):
    """Number of the picture in use. The first one gets its number when it is first redone."""
    return entry.get("chosen") or len(entry.get("tries", [])) + 1


# ---- changes --------------------------------------------------------------

def save_words(run_dir, index, text, written):
    with _change(run_dir) as data:
        _set_words(data["cards"].setdefault(str(index), {}), text, written)


def save_motion(run_dir, clip, text, written, file):
    """`file` is where the clip is saved, once it is rendered."""
    with _change(run_dir) as data:
        entry, used = {}, _rendered_with(data, clip, file, written)
        _set_words(entry, text, written)
        if os.path.isfile(file) and words(entry, written) != used:
            entry.update(made=os.path.getmtime(file), used=used)
        data.setdefault("motion", {})[str(clip)] = entry


def tick(run_dir, index, on):
    with _change(run_dir) as data:
        data["cards"].setdefault(str(index), {})["redo"] = bool(on)


def save_card_look(run_dir, index, look):
    """{"model": one of h3_image.CHOICES, "pictures": [index into the sheet]}, for the next
    picture of this card."""
    with _change(run_dir) as data:
        data["cards"].setdefault(str(index), {})["look"] = look


def add_try(run_dir, index, array, card_file, text, seed, made_for, model=""):
    """Save a new picture of this card beside the one in use. Returns its number."""
    from PIL import Image
    with _change(run_dir) as data:
        entry = data["cards"].setdefault(str(index), {})
        tries = entry.setdefault("tries", [])
        folder = os.path.join(run_dir, TRIES)
        os.makedirs(folder, exist_ok=True)

        def add(used_words, used_seed, used_model=""):
            number = len(tries) + 1
            tries.append({"n": number, "file": f"card_{index + 1:04d}_try_{number:02d}.png",
                          "words": used_words, "seed": used_seed, "model": used_model,
                          "time": int(time.time())})
            return number, os.path.join(folder, tries[-1]["file"])

        if not entry.get("chosen") and os.path.isfile(card_file):
            number, path = add(made_for["prompt"], None)
            shutil.copyfile(card_file, path)
            entry["chosen"] = number
        entry["base"] = made_for
        number, path = add(text, seed, model)
        Image.fromarray(array).save(path, compress_level=4)
        entry["waiting"] = number
        entry["redo"] = False
        return number


def keep(run_dir, index, number, card_file, clips):
    """
    Use this try from now on. `clips` are the finished ones beside the card, as
    {position: file}: they were made from the picture that is now replaced.
    """
    with _change(run_dir) as data:
        entry = card(data, index)
        path = try_path(run_dir, entry, number)
        if not os.path.isfile(path):
            raise ValueError(f"Card {index + 1} has no picture {number}.")
        for clip, file in clips.items():
            if not _clip_record(data, clip, file):
                _record_clip(data, clip, file, (clip, clip + 1))
        _put(path, card_file)
        entry["chosen"] = number
        entry.pop("waiting", None)


def new_deck(run_dir, indexes):
    """These cards are being rendered anew with the rest, so no try is in use any more."""
    with _change(run_dir) as data:
        for index in indexes:
            entry = card(data, index)
            entry.pop("chosen", None)
            entry.pop("waiting", None)


# ---- which cards a clip was made from -------------------------------------

def _clip_record(data, clip, file):
    record = data["clips"].get(str(clip)) or {}
    try:
        return record if record.get("made") == os.path.getmtime(file) else None
    except OSError:
        return None


def _record_clip(data, clip, file, cards):
    data["clips"][str(clip)] = {"made": os.path.getmtime(file) if file else None,
                                "cards": cards_in_use(data, cards)}


def cards_in_use(data, cards):
    return {str(c): _in_use(card(data, c)) for c in cards}


def clips_start(run_dir, cards_of, previous=None):
    """Clips about to render, as {position: cards}. A card may be changed meanwhile.
    `previous` is {position: file} of the clips that others of this queue start from, or None
    when every clip starts on its own card."""
    if not run_dir or not os.path.isdir(run_dir):
        return
    with _change(run_dir) as data:
        for clip, cards in cards_of.items():
            record = {"cards": cards_in_use(data, cards)}
            if previous is None:
                record["cut"] = bool(clip)
            elif clip - 1 in cards_of:      # rendered by this queue, so a new one by then
                record["prev"] = len(clip_entry(data, clip - 1).get("tries", [])) + 1
            elif clip - 1 in previous:
                record["prev"] = clip_in_use(data, clip - 1, previous[clip - 1])
            data.setdefault("rendering", {})[str(clip)] = record


def clip_saved(run_dir, clip, file):
    if not os.path.isfile(os.path.join(run_dir, FILE)):
        return
    with _change(run_dir) as data:
        record = data.get("rendering", {}).pop(str(clip), None)
        if record:
            data["clips"][str(clip)] = {"made": os.path.getmtime(file), **record}


def changed_cards(data, clip, file):
    """Cards that have another picture now than when this clip was made."""
    record = _clip_record(data, clip, file) or {}
    return sorted(int(c) for c, number in record.get("cards", {}).items()
                  if _in_use(card(data, c)) != number)


# ---- redone clips ----------------------------------------------------------
# A clip's tries: {"n", "file", "words", "seed", "time", "cards", "prev", "holds", "cut"}.
# "prev" is the version of the clip before it that it starts from, and "holds" the version
# of this same clip whose last frame it was made to end on. "cut" is a clip that starts on
# its own card instead of on the clip before it.

def clip_entry(data, clip):
    return data["clip_edits"].get(str(clip)) or {}


def clip_in_use(data, clip, file):
    """Number of the version in clips/. A clip rendered again by a normal queue is a new one."""
    entry = clip_entry(data, clip)
    try:
        if entry.get("chosen") and entry.get("made") == os.path.getmtime(file):
            return entry["chosen"]
    except OSError:
        pass
    return len(entry.get("tries", [])) + 1


def save_look(run_dir, clip, look):
    """{"reference": bool, "pictures": [index into the sheet]}, or None to follow the boxes."""
    with _change(run_dir) as data:
        entry = data["clip_edits"].setdefault(str(clip), {})
        entry.pop("look", None)
        if look is not None:
            entry["look"] = look


def _companions(path):
    """The last frame and the untrimmed video that are saved next to a try."""
    stem = os.path.splitext(path)[0]
    return stem + ".png", stem + "_full.mp4"


def is_cut(data, clip, file):
    return bool((_clip_record(data, clip, file) or {}).get("cut"))


def start_frame(run_dir, data, clip, next_file, file, handoff):
    """
    The picture the next clip starts from, as (file, version of this clip), or ("", 0).
    That is the last frame of this clip as it was when the next one was rendered.
    """
    if not os.path.isfile(next_file) or is_cut(data, clip + 1, next_file):
        return "", 0
    now = clip_in_use(data, clip, file)
    number = (_clip_record(data, clip + 1, next_file) or {}).get("prev") or now
    path = handoff
    if number != now:
        old = try_path(run_dir, clip_entry(data, clip), number, CLIP_TRIES)
        path = _companions(old)[0] if old else ""
    return (path, number) if os.path.isfile(path) else ("", 0)


def starts_from_old(data, clip, file, previous_file):
    """True when the clip before this one was replaced by one that ends differently."""
    number = (_clip_record(data, clip, file) or {}).get("prev")
    now = clip_in_use(data, clip - 1, previous_file) if clip else None
    return bool(number) and number != now and _try(
        clip_entry(data, clip - 1), now).get("holds") != number


def add_clip_try(run_dir, clip, files, write, made, written):
    """
    Save a new version of this clip beside the one in use. `files` are the clip, its last
    frame and its untrimmed video; `write` saves the new ones under three names.
    """
    folder = os.path.join(run_dir, CLIP_TRIES)
    os.makedirs(folder, exist_ok=True)

    def new_name(data):
        number = len(clip_entry(data, clip).get("tries", [])) + 1
        return number, f"clip_{clip + 1:03d}_try_{number:02d}.mp4"

    with _change(run_dir) as data:
        entry = data["clip_edits"].setdefault(str(clip), {})
        tries = entry.setdefault("tries", [])
        number, name = new_name(data)
        if os.path.isfile(files[0]) and clip_in_use(data, clip, files[0]) == number:
            path = os.path.join(folder, name)
            for source, copy in zip(files, (path, *_companions(path))):
                if os.path.isfile(source):
                    shutil.copyfile(source, copy)
            record = _clip_record(data, clip, files[0]) or {}
            tries.append({"n": number, "file": name, "seed": None, "time": int(time.time()),
                          "words": _rendered_with(data, clip, files[0], written),
                          "cards": record.get("cards"), "prev": record.get("prev"),
                          "cut": record.get("cut")})
            entry.update(chosen=number, made=os.path.getmtime(files[0]))
        number, name = new_name(data)
        path = os.path.join(folder, name)
        write(path, *_companions(path))
        tries.append({"n": number, "file": name, "time": int(time.time()),
                      **{k: made.get(k) for k in ("words", "seed", "cards", "prev", "holds", "cut")}})
        entry["waiting"] = number
        return number


def keep_clip(run_dir, clip, number, files, next_file, written):
    """Use this version from now on. The next clip stays, and remembers what it starts from."""
    with _change(run_dir) as data:
        entry = clip_entry(data, clip)
        path = try_path(run_dir, entry, number, CLIP_TRIES)
        if not os.path.isfile(path):
            raise ValueError(f"Clip {clip + 1} has no version {number}.")
        if os.path.isfile(next_file):
            record = _clip_record(data, clip + 1, next_file)
            if record is None:
                _record_clip(data, clip + 1, next_file, (clip + 1, clip + 2))
                record = data["clips"][str(clip + 1)]
            if not record.get("prev") and not record.get("cut"):
                record["prev"] = clip_in_use(data, clip, files[0])
        for source, target in zip((path, *_companions(path)), files):
            if os.path.isfile(source):
                _put(source, target)
        made, one = os.path.getmtime(files[0]), _try(entry, number)
        entry.update(chosen=number, made=made)
        entry.pop("waiting", None)
        data["clips"].pop(str(clip), None)
        if one.get("cards"):
            data["clips"][str(clip)] = {"made": made, "cards": one["cards"],
                                        **{k: one[k] for k in ("prev", "cut") if one.get(k)}}
        motion = data.setdefault("motion", {}).setdefault(str(clip), {})
        motion.pop("made", None)
        motion.pop("used", None)
        if words(motion, written) != one.get("words"):
            motion.update(made=made, used=one.get("words"))


# ---- the reference picture of a card --------------------------------------

def reference_file(run_dir, ref_id):
    """The picture of the saved sheet that cards with this reference build on."""
    folder = os.path.join(run_dir, "references")
    try:
        with open(os.path.join(folder, "references.txt"), encoding="utf-8") as handle:
            sheet = handle.read()
    except OSError:
        return ""
    names = re.findall(r"^(\S+\.png)\n.*\n    view      : .*<- attached to the cards", sheet,
                       flags=re.M)
    for name in names:
        if name.rsplit("__", 1)[0] == ref_id:
            path = os.path.join(folder, name)
            return path if os.path.isfile(path) else ""
    return ""


def to_array(image):
    return np.rint(np.clip(image.detach().cpu().float().numpy(), 0, 1) * 255).astype(np.uint8)
