"""
Changes made to single storyboard cards of a project, and to the motion prompts of its
clips, from the editor in CLIP TABLE.

Kept in <run>/card_edits.json, next to the pictures in <run>/card_tries/. The card
prompts in project.json stay as they were written, so nothing else has to know that a
card was redone: <run>/cards/ always holds the picture that is in use.

A new picture never replaces the old one by itself. It waits until one is chosen, and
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
    return json.dumps(load(run_dir).get("motion", {}), sort_keys=True)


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


def try_path(run_dir, entry, number):
    for one in entry.get("tries", []):
        if one["n"] == number:
            return os.path.join(run_dir, TRIES, one["file"])
    return ""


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
        entry = {}
        _set_words(entry, text, written)
        if entry and os.path.isfile(file):
            entry["made"] = os.path.getmtime(file)
        data.setdefault("motion", {})[str(clip)] = entry


def tick(run_dir, index, on):
    with _change(run_dir) as data:
        data["cards"].setdefault(str(index), {})["redo"] = bool(on)


def add_try(run_dir, index, array, card_file, text, seed, made_for):
    """Save a new picture of this card beside the one in use. Returns its number."""
    from PIL import Image
    with _change(run_dir) as data:
        entry = data["cards"].setdefault(str(index), {})
        tries = entry.setdefault("tries", [])
        folder = os.path.join(run_dir, TRIES)
        os.makedirs(folder, exist_ok=True)

        def add(used_words, used_seed):
            number = len(tries) + 1
            tries.append({"n": number, "file": f"card_{index + 1:04d}_try_{number:02d}.png",
                          "words": used_words, "seed": used_seed, "time": int(time.time())})
            return number, os.path.join(folder, tries[-1]["file"])

        if not entry.get("chosen") and os.path.isfile(card_file):
            number, path = add(made_for["prompt"], None)
            shutil.copyfile(card_file, path)
            entry["chosen"] = number
        entry["base"] = made_for
        number, path = add(text, seed)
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
        shutil.copyfile(path, card_file + ".tmp")
        os.replace(card_file + ".tmp", card_file)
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
                                "cards": {str(c): _in_use(card(data, c)) for c in cards}}


def clips_start(run_dir, cards_of):
    """Clips about to render, as {position: cards}. A card may be changed meanwhile."""
    if not run_dir or not os.path.isdir(run_dir):
        return
    with _change(run_dir) as data:
        for clip, cards in cards_of.items():
            data.setdefault("rendering", {})[str(clip)] = {
                str(c): _in_use(card(data, c)) for c in cards}


def clip_saved(run_dir, clip, file):
    if not os.path.isfile(os.path.join(run_dir, FILE)):
        return
    with _change(run_dir) as data:
        cards = data.get("rendering", {}).pop(str(clip), None)
        if cards:
            data["clips"][str(clip)] = {"made": os.path.getmtime(file), "cards": cards}


def changed_cards(data, clip, file):
    """Cards that have another picture now than when this clip was made."""
    record = _clip_record(data, clip, file) or {}
    return sorted(int(c) for c, number in record.get("cards", {}).items()
                  if _in_use(card(data, c)) != number)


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
