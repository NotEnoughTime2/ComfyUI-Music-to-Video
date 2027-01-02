"""
One fixed description per person, repeated word for word in every prompt.

The image model draws each card without seeing the others. A writer that describes the
man again on every card gets a slightly different man every time. So the writer decides
once what each person looks like, the shots only name them ("the driver"), and the code
here puts the same words into every card and the reference sheet, and a short form of them
into the H3 prompts.

A card gets only what its viewpoint shows. Naming eyes in a shot from behind turns the
head around, and naming boots in a close-up moves the camera back.
"""

import re

# The parts of a description, in the order they are written out.
PARTS = ("who", "face", "hair", "build", "upper", "lower")
REQUIRED = ("who", "face", "hair", "build", "upper")
CLOTHES = ("upper", "lower")

# How a card shows a person, and the parts that are visible then.
SEEN = {
    "face": {"who", "face", "hair", "upper"},
    "body": set(PARTS),
    "back": {"who", "hair", "build", "upper", "lower"},
    "hands": {"who", "upper"},
}
_GROUP = {"who", "hair", "upper"}       # with three or more people, one line each

MAX_PEOPLE = 4
MAX_CHANGES = 3


def _text(value, limit=320):
    return " ".join(str(value or "").split())[:limit].strip().rstrip(".,; ")


def name_of(value):
    """"The Driver" -> "the driver"."""
    words = re.sub(r"^(?:the|an?)\s+", "", _text(value, 60), flags=re.I).lower()
    return f"the {words}" if words else ""


# Words that already say it is about hair (or that there is none).
_HAIR_RE = re.compile(r"\b(?:\w*hair(?:ed|s|cut)?|bald\w*|shav\w+|buzz\w*|crew ?cut|curls|waves|locks|"
                      r"dreadlocks|ringlets|tresses|braids?|plaits?|pigtails?|ponytail|bun|afro|mohawk|"
                      r"mullet|bob|pixie|fringe|none|wig|hijab|turban|headscarf|hood|helmet|hat|cap)\b", re.I)
# Where the colour and length end and the rest of the first clause begins.
_HAIR_END_RE = re.compile(r"(?:^|\s)(?=(?:\w+ly\s+)?(?:with|on|at|in|to|under|over|around|cut|worn|tied|pulled|"
                          r"pushed|swept|slicked|combed|parted|styled|cropped|falling|hidden|covered)(?:\s|$))", re.I)


def _hair(text):
    """
    "dark brown, short on the sides" -> "dark brown hair, short on the sides".

    The line is labelled "hair", so a writer leaves the word out. Inside a sentence "a man
    with dark brown" says nothing, and H3 gets only the first clause.
    """
    first, comma, rest = re.match(r"([^,;]*)([,;]?)(.*)", text, re.S).groups()
    if not first.strip() or _HAIR_RE.search(first):
        return text
    second = re.match(r"[^,;]*", rest)[0]
    if re.search(r"\bhair\b", second, re.I) and len(first.split()) < 4:
        return f"{first.strip()} {rest.strip()}"        # "short, dark brown hair"
    end = _HAIR_END_RE.search(first)
    at = end.start() if end else len(first)
    return " ".join(f"{first[:at]} hair {first[at:]}".split()) + comma + rest


_LEGWEAR = (r"(?:jeans|trousers|pants|sweatpants|slacks|chinos|khakis|corduroys|joggers|leggings|"
            r"shorts|culottes|breeches|skirt|miniskirt)")
_LEGWEAR_RE = re.compile(rf"\b{_LEGWEAR}\b", re.I)
# One garment: "dark indigo jeans", "jeans with worn knees", but not "a jacket over jeans".
_LEGS_ONLY_RE = re.compile(r"(?:(?!(?:over|under|into|on|of|to|above|below|from|like|by|at|with)\b)[\w'’/-]+\s+){0,6}"
                           + _LEGWEAR + r"(?:\s+(?:with|in|at|on|that|rolled|cuffed|tucked|torn|ripped|worn)\b.*)?", re.I)


def _take_legwear(text):
    """A clothes line as (without its trousers or skirt, the trousers or skirt)."""
    kept, legs = [], []
    for clause in re.split(r"\s*[,;]\s*", text):
        # "a shirt and blue jeans", but "a black and white shirt" stays in one piece.
        pieces = re.split(r"(?:^|\s+)(and|with)\s+", clause)
        words, rest = [pieces[0]], list(zip(pieces[1::2], pieces[2::2]))
        in_legs = bool(_LEGS_ONLY_RE.fullmatch(pieces[0]))
        if in_legs:
            legs.append(words.pop())
        for joint, piece in rest:
            if _LEGS_ONLY_RE.fullmatch(piece):
                in_legs = True
                legs.append(piece)
            elif in_legs and joint == "with":
                legs[-1] += f" with {piece}"
            else:
                in_legs = False
                words.append(f"{joint} {piece}" if words and words[0] else piece)
        joined = " ".join(w for w in words if w)
        if joined:
            kept.append(joined)
    return ", ".join(kept), ", ".join(legs)


def _one_pair(person):
    """
    One pair of trousers each. A writer that lists the whole outfit under "upper" and the
    trousers again under "lower" puts two different pairs into one card. "lower" wins;
    trousers it does not have move there, so that a close-up does not name them.
    """
    look = person["look"]
    upper, first_legs = _take_legwear(look["upper"])
    if first_legs:
        look["upper"] = upper
        if not _LEGWEAR_RE.search(look["lower"]):
            look["lower"] = ", ".join(filter(None, (first_legs, look["lower"])))
    lower, known = look["lower"], first_legs.lower()
    for change in person["changes"]:
        upper, legs = _take_legwear(change.get("upper", ""))
        if legs:
            if upper:
                change["upper"] = upper
            else:
                del change["upper"]
            if "lower" not in change and legs.lower() != known:
                known = legs.lower()
                change["lower"] = ", ".join(filter(None, (legs, _take_legwear(lower)[0])))
        lower = change.get("lower", lower)
    person["changes"] = [c for c in person["changes"] if len(c) > 1]


def read_cast(raw, card_count, strict=False):
    """The writer's "cast" as a clean list. `strict` refuses a vague one."""
    cast = []
    for person in raw if isinstance(raw, list) else []:
        if not isinstance(person, dict) or len(cast) >= MAX_PEOPLE:
            continue
        name = name_of(person.get("name"))
        look = {part: _text(person.get(part)) for part in PARTS}
        missing = [part for part in REQUIRED if not look[part]]
        if not name or any(name == known["name"] for known in cast) or not look["who"]:
            continue
        if strict and missing:
            raise ValueError(f"{name} has no {', '.join(missing)}")
        if strict and len(look["face"].split()) < 12:
            raise ValueError(f"the face of {name} is too vague to draw twice")
        changes = {}
        for change in person.get("changes") if isinstance(person.get("changes"), list) else []:
            try:
                card = int(change["from_card"])
            except (TypeError, ValueError, KeyError):
                continue
            worn = {part: _text(change.get(part)) for part in CLOTHES if _text(change.get(part))}
            if 1 < card <= card_count and worn:
                changes[card] = worn
        look["hair"] = _hair(look["hair"])
        # "tidy" tells these from casts saved before: those keep the words their cards
        # and clips were made from.
        person = {"name": name, "look": look, "tidy": True,
                  "changes": [{"from_card": card, **changes[card]}
                              for card in sorted(changes)[:MAX_CHANGES]]}
        _one_pair(person)
        if strict and not look["upper"]:
            raise ValueError(f"{name} has only trousers under 'upper'")
        cast.append(person)
    if strict and not cast:
        raise ValueError("nobody is described in 'cast'")
    return cast


_LINE_RE = re.compile(r"^(who|face|hair|build|upper|lower)(?:\s+from\s+card\s+(\d+))?\s*:\s*(.*)$", re.I)


def edit_cast(cast, typed, told=""):
    """
    The cast with what the user typed in `character_look`.

    "face: ..." replaces that line, "upper from card 15: ..." changes the clothes from a
    card on, and an empty line after the colon removes it. "the driver" on a line of its
    own says who the next lines are about; without it that is the first person. Anything
    else is added to the face, unless the writer was already `told` it.
    """
    cast = [{**p, "look": dict(p["look"]), "changes": [dict(c) for c in p["changes"]]}
            for p in cast]
    if not cast:
        return cast
    known = {" ".join(row.split()) for row in str(told or "").splitlines()}
    person = cast[0]
    for row in str(typed or "").splitlines():
        row = " ".join(row.split())
        named = next((p for p in cast if p["name"] == name_of(row.rstrip(":"))), None)
        if not row:
            continue
        if named:
            person = named
            continue
        line = _LINE_RE.match(row)
        if not line:
            if row not in known:
                person["look"]["face"] = ", ".join(filter(None, (person["look"]["face"],
                                                                 _text(row))))
            continue
        part, card, text = line[1].lower(), int(line[2] or 0), _text(line[3], 600)
        if card < 2:
            if part == "hair" and person.get("tidy"):
                text = _hair(text)
            if text or part != "who":
                person["look"][part] = text
        elif part in CLOTHES:
            change = next((c for c in person["changes"] if c["from_card"] == card), None)
            if change is None:
                change = {"from_card": card}
                person["changes"].append(change)
            change[part] = text
            if not text:
                del change[part]
            person["changes"] = sorted((c for c in person["changes"] if len(c) > 1),
                                       key=lambda c: c["from_card"])
    return cast


def worn_at(person, card):
    """What the person wears on a card, counted from 1."""
    look = dict(person["look"])
    for change in person["changes"]:
        if change["from_card"] <= card:
            look.update({part: change[part] for part in CLOTHES if part in change})
    return look


def _sentence(name, look, parts):
    """"The driver is a man in his forties, with an oval face; short hair; wearing a shirt."."""
    shown = {part: look[part] for part in PARTS if part in parts and look.get(part)}
    who = shown.get("who") or "a person"
    body = "; ".join(shown[p] for p in ("face", "hair", "build") if p in shown)
    clothes = " and ".join(shown[p] for p in CLOTHES if p in shown)
    return (f"{name[:1].upper()}{name[1:]} is {who}" + (f", with {body}" if body else "")
            + (("; " if body else ", ") + f"wearing {clothes}" if clothes else "") + ".")


def describe(person, card=1, seen="body"):
    return _sentence(person["name"], worn_at(person, card), SEEN[seen])


def read_people(raw, cast, strict=False):
    """A card's "people" as {name: how they are seen}, or None when it does not say."""
    if isinstance(raw, list) and not raw:
        raw = {}
    if not isinstance(raw, dict):
        if strict and cast:
            raise ValueError("a card does not say which people it shows")
        return None
    names = {p["name"] for p in cast}
    people = {}
    for name, seen in raw.items():
        name, seen = name_of(name), str(seen or "").strip().lower()
        if name not in names or seen in ("", "none", "no", "false"):
            continue
        people[name] = seen if seen in SEEN else "face"
    return people


def _named(name, text):
    return re.search(rf"\b{re.escape(name)}\b", text, re.I)


def people_on(shot, cast):
    """Who a card shows. A writer that did not say is read from its own words."""
    if shot.get("people") is not None:
        return shot["people"]
    text = f"{shot.get('view') or ''} {shot['card']}"
    return {p["name"]: "face" for p in cast if _named(p["name"], text)}


def _all_described(cast, shown):
    """`shown` is {name: (look, parts)}; the cast decides the order."""
    return " ".join(_sentence(p["name"], shown[p["name"]][0],
                              shown[p["name"]][1] & _GROUP if len(shown) > 2
                              else shown[p["name"]][1])
                    for p in cast if p["name"] in shown)


def card_people(shot, cast, card):
    """The fixed descriptions for one card, counted from 1."""
    people = people_on(shot, cast)
    return _all_described(cast, {p["name"]: (worn_at(p, card), SEEN[people[p["name"]]])
                                 for p in cast if p["name"] in people})


def _gist(text):
    """"short brown hair, parted left" -> "short brown hair"."""
    return re.split(r"[,;]", text, maxsplit=1)[0].strip()


def clip_people(first, last, cast, card):
    """
    One short line per person for a clip between two cards.

    H3 sees them in the clip's first picture, and every extra word is one more thing to
    get wrong. So it gets the start of the same lines: who, hair and what they wear on top.
    The whole face is added only when the first picture hides it and the last one shows it.
    Clothes that change on the way are left to the clip's own text.
    """
    a, b = people_on(first, cast), people_on(last, cast)
    shown = {}
    for p in cast:
        start, end = a.get(p["name"]), b.get(p["name"])
        if not (start or end):
            continue
        before, after = worn_at(p, card), worn_at(p, card + 1)
        look = {part: _gist(before[part]) for part in _GROUP if before.get(part)}
        if before["upper"] != after["upper"]:
            look.pop("upper", None)
        if start not in ("face", "body") and end in ("face", "body"):
            look["face"] = before["face"]
        shown[p["name"]] = (look, set(look))
    return " ".join(_sentence(p["name"], *shown[p["name"]]) for p in cast if p["name"] in shown)


def into_clip(motion, people):
    """An H3 prompt with the descriptions after its opening sentence."""
    if not people:
        return motion
    text, mark, rest = motion.partition("\n\n")
    end = re.search(r"(?<=[.!?])\s+(?=[A-Z<])", text)
    at = end.end() if end else len(text)
    return f"{text[:at].rstrip()} {people} {text[at:]}".rstrip() + mark + rest


def brief(cast):
    """The cast for the writer of the shots."""
    rows = ["PEOPLE (their looks are added to your text, word for word)"]
    for p in cast:
        rows.append("  " + describe(p))
        rows += [f"    from card {c['from_card']} on: wearing "
                 + " and ".join(c[part] for part in CLOTHES if part in c) for c in p["changes"]]
    return "\n".join(rows)


def sheet(cast, note=""):
    """The cast as the lines `character_look` reads, to copy from."""
    bar = "=" * 78
    rows = [bar, " CHARACTERS - the same words go into every picture, a short form into H3 clips", bar,
            " To change one, type only that line into 'character_look' on the prompt node and",
            " queue again. The shots stay as they are."]
    for p in cast:
        rows += ["", f" {p['name']}"]
        rows += [f" {part}: {p['look'][part]}" for part in PARTS if p["look"].get(part)]
        rows += [f" {part} from card {c['from_card']}: {c[part]}"
                 for c in p["changes"] for part in CLOTHES if part in c]
    if note:
        rows += ["", " " + note]
    return "\n".join(rows + [bar])
