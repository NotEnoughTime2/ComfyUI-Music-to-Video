"""
Settings that contradict each other, and who wins.

STOP 1 lists what find() returns, with today's winner first, and the user can pick
another answer there. The answers travel with the timeline, and the prompt builder
calls settle() on its own boxes before it writes anything. Both go through the same
_walk(), so what the stop announces is what happens.

A conflict without choices is about boxes the prompt builder has no say in. It names
the box to change instead.
"""

import re
import textwrap

AUTO_LOOK = ("Auto", "Custom")
# Presets that ask for the photographic realism the Abstract approach forbids.
PHOTOGRAPHIC = ("Photorealistic", "Cinematic film", "Film noir", "Vintage retro",
                "Action blockbuster", "3D render")
CREATIVE = "Creative (artistic music video - mood, symbolism, ideas leak between verses)"
ANYONE = "Auto (detect from music theme & lyrics)"
NO_PRESET = "Custom (use my description only)"

# The boxes of the prompt builder that settle() may change.
BUILDER_BOXES = ("subject", "setting", "subject_mode", "prompt_approach",
                 "global_prompt_override")


def parse_answers(text):
    """'look=stop1; who=mode' -> {"look": "stop1", "who": "mode"}"""
    return dict(re.findall(r"(\w+)\s*=\s*(\w+)", str(text or "")))


def _join(*parts):
    return ", ".join(p.strip().rstrip(",. ") for p in parts if (p or "").strip())


def _short(text, limit=60):
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[:limit - 3].rstrip() + "..."


def _walk(settings, answers):
    """
    (conflicts, settings after the answers). Each answer is applied before the next
    question is asked, because it can make that question pointless.
    """
    s = {k: v.strip() if isinstance(v, str) else v for k, v in settings.items()}
    found = []

    def ask(key, title, now, *options):
        """options: (name, label, changes). The first is what happens by itself."""
        names = [name for name, _label, _changes in options]
        answer = answers.get(key) if answers.get(key) in names else names[0]
        found.append({"key": key, "title": title, "now": now, "answer": answer,
                      "options": [{"name": n, "label": label} for n, label, _ in options]})
        s.update(next(changes for name, _label, changes in options if name == answer))

    by_llm = not str(s["prompt_writer"]).startswith("rule tables")
    on_stage = lambda: str(s["prompt_approach"]).startswith(
        ("Stage performance", "Solo performance", "Concert"))
    abstract = lambda: str(s["prompt_approach"]).startswith("Abstract")
    preset = s["style_preset"]
    named = "" if str(preset).startswith(AUTO_LOOK) else preset
    tokens = s["preset_text"] if named else ""
    description, override = s["style_description"], s["global_prompt_override"]
    both_answer = f"'{named}' and your description, both"

    # --- the look ---------------------------------------------------------
    if override and (named or description):
        lost = " and ".join(filter(None, (named and f"the Style Preset '{named}'",
                                          description and "your style description")))
        ask("look", "global_prompt_override replaces the look you set at STOP 1",
            f"Your override wins. {lost[0].upper() + lost[1:]} will not be used.",
            ("override", "only the override", {}),
            ("stop1", "only the look from STOP 1", {"global_prompt_override": ""}),
            ("both", "both, STOP 1 first",
             {"global_prompt_override": _join(tokens, description, override)}))
        override = s["global_prompt_override"]
        override_only = found[-1]["answer"] == "override"
    else:
        override_only = bool(override)

    if named and description and not override_only:
        ask("style", "Style Preset and your style description",
            f"Both are used, '{named}' first. Check that they agree.",
            ("both", both_answer, {}),
            ("preset", f"only '{named}'", {"style_description": "", "global_prompt": tokens}),
            ("description", "only your description",
             {"style_preset": NO_PRESET, "global_prompt": description}))
        kept = found[-1]["answer"]
        if override and kept != "both":     # the look above was answered with "both"
            s["global_prompt_override"] = _join(
                tokens if kept == "preset" else description, settings["global_prompt_override"])
        if kept == "description":
            named = ""
        description = s["style_description"]

    if abstract() and named in PHOTOGRAPHIC and not override_only:
        without = {"style_preset": NO_PRESET, "global_prompt": description}
        if override:
            without["global_prompt_override"] = _join(
                description, settings["global_prompt_override"])
        ask("abstract_look", f"The Abstract approach and the Style Preset '{named}'",
            "Both are used, but Abstract asks for no photographic realism.",
            ("both", "both", {}),
            ("abstract", f"Abstract, without '{named}'", without),
            ("preset", f"'{named}', with the Creative approach", {"prompt_approach": CREATIVE}))

    # --- who and where ----------------------------------------------------
    if abstract() and (s["subject"] or s["setting"]):
        typed = " and ".join(k for k in ("subject", "setting") if s[k])
        clear = {"subject": "", "setting": ""}
        yours = ("yours", f"your {typed}, with the Creative approach", {"prompt_approach": CREATIVE})
        if by_llm:
            ask("abstract_who", f"The Abstract approach and your {typed}",
                "Both are sent, but Abstract shows no people and no places.",
                ("both", "both", {}), ("abstract", f"Abstract, without your {typed}", clear), yours)
        else:
            ask("abstract_who", f"The Abstract approach and your {typed}",
                f"Abstract wins. Your {typed} will not be used.",
                ("abstract", f"Abstract, without your {typed}", {}), yours)

    mode = str(s["subject_mode"])
    group = mode.startswith(("Band", "Crowd", "No People"))
    # Band and Crowd agree with a stage: they join the singer there.
    if on_stage() and mode.startswith("No People"):
        ask("stage", f"Stage performance and subject_mode '{mode}'",
            "Stage performance wins. The video shows a singer.",
            ("stage", "Stage performance, with a singer", {}),
            ("mode", f"'{mode}', with the Creative approach", {"prompt_approach": CREATIVE}))

    if group and not on_stage() and not abstract() and s["subject"]:
        use_mode = ("mode", f"'{mode}', without your subject", {"subject": ""})
        use_subject = ("subject", "your subject, with subject_mode on Auto",
                       {"subject_mode": ANYONE})
        title = f"subject_mode '{mode}' and your subject \"{_short(s['subject'], 40)}\""
        if by_llm:
            ask("who", title, "Both are sent. Check that they describe the same thing.",
                ("both", "both", {}), use_mode, use_subject)
        elif mode.startswith("No People"):
            ask("who", title, "No People wins. Your subject will not be used.",
                ("mode", use_mode[1], {}), use_subject)
        else:
            ask("who", title, "Your subject wins in every picture.",
                ("subject", "your subject", {}), use_mode)

    if not by_llm and s["setting"] and s["lyric_places"] and not on_stage() and not abstract():
        ask("places", "Your setting and the places in the lyrics",
            "The video visits both: " + ", ".join(s["lyric_places"]) + " as well as yours.",
            ("both", "both", {}), ("setting", "only your setting", {"only_setting": True}))

    # --- what the sound adds without being asked ---------------------------
    typed = [name for name, on in (
        ("style", s["global_prompt_override"] or s["style_description"]
         or not str(s["style_preset"]).startswith(AUTO_LOOK)),
        ("setting", s["setting"])) if on]
    if typed and s["sound_world"] and (by_llm or not abstract()):
        ask("sound", f"Your {' and '.join(typed)} and the world the song's sound suggests",
            f"Both are used. The sound adds: {s['sound_world']}",
            ("both", "both", {}),
            ("yours", f"only your {' and '.join(typed)}", {"no_sound_world": True}))
    return found, s


def find(settings, answers=None):
    return _walk(settings, answers or {})[0]


def settle(settings, answers=None):
    return _walk(settings, answers or {})[1]


def report(conflicts, notices):
    """The part of the STOP 1 table about conflicts, as lines."""
    if not conflicts and not notices:
        return []
    def lines(text, indent):
        return textwrap.wrap(text, 76, initial_indent=indent, subsequent_indent="    ")

    rows = [f" CHECK THESE SETTINGS ({len(conflicts) + len(notices)})"]
    for i, c in enumerate(conflicts, 1):
        label = next(o["label"] for o in c["options"] if o["name"] == c["answer"])
        agreed = c["answer"] == c["options"][0]["name"]
        rows += lines(f"{i}. {c['title']}", " ")
        rows += lines(c["now"] if agreed else "YOU CHOSE: " + label, "    ")
    if conflicts:
        rows += [" Agree? Then leave the lists on this node as they are. Otherwise pick another",
                 " answer there and queue again while paused, to read the new prompts."]
    for i, text in enumerate(notices, len(conflicts) + 1):
        rows.append(f" {i}. {text}")
    return rows
