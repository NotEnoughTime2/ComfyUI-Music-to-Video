"""
Full structural audit of the pack: node registration, the LTX render
expansion (frame flow, guides, one-pass encoding, ordering, resume), the
MiniMax expansion, the SegmentTable against the newest real run, and the
prompt engine (approach distinctness, abstract-as-art, music-driven visuals).

    python tools/audit.py

Exit code is non-zero when anything fails, so it can gate a release. Runs
without a ComfyUI server and without a GPU render - it verifies structure,
wiring and prompt content, not pixels.
"""

import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import weakref

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(PACK)))
sys.path.insert(0, os.path.dirname(PACK))

import importlib
import torch

pack = importlib.import_module(os.path.basename(PACK))
n = pack.nodes
PASS, FAIL = [], []


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name + ((": " + str(detail)) if detail and not ok else ""))


# ---- 1. registration consistency -----------------------------------------
cm, dm = pack.NODE_CLASS_MAPPINGS, pack.NODE_DISPLAY_NAME_MAPPINGS
check("every node has a display name", set(cm) == set(dm), set(cm) ^ set(dm))
for name, cls in cm.items():
    it = cls.INPUT_TYPES()
    check(name + ".INPUT_TYPES valid", isinstance(it, dict) and "required" in it)
    fn = getattr(cls, "FUNCTION", "")
    check(name + " RETURN/FUNCTION", hasattr(cls, "RETURN_TYPES") and callable(getattr(cls, fn, None)))

# The boxes say "clip" on screen while saved workflows keep the "segment" names.
labels = json.load(open(os.path.join(PACK, "locales", "en", "nodeDefs.json"), encoding="utf-8"))
unlabelled = []
for name, cls in cm.items():
    it, own = cls.INPUT_TYPES(), labels.get(name, {})
    boxes = [k for part in ("required", "optional") for k in it.get(part, {})]
    outs = getattr(cls, "RETURN_NAMES", ())
    unlabelled += [name + "." + k for k in boxes
                   if "segment" in k.lower() and k not in own.get("inputs", {})]
    unlabelled += [name + "." + k for i, k in enumerate(outs)
                   if ("segment" in k.lower()) != (str(i) in own.get("outputs", {}))]
check("every segment-named box is shown as clip", not unlabelled, unlabelled)

# ---- 2. LTX expansion ------------------------------------------------------
LTX = cm["LTXSegmentsRender"]()
N = 5
segs = [{"segment_index": i, "start_time": i * 6.0, "end_time": i * 6 + 6.0, "duration": 6.0,
         "lyrics": "l%d" % i, "section_type": "verse"} for i in range(N)]
run_dir = tempfile.mkdtemp(prefix="audit_")
out = LTX.render_segments(False, "M", "C", "V", "A", torch.zeros((N + 1, 32, 32, 3)),
                          json.dumps(["p%d" % i for i in range(N)]),
                          json.dumps({"segments": segs, "card_count": N + 1}),
                          run_dir, 1280, 704, 24, 100, 0.7, "neg",
                          segments_per_queue=N, resume=True)
g = out["expand"]
nodes = g.get("nodes", g) if isinstance(g, dict) else g
types = {}
for nid, nd in nodes.items():
    types.setdefault(nd["class_type"], []).append(nid)


def find(kind, suffix):
    return [x for x in types.get(kind, []) if x.endswith(suffix)][0]


cont_ok = True
for i in range(N):
    sA = nodes[find("ImageScale", "sA%d" % i)]
    sB = nodes[find("ImageScale", "sB%d" % i)]
    if not (sA["inputs"]["image"][1] == 0 and sB["inputs"]["image"][1] == 1
            and sA["inputs"]["image"][0].endswith("now%d" % i)):
        cont_ok = False
check("first/last frame flow per segment", cont_ok)

seeds = [nodes[find("RandomNoise", "noise%d" % i)]["inputs"]["noise_seed"] for i in range(N)]
check("seed per segment = seed+i", seeds == [100 + i for i in range(N)], seeds)

guide_ok = True
for i in range(N):
    gA = nodes[find("LTXVAddGuide", "gA%d" % i)]["inputs"]
    gB = nodes[find("LTXVAddGuide", "gB%d" % i)]["inputs"]
    if not (gA["frame_idx"] == 0 and abs(gA["strength"] - 0.7) < 1e-9
            and gB["frame_idx"] == -1 and abs(gB["strength"] - 0.7) < 1e-9):
        guide_ok = False
check("guides first@0/last@-1 both 0.7 (official)", guide_ok)


def deps(nid):
    for v in nodes[nid]["inputs"].values():
        if isinstance(v, list) and len(v) == 2 and v[0] in nodes:
            yield v[0]


def ancestors(start):
    seen, stack = set(), [start]
    while stack:
        for d in deps(stack.pop()):
            if d not in seen:
                seen.add(d)
                stack.append(d)
    return seen


first = find("SegmentNowRendering", "now0")
anc = ancestors(first)
check("all text encodes before first segment (one-pass Gemma)",
      len([e for e in types["CLIPTextEncode"] if e in anc]) == N + 1)
check("no sampler before first segment",
      not [s for s in types.get("SamplerCustomAdvanced", []) if s in anc])
check("frames preview gates first segment",
      len([x for x in types.get("ImageBatch", []) if x in anc]) == 2 * N - 1)

order_ok = True
for i in range(1, N):
    if not any(x.endswith("save%d" % (i - 1))
               for x in ancestors(find("SegmentVideoSaver", "save%d" % i))):
        order_ok = False
check("segments render strictly in order", order_ok)

color = {x: 0 for x in nodes}
cyc = []


def dfs(x):
    color[x] = 1
    for d in deps(x):
        if color[d] == 1:
            cyc.append(x)
        elif color[d] == 0:
            dfs(d)
    color[x] = 2


for x in list(nodes):
    if color[x] == 0:
        dfs(x)
check("expansion graph acyclic", not cyc)

board = json.loads(out["ui"]["gap_board"][0])
check("board rows == all segments", len(board["rows"]) == N)
check("board card pairing i->i+1",
      all(r["cardA"] == r["i"] and r["cardB"] == min(r["i"] + 1, N) for r in board["rows"]))

# ---- 3. resume path --------------------------------------------------------
clips = os.path.join(run_dir, "clips")
os.makedirs(clips, exist_ok=True)
for i in range(N):
    open(os.path.join(clips, "clip_%03d.mp4" % i), "wb").write(b"x")
out2 = LTX.render_segments(False, "M", "C", "V", "A", torch.zeros((N + 1, 32, 32, 3)),
                           json.dumps(["p%d" % i for i in range(N)]),
                           json.dumps({"segments": segs, "card_count": N + 1}),
                           run_dir, 1280, 704, 24, 100, 0.7, "neg",
                           segments_per_queue=2, resume=True)
check("all-rendered path returns count 0", out2["result"][2] == 0)
b2 = json.loads(out2["ui"]["gap_board"][0])
check("all-rendered path still sends full board",
      len(b2["rows"]) == N and all(r["status"] == "done" for r in b2["rows"]))

os.remove(os.path.join(clips, "clip_002.mp4"))
os.remove(os.path.join(clips, "clip_004.mp4"))
out3 = LTX.render_segments(False, "M", "C", "V", "A", torch.zeros((N + 1, 32, 32, 3)),
                           json.dumps(["p%d" % i for i in range(N)]),
                           json.dumps({"segments": segs, "card_count": N + 1}),
                           run_dir, 1280, 704, 24, 100, 0.7, "neg",
                           segments_per_queue=2, resume=True)
g3 = out3["expand"]
n3 = g3.get("nodes", g3) if isinstance(g3, dict) else g3
rendered_ids = sorted(int(x.split("save")[-1]) for x in n3
                      if n3[x]["class_type"] == "SegmentVideoSaver")
check("resume renders exactly the missing segments", rendered_ids == [2, 4], rendered_ids)

# ---- 4. MiniMax expansion --------------------------------------------------
MM = cm["MiniMaxSegmentsRender"]()
mo = MM.render_segments(False, "M", "C", "V", "A", torch.zeros((N + 1, 32, 32, 3)),
                        json.dumps(["p%d" % i for i in range(N)]),
                        json.dumps({"segments": segs, "card_count": N + 1}),
                        tempfile.mkdtemp(prefix="audit_mm_"), 768, 512, 24, 5, 8,
                        "res_multistep", "simple",
                        max_segments=999, segments_per_queue=N, resume=True)
mg = mo["expand"]
mnodes = mg.get("nodes", mg) if isinstance(mg, dict) else mg
mtypes = {}
for nid, nd in mnodes.items():
    mtypes.setdefault(nd["class_type"], []).append(nid)
check("MiniMax expansion builds N segments",
      len(mtypes.get("MiniMaxH3ImageToVideo", [])) == N)
check("MiniMax frame counts 5+17k",
      all((mnodes[x]["inputs"]["length"] - 5) % 17 == 0
          for x in mtypes.get("MiniMaxH3ImageToVideo", [])))

# ---- 4b. clips stay on the song ---------------------------------------------
# Real cut points from a 172 s song. Rendering the NEAREST valid length left
# every clip 1-3 frames short, and the video finished 3.8 s before the song.
cuts = [0.0, 5.69, 11.68, 17.69, 23.71, 29.7, 35.69, 41.68, 47.21, 53.2, 59.21, 65.2, 71.19,
        77.18, 83.2, 89.19, 94.69, 100.7, 106.67, 112.69, 118.7, 124.69, 130.68, 136.19,
        142.2, 148.19, 154.18, 160.19, 166.19, 172.0]
song = [dict(segment_index=i, start_time=a, end_time=b, duration=round(b - a, 2), lyrics="x",
             section_type="verse") for i, (a, b) in enumerate(zip(cuts, cuts[1:]))]
for chained in (True, False):
    so = MM.render_segments(False, "M", "C", "V", "A", torch.zeros((len(song) + 1, 32, 32, 3)),
                            json.dumps(["p"] * len(song)), json.dumps({"segments": song}),
                            tempfile.mkdtemp(prefix="audit_time_"), 768, 512, 24, 5, 8,
                            "res_multistep", "simple", segments_per_queue=len(song),
                            seamless_chain=chained)["expand"]
    part = {k.split(".")[-1]: v["inputs"] for k, v in so.items()}
    tag = "chained" if chained else "from cards"
    cut = [part["cut%d" % i] for i in range(len(song))]
    check("H3 clips fill the song exactly, " + tag, sum(c["length"] for c in cut) == 172 * 24)
    check("H3 renders enough frames for every clip, " + tag,
          all(c["batch_index"] + c["length"] <= part["cond%d" % i]["length"]
              for i, c in enumerate(cut)))
    check("H3 drops the repeated first frame, " + tag,
          [c["batch_index"] for c in cut] == [0] + [int(chained)] * (len(song) - 1))
    check("H3 hands on the last kept frame, " + tag,
          all(part["hand%d" % i]["batch_index"] == c["length"] - 1 for i, c in enumerate(cut)))
    # The saver gets the clip twice: cut to the song, and as H3 rendered it.
    check("H3 also passes on every untrimmed clip, " + tag,
          all(part["cut%d" % i]["image"] == part["full%d" % i]["images"]
              and part["save%d" % i]["untrimmed"][0].endswith("full%d" % i)
              and part["save%d" % i]["video"][0].endswith("vid%d" % i)
              for i in range(len(song))))

# ---- 4b2. no standstill at the cuts: later_end_card and carry_motion ---------------
def h3_song(run=None, count=len(song), **kw):
    made = MM.render_segments(False, "M", "C", "V", "A", torch.zeros((len(song) + 1, 32, 32, 3)),
                              json.dumps(["p"] * len(song)), json.dumps({"segments": song}),
                              run or tempfile.mkdtemp(prefix="audit_move_"), 768, 512, 24, 5, 8,
                              "res_multistep", "simple", segments_per_queue=count, **kw)
    return {k.split(".")[-1]: v["inputs"] for k, v in made["expand"].items()}


usual, last_ = h3_song(), len(song) - 1
both = h3_song(later_end_card="17 frames later", carry_motion=True)
for label, part in (("later card", h3_song(later_end_card="34 frames later")),
                    ("motion", h3_song(carry_motion=True)), ("both", both)):
    check("no stops, %s: the song is still filled exactly" % label, all(
        part["cut%d" % i]["length"] == usual["cut%d" % i]["length"]
        and part["cut%d" % i]["batch_index"] + part["cut%d" % i]["length"]
        <= part["cond%d" % i]["length"] and (part["cond%d" % i]["length"] - 5) % 17 == 0
        for i in range(len(song))))
    check("no stops, %s: the prompt names the time of the end card" % label, all(
        "%.2f-second mark" % (part["cond%d" % i]["length"] / 24) in part["cond%d" % i]["prompt"]
        for i in range(len(song))))
later = h3_song(later_end_card="34 frames later")
check("later_end_card: 34 frames further, except at the end of the song", [
    later["cond%d" % i]["length"] - usual["cond%d" % i]["length"] for i in range(len(song))]
    == [34] * last_ + [0])
check("carry_motion: clip 1 starts as usual", "motion0" not in both
      and both["cond0"]["length"] == usual["cond0"]["length"] + 17)
check("carry_motion: the 5 frames before the cut are pinned, and cut off again", all(
    both["tail%d" % i]["batch_index"] == both["cut%d" % (i - 1)]["length"] - 5
    and both["tail%d" % i]["image"][0].endswith("cut%d" % (i - 1))
    and both["sM%d" % i]["image"][0].endswith("tail%d" % i)
    and both["motion%d" % i]["frame_idx"] == 0
    and both["guide%d" % i]["conditioning"][0].endswith("motion%d" % i)
    and both["cut%d" % i]["batch_index"] == 5 for i in range(1, len(song))))
check("carry_motion: the clip's sound loses those frames too", all(
    abs(both["atrim%d" % i]["start_index"] - 5 / 24) < 1e-9
    and both["vid%d" % i]["audio"][0].endswith("atrim%d" % i) for i in range(1, len(song))))
check("both boxes off change nothing", not [k for k in usual if re.match("tail|sM|motion|atrim", k)])
check("carry_motion needs seamless_chain", not [
    k for k in h3_song(carry_motion=True, seamless_chain=False) if k.startswith("motion")])
if shutil.which("ffmpeg"):      # a clip of an earlier queue: its frames come from the disk
    from PIL import Image
    moving = tempfile.mkdtemp(prefix="audit_tail_")
    os.makedirs(os.path.join(moving, "clips"))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "color=black:s=64x32:r=24:d=5.708,format=gray,geq=lum='N'", "-pix_fmt", "yuv420p",
                    os.path.join(moving, "clips", "clip_001.mp4")], check=True)
    Image.new("RGB", (64, 32), (200, 200, 200)).save(
        os.path.join(moving, "clips", "handoff_001.png"))
    got = h3_song(moving, 1, carry_motion=True)
    shades = [round(float(f.mean()) * 255) for f in got["sM1"]["image"]]
    steps_ = [b - a for a, b in zip(shades, shades[1:4])]
    check("carry_motion: a saved clip gives its last frames in order, then the handoff picture",
          len(shades) == 5 and shades[4] == 200 and steps_ == sorted(steps_) and min(steps_) >= 0
          and sum(steps_) >= 2 and shades[3] > 120, shades)
    check("carry_motion: such a clip drops the 5 frames as well", got["cut1"]["batch_index"] == 5)
    open(os.path.join(moving, "clips", "clip_001.mp4"), "wb").write(b"broken")
    got = h3_song(moving, 1, carry_motion=True)
    check("carry_motion: an unreadable clip falls back to the last frame",
          "motion1" not in got and got["cut1"]["batch_index"] == 1)


# ---- 4c. singing and reference clips (ref2va) --------------------------------
def raises(fn, *a, **k):
    try:
        fn(*a, **k)
    except ValueError as exc:
        return str(exc)
    return ""


if shutil.which("ffmpeg"):
    from PIL import Image
    rrun = tempfile.mkdtemp(prefix="audit_ref_")
    os.makedirs(os.path.join(rrun, "references"))
    os.makedirs(os.path.join(rrun, "clips"))
    for name in ("hero__portrait", "bar__wide", "road__wide"):
        Image.new("RGB", (32, 32)).save(os.path.join(rrun, "references", name + ".png"))
    wav = os.path.join(rrun, "song.wav")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "aevalsrc=t/100:s=48000:d=29.7", "-c:a", "pcm_f32le", wav], check=True)
    five = [dict(seg, lyrics="line %d" % i) for i, seg in enumerate(song[:5])]
    five[3]["lyrics"] = n.INSTRUMENTAL
    rdata = json.dumps({"segments": five, "audio_path": wav, "reference_plan": {
        "references": [{"id": "hero", "kind": "character"}, {"id": "bar", "kind": "scene"},
                       {"id": "road", "kind": "scene"}],
        "assignment": {"0": "road", "1": "hero", "2": "bar", "3": "hero", "4": "hero", "5": "hero"}}})
    stored = pack.h3_prompt.build("A shot begins on Picture 1. The subject turns. The camera "
                                  "pushes in until it reaches Picture 2.", "Rain.")

    def queue(singing="2", refs="3", **kw):
        out = MM.render_segments(False, "FL", "C", "V", "A", torch.zeros((6, 32, 32, 3)),
                                 json.dumps([stored] * 5), rdata, rrun, 768, 512, 24, 5, 8,
                                 "res_multistep", "simple", segments_per_queue=99,
                                 singing_clips=singing, reference_clips=refs,
                                 **{"ref_model": "REF", **kw})
        nodes_ = {k.split(".")[-1]: v for k, v in (out.get("expand") or {}).items()}
        return nodes_, out["result"][1]

    def finish(*done):
        for i in done:
            open(os.path.join(rrun, "clips", "clip_%03d.mp4" % (i + 1)), "wb").write(b"x")
            Image.new("RGB", (32, 32)).save(os.path.join(rrun, "clips", "handoff_%03d.png" % (i + 1)))

    def lazy(**kw):
        return MM.check_lazy_status(rdata, rrun, singing_clips="2", reference_clips="3", **kw)

    saved = lambda q: sorted(int(k[4:]) for k in q if re.fullmatch(r"save\d+", k))
    q1, plan1 = queue()
    check("a queue stops where the H3 model changes", saved(q1) == [0], saved(q1))
    check("the plan counts the queues left", "batch count to 2 " in plan1, plan1[-400:])
    check("normal clips load only the normal model",
          lazy(ref_model=None) == ["model", "clip", "video_vae", "audio_vae"])
    finish(0)
    check("ref2va clips load only the ref2va model",
          lazy(ref_model=None) == ["ref_model", "clip", "video_vae", "audio_vae"])
    check("a missing ref2va model is named", "connect" in raises(queue, ref_model=None))
    q2, _ = queue()
    check("neighbouring ref2va clips share a queue", saved(q2) == [1, 2], saved(q2))
    check("ref2va clips use the ref2va model",
          all(q2["guide%d" % i]["inputs"]["model"] == "REF" for i in (1, 2))
          and q2["sig"]["inputs"]["model"] == "REF")
    for i, seg in ((1, five[1]), (2, five[2])):
        first_, count_ = n._segment_frames(seg, 24)
        c_ = q2["cut%d" % i]["inputs"]
        length_ = q2["cond%d" % i]["inputs"]["length"]
        check("ref2va clip %d fills its part of the song" % i,
              c_["batch_index"] == 1 and c_["length"] == count_ and length_ >= 124
              and (length_ - 5) % 17 == 0 and 1 + count_ <= length_)
        check("ref2va clip %d is colour matched at the join" % i,
              c_["image"][0].endswith("tone%d" % i)
              and q2["tone%d" % i]["inputs"]["image_ref"][0].endswith("sA%d" % i))
    # The test song's samples ARE its time, so a slice shows where it was cut.
    first_, count_ = n._segment_frames(five[1], 24)
    for label, got, start_, secs_ in (
            ("H3 hears", q2["song1"]["inputs"]["audio"], (first_ - 1) / 24,
             q2["cond1"]["inputs"]["length"] / 24 + 1),
            ("the clip keeps", q2["vid1"]["inputs"]["audio"], first_ / 24, count_ / 24)):
        wave_ = got["waveform"]
        check("%s the right part of the song" % label,
              abs(float(wave_[0, 0, 0]) * 100 - start_) < 1e-3
              and abs(wave_.shape[-1] / 48000 - secs_) < 1e-4)
    check("the song is locked into the latent",
          q2["lock1"]["inputs"]["mask"][0].endswith("zero1")
          and q2["ks1"]["inputs"]["latent_image"][0].endswith("av1")
          and "lock2" not in q2 and "adec2" in q2 and "adec1" not in q2)
    p1, p2 = (q2["cond%d" % i]["inputs"]["prompt"] for i in (1, 2))
    check("singing prompt gives the words, the reference prompt has none",
          "<Subject 1> (S1) keeps the face in view and sings <Audio 1>: <d>[English] line 1</d>" in p1
          and "<Audio 1>" not in p2 and "<d>" not in p2 and "(S1)" not in p2 and "Rain." in p2)
    sections = ["subject_definitions:\n", "\n\nsummary:\n[", "\n\nretention_analysis:\n",
                "\n\ndetailed_description:\n", "\n\noverall_soundscape:\n",
                "\n\nnon_diegetic_music:\n"]
    for label, text_ in (("singing", p1), ("reference", p2)):
        places = [text_.find(part) for part in sections]
        check(label + " prompt has the guide's six sections in order",
              -1 not in places and places == sorted(places), text_)
        body_ = text_.split("retention_analysis:\n")[1].split("\n\n")[0].split("\n")
        check(label + " prompt uses the guide's relationship markers",
              all(re.search(r": (fully_preserved|fully_copy) - ", row) and "(S1)" not in row
                  for row in body_), body_)
    check("the song is reused, not imitated", "+ audio reuse]" in p1 and "fully_copy" in p1
          and "audio re" not in p2)
    check("prompt numbers the pictures in the order they are sent",
          "singer in <Picture 1>" in p1 and "place in <Picture 2>" in p1
          and "<Picture 3> is the continuity reference and the first frame" in p1 and "begins on <Picture 3>" in p1
          and sum(k.startswith("ref_images.") for k in q2["cond1"]["inputs"]) == 3
          and q2["cond1"]["inputs"]["ref_images.ref_image_2"][0].endswith("sA1"))
    check("prompt has no end card", "Picture 2 " not in p1.split("detailed_description:")[1])
    own, _ = queue("2: Other words | She waves.", "")
    text_ = own["cond1"]["inputs"]["prompt"]
    check("own words and action are used", '[Shot 1] She waves. <Subject 1> (S1) sings '
          '<Audio 1>: <d>[English] Other words</d>' in text_, text_)
    finish(1, 2, 3)
    q3, _ = queue("5", "")
    tail_ = q3["song4"]["inputs"]["audio"]["waveform"]
    check("the last clip gets silence after the song ends", float(tail_[0, 0, -1]) == 0
          and abs(tail_.shape[-1] / 48000 - q3["cond4"]["inputs"]["length"] / 24 - 1) < 1e-4)
    os.remove(os.path.join(rrun, "clips", "clip_004.mp4"))
    q4, plan4 = queue("all", "")
    check("a singing clip without words becomes a reference clip", saved(q4) == [3, 4]
          and "song3" not in q4 and "song4" in q4 and "singing clip(s) 4:" in plan4, plan4[-500:])
    check("the timeline counts clips from 1", " 001" in n._timeline_table(
        {"segments": five}, "T", True, [], []) and " 000" not in n._timeline_table(
        {"segments": five}, "T", True, [], []))
    for bad in ("0", "6", "x", "2-3: words"):
        check("singing_clips rejects " + bad, bool(raises(queue, bad, "")))
    check("re-rendering everything refuses to mix models",
          "resume" in raises(queue, resume=False))
    check("a place is only used where the clip is set", [
        [p[0] for p in n._reference_pictures(json.loads(rdata), rrun, i)] for i in (0, 1, 4)]
        == [["singer", "place"], ["singer", "place"], ["singer"]])

    # ---- chosen pictures of the reference sheet
    sheet_ = [("bar", "scene", "The Bar"), ("hero", "character", "The Hero"),
              ("mic", "prop", "Chrome Microphone")]
    layout_ = [{"ref_id": r, "kind": k, "name": w, "view": v, "prompt": "p"}
               for r, k, w in sheet_ for v in ("front", "back")]
    prun = tempfile.mkdtemp(prefix="audit_pick_")
    colours = torch.linspace(0, 1, 6)[:, None, None, None].expand(6, 32, 32, 3)
    said_ = cm["StoryboardReferenceSaver"]().save_references(
        colours, json.dumps(layout_), prun)["result"][2]
    check("the saver numbers the sheet from 1", "1 front, 2 back" in said_ and "5 front, 6 back" in said_, said_)
    Image.new("RGB", (32, 32)).save(os.path.join(prun, "references", "old_sheet__front.png"))
    check("the sheet is read back in its own order", [(k, w) for _f, k, w, _v in n._sheet_pictures(prun)]
          == [(e["kind"], e["name"]) for e in layout_])

    def pick(text, singing="1", refs="2-5", run=prun, **kw):
        out = MM.render_segments(False, "FL", "C", "V", "A", torch.zeros((6, 32, 32, 3)),
                                 json.dumps([stored] * 5), rdata, run, 768, 512, 24, 5, 8,
                                 "res_multistep", "simple", segments_per_queue=99, ref_model="REF",
                                 singing_clips=singing, reference_clips=refs,
                                 reference_pictures=text, **kw)
        nodes_ = {k.split(".")[-1]: v for k, v in out["expand"].items()}
        return [nodes_["cond%d" % i]["inputs"] for i in range(5)], out["result"][1]

    def shades(cond):
        got = [v for k, v in sorted(cond.items()) if k.startswith("ref_images.")]
        return [round(float(g.mean()) * 5) + 1 for g in got[:-1]], got[-1][0].endswith("sA0")

    conds, plan_ = pick("5, 1, 4, 2\n3-4: 6")
    text_ = conds[0]["prompt"]
    check("chosen pictures go in as singer, place, object, start frame",
          shades(conds[0]) == ([4, 1, 2, 5], True), shades(conds[0]))
    check("a clip can have its own pictures", [shades(c)[0] for c in conds[1:]]
          == [[4, 1, 2, 5], [6], [6], [4, 1, 2, 5]])
    for part in ("singer in <Picture 1>, with", "<Subject 2> is the place in <Picture 2> and <Picture 3>, seen",
                 "<Subject 3> is the chrome microphone in <Picture 4>, with",
                 "<Subject 3> (appears in [Shot 1]): fully_preserved",
                 "in <Subject 2> with <Subject 3> that begins on <Picture 5>",
                 "<Picture 5> is the continuity reference and the first frame",
                 "<Picture 1> shows <Subject 1>, view from behind.",
                 "<Picture 2> is an unpopulated set reference: the bar, front view.",
                 "<Picture 3> is another unpopulated set reference: the bar, view from behind.",
                 "<Picture 4> shows <Subject 3>, front view.", "<Subject 3>, the chrome microphone, belongs"):
        check("chosen pictures are named: " + part, part in text_, text_)
    check("without a place the object is subject 2",
          "<Subject 2> is the chrome microphone in <Picture 1>" in conds[2]["prompt"], conds[2]["prompt"])
    check("clips share the picture files", conds[0]["ref_images.ref_image_0"]
          is conds[1]["ref_images.ref_image_0"])
    check("the plan names the chosen pictures", "(sheet 5, 1, 4, 2)" in plan_, plan_[:1500])
    conds, _ = pick("", singer_image=colours[:3])
    check("a connected batch is used whole", len(shades(conds[0])[0]) == 3
          and "singer in <Picture 1>, <Picture 2> and <Picture 3>, with" in conds[0]["prompt"])
    conds, _ = pick("5\n5 = a silver microphone.\nsinger 2 = the clothing worn by <Subject 1>",
                    singer_image=colours[:2])
    text_ = conds[0]["prompt"]
    check("own descriptions are used", "singer in <Picture 1>, with" in text_
          and "<Picture 1> is a picture of <Subject 1>. <Picture 2> shows the clothing worn by <Subject 1>." in text_
          and "<Picture 3> shows a silver microphone." in text_, text_)
    conds, _ = pick("singer 1 = her face", run=tempfile.mkdtemp(), singer_image=colours[:1])
    check("connected pictures can be described without a sheet", "<Picture 1> shows her face." in conds[0]["prompt"])
    text_ = pack.h3_prompt.build_reference(stored, [("clothes", "Worn Leather Jacket", "front", "")])
    check("clothing belongs to the singer", "<Picture 1> provides the clothing worn by <Subject 1>: "
          "the worn leather jacket, front view." in text_ and "person in <Picture 2>" in text_
          and "<Subject 2>" not in text_, text_)
    check("clothing is recognised", [pack.h3_prompt.is_clothing(t) for t in (
        "Worn Leather Jacket", "the clothing worn by <Subject 1>", "The Jacket", "Jacket Pocket Contents",
        "Chrome Microphone on Black Stand", "her face above the jacket")] == [True, True, True, False, False, False])
    check("an own action keeps its picture numbers", "uses <Picture 2>." in pack.h3_prompt.build_reference(
        stored, [("singer", "", "", ""), ("prop", "Mic", "front", "")], action="She uses <Picture 2>."))
    for bad, why in (("9 = x", "not there"), ("singer 1 = x", "not there"), ("a = x", "not a description"),
                     ("1 =", "not a description")):
        check("descriptions reject " + bad, why in raises(pick, bad), raises(pick, bad))
    for bad, why in (("0", "count from 1 to 6"), ("7", "count from 1 to 6"), ("x", "not a picture"),
                     ("9: 1", "this song's clips")):
        check("reference_pictures rejects " + bad, why in raises(pick, bad), raises(pick, bad))
        check("before H3 is loaded: " + bad, why in raises(
            MM.check_lazy_status, rdata, prun, singing_clips="1", reference_pictures=bad))
    check("more pictures than H3 takes are refused", "besides the start frame"
          in raises(pick, "1-6", singer_image=colours[:3]))
    check("no sheet yet is explained", "no saved reference sheet"
          in raises(pick, "1", run=tempfile.mkdtemp()))
    check("the box is ignored without ref2va clips",
          MM.check_lazy_status(rdata, prun, model=None, reference_pictures="99")[0] == "model")

class FakeVideo:
    def __init__(self, text):
        self.text = text

    def save_to(self, path, **_):
        if self.text is None:
            raise OSError("disk full")
        with open(path, "w") as fh:
            fh.write(self.text)


spare_run = tempfile.mkdtemp(prefix="audit_spare_")
real_input, n.ComfyInputImpl = n.ComfyInputImpl, None
for spare in ("whole clip", None):
    cm["SegmentVideoSaver"]().save_segment(FakeVideo("cut clip"), spare_run, 3,
                                           untrimmed=FakeVideo(spare))
    saved = os.path.join(spare_run, "clips", "clip_003.mp4")
    full = os.path.join(spare_run, "clips_untrimmed", "clip_003_full.mp4")
    check("untrimmed copy " + ("is saved apart from the clip" if spare else
                               "can fail without losing the clip"),
          open(saved).read() == "cut clip" and os.path.isfile(full) == bool(spare)
          and os.listdir(os.path.dirname(saved)) == ["clip_003.mp4"])

# ---- 4d. cards and clips count from 1, runs begun before that from 0 ---------
three_segs = json.dumps({"segments": segs[:3], "card_count": 4})
pics = torch.zeros((4, 8, 8, 3))
for first in (1, 0):
    label = "files count from %d: " % first
    rdn = tempfile.mkdtemp(prefix="audit_count_")
    os.makedirs(os.path.join(rdn, "cards"))
    if first == 0:
        from PIL import Image
        Image.new("RGB", (8, 8)).save(os.path.join(rdn, "cards", "card_0000.png"))
    # 0 is what workflows saved before the change hold in card_index.
    said = cm["StoryboardCardSaver"]().save_card(pics, first, three_segs, rdn)["result"][0]
    names = lambda sub: sorted(os.listdir(os.path.join(rdn, sub)))
    check(label + "card files", names("cards") == ["card_%04d.png" % (i + first) for i in range(4)],
          names("cards"))
    check(label + "the card report counts from 1", "[1, 2, 3, 4]" in said, said)
    check(label + "an older run says so", ("counted from 0" in said) == (first == 0), said)
    deck_, found, listing = cm["StoryboardCardLoader"]().load_cards(three_segs, rdn)["result"]
    check(label + "the whole deck loads", found == 4 and "MISSING" not in listing, listing)

    def clips_left():
        left, done_ = cm["MiniMaxSegmentsRender"]._split_segments(segs[:3], rdn, True)
        return [i for i, _seg in left], done_
    saver = cm["SegmentVideoSaver"]()
    for number in (1, 2, 1):              # the first clip again: a redo in place
        said = saver.save_segment(FakeVideo("v"), rdn, number, storyboard_data=three_segs,
                                  last_frame=pics[:1])["result"][2]
    check(label + "clip files", names("clips") == sorted(
        "%s_%03d.%s" % (kind, i + first, ext) for i in range(2)
        for kind, ext in (("clip", "mp4"), ("handoff", "png"))), names("clips"))
    check(label + "the saver counts from 1", "CLIP SAVED   1 of 3" in said
          and "MISSING: clip(s) 3" in said, said)
    check(label + "finished clips are found", clips_left() == ([2], [0, 1]), clips_left())
    check(label + "the next clip starts on the last frame", n._load_handoff(rdn, 1) is not None)
    os.remove(os.path.join(rdn, "clips", "clip_%03d.mp4" % first))
    check(label + "deleting the first clip redoes only that one",
          clips_left() == ([0, 2], [1]), clips_left())
    board_ = n._board_rows(segs[:3], [], rdn)
    check(label + "the clip table finds its files", [r["status"] for r in board_]
          == ["pending", "done", "pending"], board_)
n.ComfyInputImpl = real_input
listed = cm["SegmentTable"]().build_table(three_segs, tempfile.mkdtemp())["result"][0]
check("the clip table counts cards from 1", "1->2" in listed and "3->4" in listed
      and "0->" not in listed, listed)
prompter = cm["DynamicCardBatchPrompter"]()
four = json.dumps(["a", "b", "c", "d"])
check("the card prompter counts from 1", [prompter.get_prompt(four, i)[:2] for i in (1, 4, 9)]
      == [("a", 1), ("d", 4), ("d", 4)] and prompter.get_prompt(four, 1, 3)[0] == "c")
check("the card selector counts from 1", cm["StoryboardCardSelector"]().select_card(
    json.dumps({"segments": segs[:3]}), four, 2)[:2] == (2, "b"))
pair = cm["KeyframePairBatcher"]().get_pair(pics, four, three_segs, 3)["result"]
check("the pair batcher counts from 1", pair[7] == 3 and pair[5]
      and "card 3  ->  card 4" in pair[6], pair[6])
check("a saved card sheet is renumbered once", n._count_from_one("[CARD 000] x [CARD 001]")
      == "[CARD 001] x [CARD 002]" == n._count_from_one("[CARD 001] x [CARD 002]"))

if shutil.which("ffmpeg") and shutil.which("ffprobe"):
    def ff(*args):
        subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)

    three = song[:3]
    want = [n._segment_frames(seg, 24)[1] for seg in three]
    for label, lengths, start in (("exact clips are joined", want, 1),
                                  ("short and long clips are fitted", [141, 158, 141], 1),
                                  ("a run counted from 0 is joined", want, 0)):
        rd9 = tempfile.mkdtemp(prefix="audit_join_")
        os.makedirs(os.path.join(rd9, "clips"))
        wav = os.path.join(rd9, "song.wav")
        ff("-f", "lavfi", "-i", "sine=440:duration=20", wav)
        for i, count in enumerate(lengths):
            ff("-f", "lavfi", "-i", "testsrc=s=64x64:r=24", "-f", "lavfi", "-i", "sine=300",
               "-frames:v", str(count), "-t", str(count / 24), "-pix_fmt", "yuv420p",
               os.path.join(rd9, "clips", "clip_%03d.mp4" % (i + start)))
        final = cm["VideoSegmentStitcher"]().stitch_videos(
            wav, "video", "x", "final.mp4", storyboard_data=json.dumps({"segments": three}),
            run_dir=rd9)["result"][0]
        got = [n._probe_video_frames(os.path.join(rd9, "segments", "segment_%03d.mp4" % (i + start)))
               for i in range(3)]
        check("final cut: %s" % label, [g and g[0] for g in got] == want
              and n._probe_video_frames(final)[0] == sum(want), (got, want))
        check("final cut keeps the song's length: %s" % label,
              abs(n._probe_duration(final) - sum(want) / 24) < 0.06, n._probe_duration(final))

# ---- 5. SegmentTable on the newest real run --------------------------------
root = os.path.join(os.path.dirname(os.path.dirname(PACK)), "output", "storyboard_projects")
if os.path.isdir(root):
    runs = sorted((d for d in os.listdir(root)
                   if os.path.isfile(os.path.join(root, d, "project.json"))),
                  key=lambda d: os.path.getmtime(os.path.join(root, d, "project.json")),
                  reverse=True)
    if runs:
        rd = os.path.join(root, runs[0])
        pj = json.load(open(os.path.join(rd, "project.json"), encoding="utf-8"))
        to = cm["SegmentTable"]().build_table(json.dumps(pj), rd,
                animation_prompts=json.dumps(pj.get("animation_prompts") or []))
        tb = json.loads(to["ui"]["gap_board"][0])
        outroot = os.path.dirname(root)
        broken = [1 for r in tb["rows"] for k in ("first", "last", "clip") if r[k]
                  and not os.path.isfile(os.path.join(outroot, r[k]["subfolder"], r[k]["filename"]))]
        check("SegmentTable vs real run %s" % runs[0][:28],
              len(tb["rows"]) == len(pj["segments"]) and not broken)

# ---- 6. prompt engine ------------------------------------------------------
gen = cm["StoryboardPromptGenerator"]()
segs2 = [{"segment_index": i, "start_time": i * 6, "end_time": i * 6 + 6, "duration": 6,
          "lyrics": l, "section_type": s, "section_label": s, "local_energy": 0.5}
         for i, (l, s) in enumerate([("city lights at night", "intro"),
                                     ("rain on the road", "chorus_climax"),
                                     ("(instrumental)", "outro")])]
music = {"tempo": 120.0, "key": "A", "mode": "minor", "energy": 0.2, "brightness": 0.28,
         "brightness_hz": 3000.0, "percussive_ratio": 0.4, "flatness": 0.03,
         "contrast_db": 22.0, "arousal": 0.7, "valence": -0.2,
         "emotional_tone": "driving_kinetic",
         "look": "dark_electronic", "suggested_preset": "Cyberpunk", "palette": "neon teal"}
sd = json.dumps({"segments": segs2, "card_count": 4, "music": music})
res = {}
for ap in n.PROMPT_APPROACHES:
    r = gen.generate_prompts(sd, "", "", "", "", "Z-Image", prompt_approach=ap)
    res[ap.split(" ")[0]] = json.loads(r["result"][0])
check("all %d approaches distinct" % len(n.PROMPT_APPROACHES),
      len({json.dumps(v) for v in res.values()}) == len(n.PROMPT_APPROACHES))
check("cards unique within every deck", all(len(set(v)) == len(v) for v in res.values()))
check("music world reaches cards",
      any("cyberpunk" in c.lower() for c in res["Lyrics-focused"]))

ab = res["Abstract"]
check("abstract names a real art movement in EVERY card",
      all(re.search(r"in the (style|manner) of", c) for c in ab))
check("abstract stays in ONE movement across the deck",
      len({re.search(r"in the style of ([^.]+)\.", c).group(1)
           for c in ab if re.search(r"in the style of ([^.]+)\.", c)}) == 1)
check("abstract forbids realism",
      all("no photographic realism" in c for c in ab))
# different seed -> possibly different movement, always reproducible
r_a = gen.generate_prompts(sd, "", "", "", "", "Z-Image",
                           prompt_approach=n.PROMPT_APPROACHES[2], llm_seed=1)
r_b = gen.generate_prompts(sd, "", "", "", "", "Z-Image",
                           prompt_approach=n.PROMPT_APPROACHES[2], llm_seed=1)
check("abstract reproducible for same seed",
      r_a["result"][0] == r_b["result"][0])
check("Stage deck is stage-bound",
      all(("stage" in c.lower()) or ("perform" in c.lower()) for c in res["Stage"]))
solo_ = n.PROMPT_APPROACHES[3]
check("the old approach names still load", all(
    gen.VALIDATE_INPUTS(prompt_approach=old_) is True for old_ in n._OLD_STAGE_APPROACHES))
check("an unknown approach is refused", gen.VALIDATE_INPUTS(prompt_approach="Opera") is not True)
crowd_words = re.compile(r"\bcrowds?\b|audience|\bfans\b|concert|spectator", re.I)
for look_ in n.MUSIC_LOOKS:
    deck_ = gen.generate_prompts(json.dumps({"segments": [
        dict(segs2[0], segment_index=i, section_type=s) for i, s in enumerate(list(n._STORY_STAGES) * 3)],
        "music": dict(music, look=look_)}), "", "", "", "", "Z-Image", prompt_approach=solo_)["result"]
    check("solo has no built-in crowd: " + look_, not crowd_words.search(" ".join(deck_[:3])),
          crowd_words.findall(" ".join(deck_[:3])))
check("solo tables hold no crowd", not crowd_words.search(json.dumps(
    [n.SOLO_STAGES, n._SOLO_ACTIONS, n._SOLO_LIGHT_ARC, n.MUSIC_WORLDS])))
def on_stage_(mode, approach=solo_, **kw):
    got = gen.generate_prompts(sd, "", "", "", "", "Z-Image", prompt_approach=approach,
                               subject_mode=n.SUBJECT_MODES[mode], **kw)["result"]
    return got[0] + got[1], json.loads(got[2])


for old_ in n._OLD_STAGE_APPROACHES:
    check("the old name gives the same deck: " + old_[:7],
          all(on_stage_(m, old_) == on_stage_(m) for m in range(6)))
band_words = re.compile(r"\bband\b|drum|guitarist", re.I)
for mode_, crowd_on, band_on in ((0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 1), (4, 1, 0), (5, 0, 0)):
    text_, plan_ = on_stage_(mode_)
    name_ = "stage with " + n.SUBJECT_MODES[mode_].split(" ")[0]
    check(name_ + ": who is in the prompts", (bool(crowd_words.search(text_)),
          bool(band_words.search(text_))) == (bool(crowd_on), bool(band_on)), text_)
    check(name_ + ": the singer is on the sheet", plan_["references"][0]["kind"] == "character"
          and "solo performer" in plan_["references"][0]["prompt"], plan_)
    check(name_ + ": crowd picture", [r["kind"] for r in plan_["references"]].count("crowd") == crowd_on)
    check(name_ + ": the places stay empty", not any(
        crowd_words.search(r["prompt"]) or band_words.search(r["prompt"])
        for r in plan_["references"] if r["kind"] == "scene"))
check("no close view of a musician", not re.search(r"drummer|drumstick|\bstrum", on_stage_(3)[0]))
check("every look has an audience", set(n._STAGE_AUDIENCES) == set(n.SOLO_STAGES)
      and set(n._AUDIENCE_ACTIONS) == set(n._SOLO_ACTIONS))
for text_, wish_ in (("concert venue, fans watching the concert", True), ("a roaring crowd", True),
                     ("no band, a big crowd", True), ("not a club but a crowd in a field", True),
                     ("", False), ("no crowd", False), ("a stage without any audience", False),
                     ("no band, crowd or props", False), ("Don\u2019t show fans", False),
                     ("crowd-free stage", False), ("laser fans in the smoke", False),
                     ("a crowded street", False), ("a concert stage", False)):
    check("asks for a crowd: %r" % text_, n._asks_for_crowd("", text_) is wish_)

# framing: older workflows hold True / False, and those must mean what they did
for old, new in ((True, n.FRAMING_VARY), (False, n.FRAMING_SAME)):
    check("vary_shots=%s still works" % old,
          gen.VALIDATE_INPUTS(vary_shots=old) is True
          and gen.generate_prompts(sd, "", "", "", "", "Z-Image", vary_shots=old)["result"]
          == gen.generate_prompts(sd, "", "", "", "", "Z-Image", vary_shots=new)["result"])
check("unknown vary_shots is refused", gen.VALIDATE_INPUTS(vary_shots="sideways") is not True)

# 'follow the song': quiet holds, loud cuts, one extreme close-up at the peak
levels = [0.3, 0.4, 0.4, 0.45, 0.4, 0.9, 0.95, 1.0, 0.9, 0.4, 0.4, 0.4]
shots6 = n._song_framing([{"local_energy": e} for e in levels], len(levels) + 1)
check("follow the song: one shot per card", len(shots6) == len(levels) + 1)
check("follow the song: quiet passages hold their framing", shots6[1] == shots6[2] == shots6[3], shots6)
check("follow the song: loud passages change every card",
      all(a != b for a, b in zip(shots6[5:9], shots6[6:9])), shots6)
check("follow the song: the peak gets the extreme close-up",
      [i for i, s in enumerate(shots6) if s == "extreme close-up"] == [7], shots6)
lw = importlib.import_module(os.path.basename(PACK) + ".llm_writer")
check("follow the song: the model is not also told to vary",
      "never two identical" in lw._stage_b_system() and "never two" not in lw._stage_b_system(True))

# The camera position opens every card prompt.
shot_ = {"segment_index": 1, "view": "From the hallway, looking into the kitchen", "card": "She reads.",
         "motion": "m"}
check("a card opens with the camera position", lw._validate_stage_b([shot_], [0], set())[0]["card"]
      == "From the hallway, looking into the kitchen. She reads.")
check("a view the model repeated is not doubled", lw._validate_stage_b(
    [dict(shot_, card=shot_["view"] + ". She reads.")], [0], set())[0]["card"].count("hallway") == 1)
blind_ = [dict(shot_, view="")]
check("a card without one is accepted on the second try only",
      lw._validate_stage_b(blind_, [0], set())[0]["card"] == "She reads.")
try:
    lw._validate_stage_b(blind_, [0], set(), strict=True)
    check("a card without a camera position is asked for again", False)
except ValueError:
    check("a card without a camera position is asked for again", True)

# music looks map to movements
for look in n.MUSIC_LOOKS:
    check("art movements defined for look %s" % look,
          bool(n.ART_MOVEMENTS.get(look) or look not in n.ART_MOVEMENTS))

# ---- 7. seamless chaining --------------------------------------------------
# Segment i+1 must start from segment i's REAL rendered final frame (its
# handoff), never from the card - the card is only approached, so starting on
# it makes every boundary a visible jump.
for cls, tagname in (("LTXSegmentsRender", "LTX"), ("MiniMaxSegmentsRender", "MiniMax")):
    node7 = cm[cls]()
    rd7 = tempfile.mkdtemp(prefix="audit_seam_")
    if cls == "LTXSegmentsRender":
        o7 = node7.render_segments(False, "M", "C", "V", "A", torch.zeros((5, 32, 32, 3)),
                                   json.dumps(["p%d" % i for i in range(4)]),
                                   json.dumps({"segments": [dict(segment_index=i,
                                       start_time=i*6.0, end_time=i*6+6.0, duration=6.0,
                                       lyrics="x", section_type="verse") for i in range(4)],
                                       "card_count": 5}),
                                   rd7, 1280, 704, 24, 7, 0.7, "neg",
                                   segments_per_queue=4, resume=True, seamless_chain=True)
    else:
        o7 = node7.render_segments(False, "M", "C", "V", "A", torch.zeros((5, 32, 32, 3)),
                                   json.dumps(["p%d" % i for i in range(4)]),
                                   json.dumps({"segments": [dict(segment_index=i,
                                       start_time=i*6.0, end_time=i*6+6.0, duration=6.0,
                                       lyrics="x", section_type="verse") for i in range(4)],
                                       "card_count": 5}),
                                   rd7, 768, 512, 24, 7, 8, "res_multistep", "simple",
                                   segments_per_queue=4, resume=True, seamless_chain=True)
    g7 = o7["expand"]
    n7 = g7.get("nodes", g7) if isinstance(g7, dict) else g7
    banners = {nid: nd for nid, nd in n7.items() if nd["class_type"] == "SegmentNowRendering"}
    chained = 0
    for nid, nd in banners.items():
        src = nd["inputs"].get("start_image")
        if isinstance(src, list) and "hand" in src[0]:
            chained += 1
    savers_fed = all(isinstance(nd["inputs"].get("last_frame"), list)
                     for nd in n7.values() if nd["class_type"] == "SegmentVideoSaver")
    check("%s seamless chain: 3/4 banners start on previous handoff" % tagname, chained == 3, chained)
    check("%s seamless chain: every saver stores its handoff frame" % tagname, savers_fed)

# ---- H3 is loaded once, and only when it is needed --------------------------
rd8 = tempfile.mkdtemp(prefix="audit_lazy_")
long_song = json.dumps({"segments": [dict(segment_index=i, start_time=i * 6.0,
                                          end_time=i * 6 + 6.0, duration=6.0, lyrics="x",
                                          section_type="verse") for i in range(9)],
                        "card_count": 10})
real_mode = n._outputs_freed_early
for early, expected in ((True, 9), (False, 4)):
    n._outputs_freed_early = lambda early=early: early
    o8 = MM.render_segments(False, "M", "C", "V", "A", torch.zeros((10, 32, 32, 3)),
                            json.dumps(["p"] * 9), long_song, rd8, 768, 512, 24, 7, 8,
                            "res_multistep", "simple", segments_per_queue=0)
    check("automatic batch, --cache-none %s" % early, o8["result"][2] == expected,
          o8["result"][2])
n._outputs_freed_early = real_mode
check("H3 is requested while clips are missing",
      MM.check_lazy_status(storyboard_data=long_song, run_dir=rd8)
      == ["model", "clip", "video_vae", "audio_vae"])
os.makedirs(os.path.join(rd8, "clips"))
for i in range(9):
    open(os.path.join(rd8, "clips", "clip_%03d.mp4" % (i + 1)), "wb").write(b"x")
check("H3 is not requested for a finished song",
      MM.check_lazy_status(storyboard_data=long_song, run_dir=rd8) == [])


class OldModel:     # held only by a reference cycle, as the model of a finished job is
    def __init__(self):
        self.me = self


REDO_MODELS = {"StoryboardCardRedo": ["model", "clip", "vae"],
               "StoryboardClipRedo": ["model", "clip", "video_vae", "audio_vae"]}
for name_, wants_ in REDO_MODELS.items():
    redo_ = cm[name_]
    given_ = redo_.INPUT_TYPES()["required"]
    check(f"{name_}: its models wait until the node asks",
          all(given_[k][1].get("lazy") for k in wants_))
    old_ = weakref.ref(OldModel())
    check(f"{name_}: the finished job's model goes before the new one loads",
          redo_().check_lazy_status(**dict.fromkeys(wants_)) == wants_ and old_() is None)
    check(f"{name_}: asks for nothing once the models are there",
          redo_().check_lazy_status(**dict.fromkeys(wants_, "M")) == [])

# ---- MiniMax H3 prompt format ------------------------------------------------
h3 = importlib.import_module(os.path.basename(PACK) + ".h3_prompt")
FIELDS = [h3.DESCRIPTION + " [Shot 1] ", "\n\n" + h3.SOUNDSCAPE + " ", "\n\n" + h3.MUSIC + " "]


def h3_shaped(text):
    places = [text.find(field) for field in FIELDS]
    return -1 not in places and places == sorted(places)


h3_flow = {"1": {"class_type": "MiniMaxSegmentsRender"}}
ltx_flow = {"1": {"class_type": "LTXSegmentsRender"}}
for ap in n.PROMPT_APPROACHES:
    for mode in (n.SUBJECT_MODES[0], n.SUBJECT_MODES[-1]):
        kw = dict(prompt_approach=ap, subject_mode=mode)
        as_ltx = gen.generate_prompts(sd, "", "", "", "", "Z-Image", workflow_prompt=ltx_flow, **kw)["result"]
        as_h3 = gen.generate_prompts(sd, "", "", "", "", "Z-Image", workflow_prompt=h3_flow, **kw)["result"]
        label = "%s / %s: " % (ap.split(" ")[0], mode.split(" ")[0])
        moves = json.loads(as_h3[1])
        check(label + "H3 prompts have MiniMax's three fields", all(map(h3_shaped, moves)), moves[0])
        check(label + "H3 prompts use MiniMax's camera terms", all(map(h3.names_camera_move, moves)), moves[0])
        check(label + "H3 prompts lead from Picture 1 to Picture 2",
              all("Picture 1" in m and "Picture 2" in m for m in moves), moves[0])
        check(label + "cards do not depend on the video model", as_ltx[0] == as_h3[0])
        check(label + "LTX prompts stay plain", not any("Picture 1" in m or h3.is_h3_prompt(m)
                                                         for m in json.loads(as_ltx[1])))
for who, short in (("a lone driver, eyes on the horizon", "the lone driver"),
                   ("A young woman with long black curls", "the young woman"),
                   ("", "the subject")):
    check("subject phrase: %r" % who, h3.subject_phrase(who) == short, h3.subject_phrase(who))
for said, meant in (("The camera cranes downward with small amplitude at slow speed",
                     "pedestals down with small amplitude at slow speed"),
                    ("The camera pushes forward with medium amplitude at slow speed",
                     "pushes in at slow speed"),
                    ("The camera retreats slowly to keep him", "pulls out slowly to keep him"),
                    ("The camera slowly pulls back, revealing him", "slowly pulls out, revealing"),
                    ("The camera tilts slightly upward, tracking", "tilts up slightly, tracking"),
                    ("The camera trucks in quickly with large amplitude",
                     "pushes in quickly with large amplitude"),
                    ("The camera orbits left around her", "arcs left around her"),
                    ("The camera arcs right slowly with small amplitude",
                     "arcs right slowly with small amplitude"),
                    ("The camera moves in a slow arc", "moves in a slow arc"),
                    ("He pulls back from the camera", "He pulls back from the camera")):
    check("guide terms: %r" % said, meant in h3.use_guide_terms(said), h3.use_guide_terms(said))
for words_, language_, sung_ in (
        ("no way around it, too fast.", "en", "<d>[English] no way around it, too fast.</d>"),
        ("la vie en rose", "fr", "<d>[French] la vie en rose</d>"),
        ("[Spanish] Adi\u00f3s, amor", "en", "<d>[Spanish] Adi\u00f3s, amor</d>"),
        ("\u3055\u3088\u306a\u3089", "", "<d>[Japanese] \u3055\u3088\u306a\u3089</d>"),
        ('\u266a "Oh"... don\'t go!!! \u266a', "", "<d>[English] Oh. don't go!</d>")):
    check("sung words: %s" % ascii(words_), h3.sung_words(words_, language_) == sung_,
          ascii(h3.sung_words(words_, language_)))
for writer_ in n.PROMPT_WRITERS[:1]:
    for ap in n.PROMPT_APPROACHES:
        plan_ = json.loads(gen.generate_prompts(sd, "", "", "", "", "Z-Image", prompt_writer=writer_,
                                                prompt_approach=ap)["result"][2])
        kinds_ = [r["kind"] for r in plan_["references"]]
        check("no crowd on the sheet unless asked for: " + ap.split(" ")[0],
              "crowd" not in kinds_, kinds_)
        if n._is_stage(ap):
            plan_ = json.loads(gen.generate_prompts(
                sd, "", "", "", "", "Z-Image", prompt_writer=writer_, prompt_approach=ap,
                global_prompt_override="concert venue, fans watching the concert")["result"][2])
            kinds_ = [r["kind"] for r in plan_["references"]]
            check("a solo sheet with an asked-for crowd has the singer, the stage and the crowd last",
                  kinds_[0] == "character" and "scene" in kinds_ and kinds_[-1] == "crowd", kinds_)
            crowd_ = plan_["references"][-1]
            check("no card is built on the crowd", crowd_["id"] not in plan_["assignment"].values())
            check("the crowd picture has people in it", "no people" not in " ".join(
                n._reference_view_prompt(crowd_, *v) for v in n._reference_views("crowd", 6)).lower())
crowded = h3.build_reference(h3.build("The singer turns."), [
    ("singer", "", "front", ""), ("place", "The Stage", "wide", ""), ("crowd", "x", "reverse", "")])
check("the crowd picture is told apart from the empty stage",
      "<Subject 2> is the place in <Picture 2> and <Picture 3>, seen" in crowded
      and "<Picture 2> is an unpopulated set reference" in crowded
      and "<Picture 3> is a set reference with the audience in it, and no performer, seen from the stage." in crowded
      and "The audience in <Picture 3> stands" in crowded, crowded)
styled = h3.build_reference(h3.build("Live-action, cinematic, a wide shot begins on Picture 1. "
                                     "The singer turns.", "Rain."), [("singer", "", "", "")])
check("the style comes before [Shot 1]", "style is live-action, cinematic.\n[Shot 1] A wide shot" in styled, styled)
check("the person in the text is tied to the picture", "<Subject 1>, the singer, turns" in styled, styled)
check("also when only the face is named", "with <Subject 1>'s face filling" in h3.build_reference(
          h3.build("A close-up, with the singer's face filling the frame."), [("singer", "", "", "")]))
check("camera pushes in when the framing tightens", "pushes in" in h3.camera_move(1, 5, 0))
check("camera pulls out when the framing widens", "pulls out" in h3.camera_move(5, 1, 0))

sent = [mnodes[x]["inputs"] for x in mtypes["MiniMaxH3ImageToVideo"]]
check("H3 is told the clip's real length",
      all("with the %.2f-second mark" % (node["length"] / 24) in node["prompt"] for node in sent),
      sent[0]["prompt"])
check("a plain prompt from an older run is put into the format",
      all(h3_shaped(node["prompt"]) for node in sent), sent[0]["prompt"])
long_h3 = h3.build("Live-action, cinematic, " + "the camera pans left. " * 150, "Rain.")
old_line = ("Distorted electric guitars, bass guitar and a full drum kit at a fast tempo of about "
            "118 BPM, at a steady medium volume.")
saved = h3.build("A shot begins on Picture 1. She turns.", "Rain.")
check("new H3 prompts have no music", saved.endswith("Rain.\n\n" + h3.MUSIC + " N/A"), saved)
for old_ in (old_line, "Guitar, bass, keyboards and drums."):
    older = saved.replace("N/A", old_)
    check("a saved prompt renders without the old music line: " + old_[:10],
          h3.finish(older, 5) == h3.finish(saved, 5)
          and h3.build_reference(older, []) == h3.build_reference(saved, []), h3.finish(older, 5))
typed = saved.replace("N/A", "A music box plays slowly.")
check("music typed by hand is kept", h3.finish(typed, 5).endswith("A music box plays slowly."))
sung = h3.build_reference(saved.replace("N/A", old_line), [], words="oh")
check("a singing clip has no music text and keeps its audio",
      sung.endswith(h3.MUSIC + "\nN/A") and "<Audio 1>: fully_copy" in sung, sung)
check("H3 prompts are never trimmed", h3.finish(long_h3, 5).endswith(long_h3))


class FakeWriter:
    """Answers like a model: one unusable first reply, then good ones."""
    calls = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def chat(self, system, user, max_new_tokens=0, seed_offset=0):
        FakeWriter.calls += 1
        ids = [int(x) for x in re.findall(r"segment_index (\d+)", user)]
        if system.startswith(lw._STAGE_A_SYSTEM):
            return json.dumps({"subject": "a woman", "setting": "a pier"})
        if system != lw._STAGE_C_SYSTEM:
            return json.dumps([{"segment_index": i, "view": "CARD%d" % i, "card": "Rain.",
                                "motion": "idea%d" % i} for i in ids])
        if seed_offset == 5000:
            return json.dumps([{"segment_index": i, "description": "She walks."} for i in ids])
        FakeWriter.subjects = "SUBJECTS" in user and "a woman" in user
        pairs = re.findall(r"Picture 1: (\S+).*\n    Picture 2: (\S+)", user)
        return json.dumps([{"segment_index": i, "soundscape": "Waves.",
                            "description": "[Shot 1] Live-action, cinematic, %s to %s. The camera "
                                           "pans left at slow speed." % pairs[k]}
                           for k, i in enumerate(ids)])


store = {}
kept_io = (n.resume_cache.load_json, n.resume_cache.save_json, lw._open_writer)
n.resume_cache.load_json, n.resume_cache.save_json = store.get, store.__setitem__
lw._open_writer = lambda *a, **k: FakeWriter()


def ask(flow, **kw):
    FakeWriter.calls = 0
    out = gen.generate_prompts(sd, "", "", "", "", "Z-Image", prompt_writer=n.PROMPT_WRITERS[2],
                               llm_model="fake", workflow_prompt=flow, **kw)["result"]
    return out[0], json.loads(out[1]), FakeWriter.calls


ltx_cards, ltx_moves, _ = ask(ltx_flow)
check("LLM: LTX gets the model's plain motion", ltx_moves == ["idea1", "idea2", "idea3"], ltx_moves)
h3_cards, h3_moves, used = ask(h3_flow)
check("LLM: H3 for saved cards rewrites only the motion", h3_cards == ltx_cards and used == 2, used)
check("LLM: every H3 clip sees its first and last card",
      all("CARD%d to CARD%d" % (i + 1, i + 2) in m.replace(".", "") for i, m in enumerate(h3_moves)), h3_moves)
check("LLM: H3 format, one shot label", all(h3_shaped(m) and m.count("[Shot") == 1 for m in h3_moves))
check("LLM: H3 pass is told what the subjects look like", FakeWriter.subjects)
check("LLM: H3 prompts are saved", ask(h3_flow)[1:] == (h3_moves, 0))
check("LLM: LTX is still served its own", ask(ltx_flow)[1:] == (ltx_moves, 0))
fresh = ask(h3_flow, llm_seed=1)
# Plan (asked twice), cards, second look, H3 (asked twice). This writer describes nobody, so it is asked once again.
check("LLM: a new set for H3 is written in one session", fresh[2] == 6 and all(map(h3_shaped, fresh[1])), fresh[2])


class StageWriter(FakeWriter):
    """Builds every card on the stage and none on the singer."""
    def chat(self, system, user, **kw):
        if system.startswith(lw._STAGE_A_SYSTEM):
            return json.dumps({"subject": "a woman", "setting": "a stage", "references": [
                {"id": "singer", "kind": "character", "name": "Singer", "prompt": "A woman."},
                {"id": "stage", "kind": "scene", "name": "Stage", "prompt": "A stage."},
                {"id": "lamp", "kind": "prop", "name": "Lamp", "prompt": "A lamp."}]})
        ids = [int(x) for x in re.findall(r"segment_index (\d+)", user)]
        return json.dumps([{"segment_index": i, "view": "v", "card": "c", "motion": "m",
                            "reference_id": "stage"}
                           for i in ids])


lw._open_writer = lambda *a, **k: StageWriter()
kept_refs = [r["id"] for r in lw.write_storyboard(sd, "fake")[2]["references"]]
kept_refs2, kept_refs3 = (json.loads(gen.generate_prompts(
    sd, "", typed_, "", "", "Z-Image", prompt_writer=n.PROMPT_WRITERS[2], llm_model="fake", llm_seed=77,
    prompt_approach=solo_, workflow_prompt=ltx_flow)["result"][2])["references"]
    for typed_ in ("a club with a crowd", ""))
check("LLM: no crowd picture unless asked for",
      [r["id"] for r in kept_refs3] == ["singer", "stage"], kept_refs3)
check("LLM: an asked-for crowd stands in front of the singer's own stage",
      [r["id"] for r in kept_refs2] == ["singer", "stage", "stage_with_crowd"]
      and kept_refs2[-1]["prompt"].startswith("A stage. A dense"), kept_refs2)
check("LLM: the singer stays on the sheet when no card uses them",
      kept_refs == ["singer", "stage"], kept_refs)
# Projects started under an old name, when subject_mode did nothing on a stage.
shelf_, briefs_ = {}, []


class ShelfWriter(StageWriter):
    def chat(self, system, user, **kw):
        briefs_.append(user)
        return super().chat(system, user, **kw)


lw._open_writer = lambda *a, **k: ShelfWriter()
n.resume_cache.load_json = lambda key: shelf_.get(key)
n.resume_cache.save_json = lambda key, value: shelf_.__setitem__(key, value)


def llm_deck(approach, mode, **kw):
    del briefs_[:]
    gen.generate_prompts(sd, "", "", "", "", "Z-Image", prompt_writer=n.PROMPT_WRITERS[2],
                         llm_model="fake", prompt_approach=approach, workflow_prompt=ltx_flow,
                         subject_mode=n.SUBJECT_MODES[mode], **kw)
    return "\n".join(briefs_)


# One description per person, repeated in every prompt.
ch = importlib.import_module(os.path.basename(PACK) + ".characters")
DRIVER = {"name": "The Driver", "who": "a fair-skinned man in his early forties",
          "face": "a long oval face, grey-green eyes set wide apart, ears that stick out a little, clean-shaven",
          "hair": "short brown hair, parted left", "build": "a tall lean build", "upper": "a brown leather jacket",
          "lower": "blue jeans", "changes": [{"from_card": 3, "upper": "a grey henley shirt"}]}
SEEN_ = {1: {"the driver": "face"}, 2: {"driver": "back"}, 3: {"the driver": "body"}, 4: {}}
looks_calls = []


class CastWriter(FakeWriter):
    def chat(self, system, user, **kw):
        looks_calls.append((system, user))
        ids = [int(x) for x in re.findall(r"segment_index (\d+)", user)]
        if system.startswith(lw._STAGE_A_SYSTEM):
            return json.dumps({"subject": "a driver", "setting": "a road", "cast": [DRIVER], "references": [
                {"id": "man", "kind": "character", "name": "Driver", "prompt": "Some man."}]})
        if system.startswith("You write video prompts"):
            return json.dumps([{"segment_index": i, "soundscape": "Wind.", "description":
                "Live-action, a close-up begins on Picture 1 with the driver at the wheel. The camera "
                "pans left at slow speed to Picture 2."} for i in ids])
        return json.dumps([{"segment_index": i, "view": "VIEW%d" % i, "card": "The driver waits.",
                            "motion": "m", "people": SEEN_[i], "reference_id": "man"} for i in ids])


lw._open_writer = lambda *a, **k: CastWriter()


def looks(typed="", model="Z-Image", **kw):
    del looks_calls[:]
    out = gen.generate_prompts(sd, "", "", "", "", model, prompt_writer=n.PROMPT_WRITERS[2],
                               llm_model="cast", character_look=typed, **{"workflow_prompt": h3_flow, **kw})["result"]
    return json.loads(out[0]), json.loads(out[1]), json.loads(out[2])["references"], out[3], len(looks_calls)


cards_, clips_, refs_, sheet_, calls_ = looks()
FACE_ = "grey-green eyes set wide apart"
check("looks: face card", cards_[0].startswith("VIEW1. The driver is a fair-skinned man in his early forties, "
      "with a long oval face") and FACE_ in cards_[0] and "jeans" not in cards_[0]
      and "jacket. The driver waits." in cards_[0], cards_[0])
check("looks: no eyes from behind", "eyes" not in cards_[1] and "tall lean build" in cards_[1]
      and "leather jacket" in cards_[1], cards_[1])
check("looks: the story changes the clothes from one card on", "henley" in cards_[2]
      and "leather" not in cards_[2] and "henley" not in cards_[0] + cards_[1], cards_[2])
check("looks: nobody is described on an empty card", "forties" not in cards_[3], cards_[3])
check("looks: the sheet is drawn from the same words", FACE_ in refs_[0]["prompt"]
      and "leather jacket and blue jeans" in refs_[0]["prompt"], refs_)
check("looks: H3 gets them after its opening sentence", all(h3_shaped(m) for m in clips_)
      and "at the wheel. The driver is a fair-skinned man in his early forties, with short brown "
      "hair; wearing a brown leather jacket. The camera" in clips_[0], clips_[0])
check("looks: H3 gets the face only when the first picture hides it", FACE_ not in clips_[0] + clips_[2]
      and FACE_ in clips_[1], clips_)
check("looks: clothes that change inside a clip are not fixed there",
      "forties" in clips_[1] and "wearing" not in clips_[1], clips_[1])
check("looks: the list shows every line", "hair: short brown hair, parted left" in sheet_
      and "upper from card 3: a grey henley shirt" in sheet_, sheet_[:900])
check("looks: saved", looks()[4] == 0 and looks()[0] == cards_)
new_ = looks("face: a round face\na scar on the chin\nupper from card 2: a red coat")
check("looks: an edit asks the model nothing", new_[4] == 0, new_[4])
check("looks: an edit reaches cards, clips and sheet", all("a round face, a scar on the chin" in t for t in (
      new_[0][0], new_[1][1], new_[2][0]["prompt"])) and "red coat" in new_[0][1] and FACE_ not in new_[0][0], new_[0])
check("looks: clearing the box brings the first ones back", looks()[:4] == (cards_, clips_, refs_, sheet_))
told_ = looks("ears stick out", llm_seed=3)
check("looks: text typed first goes to the model, once", "ears stick out" in looks_calls[0][1]
      and "ears stick out" not in told_[0][0], told_[0][0])
check("looks: LTX motion stays as written", looks(workflow_prompt=ltx_flow)[1] == ["m"] * 3)
for name_, kw_ in (("SDXL", dict(model="SDXL")), ("Abstract", dict(prompt_approach=n.PROMPT_APPROACHES[2])),
                   ("Crowd", dict(subject_mode=n.SUBJECT_MODES[4])), ("No People", dict(subject_mode=n.SUBJECT_MODES[5]))):
    check("looks: not for " + name_, "forties" not in " ".join(looks(**kw_)[0]))
lw._open_writer = lambda *a, **k: StageWriter()
before_, after_ = (looks(box_, llm_seed=9, workflow_prompt=ltx_flow) for box_ in ("", "hair: red"))
check("looks: prompts without a cast stay, and the box says so", after_[0] == before_[0]
      and after_[4] == 0 and "NOT used" in after_[3] and "NOT used" not in before_[3])
ref_ = h3.build_reference(clips_[1], [("singer", "", "front", "")])
check("looks: the reference-picture prompt keeps the words", FACE_ in ref_ and "<Subject 1>" in ref_, ref_)
for bad_ in ([], [dict(DRIVER, face="a kind face")], [dict(DRIVER, hair="")]):
    check("looks: a vague cast is asked for again", raises(ch.read_cast, bad_, 4, True))

# A real answer from Qwen4: no word "hair", and jeans under "upper" and "lower".
ROAD_ = dict(DRIVER, hair="dark brown, short on sides with longer top pushed back",
             upper="worn black leather jacket over a faded grey band t-shirt with cracked white print, "
                   "dark indigo jeans",
             lower="straight-leg dark wash denim jeans with wear at the knees, black work boots", changes=[])
road_ = ch.read_cast([ROAD_], 9)
full_ = ch.describe(road_[0])
both_ = {"people": {"the driver": "body"}}
check("looks: hair is called hair", "dark brown hair, short on sides" in full_, full_)
check("looks: also in H3's short form", "with dark brown hair;" in ch.clip_people(both_, both_, road_, 1))
check("looks: one pair of trousers", full_.count("jeans") == 1 and "dark wash denim jeans" in full_
      and "cracked white print and straight-leg" in full_, full_)
for said_, want_ in (("short, dark brown hair, wavy", "short dark brown hair, wavy"), ("bald", "bald"),
                     ("black with grey streaks", "black hair with grey streaks"), ("a curly afro", "a curly afro"),
                     ("tied back in a knot", "hair tied back in a knot"), ("", "")):
    check("looks: hair line " + repr(said_), ch._hair(said_) == want_ and ch._hair(want_) == want_, ch._hair(said_))
for said_, want_ in (("a black and white shirt and blue jeans with torn knees",
                      ("a black and white shirt", "blue jeans with torn knees")),
                     ("a jeans jacket, a cap", ("a jeans jacket, a cap", "")),
                     ("a red dress with thin straps", ("a red dress with thin straps", ""))):
    check("looks: trousers in " + repr(said_), ch._take_legwear(said_) == want_, ch._take_legwear(said_))
moved_ = ch.read_cast([dict(ROAD_, lower="black work boots", changes=[
    {"from_card": 3, "upper": "a white shirt, red shorts"}, {"from_card": 5, "upper": "a coat, dark indigo jeans"}])], 9)[0]
check("looks: trousers named only under 'upper' are kept, as 'lower'",
      [ch.worn_at(moved_, c)["lower"] for c in (1, 3, 5)] == [
          t + ", black work boots" for t in ("dark indigo jeans", "red shorts", "dark indigo jeans")], moved_)
typed_ = ch.edit_cast(road_, "hair: grey\nupper: a coat, white trousers")[0]["look"]
check("looks: typed hair too, typed clothes stay as typed", typed_["hair"] == "grey hair"
      and typed_["upper"] == "a coat, white trousers", typed_)
saved_ = [{"name": "the driver", "look": {k: ROAD_[k] for k in ch.PARTS}, "changes": []}]
check("looks: a cast saved before keeps its words", ch.edit_cast(saved_, "hair: grey")[0]["look"]
      == dict(saved_[0]["look"], hair="grey"))
names_ = lw._validate_stage_a({"subject": "a", "setting": "b", "references": [
    {"id": str(i), "kind": "prop", "name": nm, "prompt": "p"} for i, nm in enumerate(
        ("The Car", "a guitar", "Theatre Door", "An", "Anna"))]})["references"]
check("reference names carry no article", [r["name"] for r in names_][1:]
      == ["Car", "guitar", "Theatre Door", "An", "Anna"], names_)

# The second look: card 2 contradicts itself, and the model corrects only that one.
class CheckWriter(CastWriter):
    answer = [{"number": 2, "problem": "The face cannot be seen from behind.", "view": "From the back seat",
               "card": "The driver grips the wheel.", "motion": "the car turns", "people": {"the driver": "hands"}},
              {"number": 3, "problem": "", "view": "x", "card": "no reason given"},
              {"number": 9, "problem": "p", "view": "x", "card": "no such card"},
              {"problem": "p", "view": "x", "card": "no number"}]

    def chat(self, system, user, **kw):
        if system.startswith(lw._CHECK_SYSTEM):
            looks_calls.append((system, user))
            if isinstance(self.answer, Exception):
                raise self.answer
            return self.answer if isinstance(self.answer, str) else json.dumps(self.answer)
        return super().chat(system, user, **kw)


lw._open_writer = lambda *a, **k: CheckWriter()
second_ = looks(llm_seed=20, workflow_prompt=ltx_flow)
plain_ = second_[0]
check("second look: only the card that failed is changed", plain_[0] == cards_[0] and plain_[2:] == cards_[2:]
      and plain_[1].startswith("From the back seat. The driver is") and "grips the wheel" in plain_[1]
      and "leather jacket" in plain_[1] and "jeans" not in plain_[1], plain_)
check("second look: its motion goes along", second_[1] == ["m", "the car turns", "m"], second_[1])
check("second look: STOP 1 lists the change", "1 card(s) corrected: 2" in second_[3]
      and "The face cannot be seen from behind." in second_[3] and "VIEW2. The driver waits." in second_[3], second_[3][:1500])
asked_ = [c for c in looks_calls if c[0].startswith(lw._CHECK_SYSTEM)]
check("second look: one question, with the cast and the rules", len(asked_) == 1 and "PEOPLE (" in asked_[0][1]
      and "One camera position per card" in asked_[0][0] and "Write the plan's style" not in asked_[0][1])
check("second look: saved", looks(llm_seed=20, workflow_prompt=ltx_flow) == (*second_[:4], 0))
typed2_ = looks("hair: red", llm_seed=20, workflow_prompt=ltx_flow)
check("second look: still listed after the description is edited", typed2_[4] == 0
      and "corrected: 2" in typed2_[3] and "red hair" in typed2_[0][0], typed2_[3][:900])
check("second look: H3 is written from the corrected card", looks(llm_seed=21) and any(
      "Picture 1: From the back seat" in c[1] for c in looks_calls))
check("second look: not for Abstract", not any(c[0].startswith(lw._CHECK_SYSTEM) for c in looks_calls)
      if looks(prompt_approach=n.PROMPT_APPROACHES[2]) else False)
for seed_, answer_, words_, calls_ in ((22, [], "No contradictions found", 1), (23, "I think they are fine", "NOT checked", 2),
                                       (24, RuntimeError("gone"), "NOT checked", 1)):
    CheckWriter.answer = answer_
    got_ = looks(llm_seed=seed_, workflow_prompt=ltx_flow)
    check("second look: cards stay after " + repr(answer_), got_[0] == cards_ and words_ in got_[3] and sum(
        c[0].startswith(lw._CHECK_SYSTEM) for c in looks_calls) == calls_, got_[3][:900])


class Recorder:
    asked = []

    def chat(self, system, user, **kw):
        self.asked.append(user)
        return json.dumps([{"number": 6, "problem": "p", "view": "v", "card": "new six"}])


deck_ = {i: {"card": f"old {i + 1}.", "motion": "m", "reference_id": None} for i in range(8)}
done_ = lw.check_cards(Recorder(), deck_)
check("second look: batches see their neighbours, corrected ones included", len(Recorder.asked) == 2
      and "AFTER THESE (only to compare)\n  card 7: old 7" in Recorder.asked[0] and "card 6: v. new six" in Recorder.asked[1]
      and [f["card"] for f in done_["fixed"]] == [6] and deck_[5]["card"] == "v. new six", (Recorder.asked, done_))

lw._open_writer = lambda *a, **k: ShelfWriter()
old_, real_direct = n._OLD_STAGE_APPROACHES[0], lw.build_direction
lw.build_direction = lambda band=False, audience=False, **kw: real_direct(**kw)
llm_deck(old_, 3)                               # what the version before saved
lw.build_direction = real_direct
check("an old project keeps its prompts", llm_deck(old_, 3) == "")
check("LLM: the new name writes a band", lw._BAND_NOTE in llm_deck(solo_, 3))
check("LLM: and keeps it", llm_deck(solo_, 3) == "")
check("LLM: Crowd adds the audience's viewpoints", lw._AUDIENCE_NOTE in llm_deck(solo_, 4))
check("LLM: an old name without saved prompts gets the band",
      lw._BAND_NOTE in llm_deck(old_, 3, llm_seed=5) and llm_deck(old_, 3, llm_seed=5) == "")
check("LLM: a rerun under an old name is not undone",
      lw._BAND_NOTE in llm_deck(old_, 3, force_rerun=True) and llm_deck(old_, 3) == "")
alone_ = llm_deck(solo_, 0)
check("LLM: Auto stays alone", alone_ and lw._BAND_NOTE not in alone_
      and lw._AUDIENCE_NOTE not in alone_)
n.resume_cache.load_json, n.resume_cache.save_json, lw._open_writer = kept_io

# ---- 7. STOP 1: retiming and conflicts -------------------------------------
cf = n.conflicts
check("conflicts.py uses the real choices", cf.CREATIVE == n.PROMPT_APPROACHES[0]
      and cf.ANYONE == n.SUBJECT_MODES[0] and cf.NO_PRESET in n.STYLE_PRESETS
      and set(cf.PHOTOGRAPHIC) <= set(n.STYLE_PRESETS))
stop = cm["SongTimelineReview"]()
quiet_loud = [0.05] * 12 + [0.3] * 12 + [0.1] * 12
song = {"segments": [dict(s) for s in segs2], "card_count": 4, "total_duration": 36.0,
        "target_duration": 6.0, "lyric_source": "large-v3",
        "music": dict(music, rms_profile=quiet_loud, frame_sec=1.0)}


def at_stop(boxes=None, answers="", more=None, **kw):
    flow = {"7": {"class_type": "StoryboardPromptGenerator", "inputs": boxes or {}}, **(more or {})}
    out = stop.review_timeline(json.dumps(song), False, workflow_prompt=flow,
                               conflict_answers=answers,
                               **{"style_preset": "Auto (match the music)", **kw})
    return json.loads(out["ui"]["gap_conflicts"][0]), out["result"][1], out["result"][2]


retimed = json.loads(at_stop(segment_durations="6, 6, 6, 6, 6, 6")[1])["segments"]
check("retimed clips keep loudness and section",
      all("local_energy" in s and "section_type" in s for s in retimed)
      and retimed[2]["local_energy"] > 0.9 > 0.4 > retimed[0]["local_energy"], retimed)
check("retimed: 'follow the song' still finds the loud part",
      n._song_framing(retimed, 7) != n._song_framing([dict(s, local_energy=0, section_type="verse")
                                                      for s in retimed], 7))

LLM_, RULES_ = n.PROMPT_WRITERS[2], n.PROMPT_WRITERS[0]
SOLO_, ABSTRACT_ = n.PROMPT_APPROACHES[3], n.PROMPT_APPROACHES[2]
BAND_, NOBODY_ = n.SUBJECT_MODES[3], n.SUBJECT_MODES[5]
check("nothing typed, nothing to warn about",
      at_stop()[0] == [] and "CHECK THESE" not in at_stop()[2])
check("a band or a crowd on a stage is no conflict", not any(
    at_stop({"prompt_approach": SOLO_, "subject_mode": m})[0] for m in n.SUBJECT_MODES[:5]))
NOIR = {"style_preset": "Film noir"}
cases = [
    ("look", {"global_prompt_override": "a concert venue"}, NOIR),
    ("style", {}, dict(NOIR, style_description="bright pastel")),
    ("abstract_look", {"prompt_approach": ABSTRACT_}, NOIR),
    ("abstract_who", {"prompt_approach": ABSTRACT_, "subject": "a drummer"}, {}),
    ("stage", {"prompt_approach": SOLO_, "subject_mode": NOBODY_}, {}),
    ("who", {"subject_mode": NOBODY_, "subject": "a drummer"}, {}),
    ("places", {"setting": "a quiet beach"}, {}),
    ("sound", {"setting": "a quiet beach"}, {}),
]
for writer_ in (LLM_, RULES_):
    for key_, boxes_, stop_ in cases:
        if key_ == "places" and writer_ == LLM_:
            continue
        boxes_ = dict(boxes_, prompt_writer=writer_)
        found_, _data, table_ = at_stop(boxes_, **stop_)
        hit_ = next((c for c in found_ if c["key"] == key_), None)
        label_ = f"conflict {key_} ({writer_[:5]})"
        check(label_ + " is listed", hit_ and hit_["title"] in " ".join(table_.split()), found_)
        if not hit_:
            continue
        seen_ = set()
        for option_ in hit_["options"]:
            again_, data_, _t = at_stop(boxes_, f"{key_}={option_['name']}", **stop_)
            check(label_ + " answer sticks: " + option_["name"], next(
                c for c in again_ if c["key"] == key_)["answer"] == option_["name"])
            directions_ = []
            real_open, io_ = lw._open_writer, (n.resume_cache.load_json, n.resume_cache.save_json)

            class Spy:
                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    return False

                def chat(self, system, user, **kw):
                    directions_.append(user)
                    raise RuntimeError("seen")
            lw._open_writer = lambda *a, **k: Spy()
            n.resume_cache.load_json = lambda key: None
            n.resume_cache.save_json = lambda key, value: None
            try:
                seen_.add(json.dumps(gen.generate_prompts(data_, **{
                    "subject": "", "setting": "", "visual_style": "", "motion_style": "",
                    "image_generator_model": "Z-Image", "llm_model": "x", **boxes_})["result"][:3]))
            except RuntimeError:
                seen_.add(directions_[0])
            finally:
                lw._open_writer = real_open
                n.resume_cache.load_json, n.resume_cache.save_json = io_
        check(label_ + ": every answer gives other prompts", len(seen_) == len(hit_["options"]),
              f"{len(seen_)} of {len(hit_['options'])}")
check("agreeing changes nothing in the timeline",
      "conflict_answers" not in json.loads(at_stop(cases[0][1], "look=override", **NOIR)[1]))
check("an answer to a conflict that is gone is dropped",
      "conflict_answers" not in json.loads(at_stop({}, "look=stop1", **NOIR)[1]))
notices_ = at_stop({"prompt_writer": RULES_, "llm_instructions": "no rain"}, more={
    "4": {"class_type": "AudioLyricsSegmenter",
          "inputs": {"audio_path": "x.mp3", "audio": ["3", 0], "custom_lyrics": "la"}},
    "18": {"class_type": "StoryboardCardsRender", "inputs": {"negative_prompt": "crowd", "cfg": 1.0}},
    "27": {"class_type": "MiniMaxSegmentsRender",
           "inputs": {"force_rerun": True, "resume": True, "singing_clips": "1-2",
                      "reference_clips": "2, 3"}}})[2]
check("notices name the box to change", all(w in notices_ for w in (
    "llm_instructions is not used", "audio_path wins", "custom_lyrics were only",
    "for the cards is not used", "RERUN on the clip", "reference_clips: 2. They")), notices_)
check("a paused stop looks again, an approved one does not",
      stop.IS_CHANGED(approve_timeline=False) != stop.IS_CHANGED(approve_timeline=False)
      and stop.IS_CHANGED(approve_timeline=True) == "cached")

h3_table = json.loads(cm["SegmentTable"]().build_table(json.dumps(song), "", workflow_prompt={
    "27": {"class_type": "MiniMaxSegmentsRender", "inputs": {}}})["ui"]["gap_board"][0])["rows"]
check("the clip table counts H3's frames in an H3 workflow",
      h3_table[0]["frames"] == n._minimax_frames(6.0, 24), h3_table[0]["frames"])
with tempfile.TemporaryDirectory(dir=n.folder_paths.get_output_directory()) as run_:
    cards_ = json.loads(cm["StoryboardCardSaver"]().save_card(
        torch.zeros((4, 8, 8, 3)), 1, json.dumps(song), run_)["ui"]["gap_board"][0])
    check("saved cards are reported to the clip table",
          cards_["kind"] == "cards" and sorted(cards_["cards"]) == ["0", "1", "2", "3"]
          and all(c and c["version"] for c in cards_["cards"].values()), cards_)

check("a card is shown as soon as it is stored or read back", all(
    json.loads(cls().__getattribute__(cls.FUNCTION)(**kw_)["ui"]["gap_board"][0])["cards"].keys() == {"2"}
    for cls, kw_ in ((cm["GAPStoreCachedImage"], {"image": torch.zeros((1, 8, 8, 3))}),
                     (cm["GAPLoadCachedImage"], {}))
    for kw_ in [dict(kw_, key="audit_card", board=n.resume_cache.card_message(2, "audit_card"))]))
os.remove(n.resume_cache._image_path("audit_card"))
saved_ = os.path.join(n._runs_root(), "audit_table__20260101-000000__abc123")
os.makedirs(saved_)
try:
    json.dump(song, open(os.path.join(saved_, "project.json"), "w"))
    check("a saved project's table needs no queue",
          len(n.saved_clip_table(os.path.basename(saved_), True)["rows"]) == 3)
    check("no table for an unknown project or a path",
          n.saved_clip_table("nope") is None and n.saved_clip_table("../" + os.path.basename(root)) is None)

    all_in_one_ = ["SongTimelineReview", "StoryboardProjectSave", "StoryboardCardsRender",
                   "StoryboardCardReview", "MiniMaxSegmentsRender", "VideoSegmentStitcher"]

    def status_(project=os.path.basename(saved_), nodes=all_in_one_, **kw):
        return n.saved_status(project, nodes, "final.mp4", **kw)

    def touch_(name, when=None):
        path = os.path.join(saved_, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "w").close()
        if when:
            os.utime(path, (when, when))

    check("status: a new project starts at step 1", "--> STEP 1" in status_(""))
    check("status: missing cards", "--> STEP 2" in status_() and "0/4" in status_())
    check("status: says that STOP 1 is still paused",
          "STOP 1" in status_(stop1=False) and "on STOP 1 to APPROVED" not in status_(stop1=True))
    for i_ in range(4):
        touch_(f"cards/card_{i_ + 1:04d}.png")
    check("status: missing clips", "--> STEP 3" in status_() and "0/3" in status_())
    check("status: Part 2 sends you to Part 3 for the clips",
          "Part 3" in status_(nodes=["StoryboardProjectLoad", "StoryboardCardsRender"]))
    touch_("clips/clip_001.mp4", 1000)
    touch_("final.mp4", 2000)
    check("status: counts the project's own clips, and a video of some clips is not final",
          "--> STEP 3" in status_() and "1/3" in status_() and "only a part" in status_())
    touch_("clips/clip_002.mp4", 3000)
    touch_("clips/clip_003.mp4", 3000)
    check("status: all clips there, join again", "--> STEP 4" in status_())
    touch_("final.mp4", 4000)
    check("status: done", "DONE" in status_() and "final.mp4" in status_())
    check("status: the node says the same as the page", cm["MusicVideoStatus"]().report(
        "video", "LTX", "other.mp4", json.dumps(song), saved_, {str(i): {
            "class_type": t, "inputs": {"output_filename": "final.mp4"}} for i, t in enumerate(all_in_one_)}
    )["result"][0] == status_())
    check("status: a path as file name stays in the project",
          saved_ in n.saved_status(os.path.basename(saved_), all_in_one_, "../../final.mp4"))
finally:
    shutil.rmtree(saved_)

# ---- redoing single cards from CLIP TABLE -----------------------------------
from PIL import Image as Img_
ce = pack.nodes.card_edits
redo_run = tempfile.mkdtemp(prefix="Redo__20261231-000000__abcde1", dir=n._runs_root())
try:
    name_ = os.path.basename(redo_run)
    os.makedirs(os.path.join(redo_run, "cards"))
    os.makedirs(os.path.join(redo_run, "clips"))
    grey = lambda v: torch.full((1, 16, 16, 3), v / 255.0)
    shade = lambda i: Img_.open(n._card_path(redo_run, i)).getpixel((0, 0))[0]
    deck_words = ["one", "two", "three", "four"]
    redo_data = {"segments": segs[:3], "card_count": 4, "run_dir": redo_run,
                 "prompt_list": deck_words, "animation_prompts": ["m1", "m2", "m3"]}
    with open(os.path.join(redo_run, "project.json"), "w") as f_:
        json.dump(redo_data, f_)
    redo_json, four_ = json.dumps(redo_data), json.dumps(deck_words)
    cm["StoryboardCardSaver"]().save_card(torch.cat([grey(10 * i) for i in range(4)]), 1,
                                          redo_json, redo_run)
    press = lambda card, action, value: n.change_card(name_, card, action, value)

    def deck_nodes(**kw):
        args = dict(force_rerun=False, model="M", clip="C", vae="V", prompt_list=four_,
                    storyboard_data=redo_json, width=16, height=16, steps=1, cfg=1.0,
                    sampler_name="euler", scheduler="simple", seed=0, negative_prompt="",
                    max_cards=9)
        made = cm["StoryboardCardsRender"]().render_all(**{**args, **kw})["expand"].values()
        return [(m["class_type"], m["inputs"]) for m in made]
    seeds_ = lambda **kw: [i["seed"] for t, i in deck_nodes(**kw) if t == "KSampler"]
    stop2 = lambda: cm["StoryboardCardReview"]().review_cards(
        torch.zeros((4, 8, 8, 3)), redo_json, True)["result"]

    press(1, "words", "two, seen from inside")
    check("card editor: saved words change no picture and no prompt",
          n.card_state(name_, 1)["words"] == "two, seen from inside" and shade(1) == 10
          and seeds_() == [0, 1, 2, 3] and [i["text"] for t, i in deck_nodes()
          if t == "CLIPTextEncode"][1:] == deck_words)
    press(1, "motion", {"clip": 2, "words": "the jacket lies on the seat"})
    boards_ = [r["prompt"] for r in n.saved_clip_table(name_, True)["rows"]]
    check("card editor: an edited motion prompt reaches its clip only", boards_
          == ["m1", "the jacket lies on the seat", "m3"], boards_)
    for engine_, extra_ in (("MiniMaxSegmentsRender", dict(
            sampler_name="euler", scheduler="simple", steps=8, segments_per_queue=9)),
            ("LTXSegmentsRender", dict(end_guide_strength=0.7, negative_prompt="",
                                       segments_per_queue=9))):
        def sent_(written):
            made = cm[engine_]().render_segments(
                force_rerun=False, model="M", clip="C", video_vae="V", audio_vae="A",
                images=torch.zeros((4, 16, 16, 3)), animation_prompts=json.dumps(written),
                storyboard_data=redo_json, run_dir=redo_run, width=16, height=16, fps=24, seed=0,
                **extra_)["expand"]
            return json.dumps([m["inputs"] for m in made.values()], default=str)
        check("card editor: " + engine_ + " renders with it", "lies on the seat" in
              sent_(["m1", "m2", "m3"]) and "lies on the seat" not in sent_(["m1", "new", "m3"]))
    boxed_ = n.card_state(name_, 1, {"singing": "2: words | she waves"})["clips"]
    check("card editor: says when singing_clips replaces the description",
          [c["action"] for c in boxed_] == ["", "she waves"], boxed_)
    check("card editor: only the clips beside a card can be changed", "no clip 3" in raises(
        press, 0, "motion", {"clip": 3, "words": "x"}))
    press(1, "redo", True)
    fresh_ = [i for t, i in deck_nodes() if t == "GAPStoreCardTry"]
    check("card editor: a ticked card gets a new picture with the new words", len(seeds_()) == 5
          and len(fresh_) == 1 and fresh_[0]["words"] == "two, seen from inside", fresh_)
    kept_ = cm["GAPStoreCardTry"]().store(grey(200), in_use=grey(10), **{
        k: v for k, v in fresh_[0].items() if k not in ("image", "in_use")})["result"][0]
    state_ = n.card_state(name_, 1)
    check("card editor: the new picture waits, the old one stays in use",
          (state_["waiting"], state_["chosen"], state_["redo"]) == (2, 1, False)
          and shade(1) == 10 and abs(float(kept_[0, 0, 0, 0]) * 255 - 10) < 1, state_)
    check("card editor: STOP 2 holds until one is chosen",
          stop2()[0] is not None and not torch.is_tensor(stop2()[0]) and "card 2" in stop2()[1])
    deck_said = lambda: cm["StoryboardCardSaver"]().save_card(
        torch.cat([grey(10 * i) for i in range(4)]), 1, redo_json, redo_run)["result"][0]
    check("card editor: the saved deck names the card to choose, and never asks for approval",
          "card 2 has a new picture" in deck_said() and "approve" not in deck_said(), deck_said())
    for clip_ in range(3):
        open(n._clip_path(redo_run, clip_), "w").close()
    press(1, "motion", {"clip": 2, "words": "the jacket hangs on a hook"})
    newer_ = [r["promptNewer"] for r in n._board_rows(segs[:3], [], redo_run)]
    check("card editor: a finished clip says that its motion prompt is newer",
          newer_ == [False, True, False], newer_)
    press(1, "motion", {"clip": 2, "words": "the jacket lies on the seat"})
    check("card editor: back to the words the clip was made with",
          not n.card_state(name_, 1)["clips"][1]["promptNewer"])
    press(1, "motion", {"clip": 2, "words": "m2"})
    check("card editor: back to the first words", n.card_state(name_, 1)["clips"][1]["prompt"]
          == "m2" and n.card_state(name_, 1)["clips"][1]["promptNewer"])
    press(1, "keep", 2)
    changed_ = lambda: [r["changed"] for r in n._board_rows(segs[:3], [], redo_run)]
    check("card editor: the chosen picture is the card, and STOP 2 opens",
          shade(1) == 200 and torch.is_tensor(stop2()[0]))
    check("card editor: after that the saved deck points to STOP 2",
          "STOP 2 shows" in deck_said() and shade(1) == 200, deck_said())
    check("card editor: clips beside it are marked, no other", changed_() == [[2], [2], []],
          changed_())
    check("card editor: the full queue keeps the chosen picture", seeds_() == [0, 2, 3], seeds_())
    cm["StoryboardCardSaver"]().save_card(torch.cat([grey(10 * i) for i in range(4)]), 1,
                                          redo_json, redo_run)
    check("card editor: a queue that began before the choice does not undo it", shade(1) == 200)
    ce.clips_start(redo_run, {0: (0, 1)})
    press(1, "keep", 1)
    check("card editor: going back clears the marks", changed_() == [[], [], []], changed_())
    ce.clip_saved(redo_run, 0, n._clip_path(redo_run, 0))
    check("card editor: a card changed while its clip renders marks the clip",
          changed_() == [[2], [], []], changed_())
    seeds_(seed=50)
    check("card editor: a refused deck forgets nothing", n.card_state(name_, 1)["chosen"] == 1)
    for clip_ in range(3):
        os.remove(n._clip_path(redo_run, clip_))
    check("card editor: another seed is a new deck", seeds_(seed=50) == [50, 51, 52, 53]
          and len(n.card_state(name_, 1)["tries"]) == 3)
    rewritten = json.dumps(["one", "another two", "three", "four"])
    press(1, "redo", True)
    check("card editor: words of a prompt written again are not used", [
        i["words"] for t, i in deck_nodes(prompt_list=rewritten) if t == "GAPStoreCardTry"]
        == ["another two"])
    check("card editor: unknown projects and pictures are refused",
          "not in a saved project" in raises(n.change_card, "../x", 1, "redo", True)
          and "no picture 9" in raises(press, 1, "keep", 9))

    # ---- single clips
    from PIL import Image as Pic_
    for i_, v_ in enumerate((11, 22, 33)):
        with open(n._clip_path(redo_run, i_), "w") as f_:
            f_.write(f"clip {i_ + 1}")
        Pic_.new("RGB", (32, 16), (v_,) * 3).save(n._handoff_path(redo_run, i_))
    os.makedirs(os.path.join(redo_run, "references"))
    sheet_was = n._sheet_pictures
    n._sheet_pictures = lambda run: [
        (n._card_path(redo_run, k), kind, name, view) for k, (kind, name, view) in enumerate((
            ("character", "The Driver", "front"), ("character", "The Driver", "profile"),
            ("scene", "Car", "wide")))]
    turn = lambda clip, action, value, boxes=None: n.change_clip(name_, clip, action, value, boxes)
    of_ = lambda clip, **boxes: n.clip_state(name_, clip, boxes)
    bytes_ = lambda i: open(n._clip_path(redo_run, i)).read()

    def redo_clip(end_on, clip=2, **kw):
        made = cm["StoryboardClipRedo"]().redo(**{**dict(
            project=name_, clip_number=clip, end_on=end_on, model="M", clip="C", video_vae="V",
            audio_vae="A", width=64, height=64, fps=24, steps=8, sampler_name="euler",
            scheduler="simple"), **kw, "clip_number": clip})["expand"]
        return [(m["class_type"], m["inputs"]) for m in made.values()]
    only_ = lambda nodes_, kind: [i for t, i in nodes_ if t == kind]

    def finish_(nodes_):
        saver = only_(nodes_, "GAPStoreClipTry")[0]
        was = n.SegmentVideoSaver._write_mp4
        n.SegmentVideoSaver._write_mp4 = staticmethod(
            lambda video, path: open(path, "w").write(video) and None)
        inputs_, n.ComfyInputImpl = n.ComfyInputImpl, None
        try:
            return cm["GAPStoreClipTry"]().store("new", torch.ones((1, 16, 32, 3)), saver["run"],
                                                 saver["clip_index"], saver["made"], "long")
        finally:
            n.SegmentVideoSaver._write_mp4, n.ComfyInputImpl = was, inputs_

    turn(1, "words", "he starts the car")
    plain_ = redo_clip("next")
    check("clip editor: renders one clip, never the saver of the deck",
          len(only_(plain_, "GAPStoreClipTry")) == 1 and not only_(plain_, "SegmentVideoSaver")
          and "starts the car" in json.dumps(only_(plain_, "MiniMaxH3ImageToVideo")))
    held_ = only_(plain_, "MiniMaxH3AddGuide")[0]["frame_idx"]
    kept_n = [i["length"] for i in only_(plain_, "ImageFromBatch") if i["length"] > 1][0]
    check("clip editor: the last kept frame is held", held_ == kept_n, (held_, kept_n))
    check("clip editor: the size is that of the finished clips", {
        (i["width"], i["height"]) for i in only_(plain_, "MiniMaxH3ImageToVideo")} == {(32, 16)})
    check("clip editor: the end picture is where the next clip starts", abs(float(
        only_(plain_, "SegmentNowRendering")[0]["end_image"].mean()) * 255 - 22) < 1)
    check("clip editor: with a card as its end nothing is held",
          not only_(redo_clip("card"), "MiniMaxH3AddGuide"))

    length_ = lambda *a, **k: only_(redo_clip(*a, **k), "MiniMaxH3ImageToVideo")[0]["length"]
    check("clip editor: later_end_card moves a card, not a frame that must fit or a free end", [
        length_(e, clip=1, later_end_card="17 frames later") - length_(e, clip=1)
        for e in ("card", "next", "free")] == [17, 0, 0])

    finish_(plain_)
    now_ = of_(1)
    check("clip editor: the new version waits, the old one stays",
          (now_["waiting"], now_["chosen"], bytes_(1)) == (2, 1, "clip 2"), now_)
    check("clip editor: the table says so", [r["clipWaiting"] for r in n._board_rows(
        segs[:3], [], redo_run)] == [False, True, False])
    turn(1, "keep", 2)
    check("clip editor: the chosen version is the clip", bytes_(1) == "new"
          and bytes_(0) == "clip 1" and not of_(1)["promptNewer"] and of_(1)["tries"][0]["words"]
          == "m2" and Pic_.open(n._handoff_path(redo_run, 1)).getpixel((0, 0))[0] == 255)
    check("clip editor: the next clip still fits a version that was held",
          not of_(2)["startsFromOld"])
    check("clip editor: and the next try is held to the same old frame", abs(float(only_(
        redo_clip("next"), "SegmentNowRendering")[0]["end_image"].mean()) * 255 - 22) < 1)

    check("clip editor: nothing changed, so the next clip's first frame is the end",
          not of_(1)["endCardChanged"] and not of_(2)["previousWaiting"])
    press(2, "redo", True)
    new_card_ = [i for t, i in deck_nodes() if t == "GAPStoreCardTry"][-1]
    cm["GAPStoreCardTry"]().store(grey(210), in_use=grey(20), **{
        k: v for k, v in new_card_.items() if k not in ("image", "in_use")})
    press(2, "keep", 2)
    check("clip editor: a new card between two clips is the end of the first",
          [of_(i)["endCardChanged"] for i in range(3)] == [False, True, False])
    press(2, "keep", 1)
    check("clip editor: the old card back, the old end back", not of_(1)["endCardChanged"])

    loose_ = only_(redo_clip("free"), "MiniMaxH3ImageToVideo")[0]
    check("clip editor: a normal clip can end freely, without an end picture",
          "last_frame" not in loose_ and "first_frame" in loose_
          and "Picture 2" not in loose_["prompt"] and "<Picture 1>" in loose_["prompt"]
          and "last_frame" in only_(redo_clip("card"), "MiniMaxH3ImageToVideo")[0])
    check("free ending: words that lead to the end picture go, the move stays", n.h3_prompt.finish(
        "integrated_multimodal_description: [Shot 1] The camera pushes in until his face fills the "
        "frame as established by Picture 2. By the end of the shot the pose, spacing and "
        "composition settle into those established by Picture 2.\n\noverall_soundscape: Wind.", 6,
        ends=False).split("\n\n", 1)[1] == "integrated_multimodal_description: [Shot 1] The camera "
        "pushes in until his face fills the frame.\n\noverall_soundscape: Wind.")
    shots_ = lambda text: n.h3_prompt.finish(f"integrated_multimodal_description: {text}", 6)
    check("end picture: it belongs to the last shot, and to Shot 1 in a single shot",
          "Picture 2 (from Shot 1) aligns with the 6.00" in shots_("[Shot 1] She waits.")
          and "Picture 2 (from Shot 1)" in shots_("She waits.")
          and all("Picture 1 (from Shot 1)" in shots_(t) and "Picture 2 (from Shot 3)" in shots_(t)
                  for t in ("[Shot 1] A. [Shot 2] B. [Shot 3] At 00:04.000, the camera cuts to C.",
                            "[Shot 1] A. [shot 2] B. [Shot 3] C, as in [Shot 1].",
                            "[Shot 1] A. [Shot 2 ] B. [Shot 3 ] C.")))
    finish_(redo_clip("free", seamless_chain=False))
    turn(1, "keep", 3)
    check("clip editor: a clean cut starts on its own card", of_(1)["cut"] and of_(0)["nextCut"]
          and not of_(0)["nextStart"] and not of_(1)["startsFromOld"] and abs(float(only_(redo_clip(
              "free", seamless_chain=False), "SegmentNowRendering")[0]["start_image"].mean()) * 255
              - shade(1)) < 2)
    finish_(redo_clip("free", clip=1))
    turn(0, "keep", 2)
    check("clip editor: a new clip before a clean cut marks nothing", not of_(1)["startsFromOld"]
          and of_(1)["cut"])
    turn(0, "keep", 1)
    turn(1, "keep", 2)
    check("clip editor: the seamless version back, the cut is gone", not of_(1)["cut"]
          and of_(0)["nextStart"])
    ce.clips_start(redo_run, {1: (1, 2), 2: (2, 3)})
    with open(os.path.join(redo_run, "card_edits.json")) as f_:
        cuts_ = json.load(f_)["rendering"]
    check("clip editor: a queue without seamless_chain makes clean cuts", [
        (cuts_[k].get("cut"), cuts_[k].get("prev")) for k in "12"] == [(True, None)] * 2, cuts_)

    turn(1, "look", {"reference": True, "pictures": [1, 3]})
    look_ = redo_clip("free")
    refs_ = only_(look_, "MiniMaxH3ReferenceToVideo")
    check("clip editor: ticked pictures go to ref2va", len(refs_) == 1 and len(
        [k for k in refs_[0] if k.startswith("ref_images")]) == 3
        and len(only_(look_, "MiniMaxH3AddGuide")) == 1)
    both_ = only_(redo_clip("next"), "MiniMaxH3AddGuide")
    check("clip editor: a reference clip can be held as well", len(both_) == 2
          and both_[0]["frame_idx"] == 0 and both_[1]["frame_idx"] > 0, both_)
    check("clip editor: a normal queue uses the choice too", sorted(n._clip_looks(
        redo_run, "", "1", segs[:3])) == [0, 1])
    turn(0, "look", {"reference": False, "pictures": []})
    check("clip editor: unticked wins over reference_clips, not over singing_clips",
          sorted(n._clip_looks(redo_run, "", "1", segs[:3])) == [1]
          and sorted(n._clip_looks(redo_run, "1: la", "", segs[:3])) == [0, 1])
    finish_(look_)
    newest_ = of_(1)["waiting"]
    check("clip editor: the next clip says that a version waits before it",
          [of_(i)["previousWaiting"] for i in range(3)] == [False, False, True])
    turn(1, "keep", newest_)
    check("clip editor: the next clip is marked after another ending", of_(2)["startsFromOld"]
          and [r["startsFromOld"] for r in n._board_rows(segs[:3], [], redo_run)]
          == [False, False, True])
    turn(1, "keep", 1)
    check("clip editor: going back clears the mark", not of_(2)["startsFromOld"]
          and bytes_(1) == "clip 2" and of_(1)["promptNewer"])
    os.remove(n._clip_path(redo_run, 2))
    check("clip editor: refuses what it cannot do",
          "not rendered yet" in raises(redo_clip, "card", clip=3)
          and "is not rendered" in raises(redo_clip, "next")
          and "reference sheet" in raises(turn, 1, "look", {"reference": True, "pictures": [9]})
          and "no version 9" in raises(turn, 1, "keep", 9)
          and "not in a saved project" in raises(n.change_clip, "../x", 1, "keep", 1))
    n._sheet_pictures = sheet_was
finally:
    shutil.rmtree(redo_run)

for js_ in sorted(os.listdir(os.path.join(PACK, "web", "js"))):
    source_ = open(os.path.join(PACK, "web", "js", js_), encoding="utf-8").read()
    paths_ = re.findall(r'from "([^"]*scripts/[^"]*)"', source_)
    check("page script finds ComfyUI: " + js_, (paths_ or 'from "./editorwindow.js"' in source_)
          and all(p.startswith("../../../scripts/") for p in paths_), paths_)

# ---- audio models: ComfyUI's folders, then the HF cache, then a download ----
import huggingface_hub
mf = pack.nodes.model_files
CT2 = ["model.bin", "config.json", "tokenizer.json", "vocabulary.json"]


def put_(folder, names):
    os.makedirs(folder, exist_ok=True)
    for name_ in names:
        with open(os.path.join(folder, name_), "w") as f_:
            f_.write("x")
    return folder


class fake_models:
    """Points model_files at an empty models folder and cache, and records downloads."""

    def __enter__(self):
        self.dir = tempfile.mkdtemp(prefix="audit_models_")
        self.said, self.downloads = [], []
        self.stt = os.path.join(self.dir, "stt", "whisper")
        self.cached = None
        self.old = (mf._roots, huggingface_hub.snapshot_download,
                    huggingface_hub.try_to_load_from_cache)
        mf._roots = lambda kind, sub="": [os.path.join(self.dir, kind, sub) if sub
                                          else os.path.join(self.dir, kind)]
        huggingface_hub.try_to_load_from_cache = lambda repo, name: (
            os.path.join(self.cached, name) if self.cached else None)

        def download(repo, local_dir, allow_patterns):
            self.downloads.append(repo)
            put_(local_dir, CT2)
        huggingface_hub.snapshot_download = download
        return self

    def __exit__(self, *_):
        (mf._roots, huggingface_hub.snapshot_download,
         huggingface_hub.try_to_load_from_cache) = self.old
        shutil.rmtree(self.dir, ignore_errors=True)


with fake_models() as fm:
    got = mf.faster_whisper("large-v3", fm.said.append)
    check("a missing Whisper is downloaded into models/stt/whisper",
          got == os.path.join(fm.stt, "faster-whisper-large-v3") and len(fm.downloads) == 1, got)
    check("a downloaded Whisper is found the next time",
          mf.faster_whisper("large-v3", fm.said.append) == got and len(fm.downloads) == 1)
with fake_models() as fm:
    fm.cached = put_(os.path.join(fm.dir, "cache"), CT2)
    check("a Whisper in the HF cache is used, not downloaded",
          mf.faster_whisper("large-v3", fm.said.append) == fm.cached and not fm.downloads)
    own_ = put_(os.path.join(fm.stt, "large-v3"), CT2)
    check("ComfyUI's Whisper wins over the HF cache",
          mf.faster_whisper("large-v3", fm.said.append) == own_ and not fm.downloads)
with fake_models() as fm:
    fm.cached = put_(os.path.join(fm.dir, "cache"), CT2[1:])
    mf.faster_whisper("large-v3", fm.said.append)
    check("a half-downloaded cache copy is not used", len(fm.downloads) == 1)
with fake_models() as fm:
    put_(fm.stt, ["base.pt"])
    mf.faster_whisper("large-v3", fm.said.append)
    check("another size of Whisper is not called a wrong format",
          not any("cannot use" in t for t in fm.said), fm.said)
    mf.faster_whisper("base", fm.said.append)
    check("a Whisper in another format is named",
          any("cannot use" in t and "base.pt" in t for t in fm.said), fm.said)

# ---- report ----------------------------------------------------------------
print("")
print("=" * 70)
print(" AUDIT: %d passed, %d failed" % (len(PASS), len(FAIL)))
print("=" * 70)
for f in FAIL:
    print(" FAIL:", f)
if not FAIL:
    print(" ALL CHECKS PASSED")
sys.exit(1 if FAIL else 0)
