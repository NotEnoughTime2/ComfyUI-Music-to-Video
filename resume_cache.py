"""
On-disk results cache, so a re-queue continues instead of starting over.

ComfyUI's own node cache lives in RAM. It is gone after a restart, and it does
not exist at all when ComfyUI runs with --cache-none, which is a common choice
on ROCm / unified-memory machines. The all-in-one workflows queue several times
for ONE project, so without a cache every queue listened to the song again,
heard it slightly differently, and therefore rebuilt every prompt and card.

Results are stored under output/storyboard_projects/_resume_cache, named by a
hash of everything that decides them. Changing any input gives a new name, so a
stale result is never picked up. The folder can be deleted at any time.
"""

import hashlib
import json
import os

import numpy as np
import torch

# Raise this when the meaning of a stored result changes.
CACHE_VERSION = 1


def _say(text):
    try:
        print(text)
    except UnicodeEncodeError:
        print(str(text).encode("ascii", "replace").decode("ascii"))


def _root():
    try:
        import folder_paths
        base = folder_paths.get_output_directory()
    except ImportError:
        base = os.path.abspath("./output")
    path = os.path.join(base, "storyboard_projects", "_resume_cache")
    os.makedirs(path, exist_ok=True)
    return path


def make_key(kind, **parts):
    blob = json.dumps([CACHE_VERSION, kind, parts], sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _replace(tmp, path):
    # A crash mid-write must never leave a half file under the final name.
    os.replace(tmp, path)


# ---- JSON results (song analysis, LLM prompts) ----------------------------

def load_json(key):
    try:
        with open(os.path.join(_root(), key + ".json"), encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def save_json(key, value):
    try:
        path = os.path.join(_root(), key + ".json")
        with open(path + ".tmp", "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False)
        _replace(path + ".tmp", path)
    except OSError as exc:
        _say(f"[ResumeCache] Could not save a result ({exc}); it will be redone next queue.")


# ---- images (reference sheets, storyboard cards) --------------------------

def _to_uint8(images):
    return np.rint(np.clip(images.detach().cpu().float().numpy(), 0.0, 1.0) * 255.0).astype(np.uint8)


def image_hash(image):
    """Identity of one [H, W, C] image at the 8-bit precision it is stored in."""
    array = _to_uint8(image)
    return hashlib.sha256(str(array.shape).encode() + array.tobytes()).hexdigest()


def _image_path(key):
    return os.path.join(_root(), key + ".png")


def _read_image(path):
    from PIL import Image
    with Image.open(path) as img:
        array = np.array(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array)[None, ...]


def card_message(index, key):
    """Tells the clip table that the card at this position is this stored image."""
    return json.dumps({"kind": "cards", "cards": {index: {
        "filename": key + ".png", "subfolder": "storyboard_projects/_resume_cache",
        "type": "output"}}})


def has_image(key):
    """True only for a file that really decodes, so a damaged one is re-rendered."""
    if not key or not os.path.isfile(_image_path(key)):
        return False
    try:
        _read_image(_image_path(key))
        return True
    except Exception:
        return False


def model_fingerprint(workflow, node_id, inputs):
    """
    What is plugged into a node's model sockets, as text: loader file names,
    LoRA strengths and every other setting upstream of them. A MODEL object
    cannot be hashed, but the graph that produced it can.

    Returns None when the graph is not available; the caller then skips caching
    rather than risk returning an image made by a different model.
    """
    node = (workflow or {}).get(str(node_id))
    if not node:
        return None

    def describe(nid, seen):
        src = workflow.get(str(nid))
        if src is None or nid in seen:
            raise KeyError(nid)
        out = {}
        for name, value in sorted((src.get("inputs") or {}).items()):
            if isinstance(value, list) and len(value) == 2 and str(value[0]) in workflow:
                out[name] = [describe(str(value[0]), seen | {nid}), value[1]]
            else:
                out[name] = value
        return [src.get("class_type"), out]

    try:
        found = {}
        for name in inputs:
            link = node["inputs"][name]
            found[name] = [describe(str(link[0]), frozenset()), link[1]]
        return json.dumps(found, sort_keys=True, default=str)
    except (KeyError, TypeError, IndexError):
        return None


def _shown(board, image):
    """The image, and for the clip table on the page the message that it exists."""
    return {"ui": {"gap_board": (board,)}, "result": (image, )} if board else (image, )


class GAPLoadCachedImage:
    """Internal: used by the render nodes in place of a sampler chain."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"key": ("STRING", {"default": ""})},
                "optional": {"board": ("STRING", {"default": ""})}}

    RETURN_TYPES = ("IMAGE", )
    FUNCTION = "load"
    CATEGORY = "Geekatplay Studio - Vladimir Chopine/VideoClipMaker"

    def load(self, key, board=""):
        return _shown(board, _read_image(_image_path(key)))


class GAPStoreCachedImage:
    """
    Internal: writes one freshly rendered image to disk the moment it is done,
    so an interrupted deck keeps what it finished. It hands on the 8-bit version
    it wrote: the cards hash their reference image, and that hash has to be the
    same whether the reference was just rendered or read back.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE", ), "key": ("STRING", {"default": ""})},
                "optional": {"board": ("STRING", {"default": ""})}}

    RETURN_TYPES = ("IMAGE", )
    FUNCTION = "store"
    CATEGORY = "Geekatplay Studio - Vladimir Chopine/VideoClipMaker"

    def store(self, image, key, board=""):
        from PIL import Image
        array = _to_uint8(image[0])
        try:
            path = _image_path(key)
            Image.fromarray(array).save(path + ".tmp", format="PNG", compress_level=1)
            _replace(path + ".tmp", path)
        except OSError as exc:
            _say(f"[ResumeCache] Could not save an image ({exc}); it will be redone next queue.")
            board = ""
        return _shown(board, torch.from_numpy(array.astype(np.float32) / 255.0)[None, ...])
