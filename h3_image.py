"""
Storyboard cards with MiniMax H3 Image, as a second choice beside the image model that is
connected to the cards node.

Z-Image starts a card from ONE reference picture and paints over it, so the pose and the
camera angle of that picture shine through. H3 Image only looks at its reference pictures,
and takes several. The prompt calls them <Picture 1>, <Picture 2> and so on.

The model files are loaded by the cards this expands into, so nothing is loaded when the
other model is chosen, and no node has to be added to a workflow.
"""

import math
import os
import re

CONNECTED = "connected model (Z-Image)"
H3_IMAGE = "MiniMax H3 Image"
CHOICES = [CONNECTED, H3_IMAGE]
AUTOMATIC = "automatic"

# What the model was distilled for: other numbers do not give better pictures.
SAMPLING = {"steps": 6, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple"}
MAX_PICTURES = 16

_SOURCE = "https://huggingface.co/Comfy-Org/MiniMax-H3-Image"
# box on the node: (model folder, how its file is named, what it is)
FILES = {
    "h3_image_model": ("diffusion_models", r"minimax[-_]h3[-_]image", "image model"),
    "h3_image_text_encoder": ("text_encoders", r"qwen3vl[-_]32b.*minimax[-_]h3", "text encoder"),
    "h3_image_vae": ("vae", r"minimax[-_]h3[-_]image.*vae", "VAE"),
}


def _installed(folder):
    try:
        import folder_paths
        return list(folder_paths.get_filename_list(folder))
    except (ImportError, KeyError):
        return []


def widgets():
    """The boxes of this model on a node. They go last, so saved workflows keep their values."""
    boxes = {"card_model": (CHOICES, {
        "default": CONNECTED,
        "tooltip": "What renders the cards. MiniMax H3 Image gets the people, objects and place "
                   "of each card as reference pictures. It ignores steps, cfg, sampler, "
                   "scheduler, negative_prompt and reference_strength."})}
    for name, (folder, _, what) in FILES.items():
        boxes[name] = ([AUTOMATIC] + _installed(folder), {
            "default": AUTOMATIC,
            "tooltip": f"Only for MiniMax H3 Image: its {what}. Automatic finds it by name "
                       f"in your {folder} folders, and takes the smallest if there are several."})
    boxes["h3_image_megapixels"] = ("FLOAT", {
        "default": 4.0, "min": 0.5, "max": 16.0, "step": 0.5,
        "tooltip": "Only for MiniMax H3 Image: the size it paints at. The card is scaled down "
                   "from that to width x height. It is made for 4; less is faster."})
    return boxes


def find_files(chosen):
    """{box: file name} for what the boxes say. Raises when a file is not there."""
    files = {}
    for box, (folder, pattern, what) in FILES.items():
        name, there = chosen.get(box) or AUTOMATIC, _installed(folder)
        if name == AUTOMATIC:
            fitting = [f for f in there
                       if re.search(pattern, os.path.basename(f.replace("\\", "/")), re.I)]
            if not fitting:
                raise ValueError(f"MiniMax H3 Image: no {what} was found in your {folder} folders. "
                                 f"Download it from {_SOURCE}, or choose the file in {box}.")
            name = min(fitting, key=lambda f: (_size(folder, f), f))
        elif name not in there:
            raise ValueError(f"MiniMax H3 Image: {box} is '{name}', which is not in your {folder} "
                             f"folders. Choose another file, or '{AUTOMATIC}'.")
        files[box] = name
    return files


def _size(folder, name):
    import folder_paths
    try:
        return os.path.getsize(folder_paths.get_full_path(folder, name))
    except (OSError, TypeError):
        return math.inf


def require():
    """Say that ComfyUI is too old before anything is rendered."""
    try:
        from nodes import NODE_CLASS_MAPPINGS as core
    except ImportError:
        return
    if "MiniMaxH3ImageConditioning" not in core:
        raise ValueError("MiniMax H3 Image needs ComfyUI 0.45 or newer.")


def canvas(width, height, megapixels):
    """The size to paint at: the shape of the card, never smaller than the card."""
    scale = max(1.0, math.sqrt(megapixels * 1024 * 1024 / (width * height)))
    return tuple(max(32, round(side * scale / 32) * 32) for side in (width, height))


# ---- reference pictures ----------------------------------------------------

def _mentioned(ref, prompt):
    """True when the prompt names this reference. 'The Car' with the id worn_sedan is a car
    or a sedan; the words before those, such as 'worn', say nothing."""
    names = {words[-1] for words in (re.findall(r"[^\W_]+", str(ref.get(key) or "").lower())
                                     for key in ("name", "id")) if words}
    return any(re.search(rf"\b{re.escape(name)}\b", prompt, re.I) for name in names)


def references_of(plan, index, prompt):
    """
    The references whose picture a card gets: the one it was planned with, and every person
    and object its prompt names. Other places would only compete with the card's own.
    """
    refs = plan.get("references") or []
    own = (plan.get("assignment") or {}).get(str(index), refs[0]["id"] if refs else None)
    picked = [ref for ref in refs if ref["id"] == own
              or ref.get("kind") in ("character", "prop") and _mentioned(ref, prompt)]
    order = ("character", "prop", "scene")
    return sorted(picked, key=lambda ref: order.index(ref["kind"])
                  if ref.get("kind") in order else len(order))[:MAX_PICTURES]


_KEEP = {"character": "the same face, hair, build and clothes",
         "prop": "the same shape, colours and wear",
         "scene": "the same place",
         "crowd": "the same kind of people"}


def describe(pictures):
    """What each picture shows, to add to the prompt. `pictures` are (kind, name) in order.
    Several pictures of one thing are named together, or it would appear several times."""
    if not pictures:
        return ""
    groups = {}
    for number, (kind, name) in enumerate(pictures, 1):
        groups.setdefault((kind, name), []).append(f"<Picture {number}>")
    lines = []
    for (kind, name), labels in groups.items():
        shown = labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + " and " + labels[-1]
        verb = "shows" if len(labels) == 1 else "all show"
        lines.append(f"{shown} {verb} {name}: {_KEEP.get(kind, _KEEP['prop'])}.")
    return ("\n\n" + " ".join(lines) + " Take only these looks from the pictures. The pose, the "
            "framing and the camera angle are the ones described above.")


# ---- the nodes of one card -------------------------------------------------

class Painter:
    """Adds cards to `graph`. The three loaders are made once, with the first card."""

    def __init__(self, graph, files, megapixels):
        self.graph, self.files, self.megapixels = graph, files, megapixels
        self.loaders = None

    def _load(self):
        if self.loaders is None:
            node, files = self.graph.node, self.files
            self.loaders = (
                node("UNETLoader", id="h3_model", unet_name=files["h3_image_model"],
                     weight_dtype="default"),
                node("CLIPLoader", id="h3_clip", clip_name=files["h3_image_text_encoder"],
                     type="minimax", device="default"),
                node("VAELoader", id="h3_vae", vae_name=files["h3_image_vae"]))
        return [loader.out(0) for loader in self.loaders]

    def card(self, name, prompt, seed, width, height, images):
        """`prompt` already describes the `images`."""
        node = self.graph.node
        model, clip, vae = self._load()
        wide, high = canvas(width, height, self.megapixels)
        positive = node("MiniMaxH3ImageConditioning", id=f"h3_pos{name}", clip=clip, vae=vae,
                        prompt=prompt, width=wide, height=high,
                        **{f"images.image_{n}": image for n, image in enumerate(images, 1)})
        negative = node("ConditioningZeroOut", id=f"h3_neg{name}", conditioning=positive.out(0))
        sampler = node("KSampler", id=f"h3_ks{name}", model=model, seed=seed,
                       positive=positive.out(0), negative=negative.out(0),
                       latent_image=positive.out(1), denoise=1.0, **SAMPLING)
        picture = node("VAEDecode", id=f"h3_vd{name}", samples=sampler.out(0), vae=vae)
        return node("ImageScale", id=f"h3_size{name}", image=picture.out(0),
                    upscale_method="lanczos", width=width, height=height, crop="center")
