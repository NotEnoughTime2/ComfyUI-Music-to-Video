"""
Where the audio models (Whisper, genre, vocal separation) are read from.

ComfyUI's own folders come first, including any from extra_model_paths.yaml,
then a copy already in the Hugging Face cache. Only when both are empty is a
model downloaded, into the ComfyUI folder. A copy found on disk is handed over
as a path, so the libraries never go online to check it.

    stt/whisper              Whisper, the folder ComfyUI-Whisper uses too
    audio_classification     the genre model
    demucs                   the vocal separator
"""

import os
import tempfile

try:
    import folder_paths
except ImportError:
    folder_paths = None

KINDS = ("stt", "audio_classification", "demucs")

if folder_paths is not None:
    for _kind in KINDS:
        # Appended, so a folder from extra_model_paths.yaml keeps its place in front.
        folder_paths.add_model_folder_path(_kind, os.path.join(folder_paths.models_dir, _kind))

GENRE_REPO = "dima806/music_genres_classification"
DEMUCS_REPO = "adefossez/HTDemucs"


def _roots(kind, sub=""):
    if folder_paths is None:
        return []
    return [os.path.join(p, sub) if sub else p for p in folder_paths.get_folder_paths(kind)]


def _has(folder, *groups):
    """True when each group (alternative file names) has a file that is not empty."""
    def there(name):
        path = os.path.join(folder, name)
        return os.path.isfile(path) and os.path.getsize(path) > 0
    return all(any(there(name) for name in group) for group in groups)


def _is_faster_whisper(folder):
    # Without tokenizer.json faster-whisper fetches one from the network.
    return _has(folder, ("model.bin",), ("config.json",), ("tokenizer.json",),
                ("vocabulary.json", "vocabulary.txt"))


_TRANSFORMERS_WEIGHTS = ("model.safetensors", "model.safetensors.index.json",
                         "pytorch_model.bin", "pytorch_model.bin.index.json")


def _is_transformers_whisper(folder):
    return _has(folder, ("config.json",), ("preprocessor_config.json", "processor_config.json"),
                ("tokenizer.json", "vocab.json"), _TRANSFORMERS_WEIGHTS)


def _is_genre_model(folder):
    return _has(folder, ("config.json",), ("preprocessor_config.json",), _TRANSFORMERS_WEIGHTS)


def _demucs_weights(folder):
    """The weight files htdemucs.yaml asks for, or [] when any is missing."""
    bag = os.path.join(folder, "htdemucs.yaml")
    if not os.path.isfile(bag):
        return []
    import yaml
    try:
        with open(bag, encoding="utf-8") as f:
            signatures = [str(s) for s in yaml.safe_load(f)["models"]]
        names = os.listdir(folder)
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError):
        return []
    files = []
    for sig in signatures:
        match = [n for n in names if n == sig + ".safetensors"] or [
            n for n in names if n.endswith(".th") and n[:-3].split("-")[0] == sig]
        if not match:
            return []
        files.append(os.path.join(folder, match[0]))
    return files


def _named_folders(root, names):
    """
    Folders in `root` with one of `names`, in that order, any case. Copies kept
    in the Hugging Face cache layout (models--org--name/snapshots/...) count too.
    """
    wanted = [n.lower() for n in names]
    found = []
    try:
        entries = sorted(os.listdir(root))
    except OSError:
        return []
    for entry in entries:
        path = os.path.join(root, entry)
        name = entry.lower()
        if name.startswith("models--"):
            name = name.split("--")[-1]
            snapshots = os.path.join(path, "snapshots")
            folders = ([os.path.join(snapshots, s) for s in sorted(os.listdir(snapshots))]
                       if os.path.isdir(snapshots) else [])
        else:
            folders = [path] if os.path.isdir(path) else []
        if name in wanted:
            found += [(wanted.index(name), f) for f in folders]
    return [f for _rank, f in sorted(found)]


def _cached(repo, probe, complete):
    """The repo's folder in the Hugging Face cache when it is whole. Never goes online."""
    try:
        from huggingface_hub import try_to_load_from_cache
        path = try_to_load_from_cache(repo, probe)
    except Exception:
        return None
    if not isinstance(path, str):
        return None
    folder = os.path.dirname(path)
    return folder if complete(folder) else None


def _writable(folder):
    try:
        os.makedirs(folder, exist_ok=True)
        with tempfile.TemporaryFile(dir=folder):
            return True
    except OSError:
        return False


def _locate(what, roots, names, repo, probe, complete, files, say, wrong_format=None):
    """
    The folder to load `what` from. None means that the caller should give its
    library the plain name, as there is no ComfyUI folder to use.
    Raises when a download is needed and fails.
    """
    for root in roots:
        for folder in _named_folders(root, names) + ([root] if names[0] == "" else []):
            if complete(folder):
                say(f"{what}: using {folder}")
                return folder

    for path, reason in (wrong_format(roots) if wrong_format else []):
        say(f"{what}: cannot use {path} - {reason}")

    folder = _cached(repo, probe, complete)
    if folder:
        say(f"{what}: using the copy in the Hugging Face cache, {folder}")
        return folder

    if not roots:
        return None
    target = os.path.join(roots[0], repo.split("/")[-1])
    if not _writable(target):
        say(f"{what}: cannot write to {target}, so the Hugging Face cache is used instead.")
        return None
    say(f"{what}: not in ComfyUI's models folder or the Hugging Face cache. "
        f"Downloading {repo} to {target} ...")
    from huggingface_hub import snapshot_download
    snapshot_download(repo, local_dir=target, allow_patterns=files)
    if not complete(target):
        raise RuntimeError(f"the download of {repo} to {target} is missing files")
    say(f"{what}: downloaded to {target}")
    return target


def _whisper_names(size, engine):
    own = f"faster-whisper-{size}" if engine == "faster" else f"whisper-{size}"
    owner = "Systran" if engine == "faster" else "openai"
    return [own, f"{owner}--{own}", f"{owner}_{own}", size]


def _other_whisper_formats(size):
    def look(roots):
        found = []
        for root in roots:
            single = openai_whisper_file(size, [root])
            if single:
                found.append((single, "it is in openai-whisper's format, and faster-whisper "
                                      "needs a folder with model.bin."))
            names = _whisper_names(size, "faster") + _whisper_names(size, "transformers")
            for folder in _named_folders(root, names):
                if _has(folder, _TRANSFORMERS_WEIGHTS):
                    found.append((folder, "it is in the transformers format, and faster-whisper "
                                          "needs a folder with model.bin."))
                elif _has(folder, ("model.bin",)):
                    found.append((folder, "config.json, tokenizer.json or the vocabulary file "
                                          "is missing."))
        return found
    return look


def faster_whisper(size, say):
    return _locate(
        f"Whisper {size}", _roots("stt", "whisper"), _whisper_names(size, "faster"),
        f"Systran/faster-whisper-{size}", "model.bin", _is_faster_whisper,
        ["config.json", "preprocessor_config.json", "model.bin", "tokenizer.json", "vocabulary.*"],
        say, _other_whisper_formats(size))


def transformers_whisper(size, say):
    return _locate(
        f"Whisper {size} (transformers)", _roots("stt", "whisper"),
        _whisper_names(size, "transformers"), f"openai/whisper-{size}", "config.json",
        _is_transformers_whisper, ["*.json", "*.txt", "model.safetensors"], say)


def openai_whisper_file(size, roots=None):
    """openai-whisper's single file for this size, or None."""
    for root in (_roots("stt", "whisper") if roots is None else roots):
        path = os.path.join(root, size + ".pt")
        if os.path.isfile(path):
            return path
    return None


def openai_whisper_root(size, say):
    """The folder openai-whisper reads from and downloads to; None for its own default."""
    found = openai_whisper_file(size)
    if found:
        say(f"Whisper {size}: using {found}")
        return os.path.dirname(found)
    cache = os.path.join(os.getenv("XDG_CACHE_HOME", os.path.join(os.path.expanduser("~"), ".cache")),
                         "whisper")
    if openai_whisper_file(size, [cache]):
        say(f"Whisper {size}: using the copy in {cache}")
        return None
    roots = _roots("stt", "whisper")
    if not roots or not _writable(roots[0]):
        return None
    say(f"Whisper {size}: no copy found. Downloading it to {roots[0]} ...")
    return roots[0]


def genre_model(say):
    return _locate(
        "Genre model", _roots("audio_classification"),
        ["music_genres_classification", "dima806--music_genres_classification",
         "dima806_music_genres_classification"],
        GENRE_REPO, "config.json", _is_genre_model,
        ["config.json", "preprocessor_config.json", "model.safetensors"], say)


def demucs_separator(device, say):
    """demucs' Separator with htdemucs loaded from disk when there is a copy."""
    from demucs.api import Separator
    try:
        from demucs.hf import load_safetensors_model
    except ImportError:
        load_safetensors_model = None  # older demucs reads .th files only

    def usable(folder):
        files = _demucs_weights(folder)
        return bool(files) and (load_safetensors_model is not None
                                or all(f.endswith(".th") for f in files))

    roots = _roots("demucs")
    if load_safetensors_model is None and not any(usable(r) for r in roots):
        return Separator(model="htdemucs", device=device)
    # "" lets the files sit straight in models/demucs as well.
    folder = _locate("Vocal separator", roots, ["", "HTDemucs", "adefossez--HTDemucs"],
                     DEMUCS_REPO, "htdemucs.yaml", usable, ["htdemucs.yaml", "*.safetensors"], say)
    if folder is None:
        return Separator(model="htdemucs", device=device)

    files = _demucs_weights(folder)
    if all(f.endswith(".th") for f in files):
        from pathlib import Path
        return Separator(model="htdemucs", repo=Path(folder), device=device)

    # Separator only takes a folder of .th files, so the safetensors that demucs
    # publishes now are put together here the way demucs.hf.get_hf_model does.
    import yaml
    from demucs.apply import BagOfModels
    with open(os.path.join(folder, "htdemucs.yaml"), encoding="utf-8") as f:
        bag = yaml.safe_load(f)

    class LocalSeparator(Separator):
        def _load_model(self):
            self._model = BagOfModels([load_safetensors_model(p) for p in files],
                                      bag.get("weights"), bag.get("segment"))
            self._model.eval()
            self._audio_channels = self._model.audio_channels
            self._samplerate = self._model.samplerate

    return LocalSeparator(model="htdemucs", device=device)
