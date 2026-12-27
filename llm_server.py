"""
Prompt writing through a model server that already runs on this machine.

llm_writer.LocalWriter loads full-precision weights with transformers, which
rules out anything much past 12B. Unsloth Studio, Ollama and llama.cpp run
quantised GGUF models, so a 35B fits. They share the OpenAI chat API, which is
all ServerWriter uses, plus each server's own way of freeing the memory again
before the image and video models load.

The API key never goes into a node: workflows get saved and shared. It is read
from the MUSIC_VIDEO_LLM_KEY environment variable or from KEY_FILE_NAME in the
ComfyUI user folder, and it is only ever sent to this machine. A workflow from
someone else can name any server address, and must not be able to collect it.
"""

import ipaddress
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request

try:
    import folder_paths
except ImportError:
    folder_paths = None

DEFAULT_SERVER = "http://127.0.0.1:8888"
KEY_ENV = "MUSIC_VIDEO_LLM_KEY"
KEY_FILE_NAME = "music_to_video_llm_key.txt"

LIST_TIMEOUT = 30
LOAD_TIMEOUT = 1200
CHAT_TIMEOUT = 1200

# Room for a model that thinks although it was asked not to. The reply itself
# is short, so a model that behaves never uses it.
THINKING_HEADROOM = 3000

_THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)


class ServerError(RuntimeError):
    """The server refused, or could not be reached. `status` is 0 when unreachable."""

    def __init__(self, message, status=0):
        super().__init__(message)
        self.status = status


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect would carry the Authorization header to another address."""

    def redirect_request(self, *args, **kwargs):
        return None


# No proxy either: a system proxy would be handed the key for a local address.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)


def normalise_server(address):
    """'127.0.0.1:8888/v1/' and 'http://127.0.0.1:8888' name the same server."""
    address = str(address or "").strip().rstrip("/") or DEFAULT_SERVER
    if "://" not in address:
        address = "http://" + address
    if address.endswith("/v1"):
        address = address[:-3].rstrip("/")
    parts = urllib.parse.urlsplit(address)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ServerError(f"'{address}' is not a server address. Example: {DEFAULT_SERVER}")
    return address


def is_this_machine(server):
    host = urllib.parse.urlsplit(server).hostname or ""
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def key_file_path():
    if folder_paths is None:
        return KEY_FILE_NAME
    return os.path.join(folder_paths.get_user_directory(), KEY_FILE_NAME)


def read_api_key():
    key = os.environ.get(KEY_ENV, "").strip()
    if key:
        return key
    try:
        with open(key_file_path(), encoding="utf-8-sig") as handle:
            return handle.read().strip()
    except (OSError, UnicodeDecodeError):
        return ""


def _error_text(raw):
    """The human sentence out of the error shapes these servers use."""
    try:
        body = json.loads(raw)
    except ValueError:
        return raw.decode("utf-8", "replace").strip()[:300]
    for _ in range(3):
        if not isinstance(body, dict):
            break
        body = body.get("error") or body.get("detail") or body.get("message") or body
    return str(body)[:300]


def request(server, path, payload=None, timeout=LIST_TIMEOUT):
    headers = {"Accept": "application/json"}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if is_this_machine(server):
        key = read_api_key()
        if key:
            headers["Authorization"] = f"Bearer {key}"

    try:
        call = urllib.request.Request(server + path, data=data, headers=headers)
        with _OPENER.open(call, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        detail = _error_text(exc.read())
        if exc.code in (401, 403):
            detail += (f" - put an API key with full access in {key_file_path()} "
                       "(Unsloth Studio: Settings > API), or check the one that is there.")
        raise ServerError(f"{server} answered {exc.code}: {detail}", exc.code)
    except (OSError, ValueError) as exc:
        reason = getattr(exc, "reason", None) or exc
        raise ServerError(f"No answer from {server} ({reason}). Is the model server running, "
                          "and is llm_server its address?")

    try:
        body = json.loads(raw)
    except ValueError:
        raise ServerError(f"{server}{path} did not answer with JSON. Is this a model server?")

    # Unsloth answers 200 first on long jobs, and reports a failure in the body.
    late = body.get("_deferred_error") if isinstance(body, dict) else None
    if late:
        raise ServerError(f"{server} answered {late.get('status_code')}: {late.get('detail')}",
                          int(late.get("status_code") or 500))
    return body


def list_models(server):
    """
    [{"id", "loaded", "kind", "build"}] for every chat model the server has on disk.

    `kind` says how to free the memory afterwards: "unsloth", "ollama" or "".
    `build` is the same for two names of one model: Unsloth lists a loaded
    "repo" at Q4 a second time as "repo:Q4".
    """
    server = normalise_server(server)
    body = request(server, "/v1/models")
    rows = body.get("data") if isinstance(body, dict) else None
    if not isinstance(rows, list):
        raise ServerError(f"{server} did not return a model list.")

    unsloth = any(isinstance(r, dict) and r.get("owned_by") == "unsloth-studio" for r in rows)
    kind = "unsloth" if unsloth else ""
    if not unsloth:
        try:
            if "version" in request(server, "/api/version", timeout=5):
                kind = "ollama"
        except (ServerError, TypeError):
            pass

    models = []
    for row in rows:
        if not isinstance(row, dict) or not row.get("id"):
            continue
        # Unsloth also lists image, video and speech models (they have a task)
        # and connected cloud models (they have no loaded flag). Neither can
        # write prompts on this machine.
        if unsloth and (row.get("task") or "loaded" not in row):
            continue
        name, quant = str(row["id"]).lower(), str(row.get("quant") or "").lower()
        if quant and not name.endswith(":" + quant):
            name += ":" + quant
        models.append({"id": str(row["id"]), "loaded": bool(row.get("loaded")), "kind": kind,
                       "build": name})
    return models


class ServerWriter:
    """Same interface as llm_writer.LocalWriter, answered by a model server."""

    def __init__(self, server, model_name, seed=0, temperature=0.85):
        self.server = normalise_server(server)
        self.model_name = str(model_name or "").strip()
        self.seed = int(seed)
        self.temperature = float(temperature)
        self.kind = ""
        self.thinking_fields = True

    def __enter__(self):
        models = list_models(self.server)
        wanted = next((m for m in models if m["id"].lower() == self.model_name.lower()), None)
        if wanted is None:
            names = ", ".join(m["id"] for m in models[:12]) or "none"
            raise ServerError(f"{self.server} has no model called '{self.model_name}'. "
                              f"Press 'choose model' on the node. Available: {names}")
        self.model_name, self.kind = wanted["id"], wanted["kind"]

        _free_comfy_memory()
        if self.kind == "unsloth":
            self._clear_others(models, wanted)
        if self.kind == "unsloth" and not wanted["loaded"]:
            print(f"[LLMWriter] Asking {self.server} to load '{self.model_name}'...")
            try:
                request(self.server, "/models/load", {"model": self.model_name}, LOAD_TIMEOUT)
            except ServerError as exc:
                if exc.status == 0:     # timed out: it may still finish and hold the memory
                    self.unload()
                raise
        print(f"[LLMWriter] Writing with '{self.model_name}' on {self.server}")
        return self

    def __exit__(self, exc_type, exc, tb):
        self.unload()
        return False

    def _clear_others(self, models, wanted):
        """
        Unload every other chat model first.

        With "keep multiple models loaded" on, Unsloth puts a new model beside
        the old one, and both would still be there when the renders start.
        """
        keep = wanted["build"] if wanted["loaded"] else None
        done = set()
        for model in models:
            if not model["loaded"] or model["build"] == keep or model["build"] in done:
                continue
            done.add(model["build"])
            print(f"[LLMWriter] Unloading '{model['id']}', which was already loaded, to make room "
                  f"for '{self.model_name}'.")
            try:
                request(self.server, "/models/unload", {"model": model["id"]}, 300)
            except ServerError as exc:
                raise ServerError(f"'{model['id']}' is loaded in {self.server} and could not be "
                                  f"unloaded ({exc}). Two models would not leave room for the "
                                  "renders. Wait for it to finish or unload it there, then queue "
                                  "again.", exc.status)
        if done:
            self._require_unloaded(done)

    def _require_unloaded(self, builds):
        left = [m["id"] for m in list_models(self.server) if m["loaded"] and m["build"] in builds]
        if left:
            raise ServerError(f"{self.server} still has {', '.join(left)} loaded. Unload it there, "
                              "then queue again.")

    def unload(self):
        """Give the memory back before the image and video models need it."""
        try:
            if self.kind == "unsloth":
                request(self.server, "/models/unload", {"model": self.model_name}, 300)
            elif self.kind == "ollama":
                request(self.server, "/api/generate",
                        {"model": self.model_name, "keep_alive": 0}, 300)
            else:
                print(f"[LLMWriter] '{self.model_name}' may still be in memory on "
                      f"{self.server}. Unload it there if the renders run short.")
                return
            # Ask rather than assume: a server can accept an unload and keep the model.
            left = [m["id"] for m in list_models(self.server) if m["loaded"]]
            if left:
                print(f"[LLMWriter] WARNING: {self.server} still has {', '.join(left)} loaded. "
                      "Unload it by hand, or the renders may run out of memory.")
            else:
                print(f"[LLMWriter] Unloaded '{self.model_name}'.")
        except ServerError as exc:
            print(f"[LLMWriter] WARNING: '{self.model_name}' was NOT unloaded ({exc}). Unload it "
                  "by hand, or the renders may run out of memory.")

    def chat(self, system, user, max_new_tokens=1600, seed_offset=0):
        _stop_if_cancelled()
        payload = {
            "model": self.model_name,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "temperature": self.temperature,
            "top_p": 0.9,
            # llama.cpp keeps seeds in 32 bits; ComfyUI's go to 64.
            "seed": (self.seed + seed_offset) % 0x7FFFFFFF,
            "max_tokens": int(max_new_tokens) + THINKING_HEADROOM,
            "stream": False,
        }
        # Thinking multiplies the time per call and the plan does not need it.
        off = {"reasoning_effort": "none"}
        if self.kind == "unsloth":
            off.update(enable_thinking=False, enable_tools=False)
        elif not self.kind:
            off["chat_template_kwargs"] = {"enable_thinking": False}

        try:
            body = request(self.server, "/v1/chat/completions",
                           {**payload, **(off if self.thinking_fields else {})}, CHAT_TIMEOUT)
        except ServerError as exc:
            if not self.thinking_fields or exc.status not in (400, 422):
                raise
            self.thinking_fields = False
            body = request(self.server, "/v1/chat/completions", payload, CHAT_TIMEOUT)
        _stop_if_cancelled()

        try:
            text = body["choices"][0]["message"].get("content") or ""
        except (KeyError, IndexError, TypeError, AttributeError):
            raise ServerError(f"{self.server} sent a reply without any text in it.")
        return _THINK_RE.sub("", text).strip()


def _free_comfy_memory():
    """A video model kept from the last queue would leave no room for this one."""
    try:
        import comfy.model_management as mm
        mm.unload_all_models()
        mm.soft_empty_cache()
    except ImportError:
        pass


def _stop_if_cancelled():
    try:
        import comfy.model_management as mm
    except ImportError:
        return
    mm.throw_exception_if_processing_interrupted()


# --------------------------------------------------------------------------
# What the 'choose model' button on the node shows.

def _loadable_folder(path):
    """Size in GB if transformers can load this folder as a chat model, else None."""
    try:
        with open(os.path.join(path, "config.json"), encoding="utf-8") as handle:
            archs = json.load(handle).get("architectures") or []
        if not any(str(a).endswith(("ForCausalLM", "ForConditionalGeneration")) for a in archs):
            return None
        if not os.path.isfile(os.path.join(path, "chat_template.jinja")):
            with open(os.path.join(path, "tokenizer_config.json"), encoding="utf-8") as handle:
                if not json.load(handle).get("chat_template"):
                    return None
        weights = [os.path.join(path, f) for f in os.listdir(path) if f.endswith(".safetensors")]
        return sum(os.path.getsize(w) for w in weights) / 1e9 if weights else None
    except (OSError, ValueError, AttributeError):
        return None


def list_local_folders():
    """[{"id", "gb"}] for models/LLM and the Hugging Face cache."""
    found = {}
    if folder_paths is not None:
        root = os.path.join(folder_paths.models_dir, "LLM")
        for name in sorted(os.listdir(root)) if os.path.isdir(root) else []:
            size = _loadable_folder(os.path.join(root, name))
            if size is not None:
                found[name] = size

    try:
        from huggingface_hub.constants import HF_HUB_CACHE as cache
    except ImportError:
        cache = ""
    for name in sorted(os.listdir(cache)) if os.path.isdir(cache) else []:
        if not name.startswith("models--"):
            continue
        snapshots = os.path.join(cache, name, "snapshots")
        for revision in os.listdir(snapshots) if os.path.isdir(snapshots) else []:
            size = _loadable_folder(os.path.join(snapshots, revision))
            if size is not None:
                found.setdefault(name[len("models--"):].replace("--", "/"), size)
    return [{"id": name, "gb": round(size, 1)} for name, size in found.items()]


def model_choices(server):
    """Never raises: a server that is off is shown as such next to the folders."""
    result = {"server": str(server or DEFAULT_SERVER), "models": [], "error": "",
              "local": list_local_folders()}
    try:
        result["server"] = normalise_server(server)
        result["models"] = list_models(server)
    except ServerError as exc:
        result["error"] = str(exc)
    return result


def register_route():
    try:
        from aiohttp import web
        from server import PromptServer
        routes = PromptServer.instance.routes
    except (ImportError, AttributeError):
        return      # imported outside a running ComfyUI (audit, tests)

    import asyncio

    @routes.get("/music_video/llm_models")
    async def _llm_models(request_):
        choices = await asyncio.to_thread(model_choices, request_.query.get("server", ""))
        return web.json_response(choices)
