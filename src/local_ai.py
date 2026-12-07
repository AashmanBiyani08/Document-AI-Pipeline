"""
local_ai.py - the project's AI models, run by Ollama: free, on this computer, nothing leaves it, works offline.

Ollama (https://ollama.com) runs open AI models on your own computer. This project uses two:
  * TranslateGemma 4B (Google; 55 languages)       - translation (translate.py)
  * Qwen3-VL 4B (Qwen team; also reads pictures)   - the AI summary, and re-reading pages the OCR ladder is
                                                     still unsure about (pipeline.py)

One-time setup on a Mac:
    brew install ollama
    python src/local_ai.py --setup                 # both models, downloaded once (5.5 GB), checked, added to Ollama
    python src/local_ai.py --setup translation     # only the translator (2.5 GB)
    python src/local_ai.py --setup assistant       # only the summary / page-reading model (3 GB)

The models come from Hugging Face as llama.cpp files (GGUF, 4-bit) and are checked against their fingerprints.
(Not `ollama pull translategemma:4b`: Ollama's own copy is packaged for its older engine, and Ollama 0.40
cannot load it.)

You don't need to start Ollama yourself: the demo screen, translate.py and --setup start it when it is installed.
Not available in the online demo: the free server has far too little memory for AI models.

    python src/local_ai.py            are the models ready?
"""

import base64
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import requests

HOST = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434")
HOST = HOST if HOST.startswith("http") else "http://" + HOST
TRANSLATE_MODEL = os.environ.get("TRANSLATE_MODEL", "translategemma-gguf:4b")
ASSISTANT_MODEL = os.environ.get("ASSISTANT_MODEL", "qwen3-vl-gguf:4b")
KEEP_LOADED = "5m"     # keep a model in memory between requests (loading takes a few seconds), then free it
ASSISTANT_CTX = 8192   # how much the assistant sees at once (tokens): a page picture + its text, or a document

# The conversation formats the two models were trained with
GEMMA_TEMPLATE = """{{- range $i, $_ := .Messages }}
{{- $last := eq (len (slice $.Messages $i)) 1 }}
{{- if or (eq .Role "user") (eq .Role "system") }}<start_of_turn>user
{{ .Content }}<end_of_turn>
{{ if $last }}<start_of_turn>model
{{ end }}
{{- else if eq .Role "assistant" }}<start_of_turn>model
{{ .Content }}{{ if not $last }}<end_of_turn>
{{ end }}
{{- end }}
{{- end }}"""
QWEN_TEMPLATE = """{{- range $i, $_ := .Messages }}
{{- $last := eq (len (slice $.Messages $i)) 1 -}}
<|im_start|>{{ .Role }}
{{ .Content }}<|im_end|>
{{ if and $last (ne .Role "assistant") }}<|im_start|>assistant
{{ end }}
{{- end }}"""

# What --setup installs: per model its files on Hugging Face (repo, file, SHA-256 fingerprint, bytes),
# its conversation format and the word that ends an answer
SETUP = {
    "translation": {
        "model": TRANSLATE_MODEL, "about": "TranslateGemma 4B, for translation",
        "template": GEMMA_TEMPLATE, "stop": "<end_of_turn>",
        "files": [("mradermacher/translategemma-4b-it-GGUF", "translategemma-4b-it.Q4_K_M.gguf",
                   "81200d03e843d2ec1ece6eeafe7d13cb6e5211e1fcd336ade55790b683a08330", 2_489_909_760)]},
    "assistant": {
        "model": ASSISTANT_MODEL, "about": "Qwen3-VL 4B, for AI summaries and re-reading hard pages",
        "template": QWEN_TEMPLATE, "stop": "<|im_end|>",
        "files": [("Qwen/Qwen3-VL-4B-Instruct-GGUF", "Qwen3VL-4B-Instruct-Q4_K_M.gguf",
                   "66358cb18bb6b3b1b6675aa412c7a88ef01d228f481184d13668e5201c730a0a", 2_497_281_664),
                  ("Qwen/Qwen3-VL-4B-Instruct-GGUF", "mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf",  # its picture reader
                   "30ba2c7dd3127a4561b6cba9d13d0f711c91bdb38742e2f56d73c8cb596bd06d", 453_974_304)]},
}

SUMMARY_PROMPT = (
    "Below is the text extracted from a document (pages are separated by '=== Page N ===').\n"
    "Write a short summary for someone who has not seen it:\n"
    "1. What kind of document it is and who it is from/for.\n"
    "2. The key facts: amounts, dates, items, decisions.\n"
    "3. Anything that needs attention (deadlines, missing or unclear parts).\n"
    "Use at most 150 words, plain language, bullet points. Write in English even if the document is not.\n"
    "Use only what the document says. Never repeat personal ID numbers (Aadhaar, PAN, bank account, phone): "
    "mention only that they are present.\n\n")
READ_PROMPT = ("Transcribe all the text on this document page exactly as written, line by line, including "
               "handwriting. Keep the original language and spelling. Write [?] for a word you cannot read. "
               "Output only the transcription.")


def _program():
    """Path of the ollama program, or None if it is not installed."""
    return shutil.which("ollama") or next(
        (p for p in ("/opt/homebrew/bin/ollama", "/usr/local/bin/ollama",
                     "/Applications/Ollama.app/Contents/Resources/ollama") if Path(p).exists()), None)


def running() -> bool:
    try:
        return requests.get(f"{HOST}/api/version", timeout=1.5).ok
    except requests.RequestException:
        return False


def start(wait=20) -> bool:
    """Start Ollama in the background if it is installed but not running. True when it is ready."""
    if running():
        return True
    program = _program()
    if not program:
        return False
    # faster, less memory; 4 requests at once (translate.py sends 4 parts at a time); only one model in memory
    # at a time (translator ~3 GB, assistant ~6 GB): switching costs a few seconds, and a 16 GB laptop stays fast
    env = dict(os.environ, OLLAMA_FLASH_ATTENTION="1", OLLAMA_KV_CACHE_TYPE="q8_0", OLLAMA_NUM_PARALLEL="4",
               OLLAMA_MAX_LOADED_MODELS="1")
    subprocess.Popen([program, "serve"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, env=env, start_new_session=True)  # keeps running after we exit
    t = time.time()
    while time.time() - t < wait:
        if running():
            return True
        time.sleep(0.5)
    return False


def models() -> set:
    """Names of the models already downloaded."""
    try:
        return {m["name"] for m in requests.get(f"{HOST}/api/tags", timeout=5).json().get("models", [])}
    except (requests.RequestException, ValueError):
        return set()


_CHECKED = {}  # model -> (when, error or None): result of the last load test


def load_error(model, retry_after=60):
    """None if Ollama can load and run `model`, else why not. (A downloaded model can still fail to load,
    e.g. one packaged for an older Ollama.) A success is remembered; a failure is tested again after a minute,
    so the demo screen doesn't retry on every click. The test unloads the model again, to free the memory."""
    when, error = _CHECKED.get(model, (0.0, "not tested yet"))
    if error is None or time.time() - when < retry_after:
        return error
    try:
        chat("Hi", model, max_tokens=1, timeout=180, keep_alive="0")
        error = None
    except RuntimeError as e:
        error = str(e)
    _CHECKED[model] = (time.time(), error)
    return error


def status(model=TRANSLATE_MODEL):
    """(ready, message): can `model` be used right now? Starts Ollama if it is installed but not running."""
    which = next((k for k, s in SETUP.items() if s["model"] == model), "")
    if not running() and not _program():
        return False, "Needs Ollama on this computer (free) - see README, section Local AI."
    if not start():
        return False, "Ollama is installed but did not start. In a terminal run:  ollama serve"
    have = models()
    if model not in have and f"{model}:latest" not in have:
        return False, f"The AI model is not set up yet. In a terminal run:  python src/local_ai.py --setup {which}"
    error = load_error(model)
    if error:
        return False, f"The AI model is downloaded, but Ollama could not load it ({error[:140]}...)"
    friendly = SETUP[which]["about"].split(",")[0] if which else model
    return True, f"Ready: {friendly}, running on this computer through Ollama (free, nothing is sent anywhere)"


def chat(prompt, model=TRANSLATE_MODEL, max_tokens=1024, temperature=0.0, seed=0, timeout=300, images=None,
         num_ctx=None, keep_alive=KEEP_LOADED):
    """One request to a local model (images: base64 pictures). Returns (answer, done_reason); done_reason
    "length" = it was cut off. Raises RuntimeError with a plain-language message if Ollama does not answer."""
    message = {"role": "user", "content": prompt}
    if images:
        message["images"] = images
    options = {"temperature": temperature, "seed": seed, "num_predict": max_tokens}
    if num_ctx:
        options["num_ctx"] = num_ctx
    body = {"model": model, "stream": False, "keep_alive": keep_alive, "messages": [message], "options": options}
    try:
        r = requests.post(f"{HOST}/api/chat", json=body, timeout=(5, timeout))
    except requests.RequestException as e:
        raise RuntimeError(f"no answer from Ollama ({type(e).__name__})") from e
    if not r.ok:
        raise RuntimeError(f"Ollama error {r.status_code}: {r.text[:200]}")
    data = r.json()
    return data.get("message", {}).get("content", "").strip(), data.get("done_reason")


def _tokens(text):
    """Rough size in tokens: English ~3-4 letters per token, Hindi/Tamil/Chinese ~1."""
    return sum(0.3 if ord(c) < 128 else 0.9 for c in text)


def summarize(document_text, model=ASSISTANT_MODEL):
    """A short written summary of a whole document (text as summary.for_ai gives it). Returns (summary, error).
    A document too long for the model is summarized from its first pages, and the summary says so."""
    pages = re.split(r"\n\n(?==== Page \d+ ===)", document_text)
    room, kept = ASSISTANT_CTX - 1000, []   # leave room for the instructions and the answer
    for p in pages:
        if _tokens("\n\n".join(kept + [p])) > room:
            break
        kept.append(p)
    if not kept:   # even the first page is too long: cut it
        kept = [pages[0][:int(room / 0.9)]]
    try:
        text, why = chat(SUMMARY_PROMPT + "<document>\n" + "\n\n".join(kept) + "\n</document>", model,
                         max_tokens=600, temperature=0.2, num_ctx=ASSISTANT_CTX, timeout=600)
    except RuntimeError as e:
        return None, str(e)
    if not text:
        return None, "the AI gave an empty answer"
    if len(kept) < len(pages):
        text += f"\n\n*(The document is long: this summary covers its first {len(kept)} of {len(pages)} pages.)*"
    return text, None


def read_page(png, model=ASSISTANT_MODEL):
    """Read a page picture (bad scan, messy handwriting) with the local AI. Returns the text, or None."""
    import cv2
    import numpy as np

    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
    scale = min(1.0, 1600 / max(img.shape))  # ~1,800 picture tokens: sharp enough, and fits the model's view
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    picture = base64.b64encode(cv2.imencode(".png", img)[1].tobytes()).decode("ascii")
    try:
        text, _ = chat(READ_PROMPT, model, images=[picture], max_tokens=3000, num_ctx=ASSISTANT_CTX, timeout=600)
    except RuntimeError:
        return None
    return text or None


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _download(repo, file, sha256, size, folder):
    """Download one model file (continuing an interrupted download) and check its fingerprint. Path or None."""
    path = folder / file
    if path.exists() and path.stat().st_size > size:
        path.unlink()
    if not (path.exists() and path.stat().st_size == size):
        print(f"Downloading {file} ({size / 1e9:.2f} GB, only once) from Hugging Face...")
        url = f"https://huggingface.co/{repo}/resolve/main/{file}"
        if not shutil.which("curl"):
            print(f"curl is missing. Download this file in a browser:\n  {url}\nput it here:  {path}\n"
                  "and run --setup again.")
            return None
        # -C - continues an interrupted download instead of starting again; HTTP/1.1 because long HTTP/2
        # downloads from Hugging Face were seen to break off ("stream was not closed cleanly")
        download = ["curl", "-L", "--fail", "--http1.1", "--retry", "5", "--retry-delay", "3", "-C", "-",
                    "--progress-bar", "-o", str(path), url]
        for _ in range(10):
            if subprocess.run(download).returncode == 0:
                break
            print("The connection dropped - continuing where it stopped...")
            time.sleep(5)
        else:
            print("The download keeps stopping (internet?). Run --setup again later: it continues where it stopped.")
            return None
    print(f"Checking {file}'s fingerprint...")
    if _sha256(path) != sha256:
        path.unlink()
        print("The downloaded file is damaged (its fingerprint does not match), so it was deleted. Run --setup again.")
        return None
    return path


def _install(spec):
    """Download one model's files and add it to Ollama. True when it loads."""
    model = spec["model"]
    if model in models() and not load_error(model):
        print(f"Already set up: {model} ({spec['about']})")
        return True
    folder = Path(tempfile.gettempdir()) / "document-ai-pipeline"  # not the project folder: it may sync to iCloud
    folder.mkdir(exist_ok=True)
    paths = []
    for repo, file, sha256, size in spec["files"]:
        path = _download(repo, file, sha256, size, folder)
        if path is None:
            return False
        paths.append(path)
    modelfile = folder / f"{model.replace(':', '-')}.Modelfile"
    modelfile.write_text("".join(f"FROM ./{p.name}\n" for p in paths) +   # model (+ its picture reader)
                         f'TEMPLATE """{spec["template"]}"""\nPARAMETER stop "{spec["stop"]}"\n')
    print(f"Adding it to Ollama as {model} ({spec['about']})...")
    if subprocess.run([_program(), "create", model, "-f", modelfile.name], cwd=folder).returncode != 0:
        print("Ollama could not add the model (see the message above).")
        return False
    for p in paths + [modelfile]:
        p.unlink()  # Ollama keeps its own copy
    _CHECKED.pop(model, None)
    error = load_error(model)
    print(f"Ready: {model}" if not error else f"Added, but Ollama could not load {model}: {error}")
    return not error


def setup(which=tuple(SETUP)) -> bool:
    """One-time install of the AI models into Ollama (both, or the ones named). True when all are ready."""
    if not _program():
        print("Ollama is not installed. On a Mac:  brew install ollama   (other computers: https://ollama.com/download)")
        return False
    if not start():
        print("Ollama is installed but did not start. In a terminal run:  ollama serve")
        return False
    return all([_install(SETUP[w]) for w in which])   # a list: try every model, even after one fails


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--setup" in args:
        chosen = [a for a in args if a in SETUP] or list(SETUP)
        sys.exit(0 if setup(chosen) else 1)
    for name, spec in SETUP.items():
        print(f"{name:12} {status(spec['model'])[1]}")
