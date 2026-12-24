"""
local_ai.py - the project's AI models, run by Ollama: free, on this computer, nothing leaves it, works offline.

Ollama (https://ollama.com) runs open AI models on your own computer. This project uses two, and a third if you add it:
  * TranslateGemma 4B (Google; 55 languages)       - translation (translate.py)
  * Qwen3-VL 4B (Qwen team; also reads pictures)   - the AI summary, and re-reading pages the OCR ladder is
                                                     still unsure about (pipeline.py)
  * IndicOCR 0.8B (Bodhan AI / AI4Bharat; optional) - Hindi handwriting, one unsure line at a time (pipeline.py)

One-time setup on a Mac:
    brew install ollama
    python src/local_ai.py --setup                 # both models, downloaded once (5.5 GB), checked, added to Ollama
    python src/local_ai.py --setup translation     # only the translator (2.5 GB)
    python src/local_ai.py --setup assistant       # only the summary / page-reading model (3 GB)
    python src/local_ai.py --setup handwriting     # + the Hindi handwriting model (0.9 GB), not part of plain --setup

The models come from Hugging Face as llama.cpp files (GGUF, 4-bit) and are checked against their fingerprints.
(Not `ollama pull translategemma:4b`: Ollama's own copy is packaged for its older engine, and Ollama 0.40
cannot load it.)

You don't need to start Ollama yourself: the demo screen, translate.py and --setup start it when it is installed.
Not available in the online demo: the free server has far too little memory for AI models.

    python src/local_ai.py            are the models ready?
"""

import base64
import hashlib
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import unicodedata
from pathlib import Path

import requests

HOST = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434")
HOST = HOST if HOST.startswith("http") else "http://" + HOST
TRANSLATE_MODEL = os.environ.get("TRANSLATE_MODEL", "translategemma-gguf:4b")
ASSISTANT_MODEL = os.environ.get("ASSISTANT_MODEL", "qwen3-vl-gguf:4b")
HANDWRITING_MODEL = os.environ.get("HANDWRITING_MODEL", "indic-ocr-gguf:0.8b")
HANDWRITING_CREDIT = "Built with IndicOCR from Bodhan AI / AI4Bharat"   # its licence asks for this line on the screen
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
    # optional, on trial (Dec 2026): the larger Qwen3-VL, the best open model up to 8B on printed Hindi scans in
    # one 2026 study (arXiv 2606.29213). Official Qwen files, Apache-2.0 licence. Kept only if it reads our pages better.
    "assistant-8b": {
        "model": "qwen3-vl-gguf:8b", "about": "Qwen3-VL 8B (optional, larger), for re-reading hard pages",
        "template": QWEN_TEMPLATE, "stop": "<|im_end|>",
        "files": [("Qwen/Qwen3-VL-8B-Instruct-GGUF", "Qwen3VL-8B-Instruct-Q4_K_M.gguf",
                   "67d1659bfe71b89d50b45a4ad1a9e5b997e5bb16ce5da66a6a6167abd569e9e2", 5_027_784_800),
                  ("Qwen/Qwen3-VL-8B-Instruct-GGUF", "mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf",
                   "c6ba85508d82f42590e6eb77d5340369ab6fecf107a7561d809523d8aa5f3bfd", 752_289_728)]},
    # optional: reads Hindi handwriting, one line at a time. Its own licence (Indic Open Model License 1.0) allows
    # business use, and asks to show HANDWRITING_CREDIT. Files: a llama.cpp copy of bodhan-ai/indic-ocr.
    "handwriting": {
        "model": HANDWRITING_MODEL, "about": "IndicOCR 0.8B (optional), for Hindi handwriting",
        "template": QWEN_TEMPLATE, "stop": "<|im_end|>",
        "files": [("Hansda/indic-ocr-GGUF", "IndicBlockOCR-Q8_0.gguf",
                   "a6ad87756cc04cbb8ac3a35c94e067f7fec5c286feac3c1e67737c8b7395dc07", 830_956_992),
                  ("Hansda/indic-ocr-GGUF", "mmproj-IndicBlockOCR-Q8_0.gguf",   # its picture reader
                   "a848487c74efcc7a62fe969e8689f2805545b17cd68d5a0d8486b9d990289ab7", 115_923_136)]},
}
DEFAULT_SETUP = ("translation", "assistant")   # what a plain --setup installs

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
LINE_FITS = 10         # letters that could fit in a stretch of line as long as the line is high (writing has fewer)
LINE_PROMPT = ("Transcribe the text in this image. Write any mathematical expressions in LaTeX, using $...$ for "
               "inline math and $$...$$ for display equations.")   # the prompt IndicOCR's own code uses, word for word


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


ASK_PROMPT = (
    "Answer the question using ONLY the document parts below (each starts with '=== Page N ===').\n"
    "- Be short: one to three sentences, or a short list.\n"
    "- After each fact write the page it is on, like (page 2).\n"
    "- Copy numbers, dates and names exactly as the document writes them.\n"
    "- If the document does not answer the question, say only: The document does not say.\n"
    "- Answer in the language of the question.\n"
    "- Never repeat personal ID numbers (Aadhaar, PAN, bank account, phone): say only that they are present.\n\n")


def _words(text):
    return set(re.findall(r"\w{2,}", text.lower()))


def _pick_parts(question, document_text, room):
    """The parts of the document most likely to hold the answer, as many as fit in `room` tokens, in document
    order. Parts are pages (a long page is cut into paragraphs); a part scores by how many of the question's words
    it has (rare words count more, so 'consignee' matters more than 'the')."""
    parts = []
    for page in re.split(r"\n\n(?==== Page \d+ ===)", document_text):
        head, _, body = page.partition("\n")
        if _tokens(page) <= room / 2:
            parts.append((head, body))
            continue
        chunk = []
        for para in body.split("\n"):
            if chunk and _tokens("\n".join(chunk + [para])) > room / 4:
                parts.append((head, "\n".join(chunk)))
                chunk = []
            chunk.append(para)
        if chunk:
            parts.append((head, "\n".join(chunk)))
    q = _words(question)
    seen_in = {w: sum(w in _words(b) for _, b in parts) for w in q}
    score = [sum(1 / seen_in[w] for w in q & _words(b) if seen_in[w]) for _, b in parts]
    order = sorted(range(len(parts)), key=lambda i: -score[i])
    kept, used = [], 0
    for i in order:
        size = _tokens(parts[i][0] + parts[i][1])
        if used + size > room:
            continue
        kept.append(i)
        used += size
    return [parts[i] for i in sorted(kept)], len(kept) < len(parts)


def _digits(text):
    """Every number in a text with its separators removed (1,00,000.00 -> 100000.00), in Western digits."""
    text = "".join(str(unicodedata.digit(c)) if c.isdigit() and not c.isascii() else c for c in text)
    out = set()
    for n in re.findall(r"\d[\d,.]*\d|\d", text):
        n = n.replace(",", "")
        out |= {n, re.sub(r"\.0+$", "", n)}
    return out


def unchecked_numbers(answer, source_text):
    """Numbers in an AI answer that are not in the document text it was given (page references left out)."""
    body = re.sub(r"\((?:page|pages|p\.)\s*[\d,\s and-]+\)", " ", answer, flags=re.I)
    have = _digits(source_text)
    return sorted(n for n in _digits(body) - have if re.sub(r"\.0+$", "", n) not in have and len(n) > 1)


def wrong_pages(answer, parts):
    """Numbers and codes the answer says are on page N but that are only on other pages of what it was shown:
    ["HR-2026-1107 is on page 25, not page 1"]. parts: [(=== Page N === header, text)]."""
    page_text = {}
    for head, body in parts:
        m = re.search(r"\d+", head)
        if m:
            page_text[int(m[0])] = page_text.get(int(m[0]), "") + "\n" + body
    notes = []
    for sentence in re.split(r"(?<=[.!?।])\s+|\n+", answer):
        cited = {int(n) for ref in re.findall(r"\((?:page|pages|p\.)\s*([\d,\s and-]+)\)", sentence, flags=re.I)
                 for n in re.findall(r"\d+", ref)}
        if not cited:
            continue
        body = re.sub(r"\((?:page|pages|p\.)\s*[\d,\s and-]+\)", " ", sentence, flags=re.I)
        for token in (t.strip(".,;:'\"“”") for t in re.findall(r"[^\s()]+", body)):
            if len(token) < 3 or not re.search(r"\d", token):
                continue
            on = sorted(pg for pg, t in page_text.items() if token in t)
            if on and not set(on) & cited:
                notes.append(f"{token} is on page {', '.join(map(str, on[:3]))}, not page "
                             f"{', '.join(map(str, sorted(cited)))}")
    return list(dict.fromkeys(notes))


def ask(question, document_text, model=ASSISTANT_MODEL):
    """Answer a question about a document (text as summary.for_ai gives it) with the local AI.
    Returns {"answer", "pages" (the pages it was shown), "partial" (not all of a long document fitted),
    "unchecked" (numbers in the answer that are not in the document: check them), "wrong_pages" (a number or code
    cited with the wrong page), "error"}."""
    room = ASSISTANT_CTX - 1200   # the instructions, the question and the answer need the rest
    parts, partial = _pick_parts(question, document_text, room)
    shown = "\n\n".join(f"{h}\n{b}" for h, b in parts)
    pages = sorted({int(m) for m in re.findall(r"=== Page (\d+) ===", shown)})
    try:
        text, _ = chat(ASK_PROMPT + "<document>\n" + shown + "\n</document>\n\nQuestion: " + question.strip(),
                       model, max_tokens=400, temperature=0.0, num_ctx=ASSISTANT_CTX, timeout=600)
    except RuntimeError as e:
        return {"answer": None, "pages": pages, "partial": partial, "unchecked": [], "error": str(e)}
    if not text:
        return {"answer": None, "pages": pages, "partial": partial, "unchecked": [], "error": "the AI gave an empty answer"}
    return {"answer": text, "pages": pages, "partial": partial, "unchecked": unchecked_numbers(text, shown),
            "wrong_pages": wrong_pages(text, parts), "error": None}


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


def read_line(png, model=HANDWRITING_MODEL):
    """Read the picture of one line with the Hindi handwriting model. Returns (text, how sure 0-100), or ("", 0) when
    its answer can't be used: longer than fits in the picture (on a smudge it can write a whole sentence that is not
    there, or repeat itself), a formula, or a script other than Hindi and English (it knows many, and drifts into them
    when it can't read a word). How sure: the average chance the model gave each piece of its answer. Raises
    RuntimeError if Ollama does not answer."""
    width, height = struct.unpack(">II", png[16:24])   # the picture's size, from the start of the PNG file
    fits = 8 + int(LINE_FITS * width / height)
    body = {"model": model, "stream": False, "think": False, "logprobs": True, "keep_alive": KEEP_LOADED,
            "messages": [{"role": "user", "content": LINE_PROMPT, "images": [base64.b64encode(png).decode("ascii")]}],
            "options": {"temperature": 0, "seed": 0, "num_predict": min(fits, 256), "num_ctx": 4096}}
    try:
        r = requests.post(f"{HOST}/api/chat", json=body, timeout=(5, 60))
        r.raise_for_status()
        data = r.json()
    except (requests.RequestException, ValueError) as e:
        raise RuntimeError(f"no answer from Ollama ({type(e).__name__})") from e
    text = (data.get("message") or {}).get("content", "")
    chances = [p["logprob"] for p in data.get("logprobs") or []]
    # the letters of a neighbouring line can reach into the picture: the line itself is the longest one read
    text = max((ln.strip() for ln in text.splitlines()), key=len, default="")
    if not text or not chances or data.get("done_reason") != "stop" or len(text) > fits or "$" in text or any(
            c.isalpha() and not (c.isascii() or "\u0900" <= c <= "\u097f") for c in text):
        return "", 0.0
    return text, 100 * math.exp(sum(chances) / len(chances))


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


def setup(which=DEFAULT_SETUP) -> bool:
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
        chosen = [a for a in args if a in SETUP] or list(DEFAULT_SETUP)
        sys.exit(0 if setup(chosen) else 1)
    for name, spec in SETUP.items():
        print(f"{name:12} {status(spec['model'])[1]}")
