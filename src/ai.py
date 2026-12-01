"""
ai.py - OPTIONAL Claude features. Everything else in the project works without them.

  summarize(text)  -> a short plain-language summary of the whole document
  read_page(png)   -> read a hard page (bad scan, messy handwriting) straight from its picture

They cost money (pay-per-use Anthropic API) and send the document text/picture to Anthropic,
so they are OFF unless you switch them on in the demo screen AND an API key is set.

Setup (once per terminal session, before `streamlit run src/app.py`):
    export ANTHROPIC_API_KEY="sk-ant-..."        # key from console.anthropic.com
"""

import base64
import os
from pathlib import Path

MODEL = "claude-opus-5-5"


def available() -> bool:
    """True if this computer has Anthropic credentials (an API key, a token, or an `ant auth login` profile)."""
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    return (Path.home() / ".config" / "anthropic").is_dir()


def _ask(content, max_tokens=4000):
    """One request to Claude. Returns (text, error_message)."""
    import anthropic

    client = anthropic.Anthropic()
    try:
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=max_tokens,
            output_config={"effort": "low"},          # simple tasks: quick and cheap
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",                       # if the request is declined, retry on a fallback model
            messages=[{"role": "user", "content": content}],
        )
    except anthropic.AuthenticationError:
        return None, "the API key was not accepted"
    except anthropic.PermissionDeniedError:
        return None, "this API key is not allowed to use this model"
    except anthropic.RateLimitError:
        return None, "too many requests right now - try again in a minute"
    except anthropic.APIStatusError as e:
        return None, f"Claude API error {e.status_code}"
    except anthropic.APIConnectionError:
        return None, "no connection to the Claude API (check the internet)"
    if response.stop_reason == "refusal":
        return None, "Claude declined this request"
    text = "".join(block.text for block in response.content if block.type == "text").strip()
    return (text, None) if text else (None, "empty answer")


def summarize(document_text: str):
    """Returns (summary, error)."""
    if len(document_text) > 1_500_000:
        return None, "document too long for one summary request"
    prompt = (
        "Below is the text extracted from a document (pages are separated by '=== Page N ===').\n"
        "Write a short summary for someone who has not seen it:\n"
        "1. What kind of document it is and who it is from/for.\n"
        "2. The key facts: amounts, dates, items, decisions.\n"
        "3. Anything that needs attention (deadlines, missing or unclear parts).\n"
        "Use at most 150 words, plain language, bullet points. Write in English even if the document is not.\n"
        "Never repeat personal ID numbers (Aadhaar, PAN, bank account, phone): mention only that they are present.\n\n"
        f"<document>\n{document_text}\n</document>"
    )
    return _ask(prompt, max_tokens=4000)


def read_page(png: bytes):
    """Transcribe a page picture. Returns the text, or None if it failed."""
    import cv2
    import numpy as np

    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
    scale = min(1.0, 2000 / max(img.shape))  # Claude downsizes big pictures anyway; sending smaller is cheaper
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    data = base64.standard_b64encode(cv2.imencode(".png", img)[1].tobytes()).decode("utf-8")
    text, _ = _ask([
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}},
        {"type": "text", "text": "Transcribe all the text on this document page exactly as written, line by line, "
                                 "including handwriting. Keep the original language and spelling. "
                                 "Write [?] for a word you cannot read. Output only the transcription."},
    ], max_tokens=8000)
    return text
