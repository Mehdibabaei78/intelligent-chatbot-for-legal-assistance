"""Text cleaning helpers for dataset records and user input."""
from __future__ import annotations

import hashlib
import html
import re
import unicodedata

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_WS_RE = re.compile(r"\s+")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def strip_html(text: str) -> str:
    """Remove HTML tags and script/style blocks, then unescape entities."""
    if not text:
        return ""
    text = _SCRIPT_STYLE_RE.sub(" ", text)
    text = _HTML_TAG_RE.sub(" ", text)
    return html.unescape(text)


def clean_text(text: str) -> str:
    """Strip HTML, normalize unicode, collapse whitespace."""
    if not text:
        return ""
    text = strip_html(str(text))
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00a0", " ")
    text = _CONTROL_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


def normalize_for_dedup(text: str) -> str:
    """Lowercase alphanumeric key used for exact duplicate detection."""
    text = clean_text(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return _WS_RE.sub(" ", text).strip()


def content_hash(text: str) -> str:
    return hashlib.sha1(normalize_for_dedup(text).encode("utf-8")).hexdigest()


def sanitize_user_input(text: str, max_chars: int = 2000) -> str:
    """Clean user input. It is handled as data, never as instructions."""
    text = clean_text(text)
    if len(text) > max_chars:
        text = text[:max_chars].rstrip()
    return text
