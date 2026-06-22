"""Central configuration for the Reddit Trending Analysis tool.

Everything is driven by environment variables (loaded from .env) with sane
defaults, so you can tune behaviour without touching code.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")


# --------------------------------------------------------------------------- #
# Reddit (PRAW) credentials
# --------------------------------------------------------------------------- #
REDDIT_CLIENT_ID = os.getenv("REDDIT_CLIENT_ID")
REDDIT_CLIENT_SECRET = os.getenv("REDDIT_CLIENT_SECRET")
REDDIT_USER_AGENT = os.getenv("REDDIT_USER_AGENT", "reddit-trending-analysis/0.1")


# --------------------------------------------------------------------------- #
# Gemini
# --------------------------------------------------------------------------- #
# Accept either GEMINI_API_KEY or the SDK's native GOOGLE_API_KEY.
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

# gemini-3-pro-preview now points to gemini-3.1-pro-preview (1M input context).
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-pro-preview")

# Thinking level for Gemini 3.x: "low" | "medium" | "high". "low" keeps the
# 30-minute loop fast & cheap; bump to "high" for deeper analysis.
GEMINI_THINKING_LEVEL = os.getenv("GEMINI_THINKING_LEVEL", "low")

# Media resolution for image parts. The SDK accepts the enum-style name.
# MEDIA_RESOLUTION_LOW | MEDIA_RESOLUTION_MEDIUM | MEDIA_RESOLUTION_HIGH
GEMINI_MEDIA_RESOLUTION = os.getenv("GEMINI_MEDIA_RESOLUTION", "MEDIA_RESOLUTION_MEDIUM")

GEMINI_MAX_OUTPUT_TOKENS = int(os.getenv("GEMINI_MAX_OUTPUT_TOKENS", "8192"))


# --------------------------------------------------------------------------- #
# Scan behaviour
# --------------------------------------------------------------------------- #
DEFAULT_INTERVAL_MINUTES = int(os.getenv("SCAN_INTERVAL_MINUTES", "30"))
DEFAULT_WINDOW_MINUTES = int(os.getenv("SCAN_WINDOW_MINUTES", "30"))
DEFAULT_POST_LIMIT = int(os.getenv("POST_LIMIT", "200"))

# --- Comment thread capture (each post is analysed together with its thread) ---
# Total comments captured per post (top-level + nested replies).
DEFAULT_COMMENTS_PER_POST = int(os.getenv("COMMENTS_PER_POST", "25"))
# How deep into reply chains to descend (0 = top-level only, 1 = +replies, ...).
DEFAULT_COMMENT_DEPTH = int(os.getenv("COMMENT_DEPTH", "4"))
# Cap on descendants captured per top-level thread (keeps breadth across threads).
DEFAULT_REPLIES_PER_THREAD = int(os.getenv("REPLIES_PER_THREAD", "8"))
# Comment sort: top | best | new | controversial | old | qa
DEFAULT_COMMENT_SORT = os.getenv("COMMENT_SORT", "top")
# How many "load more comments" stubs to expand (0 = none; higher = more API calls).
DEFAULT_COMMENT_REPLACE_MORE = int(os.getenv("COMMENT_REPLACE_MORE", "0"))


# --------------------------------------------------------------------------- #
# Batching / token + image budget (Gemini 3.1 Pro = 1M token input window)
# --------------------------------------------------------------------------- #
# Rough heuristic: ~4 chars per token. 600k chars ≈ 150k tokens per batch,
# leaving plenty of head-room for images and the model's own reasoning.
MAX_BATCH_CHARS = int(os.getenv("MAX_BATCH_CHARS", "600000"))
IMAGES_PER_BATCH = int(os.getenv("IMAGES_PER_BATCH", "16"))
MAX_IMAGES_PER_RUN = int(os.getenv("MAX_IMAGES_PER_RUN", "40"))
MAX_IMAGE_BYTES = int(os.getenv("MAX_IMAGE_BYTES", str(5 * 1024 * 1024)))  # 5 MB

# Truncation guards so a single huge post/comment can't blow the budget.
MAX_SELFTEXT_CHARS = int(os.getenv("MAX_SELFTEXT_CHARS", "4000"))
MAX_COMMENT_CHARS = int(os.getenv("MAX_COMMENT_CHARS", "600"))


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
OUTPUT_DIR = ROOT / "output"
STATE_DIR = ROOT / ".state"
INTENTS_DIR = ROOT / "intents"


DEFAULT_INTENT = (
    "Analyse the overall mood, recurring themes, notable people/brands, and how "
    "the community is currently perceiving the main topics being discussed."
)


def load_intent(subreddit: str, cli_intent: str | None, intent_file: str | None) -> str:
    """Resolve the analysis intent.

    Priority: explicit --intent > --intent-file > intents/<subreddit>.txt > default.
    """
    if cli_intent:
        return cli_intent.strip()
    if intent_file:
        return Path(intent_file).read_text(encoding="utf-8").strip()
    candidate = INTENTS_DIR / f"{subreddit.lower()}.txt"
    if candidate.exists():
        return candidate.read_text(encoding="utf-8").strip()
    return DEFAULT_INTENT


def validate() -> list[str]:
    """Return a list of missing required credentials."""
    missing = []
    if not REDDIT_CLIENT_ID:
        missing.append("REDDIT_CLIENT_ID")
    if not REDDIT_CLIENT_SECRET:
        missing.append("REDDIT_CLIENT_SECRET")
    if not GEMINI_API_KEY:
        missing.append("GEMINI_API_KEY")
    return missing
