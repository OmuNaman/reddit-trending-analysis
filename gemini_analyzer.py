"""Send scraped Reddit posts to Gemini 3.1 Pro and get an intent-driven analysis.

Optimised for the model's 1M-token context window:
  * Posts + top comments are packed into large batches.
  * Images (memes, screenshots) are attached as native multimodal parts.
  * If a single window ever exceeds the per-batch budget, we fall back to a
    map-reduce: analyse each batch, then synthesise one final report.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from google import genai
from google.genai import types

import config
from reddit_scraper import Post


SYSTEM_INSTRUCTION = (
    "You are a sharp social-media intelligence analyst specialising in Reddit "
    "community dynamics. You read raw posts and comments and explain what is "
    "actually happening: the sentiment, the recurring themes, the in-jokes and "
    "slang, and the named people / brands / institutions involved and how the "
    "community perceives them. Be concise and specific, cite post numbers like "
    "(Post 3) when referencing evidence, quote short telling phrases, and NEVER "
    "invent data that is not present in the provided posts or images."
)


@dataclass
class Analysis:
    report: str
    usage: dict
    batches: int
    images_sent: int


def _client() -> genai.Client:
    return genai.Client(api_key=config.GEMINI_API_KEY)


def _post_to_md(post: Post, idx: int) -> str:
    lines = [
        f"### Post {idx}: {post.title}",
        (
            f"- meta: u/{post.author} | score {post.score} | "
            f"upvote_ratio {post.upvote_ratio:.2f} | "
            f"{post.num_comments} comments | {post.age_minutes:.0f} min old"
        ),
    ]
    if post.flair:
        lines.append(f"- flair: {post.flair}")
    lines.append(f"- link: https://www.reddit.com{post.permalink}")
    if post.selftext.strip():
        lines.append(f"- body: {post.selftext.strip()}")
    elif not post.image_urls:
        lines.append(f"- link/url: {post.url}")
    if post.images:
        lines.append(f"- [{len(post.images)} image(s) for this post are attached below]")
    if post.comments:
        lines.append(f"- comment thread ({len(post.comments)} captured, indent = reply depth):")
        for c in post.comments:
            indent = "    " + "  " * c.depth
            prefix = "* " if c.depth == 0 else "↳ "
            lines.append(f"{indent}{prefix}u/{c.author} ({c.score:+d}): {c.body}")
    return "\n".join(lines)


def _build_batches(posts: list[Post]) -> list[tuple[list[str], list[tuple[bytes, str]]]]:
    """Pack posts into (text_blocks, images) batches under the char/image budget."""
    batches: list[tuple[list[str], list[tuple[bytes, str]]]] = []
    cur_text: list[str] = []
    cur_imgs: list[tuple[bytes, str]] = []
    cur_len = 0

    for idx, post in enumerate(posts, start=1):
        block = _post_to_md(post, idx)
        block_imgs = post.images

        too_long = cur_len + len(block) > config.MAX_BATCH_CHARS
        too_many_imgs = len(cur_imgs) + len(block_imgs) > config.IMAGES_PER_BATCH
        if cur_text and (too_long or too_many_imgs):
            batches.append((cur_text, cur_imgs))
            cur_text, cur_imgs, cur_len = [], [], 0

        cur_text.append(block)
        cur_imgs.extend(block_imgs)
        cur_len += len(block)

    if cur_text:
        batches.append((cur_text, cur_imgs))
    return batches


def _final_prompt(subreddit: str, intent: str, body: str) -> str:
    return (
        f"Subreddit: r/{subreddit}\n\n"
        f"ANALYSIS INTENT (what the user actually wants to understand):\n"
        f"\"\"\"\n{intent}\n\"\"\"\n\n"
        "Below are the posts from roughly the last scan window, EACH WITH ITS "
        "COMMENT THREAD (replies are indented by depth). Treat every post and "
        "its comments as one unit: the comments often carry the real sentiment, "
        "consensus, dissent, and in-jokes — weigh them heavily, and note when "
        "the comments contradict or pile onto the original post. Some posts have "
        "images attached after this text.\n\n"
        f"{body}\n\n"
        "------\n"
        "Write a focused intelligence brief in Markdown. Lead by directly "
        "answering the analysis intent above. Then include:\n"
        "1. **Headline** — one sentence on what's happening right now.\n"
        "2. **Direct answer to the intent** — the core deliverable, evidence-backed.\n"
        "3. **Dominant themes & narratives** — what people keep talking about.\n"
        "4. **Sentiment & perception** — mood and how key people/brands are seen.\n"
        "5. **Notable / highest-signal posts** — cite post numbers and quote phrases.\n"
        "6. **Emerging / watch-list** — anything early that may grow next cycle.\n"
        "Keep it tight and specific. Cite post numbers. Do not invent data."
    )


def _batch_prompt(subreddit: str, intent: str, body: str, i: int, n: int) -> str:
    return (
        f"Subreddit: r/{subreddit} — batch {i} of {n}.\n\n"
        f"ANALYSIS INTENT:\n\"\"\"\n{intent}\n\"\"\"\n\n"
        f"{body}\n\n------\n"
        "Extract the signal from THIS batch only: key themes, sentiment, named "
        "people/brands and how they're perceived, and the most notable posts "
        "(cite post numbers, quote short phrases). Be terse and factual — this "
        "is an intermediate note that will be merged with other batches."
    )


def _synthesis_prompt(subreddit: str, intent: str, notes: list[str]) -> str:
    joined = "\n\n".join(f"## Batch note {i}\n{n}" for i, n in enumerate(notes, 1))
    return (
        f"Subreddit: r/{subreddit}. You are merging per-batch analyst notes into "
        f"one final brief.\n\nANALYSIS INTENT:\n\"\"\"\n{intent}\n\"\"\"\n\n"
        f"{joined}\n\n------\n"
        "Produce the final Markdown intelligence brief with the sections: "
        "Headline, Direct answer to the intent, Dominant themes & narratives, "
        "Sentiment & perception, Notable posts, Emerging / watch-list. "
        "Deduplicate across batches and keep it specific."
    )


def _generate(client: genai.Client, contents: list, max_tokens: int):
    """Call Gemini, degrading gracefully if the SDK rejects advanced config."""
    base = dict(
        system_instruction=SYSTEM_INSTRUCTION,
        temperature=1.0,
        max_output_tokens=max_tokens,
    )

    # Most-featured first; each fallback drops one optional field.
    full = dict(base)
    try:
        full["thinking_config"] = types.ThinkingConfig(
            thinking_level=config.GEMINI_THINKING_LEVEL
        )
    except Exception:
        pass
    if config.GEMINI_MEDIA_RESOLUTION:
        full["media_resolution"] = config.GEMINI_MEDIA_RESOLUTION

    no_media = {k: v for k, v in full.items() if k != "media_resolution"}
    variants = [full, no_media, base]

    last_err: Optional[Exception] = None
    for kwargs in variants:
        try:
            cfg = types.GenerateContentConfig(**kwargs)
        except Exception as exc:  # invalid field for this SDK version
            last_err = exc
            continue
        try:
            return client.models.generate_content(
                model=config.GEMINI_MODEL, contents=contents, config=cfg
            )
        except Exception as exc:
            last_err = exc
            continue
    raise RuntimeError(f"Gemini request failed: {last_err}")


def _usage(resp) -> dict:
    meta = getattr(resp, "usage_metadata", None)
    if not meta:
        return {}
    return {
        "input_tokens": getattr(meta, "prompt_token_count", None),
        "output_tokens": getattr(meta, "candidates_token_count", None),
        "thought_tokens": getattr(meta, "thoughts_token_count", None),
        "total_tokens": getattr(meta, "total_token_count", None),
    }


def _text(resp) -> str:
    try:
        return resp.text or "(empty response)"
    except Exception:
        return f"(could not read response text: {resp!r})"


def _contents(text: str, images: list[tuple[bytes, str]]) -> list:
    parts: list = [text]
    for data, mime in images:
        parts.append(types.Part.from_bytes(data=data, mime_type=mime))
    return parts


def analyze(subreddit: str, intent: str, posts: list[Post]) -> Analysis:
    client = _client()
    batches = _build_batches(posts)
    images_sent = sum(len(imgs) for _, imgs in batches)

    if len(batches) == 1:
        text_blocks, images = batches[0]
        prompt = _final_prompt(subreddit, intent, "\n\n".join(text_blocks))
        resp = _generate(
            client, _contents(prompt, images), config.GEMINI_MAX_OUTPUT_TOKENS
        )
        return Analysis(_text(resp), _usage(resp), batches=1, images_sent=images_sent)

    # Map-reduce for very large windows.
    notes: list[str] = []
    agg_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    for i, (text_blocks, images) in enumerate(batches, start=1):
        prompt = _batch_prompt(subreddit, intent, "\n\n".join(text_blocks), i, len(batches))
        resp = _generate(client, _contents(prompt, images), config.GEMINI_MAX_OUTPUT_TOKENS)
        notes.append(_text(resp))
        for k in agg_usage:
            agg_usage[k] += (_usage(resp).get(k) or 0)

    synth = _synthesis_prompt(subreddit, intent, notes)
    resp = _generate(client, [synth], config.GEMINI_MAX_OUTPUT_TOKENS)
    final_usage = _usage(resp)
    for k in agg_usage:
        agg_usage[k] += (final_usage.get(k) or 0)

    return Analysis(_text(resp), agg_usage, batches=len(batches), images_sent=images_sent)
