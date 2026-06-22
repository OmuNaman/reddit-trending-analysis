"""Scrape recent posts (+ top comments + images) from a subreddit.

Unlike the user-scraper inspiration, this targets a *subreddit* and only
returns posts created within the last `window_minutes`, which is exactly what
the 30-minute trending loop needs.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import praw
import requests
from prawcore.exceptions import (
    Forbidden,
    NotFound,
    RequestException,
    ResponseException,
    ServerError,
)

import config

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".gif")


@dataclass
class Comment:
    author: str
    score: int
    depth: int  # 0 = top-level, 1 = reply, 2 = reply-to-reply, ...
    body: str


@dataclass
class Post:
    id: str
    title: str
    author: str
    score: int
    upvote_ratio: float
    num_comments: int
    created_utc: float
    age_minutes: float
    flair: Optional[str]
    url: str
    permalink: str
    selftext: str
    comments: list[Comment] = field(default_factory=list)
    image_urls: list[str] = field(default_factory=list)
    # Downloaded image payloads ready for Gemini: list of (bytes, mime_type)
    images: list[tuple[bytes, str]] = field(default_factory=list)


def _retry(func: Callable, *args, retries: int = 5, backoff: int = 2, **kwargs):
    """Retry on transient rate-limit / server errors; bail fast on 403/404."""
    attempt = 0
    while attempt < retries:
        try:
            return func(*args, **kwargs)
        except (Forbidden, NotFound):
            return None
        except (RequestException, ServerError, ResponseException) as exc:
            attempt += 1
            wait = backoff ** attempt
            print(f"  [reddit] {exc}; retrying in {wait}s ({attempt}/{retries})")
            time.sleep(wait)
    print(f"  [reddit] gave up after {retries} attempts")
    return None


def get_reddit() -> praw.Reddit:
    return praw.Reddit(
        client_id=config.REDDIT_CLIENT_ID,
        client_secret=config.REDDIT_CLIENT_SECRET,
        user_agent=config.REDDIT_USER_AGENT,
        check_for_async=False,
    )


def _image_urls(submission) -> list[str]:
    """Best-effort extraction of image URLs from a submission."""
    urls: list[str] = []
    try:
        url = (submission.url or "").split("?")[0]
        if url.lower().endswith(IMAGE_EXTS):
            urls.append(submission.url)

        # Reddit galleries
        if getattr(submission, "is_gallery", False) and getattr(
            submission, "media_metadata", None
        ):
            for item in submission.media_metadata.values():
                source = item.get("s", {})
                candidate = source.get("u") or source.get("gif")
                if candidate:
                    urls.append(candidate.replace("&amp;", "&"))
    except Exception:
        pass
    # de-dup, cap per post
    seen, out = set(), []
    for u in urls:
        if u not in seen:
            seen.add(u)
            out.append(u)
    return out[:4]


def _download_image(url: str, session: requests.Session) -> Optional[tuple[bytes, str]]:
    try:
        resp = session.get(url, timeout=15)
        resp.raise_for_status()
        ctype = resp.headers.get("Content-Type", "").split(";")[0].strip().lower()
        if not ctype.startswith("image/"):
            return None
        data = resp.content
        if not data or len(data) > config.MAX_IMAGE_BYTES:
            return None
        return data, ctype
    except Exception:
        return None


def _clean_body(comment) -> Optional[str]:
    # Skip bot/mod boilerplate that adds noise but no community signal.
    author = str(getattr(comment, "author", "") or "")
    if author.lower() == "automoderator" or getattr(comment, "stickied", False):
        return None
    body = (getattr(comment, "body", "") or "").strip()
    if not body or body in ("[deleted]", "[removed]"):
        return None
    return body[: config.MAX_COMMENT_CHARS]


def _collect_replies(comment, depth: int, max_depth: int,
                     branch_budget: list[int], out: list["Comment"], cap: int) -> None:
    """Depth-first walk of a comment's replies, bounded by depth + per-thread budget."""
    if depth > max_depth:
        return
    for reply in getattr(comment, "replies", []) or []:
        if branch_budget[0] <= 0 or len(out) >= cap:
            return
        body = _clean_body(reply)
        if body is not None:
            out.append(
                Comment(
                    author=str(reply.author) if reply.author else "[deleted]",
                    score=int(getattr(reply, "score", 0) or 0),
                    depth=depth,
                    body=body,
                )
            )
            branch_budget[0] -= 1
        _collect_replies(reply, depth + 1, max_depth, branch_budget, out, cap)


def _extract_comments(
    submission,
    max_comments: int,
    max_depth: int,
    replies_per_thread: int,
    sort: str,
    replace_more: int,
) -> list["Comment"]:
    """Capture a post's comment thread: top-level comments + nested replies.

    `max_comments`      hard cap on total comments captured for the post
    `max_depth`         how deep into reply chains to descend (0 = top-level only)
    `replies_per_thread` cap on descendants captured under each top-level comment
                         (keeps breadth so one viral thread can't eat the budget)
    `sort`              "top" | "best" | "new" | "controversial"
    `replace_more`      how many "load more comments" stubs to expand (0 = none)
    """
    if max_comments <= 0:
        return []
    out: list["Comment"] = []
    try:
        submission.comment_sort = sort
        submission.comments.replace_more(limit=replace_more)
        for top in submission.comments:
            if len(out) >= max_comments:
                break
            body = _clean_body(top)
            if body is None:
                continue
            out.append(
                Comment(
                    author=str(top.author) if top.author else "[deleted]",
                    score=int(getattr(top, "score", 0) or 0),
                    depth=0,
                    body=body,
                )
            )
            if max_depth >= 1 and replies_per_thread > 0:
                _collect_replies(top, 1, max_depth, [replies_per_thread], out, max_comments)
    except Exception:
        pass
    return out[:max_comments]


def scrape_recent(
    subreddit_name: str,
    window_minutes: int,
    limit: int = config.DEFAULT_POST_LIMIT,
    comments_per_post: int = config.DEFAULT_COMMENTS_PER_POST,
    comment_depth: int = config.DEFAULT_COMMENT_DEPTH,
    replies_per_thread: int = config.DEFAULT_REPLIES_PER_THREAD,
    comment_sort: str = config.DEFAULT_COMMENT_SORT,
    replace_more: int = config.DEFAULT_COMMENT_REPLACE_MORE,
    fetch_images: bool = True,
    seen_ids: Optional[set[str]] = None,
    on_post: Optional[Callable[[Post], None]] = None,
) -> list[Post]:
    """Return new posts from `subreddit_name` created in the last window.

    `seen_ids` lets the caller skip posts already analysed in earlier cycles.
    `on_post` is an optional progress callback fired per scraped post.
    """
    reddit = get_reddit()
    subreddit = reddit.subreddit(subreddit_name)
    cutoff = time.time() - window_minutes * 60
    seen_ids = seen_ids or set()

    session = requests.Session()
    session.headers["User-Agent"] = config.REDDIT_USER_AGENT

    listing = _retry(lambda: list(subreddit.new(limit=limit)))
    if listing is None:
        raise RuntimeError(
            f"Could not fetch r/{subreddit_name} "
            "(private, banned, misspelled, or bad credentials?)"
        )

    posts: list[Post] = []
    images_used = 0

    for submission in listing:
        # Stickied posts ignore chronology — skip without stopping the scan.
        if getattr(submission, "stickied", False):
            continue
        # `.new()` is reverse-chronological, so the first too-old post ends it.
        if submission.created_utc < cutoff:
            break
        if submission.id in seen_ids:
            continue

        post = Post(
            id=submission.id,
            title=submission.title or "",
            author=str(submission.author) if submission.author else "[deleted]",
            score=int(submission.score or 0),
            upvote_ratio=float(getattr(submission, "upvote_ratio", 0.0) or 0.0),
            num_comments=int(submission.num_comments or 0),
            created_utc=float(submission.created_utc),
            age_minutes=(time.time() - float(submission.created_utc)) / 60.0,
            flair=getattr(submission, "link_flair_text", None),
            url=submission.url or "",
            permalink=submission.permalink or "",
            selftext=(submission.selftext or "")[: config.MAX_SELFTEXT_CHARS],
        )

        post.comments = _extract_comments(
            submission,
            max_comments=comments_per_post,
            max_depth=comment_depth,
            replies_per_thread=replies_per_thread,
            sort=comment_sort,
            replace_more=replace_more,
        )

        if fetch_images and images_used < config.MAX_IMAGES_PER_RUN:
            post.image_urls = _image_urls(submission)
            for img_url in post.image_urls:
                if images_used >= config.MAX_IMAGES_PER_RUN:
                    break
                downloaded = _download_image(img_url, session)
                if downloaded:
                    post.images.append(downloaded)
                    images_used += 1

        posts.append(post)
        if on_post:
            on_post(post)

    return posts
