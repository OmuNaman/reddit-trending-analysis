"""Reddit Trending Analysis — terminal app.

Give it a subreddit and an intent; every N minutes it scrapes the posts created
in the last window, sends them (text + images) to Gemini 3.1 Pro, prints an
intent-driven brief in the terminal, and saves it to ./output.

Examples
--------
  python main.py jeeneetards
  python main.py jeeneetards --intent "What's the PW fame here? How is PW (Physics Wallah) perceived?"
  python main.py jeeneetards --once
  python main.py jeeneetards --interval 30 --window 30 --comments 10
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone

# Reddit content is full of Hindi/emoji; the legacy Windows console is cp1252.
# Force UTF-8 so titles/comments don't crash the terminal output.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

import config
import gemini_analyzer
import reddit_scraper

console = Console()


# --------------------------------------------------------------------------- #
# State (so we don't re-analyse the same posts across overlapping cycles)
# --------------------------------------------------------------------------- #
def _state_path(subreddit: str):
    return config.STATE_DIR / f"{subreddit.lower()}.json"


def load_seen(subreddit: str) -> set[str]:
    path = _state_path(subreddit)
    if path.exists():
        try:
            return set(json.loads(path.read_text(encoding="utf-8")).get("seen_ids", []))
        except Exception:
            return set()
    return set()


def save_seen(subreddit: str, seen: set[str]) -> None:
    config.STATE_DIR.mkdir(parents=True, exist_ok=True)
    # Keep the file bounded; recent ids are all that matter for de-duping.
    trimmed = list(seen)[-5000:]
    _state_path(subreddit).write_text(
        json.dumps({"seen_ids": trimmed}, indent=2), encoding="utf-8"
    )


# --------------------------------------------------------------------------- #
# Output rendering / saving
# --------------------------------------------------------------------------- #
def render_post_table(posts: list[reddit_scraper.Post]) -> Table:
    table = Table(title=f"Scraped {len(posts)} new post(s)", header_style="bold cyan")
    table.add_column("#", justify="right", style="dim")
    table.add_column("Title", overflow="fold", max_width=60)
    table.add_column("Score", justify="right")
    table.add_column("Cmts", justify="right", header_style="bold cyan")
    table.add_column("Age", justify="right")
    table.add_column("Img", justify="center")
    for i, p in enumerate(posts, 1):
        table.add_row(
            str(i),
            p.title,
            str(p.score),
            f"{len(p.comments)}/{p.num_comments}",  # captured / total
            f"{p.age_minutes:.0f}m",
            "🖼" if p.images else "",
        )
    return table


def save_report(subreddit: str, intent: str, analysis: gemini_analyzer.Analysis,
                posts: list[reddit_scraper.Post], stamp: datetime) -> tuple[str, str]:
    out_dir = config.OUTPUT_DIR / subreddit.lower()
    out_dir.mkdir(parents=True, exist_ok=True)
    base = stamp.strftime("%Y%m%d_%H%M%S")

    md_path = out_dir / f"{base}.md"
    header = (
        f"# r/{subreddit} — trending brief\n\n"
        f"*Generated {stamp.isoformat()} · {len(posts)} posts · "
        f"{analysis.images_sent} images · {analysis.batches} batch(es) · "
        f"model {config.GEMINI_MODEL}*\n\n"
        f"**Intent:** {intent}\n\n---\n\n"
    )
    md_path.write_text(header + analysis.report, encoding="utf-8")

    json_path = out_dir / f"{base}.json"
    json_path.write_text(
        json.dumps(
            {
                "subreddit": subreddit,
                "generated_at": stamp.isoformat(),
                "intent": intent,
                "model": config.GEMINI_MODEL,
                "usage": analysis.usage,
                "images_sent": analysis.images_sent,
                "batches": analysis.batches,
                "posts": [
                    {
                        "id": p.id,
                        "title": p.title,
                        "author": p.author,
                        "score": p.score,
                        "num_comments": p.num_comments,
                        "comments_captured": len(p.comments),
                        "permalink": f"https://www.reddit.com{p.permalink}",
                        "age_minutes": round(p.age_minutes, 1),
                        "comments": [
                            {
                                "author": c.author,
                                "score": c.score,
                                "depth": c.depth,
                                "body": c.body,
                            }
                            for c in p.comments
                        ],
                    }
                    for p in posts
                ],
                "report": analysis.report,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return str(md_path), str(json_path)


# --------------------------------------------------------------------------- #
# One scan cycle
# --------------------------------------------------------------------------- #
def run_cycle(args, intent: str, seen: set[str]) -> None:
    stamp = datetime.now(timezone.utc)
    console.rule(f"[bold]r/{args.subreddit}[/] · {stamp.strftime('%Y-%m-%d %H:%M:%S UTC')}")

    with console.status(f"Scraping last {args.window} min of r/{args.subreddit}…"):
        posts = reddit_scraper.scrape_recent(
            args.subreddit,
            window_minutes=args.window,
            limit=args.limit,
            comments_per_post=args.comments,
            comment_depth=args.comment_depth,
            replies_per_thread=args.replies_per_thread,
            comment_sort=args.comment_sort,
            replace_more=args.expand_more,
            fetch_images=not args.no_images,
            seen_ids=seen,
        )

    if not posts:
        console.print(
            f"[yellow]No new posts in the last {args.window} minutes. "
            "Skipping Gemini call.[/]"
        )
        return

    console.print(render_post_table(posts))

    with console.status(f"Analysing with {config.GEMINI_MODEL}…"):
        analysis = gemini_analyzer.analyze(args.subreddit, intent, posts)

    console.print(
        Panel(
            Markdown(analysis.report),
            title=f"📊 r/{args.subreddit} trending brief",
            border_style="green",
        )
    )

    md_path, json_path = save_report(args.subreddit, intent, analysis, posts, stamp)
    u = analysis.usage
    console.print(
        f"[dim]tokens in/out/total: "
        f"{u.get('input_tokens')}/{u.get('output_tokens')}/{u.get('total_tokens')} · "
        f"images: {analysis.images_sent} · batches: {analysis.batches}[/]"
    )
    console.print(f"[dim]saved → {md_path}[/]")

    for p in posts:
        seen.add(p.id)
    save_seen(args.subreddit, seen)


def sleep_until_next(minutes: int) -> None:
    next_run = time.time() + minutes * 60
    next_dt = datetime.fromtimestamp(next_run).strftime("%H:%M:%S")
    console.print(f"[dim]Next scan at ~{next_dt} (in {minutes} min). Ctrl+C to stop.[/]\n")
    time.sleep(minutes * 60)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scrape a subreddit every N minutes and analyse it with Gemini 3.1 Pro.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("subreddit", help="Subreddit name (without r/), e.g. jeeneetards")
    parser.add_argument("--intent", help="What you want to understand about the subreddit.")
    parser.add_argument("--intent-file", help="Path to a file containing the intent.")
    parser.add_argument("--interval", type=int, default=config.DEFAULT_INTERVAL_MINUTES,
                        help="Minutes between scans (default %(default)s).")
    parser.add_argument("--window", type=int, default=None,
                        help="Minutes of history to scrape per scan (default = interval).")
    parser.add_argument("--limit", type=int, default=config.DEFAULT_POST_LIMIT,
                        help="Max posts to pull from /new before time-filtering.")
    parser.add_argument("--comments", type=int, default=config.DEFAULT_COMMENTS_PER_POST,
                        help="Max comments captured per post incl. replies (0 to skip).")
    parser.add_argument("--comment-depth", type=int, default=config.DEFAULT_COMMENT_DEPTH,
                        help="How deep into reply chains to descend (0 = top-level only).")
    parser.add_argument("--replies-per-thread", type=int, default=config.DEFAULT_REPLIES_PER_THREAD,
                        help="Cap on replies captured under each top-level comment.")
    parser.add_argument("--comment-sort", default=config.DEFAULT_COMMENT_SORT,
                        choices=["top", "best", "new", "controversial", "old", "qa"],
                        help="How to sort a post's comments before capturing.")
    parser.add_argument("--expand-more", type=int, default=config.DEFAULT_COMMENT_REPLACE_MORE,
                        help="Expand N 'load more comments' stubs (0 = none; costs API calls).")
    parser.add_argument("--no-images", action="store_true", help="Skip downloading/sending images.")
    parser.add_argument("--once", action="store_true", help="Run a single scan and exit.")
    args = parser.parse_args(argv)
    if args.window is None:
        args.window = args.interval
    args.subreddit = args.subreddit.lstrip("r/").strip("/")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)

    missing = config.validate()
    if missing:
        console.print(f"[red]Missing required env vars: {', '.join(missing)}[/]")
        console.print("Set them in your .env (see .env.example).")
        return 1

    intent = config.load_intent(args.subreddit, args.intent, args.intent_file)

    console.print(
        Panel(
            f"[bold]Subreddit:[/] r/{args.subreddit}\n"
            f"[bold]Intent:[/] {intent}\n"
            f"[bold]Interval:[/] {args.interval} min   "
            f"[bold]Window:[/] {args.window} min   "
            f"[bold]Mode:[/] {'single run' if args.once else 'continuous loop'}\n"
            f"[bold]Model:[/] {config.GEMINI_MODEL}",
            title="Reddit Trending Analysis",
            border_style="cyan",
        )
    )

    seen = load_seen(args.subreddit)

    try:
        while True:
            try:
                run_cycle(args, intent, seen)
            except RuntimeError as exc:
                console.print(f"[red]{exc}[/]")
                if args.once:
                    return 1
            except Exception as exc:  # keep the loop alive across transient failures
                console.print(f"[red]Cycle error:[/] {exc}")
                if args.once:
                    return 1
            if args.once:
                break
            sleep_until_next(args.interval)
    except KeyboardInterrupt:
        console.print("\n[yellow]Stopped.[/]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
