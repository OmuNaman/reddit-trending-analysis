# Reddit Trending Analysis

A terminal app that watches a subreddit and, **every 30 minutes**, scrapes the
posts created in the last window (titles, bodies, top comments, and images),
sends them to **Gemini 3.1 Pro** (1M-token context, multimodal) with *your
intent*, and prints + saves an intent-driven intelligence brief.

> Example intent for `r/jeeneetards`: *"What's the PW (Physics Wallah) fame here?
> How are students perceiving it?"* — the model reads the posts **and the meme
> images** and tells you the mood, narratives, and how PW is being perceived.

## Features

- 🔁 **30-min loop** (configurable) — scrapes only posts newer than the window.
- 🧠 **Gemini 3.1 Pro** with intent-driven prompting, tuned for community analysis.
- 🖼 **Multimodal** — downloads post images/memes and sends them as native parts.
- 💬 **Full comment threads** — each post is sent *with its reply tree* (nested,
  depth-aware, author + score), since the real sentiment lives in the comments.
  AutoModerator/stickied boilerplate is filtered out.
- 📦 **Batching / map-reduce** — packs into the 1M window; falls back to per-batch
  analysis + synthesis for huge windows.
- 🗂 **De-dup state** — never re-analyses the same post across cycles.
- 💾 Saves Markdown + JSON reports under `output/<subreddit>/`.
- 🎨 Clean terminal UI via `rich`.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # then fill in your keys (your .env already has them)
```

Reddit keys: create a **script** app at https://www.reddit.com/prefs/apps
Gemini key: https://aistudio.google.com/apikey

## Usage

```bash
# Continuous: scan r/jeeneetards every 30 min (uses intents/jeeneetards.txt)
python main.py jeeneetards

# One-off run with an inline intent
python main.py jeeneetards --once \
  --intent "What's the PW fame here? How is Physics Wallah perceived?"

# Tune it
python main.py jeeneetards --interval 30 --window 30 --comments 10
python main.py jeeneetards --once --no-images        # text-only, cheaper
python main.py jeeneetards --intent-file my_intent.txt
```

### Where the intent comes from (priority order)

1. `--intent "..."`
2. `--intent-file path.txt`
3. `intents/<subreddit>.txt` (e.g. [intents/jeeneetards.txt](intents/jeeneetards.txt))
4. a sensible default

## CLI flags

| Flag | Default | Meaning |
|---|---|---|
| `subreddit` | — | Subreddit name (without `r/`) |
| `--intent` / `--intent-file` | auto | What you want to understand |
| `--interval` | 30 | Minutes between scans |
| `--window` | = interval | Minutes of history per scan |
| `--limit` | 200 | Max posts pulled from `/new` before time-filtering |
| `--comments` | 25 | Max comments per post incl. nested replies (0 to skip) |
| `--comment-depth` | 4 | How deep into reply chains (0 = top-level only) |
| `--replies-per-thread` | 8 | Cap on replies under each top-level comment |
| `--comment-sort` | top | `top`/`best`/`new`/`controversial`/`old`/`qa` |
| `--expand-more` | 0 | Expand N "load more comments" stubs (costs API calls) |
| `--no-images` | off | Skip image download/sending |
| `--once` | off | Single run then exit |

## Config (`.env`)

All knobs in [.env.example](.env.example): model, `GEMINI_THINKING_LEVEL`
(`low`/`medium`/`high`), `GEMINI_MEDIA_RESOLUTION`, batching/image budgets, etc.

## Project layout

```
config.py            settings + intent resolution
reddit_scraper.py    subreddit recent-window scrape (posts + comments + images)
gemini_analyzer.py   batching + multimodal Gemini calls
main.py              CLI, 30-min scheduler loop, terminal UI, report saving
intents/             per-subreddit intent files
output/              generated reports (md + json)
```

## Notes

- Run it as a long-lived process (terminal/`tmux`/Task Scheduler). For a true
  cron-style daemon you can also wrap `python main.py <sub> --once` in your OS
  scheduler every 30 min instead of the built-in loop.
- Costs scale with posts × comments × images. Use `--no-images`, lower
  `--comments`, or `GEMINI_THINKING_LEVEL=low` to economise.
