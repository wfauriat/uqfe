# transcript tool

Turns Claude Code session logs into a **self-contained, appendable HTML transcript** (user / assistant turns, timestamps, foldable
tool calls, search, local-time toggle). Standard library only (Python ≥ 3.9).

```bash
# ingest + render in one go (run from the repo root)
python3 tools/transcript/transcript.py sync --thread main --label "Main session (human + assistant)" \
        --title "My transcript"                      # -> transcripts/local/transcript.html
python3 tools/transcript/transcript.py stats
```

## How appending works

* Source = the session JSONL Claude Code writes (`~/.claude/projects/<project>/<session>.jsonl`, auto-discovered; or pass `--source FILE`).
* `ingest` normalises it into a **store** (`<store-dir>/<thread>.jsonl`, first line = header) and merges by event id: idempotent, only new events are added.
* `render` builds the HTML from all stores. The HTML **embeds its own sanitised data** (zlib + base64), so the file itself is a portable archive:
  `--source old_transcript.html` recovers it, even after the container that produced it is gone. Resumed sessions (new session id) just add a new
  *segment* to the same thread.

## Cloud vs local CLI logs

Both write the same record family; the tool ignores record types it does not know. Differences handled: the local CLI logs some slash commands
(`/usage`, `/context`, ...) as `system`/`local_command` records (rendered as *Slash command* turns; their output is kept only when it is plain text,
ANSI terminal renderings are dropped). Recovering a store from an HTML into an empty store keeps the thread header (label, session ids).
To append a local session to a transcript produced in the cloud:

```bash
python3 tools/transcript/transcript.py ingest --thread main --source transcripts/local/transcript.html   # once: recover the store
python3 tools/transcript/transcript.py ingest --thread main                                              # local session JSONL (auto)
python3 tools/transcript/transcript.py render --title "..."                                              # local + shared stores
```

## What is kept / dropped (sanitising)

Dropped: system reminders and injected context, images (placeholder with size), thinking text. Clipped: long tool output (head + tail), long string
fields of tool inputs. Redacted: e-mail addresses, shell-prompt `user@host`, common token formats. Slash commands and mid-turn (queued) messages are kept
and labelled.

## Who is the "user"? (orchestrated sessions)

Every thread header says who the *user* is. In a child session driven by another Claude session, start it with
`--default-user orchestrator --orchestrator <parent-session-id>`: its "user" turns are rendered as **Orchestrator (Claude session)**, not as the human,
unless a record explicitly carries `origin.kind == "human"`. Orchestration calls (`create_session`, `send_message`) are shown as highlighted blocks in the
parent thread with the full message text.

## Privacy and git

* `transcripts/local/` is **git-ignored** (the main human thread contains the user's pastes: user/host names, paths).
* `transcripts/shared/` is meant to be committed (child-session threads, project work only). The repo may be public: never put personal data there.

## Full project transcript (all platforms, chronological): `assemble.py`

```bash
python3 tools/transcript/assemble.py --out transcripts/local/full_transcript.html   # read-only on every source
```
Merges, in time order, the stores (`transcripts/local`, `transcripts/shared`), the local Claude Code logs not yet in a store,
the Claude Code sub-agent logs (`<sid>/subagents/agent-*.jsonl`, linked to the parent `Agent` call via `.meta.json`), and the
Gemini Antigravity CLI conversations (`~/.gemini/antigravity-cli/conversations/<id>.db`, protobuf steps decoded schemalessly;
thought summaries dropped). Child sessions (orchestrated cloud workers, sub-agents) are folded in at the call that spawned them;
gaps between sessions list the git commits made in between. The page has a **"my prompts only"** toggle (click a prompt to jump back
to it in the full view), per-turn folding of assistant turns, search and local time. The session catalogue (which sources, labels,
parent/child links) is `SESSIONS` at the top of the script, or a JSON file passed with `--sessions`: add a new session there.
The output contains the human threads: keep it in `transcripts/local/` (git-ignored).

## Child-session protocol (what a spawned session must do)

```bash
python3 tools/transcript/transcript.py ingest --thread uq-wrapper --store-dir transcripts/shared \
        --label "UQ library session" --default-user orchestrator --orchestrator <PARENT_SESSION_ID> \
        --assistant-label "Assistant (UQ session)" --note "Built from docs/specs/UQ_WRAPPER_SPEC.md"
git add transcripts/shared && git commit -m "transcript: uq-wrapper" && git pull --no-rebase && git push
```
Run it at every gate (and at the end). The parent then renders everything with `render` (stores in `transcripts/local` + `transcripts/shared`).
