"""Export a Claude Code session log to a clean, standalone JSONL transcript.

Usage:
    python tools/export_transcript.py SESSION.jsonl OUT.jsonl [--redact TEXT ...]

Output: line 1 is a header {"kind": "header", ...} describing the schema; then one record per
event in conversation order:
    {"seq", "timestamp", "role": "user"|"assistant", "kind": ..., ...}
kinds:
    "user_message"      text typed by the user (meta=true: harness-injected text such as
                        reminders, hook feedback, task notifications, the compaction summary)
    "assistant_message" assistant text shown to the user
    "tool_use"          {"tool", "tool_use_id", "input"}
    "tool_result"       {"tool_use_id", "tool", "is_error", "output"}  (images -> placeholders)
Dropped: thinking blocks, internal bookkeeping records (queue, routing, cost, attachments,
data-flow, stop-hook summaries), model identifiers and request metadata.  Each TEXT passed to
--redact is replaced by "[redacted]" everywhere.
"""

from __future__ import annotations

import argparse
import json


def _scrub(obj, red):
    if isinstance(obj, str):
        for r in red:
            obj = obj.replace(r, "[redacted]")
        return obj
    if isinstance(obj, list):
        return [_scrub(x, red) for x in obj]
    if isinstance(obj, dict):
        return {k: _scrub(v, red) for k, v in obj.items()}
    return obj


def _result_text(content) -> str:
    if isinstance(content, str):
        return content
    parts = []
    for b in content or []:
        t = b.get("type")
        if t == "text":
            parts.append(b["text"])
        elif t == "image":
            src = b.get("source", {})
            n = len(src.get("data", "")) * 3 // 4
            parts.append(f"[image omitted: {src.get('media_type', 'image')}, ~{n:,} bytes]")
        else:
            parts.append(f"[{t} omitted]")
    return "\n".join(parts)


def export(src: str, dst: str, redact: list[str]) -> dict:
    tool_names: dict[str, str] = {}
    out, session, branch, first_ts, last_ts = [], None, None, None, None
    for line in open(src, encoding="utf-8"):
        d = json.loads(line)
        if d.get("type") not in ("user", "assistant") or d.get("isSidechain"):
            continue
        session = session or d.get("sessionId")
        branch = d.get("gitBranch") or branch
        ts = d.get("timestamp")
        first_ts = first_ts or ts
        last_ts = ts or last_ts
        role = d["type"]
        c = d["message"]["content"]
        blocks = [{"type": "text", "text": c}] if isinstance(c, str) else c
        meta = bool(d.get("isMeta") or d.get("isCompactSummary"))
        for b in blocks:
            t = b.get("type")
            rec = {"timestamp": ts, "role": role}
            if t == "text":
                text = b["text"]
                if role == "user":
                    is_meta = meta or text.lstrip().startswith(("<system-reminder>",
                                                                 "<task-notification>",
                                                                 "<local-command", "<command-"))
                    rec.update(kind="user_message", meta=is_meta, text=text)
                    if d.get("isCompactSummary"):
                        rec["compaction_summary"] = True
                else:
                    if not text.strip():
                        continue
                    rec.update(kind="assistant_message", text=text)
            elif t == "tool_use":
                tool_names[b["id"]] = b["name"]
                rec.update(kind="tool_use", tool=b["name"], tool_use_id=b["id"], input=b["input"])
            elif t == "tool_result":
                rec.update(kind="tool_result", tool_use_id=b["tool_use_id"],
                           tool=tool_names.get(b["tool_use_id"]), is_error=bool(b.get("is_error")),
                           output=_result_text(b.get("content")))
            else:                                   # thinking, redacted_thinking, ...
                continue
            out.append(rec)
    header = {
        "kind": "header", "format": "claude-code-transcript/v1", "session_id": session,
        "git_branch": branch, "started": first_ts, "ended": last_ts, "n_records": len(out),
        "schema": {
            "user_message": ["seq", "timestamp", "role", "meta", "text"],
            "assistant_message": ["seq", "timestamp", "role", "text"],
            "tool_use": ["seq", "timestamp", "role", "tool", "tool_use_id", "input"],
            "tool_result": ["seq", "timestamp", "role", "tool_use_id", "tool", "is_error", "output"],
        },
        "notes": "thinking blocks, images, model identifiers and internal bookkeeping removed; "
                 "meta=true marks harness-injected user-role text",
    }
    with open(dst, "w", encoding="utf-8") as f:
        f.write(json.dumps(_scrub(header, redact), ensure_ascii=False) + "\n")
        for i, rec in enumerate(out):
            f.write(json.dumps(_scrub({"seq": i, **rec}, redact), ensure_ascii=False) + "\n")
    return header


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--redact", nargs="*", default=[])
    a = ap.parse_args(argv)
    h = export(a.src, a.dst, a.redact)
    print(json.dumps({k: h[k] for k in ("session_id", "started", "ended", "n_records")}))


if __name__ == "__main__":
    main()
