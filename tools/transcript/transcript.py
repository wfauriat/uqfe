#!/usr/bin/env python3
"""transcript.py - turn Claude Code session logs into a browsable, appendable, self-contained HTML transcript.

    transcript.py ingest --thread main [--source auto|FILE.jsonl|FILE.html] [--store-dir DIR] [options]
    transcript.py render [--store-dir DIR ...] [--out FILE.html]
    transcript.py sync   (ingest + render)
    transcript.py stats

Design
------
* Source of truth = the session JSONL that Claude Code writes (``~/.claude/projects/<project>/<session>.jsonl``).
* ``ingest`` normalises it into a **store** (one JSONL per *thread*, first line = header) and merges by event id, so it is
  idempotent and appendable: run it again later and only new events are added. Sessions that are resumed or replaced
  (new container, new session id) just contribute more events to the same thread.
* The store is **sanitised**: system reminders/context dropped, images replaced by a placeholder, thinking text (empty anyway) dropped,
  long tool output clipped, e-mails / shell-prompt user@host / common tokens redacted.
* ``render`` produces one self-contained HTML file (inline CSS/JS) and **embeds the sanitised data** (zlib+base64), so an old HTML
  can be fed back as ``--source old.html`` to recover the store (appending works without git or a surviving container).
* Who said what: every thread header says who the *user* is. In an orchestrated child session the "user" turns are messages from the
  orchestrating Claude session, not from a human (unless a record carries ``origin.kind == "human"``). Labels are explicit in the output.
* Python >= 3.9, standard library only.
"""
import argparse, base64, datetime as dt, glob, html, json, os, re, sys, zlib

SCHEMA = 1
DEFAULT_STORE = os.path.join("transcripts", "local")
MAX_RESULT = (3500, 1500)      # head/tail chars kept for a tool result
MAX_INPUT_FIELD = (3000, 800)  # head/tail chars kept for one long string field of a tool call

# ----------------------------------------------------------------------------- sanitising
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
EMAIL_ALLOW = {"noreply@anthropic.com", "git@github.com"}
PROMPT = re.compile(r"\b[A-Za-z][\w.-]*@[A-Za-z0-9][\w-]*(?=:[~/])")
TOKENS = [re.compile(p) for p in (r"gh[pousr]_[A-Za-z0-9]{20,}", r"sk-ant-[A-Za-z0-9_-]{20,}", r"AKIA[0-9A-Z]{16}",
                                   r"(?i)bearer\s+[A-Za-z0-9._~+/=-]{20,}", r"xox[baprs]-[A-Za-z0-9-]{10,}")]
SYSREM = re.compile(r"<system-reminder>.*?</system-reminder>", re.S)
CAVEAT = re.compile(r"<local-command-caveat>.*?</local-command-caveat>", re.S)


def redact(s):
    if not s:
        return s
    s = EMAIL.sub(lambda m: m.group(0) if m.group(0).lower() in EMAIL_ALLOW else "[email]", s)
    s = PROMPT.sub("user@host", s)
    for t in TOKENS:
        s = t.sub("[token]", s)
    return s


def clip(s, ht=MAX_RESULT):
    h, t = ht
    if len(s) <= h + t + 200:
        return s
    return s[:h] + f"\n… [{len(s) - h - t:,} characters omitted] …\n" + s[-t:]


def clean_text(s):
    s = SYSREM.sub("", s)
    s = CAVEAT.sub("", s)
    return redact(s).strip()


# fields carrying what one session says to another: kept in full (redacted only), never clipped
FULL_FIELDS = {"prompt", "message", "append_system_prompt"}
FULL_TOOLS = ("mcp__claude-code-remote__create_session", "mcp__claude-code-remote__send_message", "Agent", "SendMessage")


def clean_obj(o, full_keys=()):
    if isinstance(o, str):
        return redact(o)
    if isinstance(o, list):
        return [clean_obj(x) for x in o]
    if isinstance(o, dict):
        return {k: (redact(v) if k in full_keys and isinstance(v, str) else
                    redact(clip(v, MAX_INPUT_FIELD)) if isinstance(v, str) else clean_obj(v)) for k, v in o.items()}
    return o


# ----------------------------------------------------------------------------- normalising
def parse_ts(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")) if s else None


def flat_result(content):
    """tool_result content -> (text, n_images, bytes)."""
    if isinstance(content, str):
        return content, 0, len(content)
    parts, imgs, nbytes = [], 0, 0
    for b in content or []:
        if b.get("type") == "text":
            parts.append(b.get("text", "")); nbytes += len(b.get("text", ""))
        elif b.get("type") == "image":
            imgs += 1; nbytes += len(json.dumps(b))
        else:
            parts.append(f"[{b.get('type')} block]")
    return "\n".join(parts), imgs, nbytes


def provenance(r, att=None):
    """Evidence of who produced a user record (kept in the store so labelling can be audited / re-derived)."""
    o = (att or {}).get("origin") if att else r.get("origin")
    src = {"origin_kind": (o or {}).get("kind"), "turn_origin": r.get("turnOrigin"), "client": r.get("clientPlatform")}
    return {k: v for k, v in src.items() if v}


def classify(src, default):
    """human if there is human evidence; non-human evidence -> orchestrator (in orchestrated threads); else the thread default."""
    if src.get("origin_kind") == "human" or src.get("turn_origin") == "human":
        return "human"
    if src:
        return "orchestrator" if default == "orchestrator" else "other"
    return default


def normalise(records, header):
    """Session records -> list of normalised events (ids are stable, so merging is idempotent)."""
    removed = {r.get("commandUuid"): r.get("timestamp") for r in records
               if r.get("type") == "queue-operation" and r.get("operation") == "remove"}
    default_user = header.get("default_user", "human")
    ev = []

    def add(r, i, **kw):
        ev.append(dict(id=f"{r.get('uuid') or r.get('sessionId')}:{i}", sid=r.get("sessionId"), ts=r.get("timestamp"), **kw))

    for r in records:
        t = r.get("type")
        if r.get("isSidechain"):
            continue
        if t == "assistant":
            msg = r.get("message") or {}
            for i, b in enumerate(msg.get("content") or []):
                bt = b.get("type")
                if bt == "text" and b.get("text", "").strip():
                    add(r, i, k="text", text=clean_text(b["text"]))
                elif bt == "tool_use":
                    add(r, i, k="call", tid=b.get("id"), name=b.get("name"),
                        input=clean_obj(b.get("input") or {}, FULL_FIELDS if b.get("name") in FULL_TOOLS else ()))
                elif bt == "thinking" and r.get("thinkingDurationMs"):
                    add(r, i, k="thinking", ms=r["thinkingDurationMs"])
        elif t == "user":
            msg = r.get("message") or {}
            c = msg.get("content")
            blocks = c if isinstance(c, list) else [{"type": "text", "text": c or ""}]
            for i, b in enumerate(blocks):
                if b.get("type") == "tool_result":
                    text, imgs, nbytes = flat_result(b.get("content"))
                    add(r, i, k="result", tid=b.get("tool_use_id"), text=redact(clip(SYSREM.sub("", text).strip())),
                        err=bool(b.get("is_error")), images=imgs, bytes=nbytes)
                elif b.get("type") == "text":
                    text = b.get("text", "")
                    if r.get("isMeta"):
                        if text.startswith("<local-command-caveat>"):
                            continue
                        first = clean_text(text).splitlines()[0] if clean_text(text) else "meta"
                        add(r, i, k="note", title="Injected context", text=first[:200])
                        continue
                    m = re.search(r"<command-name>(.*?)</command-name>", text, re.S)
                    if m:
                        args = re.search(r"<command-args>(.*?)</command-args>", text, re.S)
                        add(r, i, k="user", who="command", text=f"{m.group(1).strip()} {(args.group(1).strip() if args else '')}".strip())
                        continue
                    if text.lstrip().startswith("<local-command-stdout>"):
                        out = re.sub(r"</?local-command-stdout>", "", text).strip()
                        add(r, i, k="note", title="Command output", text=redact(out)[:500])
                        continue
                    src = provenance(r)
                    who = classify(src, default_user)
                    if re.search(r"cross[-_ ]session|sent by (another|the parent) session", text[:300], re.I):
                        who = "orchestrator"
                    text = clean_text(text)
                    if text:
                        add(r, i, k="user", who=who, text=text, src=src)
        elif t == "system" and r.get("subtype") == "local_command":
            # the local CLI logs some slash commands (/usage, /context, ...) as system records, not as user records
            text = r.get("content") or ""
            m = re.search(r"<command-name>(.*?)</command-name>", text, re.S)
            if m:
                args = re.search(r"<command-args>(.*?)</command-args>", text, re.S)
                add(r, 0, k="user", who="command", text=f"{m.group(1).strip()} {(args.group(1).strip() if args else '')}".strip())
            elif text.lstrip().startswith("<local-command-stdout>"):
                out = re.sub(r"</?local-command-stdout>", "", text).strip()
                if out and "\x1b[" not in out:       # keep short plain outputs; drop ANSI terminal renderings
                    add(r, 0, k="note", title="Command output", text=redact(out)[:500])
        elif t == "attachment":
            a = r.get("attachment") or {}
            if a.get("type") == "queued_command" and a.get("prompt"):
                src = provenance(r, a)
                ev.append(dict(id=f"{r.get('uuid')}:q", sid=r.get("sessionId"), ts=r.get("timestamp"), k="user",
                               who=classify(src, default_user), src=src, text=clean_text(a["prompt"]), mid_turn=True,
                               delivered=removed.get(a.get("source_uuid"))))
    return ev


# ----------------------------------------------------------------------------- store
def store_path(store_dir, thread):
    return os.path.join(store_dir, f"{thread}.jsonl")


def load_store(path):
    header, events = None, []
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            o = json.loads(line)
            if "_header" in o:
                header = o["_header"]
            else:
                events.append(o)
    return header, events


def save_store(path, header, events):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"_header": header}, ensure_ascii=False) + "\n")
        for e in events:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")


def discover_source(explicit):
    if explicit and explicit != "auto":
        return explicit
    base = os.path.join(os.environ.get("CLAUDE_CONFIG_DIR", os.path.expanduser("~/.claude")), "projects")
    files = glob.glob(os.path.join(base, "*", "*.jsonl"))
    if not files:
        sys.exit(f"no session JSONL found under {base}")
    return max(files, key=os.path.getmtime)


def stores_from_html(path):
    """Recover {thread: (header, events)} from a transcript HTML produced by render()."""
    s = open(path, encoding="utf-8").read()
    m = re.search(r'<script type="application/x-transcript-store" id="store">(.*?)</script>', s, re.S)
    if not m:
        sys.exit(f"{path}: no embedded store found")
    data = json.loads(zlib.decompress(base64.b64decode(m.group(1))).decode("utf-8"))
    return {k: (v["header"], v["events"]) for k, v in data["threads"].items()}


def cmd_ingest(a):
    path = store_path(a.store_dir, a.thread)
    header, events = load_store(path)
    if header is None and a.source and a.source.endswith(".html"):   # new store recovered from an HTML: keep its header
        src_threads = stores_from_html(a.source)
        h = src_threads.get(a.thread, next(iter(src_threads.values())) if len(src_threads) == 1 else (None, None))[0]
        header = dict(h, thread=a.thread) if h else None
    header = header or dict(thread=a.thread, label=a.thread, default_user="human", schema=SCHEMA, sessions=[])
    for k, v in (("label", a.label), ("default_user", a.default_user), ("orchestrator", a.orchestrator), ("note", a.note),
                 ("user_label", a.user_label), ("assistant_label", a.assistant_label)):
        if v:
            header[k] = v
    added = 0
    byid = {e["id"]: e for e in events}
    seq = max([e.get("n", 0) for e in events] + [0])
    if a.source and a.source.endswith(".html"):
        src = stores_from_html(a.source)
        for th, (h, evs) in src.items():
            if th == a.thread or len(src) == 1:
                for e in evs:
                    if e["id"] not in byid or a.refresh:
                        seq += 1; e["n"] = seq; byid[e["id"]] = e; added += 1
        origin = a.source
    else:
        origin = discover_source(a.source)
        records = [json.loads(l) for l in open(origin, encoding="utf-8") if l.strip()]
        for e in normalise(records, header):
            if e["id"] not in byid:
                seq += 1; e["n"] = seq; byid[e["id"]] = e; added += 1
            elif a.refresh:
                e["n"] = byid[e["id"]].get("n", 0); byid[e["id"]] = e
        sid = next((r.get("sessionId") for r in records if r.get("sessionId")), None)
        if sid and sid not in header["sessions"]:
            header["sessions"].append(sid)
    evs = sorted(byid.values(), key=lambda e: (e.get("ts") or "", e.get("n", 0)))
    save_store(path, header, evs)
    print(f"ingest: thread '{a.thread}' <- {origin}: +{added} events (total {len(evs)}) -> {path}")


# ----------------------------------------------------------------------------- markdown (minimal, escape-first)
def inline(s):
    s = html.escape(s, quote=False)
    s = re.sub(r"`([^`\n]+)`", lambda m: f"<code>{m.group(1)}</code>", s)
    s = re.sub(r"\*\*([^*\n]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<![*\w])\*([^*\n]+)\*(?!\w)", r"<em>\1</em>", s)
    s = re.sub(r"\[([^\]\n]+)\]\((https?://[^)\s]+)\)", r'<a href="\2" target="_blank" rel="noopener">\1</a>', s)
    return s


def md(text):
    lines, out, i = text.split("\n"), [], 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("```"):
            lang, buf = ln[3:].strip(), []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                buf.append(lines[i]); i += 1
            i += 1
            out.append(f'<pre class="code" data-lang="{html.escape(lang)}"><code>{html.escape(chr(10).join(buf))}</code></pre>')
        elif re.match(r"^#{1,6}\s", ln):
            n = len(ln) - len(ln.lstrip("#"))
            out.append(f"<h{min(n + 2, 6)}>{inline(ln[n:].strip())}</h{min(n + 2, 6)}>"); i += 1
        elif re.match(r"^\s*(-{3,}|\*{3,})\s*$", ln):
            out.append("<hr>"); i += 1
        elif "|" in ln and i + 1 < len(lines) and re.match(r"^\s*\|?\s*:?-{2,}", lines[i + 1]) and "|" in lines[i + 1]:
            def cells(l): return [c.strip() for c in l.strip().strip("|").split("|")]
            head = cells(ln); i += 2; rows = []
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                rows.append(cells(lines[i])); i += 1
            out.append("<table><thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr></thead><tbody>" +
                       "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in rows) + "</tbody></table>")
        elif re.match(r"^\s*([-*]|\d+\.)\s+", ln):
            items = []
            while i < len(lines) and (re.match(r"^\s*([-*]|\d+\.)\s+", lines[i]) or (lines[i].startswith("  ") and items and lines[i].strip())):
                m = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)", lines[i])
                if m:
                    items.append([len(m.group(1)), m.group(2), m.group(3)])
                else:
                    items[-1][2] += " " + lines[i].strip()
                i += 1
            out.append(render_list(items))
        elif ln.startswith(">"):
            buf = []
            while i < len(lines) and lines[i].startswith(">"):
                buf.append(lines[i].lstrip("> ")); i += 1
            out.append(f"<blockquote>{md(chr(10).join(buf))}</blockquote>")
        elif not ln.strip():
            i += 1
        else:
            buf = []
            while i < len(lines) and lines[i].strip() and not re.match(r"^(```|#{1,6}\s|>|\s*([-*]|\d+\.)\s+)", lines[i]) \
                    and not ("|" in lines[i] and i + 1 < len(lines) and re.match(r"^\s*\|?\s*:?-{2,}", lines[i + 1])):
                buf.append(lines[i]); i += 1
            out.append("<p>" + "<br>".join(inline(b) for b in buf) + "</p>")
    return "\n".join(out)


def render_list(items):
    out, stack = [], []   # stack of (indent, tag)
    for ind, mark, txt in items:
        tag = "ol" if mark[0].isdigit() else "ul"
        while stack and ind < stack[-1][0]:
            out.append(f"</li></{stack.pop()[1]}>")
        if not stack or ind > stack[-1][0]:
            stack.append((ind, tag)); out.append(f"<{tag}><li>")
        else:
            out.append("</li><li>")
        out.append(inline(txt))
    while stack:
        out.append(f"</li></{stack.pop()[1]}>")
    return "".join(out)


# ----------------------------------------------------------------------------- HTML rendering
ORCH_TOOLS = {"mcp__claude-code-remote__create_session": "prompt", "mcp__claude-code-remote__send_message": "message"}


def fmt_time(ts):
    d = parse_ts(ts)
    return f'<time datetime="{ts}" data-utc="{d:%d %b %H:%M:%S}">{d:%d %b %H:%M:%S}</time>' if d else ""


def dur(a, b):
    if not a or not b:
        return ""
    s = (parse_ts(b) - parse_ts(a)).total_seconds()
    return f"{s:.1f}s" if s < 90 else (f"{s/60:.1f}min" if s < 5400 else f"{s/3600:.1f}h")


def call_desc(name, inp):
    for k in ("description", "file_path", "pattern", "path", "command", "query", "prompt", "message", "title", "skill"):
        v = inp.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip().splitlines()[0][:140]
    return ""


def pre(text, cls=""):
    return f'<pre class="{cls}">{html.escape(text)}</pre>'


def call_body(name, inp):
    if name == "Bash":
        return pre(inp.get("command", ""), "cmd")
    if name == "Write":
        return f'<div class="path">{html.escape(inp.get("file_path", ""))}</div>' + pre(inp.get("content", ""), "file")
    if name == "Edit":
        return (f'<div class="path">{html.escape(inp.get("file_path", ""))}</div>'
                f'<div class="diff-old">{pre(inp.get("old_string", ""))}</div><div class="diff-new">{pre(inp.get("new_string", ""))}</div>')
    if name in ("Read", "Glob", "Grep", "Skill", "Agent"):
        extra = {k: v for k, v in inp.items() if k != "prompt"}
        body = pre(json.dumps(extra, indent=1, ensure_ascii=False))
        if isinstance(inp.get("prompt"), str):
            body += f'<div class="md">{md(inp["prompt"])}</div>'
        return body
    return pre(json.dumps(inp, indent=1, ensure_ascii=False))


def render_result(r):
    if not r:
        return '<div class="res pending">no result recorded</div>'
    txt = r.get("text") or ""
    extra = []
    if r.get("images"):
        extra.append(f"[{r['images']} image(s) omitted, ~{r.get('bytes', 0)//1024} KB]")
    return f'<div class="res{" err" if r.get("err") else ""}">{pre(txt) if txt else ""}{"<div class=imgnote>" + " ".join(extra) + "</div>" if extra else ""}</div>'


def render_call(c, res, header):
    name, inp = c["name"], c["input"]
    t = f'{fmt_time(c["ts"])} · {dur(c["ts"], res["ts"]) if res else "?"}'
    if name in ORCH_TOOLS:
        key = ORCH_TOOLS[name]
        who = html.escape(str(inp.get("session_id") or inp.get("title") or "new session"))
        verb = "creates child session" if name.endswith("create_session") else "messages session"
        msg = inp.get(key) or ""
        meta = {k: v for k, v in inp.items() if k not in (key,)}
        return (f'<details class="orch" open><summary><span class="tn">ORCHESTRATION</span> {verb} <code>{who}</code>'
                f'<span class="t">{t}</span></summary><div class="orchbody"><div class="md">{md(msg)}</div>'
                f'<details class="meta"><summary>call parameters</summary>{pre(json.dumps(meta, indent=1, ensure_ascii=False))}</details>'
                f'<details class="meta"><summary>result</summary>{render_result(res)}</details></div></details>')
    cls = "call err" if res and res.get("err") else "call"
    return (f'<details class="{cls}"><summary><span class="tn">{html.escape(name)}</span>'
            f'<span class="desc">{html.escape(call_desc(name, inp))}</span><span class="t">{t}</span></summary>'
            f'<div class="body"><div class="lbl">input</div>{call_body(name, inp)}<div class="lbl">result</div>{render_result(res)}</div></details>')


def render_thread(th, header, events):
    ul = header.get("user_label")
    al = header.get("assistant_label") or "Assistant"
    labels = {"human": ul or "Human", "orchestrator": ul or "Orchestrator (Claude session)" if header.get("default_user") == "orchestrator" else "Orchestrator (Claude session)",
              "command": "Slash command", "other": "Other source"}
    if header.get("default_user") == "orchestrator" and not ul:
        labels["human"] = "Human"
    results = {e["tid"]: e for e in events if e["k"] == "result"}
    out, i, n_turn = [], 0, 0
    seen_sid = None
    evs = [e for e in events if e["k"] != "result"]
    while i < len(evs):
        e = evs[i]
        if e.get("sid") and e["sid"] != seen_sid:
            out.append(f'<div class="segment">session segment <code>{html.escape(e["sid"])}</code> starts {fmt_time(e["ts"])}</div>')
            seen_sid = e["sid"]
        if e["k"] == "user":
            n_turn += 1
            who = e.get("who", "human")
            extra = ""
            if e.get("mid_turn"):
                extra = f' <span class="chip">sent while the assistant was working' + (f' · delivered {fmt_time(e["delivered"])}' if e.get("delivered") else "") + "</span>"
            if who != "human" and (e.get("src") or {}).get("client"):
                extra += f' <span class="chip">via {html.escape(e["src"]["client"])}</span>'
            out.append(f'<article class="turn user who-{who}" id="{th}-t{n_turn}"><header><span class="who">{html.escape(labels.get(who, who))}</span>'
                       f'{extra}<span class="t">{fmt_time(e["ts"])}</span></header><div class="md">{md(e["text"])}</div></article>')
            i += 1
            continue
        j = i
        while j < len(evs) and evs[j]["k"] != "user":
            j += 1
        seg = evs[i:j]
        i = j
        n_turn += 1
        parts, buf, think = [], [], 0
        def flush():
            if not buf:
                return
            names = {}
            for c in buf:
                names[c["name"]] = names.get(c["name"], 0) + 1
            first, last = buf[0]["ts"], max([(results.get(c["tid"]) or c)["ts"] for c in buf])
            summ = ", ".join(f"{k}×{v}" if v > 1 else k for k, v in names.items())
            parts.append(f'<details class="tools"><summary>{len(buf)} tool call{"s" if len(buf) > 1 else ""} — {html.escape(summ)}'
                         f'<span class="t">{dur(first, last)}</span></summary>' +
                         "".join(render_call(c, results.get(c["tid"]), header) for c in buf) + "</details>")
            buf.clear()
        for s in seg:
            if s["k"] == "text":
                flush(); parts.append(f'<div class="md">{md(s["text"])}</div>')
            elif s["k"] == "call":
                if s["name"] in ORCH_TOOLS:
                    flush(); parts.append(render_call(s, results.get(s["tid"]), header))
                else:
                    buf.append(s)
            elif s["k"] == "thinking":
                think += s.get("ms", 0)
            elif s["k"] == "note":
                flush(); parts.append(f'<details class="note"><summary>{html.escape(s.get("title", "note"))}</summary>{pre(s["text"])}</details>')
        flush()
        if not parts and not think:
            continue
        ncalls = sum(1 for s in seg if s["k"] == "call")
        meta = f'{ncalls} tool call{"s" if ncalls != 1 else ""} · {dur(seg[0]["ts"], seg[-1]["ts"])}' + (f' · thinking {think/1000:.0f}s' if think else "")
        out.append(f'<article class="turn assistant" id="{th}-t{n_turn}"><header><span class="who">{html.escape(al)}</span>'
                   f'<span class="meta">{meta}</span><span class="t">{fmt_time(seg[0]["ts"])}</span></header>{"".join(parts)}</article>')
    return "\n".join(out), n_turn


CSS = """
:root{--bg:#fafaf8;--fg:#1c1c1c;--mut:#6b6b6b;--line:#e2e2dc;--user:#eaf2fc;--userb:#b9d3f3;--orc:#f3ecfa;--orcb:#cdb6e8;--asst:#fff;--code:#f4f4f0;--err:#fdeceb;--erb:#e8a19b;--acc:#257de0}
@media(prefers-color-scheme:dark){:root{--bg:#161616;--fg:#e6e6e6;--mut:#9a9a9a;--line:#303030;--user:#16273b;--userb:#274a73;--orc:#251b33;--orcb:#4e3a70;--asst:#1d1d1d;--code:#242424;--err:#3a1e1c;--erb:#7a3b36;--acc:#5aa2f0}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif}
header.top{position:sticky;top:0;z-index:10;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 20px;display:flex;flex-wrap:wrap;gap:10px 18px;align-items:center}
header.top h1{font-size:16px;margin:0}header.top .stats{color:var(--mut);font-size:13px}
header.top input[type=search]{padding:5px 8px;border:1px solid var(--line);border-radius:6px;background:var(--asst);color:var(--fg);min-width:200px}
header.top button,header.top label{font-size:13px;color:var(--fg)}header.top button{padding:4px 9px;border:1px solid var(--line);border-radius:6px;background:var(--asst);cursor:pointer}
nav.threads{padding:8px 20px;font-size:13px;color:var(--mut)}nav.threads a{margin-right:14px;color:var(--acc)}
main{max-width:980px;margin:0 auto;padding:10px 20px 80px}
section.thread>h2{margin:30px 0 4px;font-size:20px}section.thread>.tnote{color:var(--mut);font-size:13px;margin:0 0 14px;padding:8px 10px;border-left:3px solid var(--orcb);background:var(--orc)}
.segment{font-size:12px;color:var(--mut);text-align:center;margin:18px 0;border-top:1px dashed var(--line);padding-top:6px}
article.turn{border:1px solid var(--line);border-radius:10px;margin:12px 0;padding:10px 14px;background:var(--asst)}
article.turn>header{display:flex;gap:10px;align-items:baseline;font-size:12.5px;color:var(--mut);margin-bottom:4px}
article.turn>header .who{font-weight:600;color:var(--fg);font-size:13px}article.turn>header .t,.t{margin-left:auto;color:var(--mut);font-size:12px;white-space:nowrap}
article.user.who-human{background:var(--user);border-color:var(--userb);margin-left:60px}article.user.who-orchestrator{background:var(--orc);border-color:var(--orcb);margin-left:60px}
article.user.who-command{background:var(--code);margin-left:60px}.chip{background:var(--code);border:1px solid var(--line);border-radius:10px;padding:0 7px;font-size:11.5px}
.md p{margin:.45em 0}.md h3,.md h4,.md h5,.md h6{margin:.9em 0 .3em}.md h3{font-size:1.1em}.md ul,.md ol{margin:.3em 0;padding-left:1.4em}
.md table{border-collapse:collapse;margin:.6em 0;font-size:13.5px;display:block;overflow-x:auto}.md th,.md td{border:1px solid var(--line);padding:3px 8px;text-align:left;vertical-align:top}.md th{background:var(--code)}
.md blockquote{margin:.5em 0;padding:.1em .9em;border-left:3px solid var(--line);color:var(--mut)}.md code{background:var(--code);padding:1px 4px;border-radius:4px;font-size:.92em}
pre{background:var(--code);padding:8px 10px;border-radius:6px;overflow-x:auto;font:12.5px/1.45 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;margin:.4em 0;white-space:pre-wrap;word-break:break-word}pre.code code{background:none;padding:0}
details{margin:6px 0}summary{cursor:pointer;color:var(--fg)}details.tools>summary{font-size:13px;color:var(--mut);padding:2px 0;display:flex;gap:8px}details.tools>summary::marker{color:var(--mut)}
details.call{margin:4px 0 4px 14px;border-left:2px solid var(--line);padding-left:10px}details.call>summary{display:flex;gap:10px;font-size:13px}details.call.err{border-left-color:var(--erb)}
.tn{font-weight:600;font-family:ui-monospace,Menlo,monospace;font-size:12px;background:var(--code);padding:0 6px;border-radius:4px;white-space:nowrap}.desc{color:var(--mut);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;min-width:0}
.lbl{font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:var(--mut);margin-top:6px}.path{font:12px ui-monospace,Menlo,monospace;color:var(--mut)}
.res.err pre{background:var(--err);border:1px solid var(--erb)}.imgnote,.pending{font-size:12px;color:var(--mut)}.diff-old pre{background:var(--err)}.diff-new pre{background:rgba(80,180,100,.15)}
details.orch{border:1px solid var(--orcb);background:var(--orc);border-radius:8px;padding:6px 10px;margin:8px 0}details.orch>summary{display:flex;gap:8px;font-size:13px}details.orch .tn{background:var(--orcb)}
details.note{font-size:12.5px;color:var(--mut)}details.meta{font-size:12.5px}.hidden{display:none!important}body.hide-tools details.tools{display:none}
"""
JS = """
const q=s=>document.querySelector(s),qa=s=>[...document.querySelectorAll(s)];
q('#expand').onclick=()=>qa('details.tools,details.call').forEach(d=>d.open=true);
q('#collapse').onclick=()=>qa('details.tools,details.call').forEach(d=>d.open=false);
q('#hidetools').onchange=e=>document.body.classList.toggle('hide-tools',e.target.checked);
q('#local').onchange=e=>qa('time').forEach(t=>{const d=new Date(t.dateTime);t.textContent=e.target.checked?d.toLocaleString([], {day:'2-digit',month:'short',hour:'2-digit',minute:'2-digit',second:'2-digit'}):t.dataset.utc});
q('#search').oninput=e=>{const v=e.target.value.toLowerCase();qa('article.turn').forEach(a=>a.classList.toggle('hidden',v&&!a.textContent.toLowerCase().includes(v)))};
"""


def render_html(threads, title, out_path):
    secs, nav, tot_turns, tot_calls, t0, t1 = [], [], 0, 0, None, None
    order = sorted(threads.items(), key=lambda kv: (0 if kv[0] == "main" else 1, kv[0]))
    for th, (header, events) in order:
        body, n = render_thread(th, header, events)
        tot_turns += n
        tot_calls += sum(1 for e in events if e["k"] == "call")
        ts = [e["ts"] for e in events if e.get("ts")]
        if ts:
            t0, t1 = min(filter(None, [t0, min(ts)])), max(filter(None, [t1, max(ts)]))
        note = header.get("note") or ""
        if header.get("default_user") == "orchestrator":
            note = (f'In this thread the "user" turns are messages from the orchestrating Claude session'
                    f'{" <code>" + html.escape(header["orchestrator"]) + "</code>" if header.get("orchestrator") else ""}, not from the human '
                    f'(unless a turn is labelled Human). ') + html.escape(note)
        else:
            note = html.escape(note)
        secs.append(f'<section class="thread" id="{th}"><h2>{html.escape(header.get("label", th))}</h2>'
                    + (f'<p class="tnote">{note}</p>' if note else "") + body + "</section>")
        nav.append(f'<a href="#{th}">{html.escape(header.get("label", th))} ({len(events)} events)</a>')
    blob = base64.b64encode(zlib.compress(json.dumps(
        {"schema": SCHEMA, "threads": {k: {"header": h, "events": e} for k, (h, e) in threads.items()}}, ensure_ascii=False).encode("utf-8"), 9)).decode("ascii")
    gen = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    span = f"{t0[:16].replace('T', ' ')} → {t1[:16].replace('T', ' ')} UTC" if t0 else ""
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title><style>{CSS}</style></head><body>
<header class="top"><h1>{html.escape(title)}</h1><span class="stats">{tot_turns} turns · {tot_calls} tool calls · {span} · generated {gen}</span>
<input id="search" type="search" placeholder="filter turns…"><button id="expand">expand tools</button><button id="collapse">collapse tools</button>
<label><input id="hidetools" type="checkbox"> hide tool calls</label><label><input id="local" type="checkbox"> local time</label></header>
<nav class="threads">Threads: {" ".join(nav)} · <em>sanitised: system context, images and reasoning omitted; long outputs clipped; e-mails redacted</em></nav>
<main>{"".join(secs)}</main>
<script type="application/x-transcript-store" id="store">{blob}</script><script>{JS}</script></body></html>"""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    open(out_path, "w", encoding="utf-8").write(doc)
    print(f"render: {len(threads)} thread(s), {tot_turns} turns, {tot_calls} tool calls -> {out_path} ({len(doc)//1024} KB)")


def collect(store_dirs):
    threads = {}
    for d in store_dirs:
        for p in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
            h, ev = load_store(p)
            if h:
                key = h["thread"]
                if key in threads:                       # same thread in two dirs: merge by id
                    seen = {e["id"] for e in threads[key][1]}
                    threads[key][1].extend(e for e in ev if e["id"] not in seen)
                    threads[key][1].sort(key=lambda e: (e.get("ts") or "", e.get("n", 0)))
                else:
                    threads[key] = (h, ev)
    return threads


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("ingest", "sync"):
        p = sub.add_parser(name)
        p.add_argument("--thread", required=True)
        p.add_argument("--source", default="auto", help="auto | session .jsonl | previously rendered .html")
        p.add_argument("--store-dir", default=DEFAULT_STORE)
        p.add_argument("--label"); p.add_argument("--note"); p.add_argument("--user-label"); p.add_argument("--assistant-label")
        p.add_argument("--default-user", choices=["human", "orchestrator"])
        p.add_argument("--orchestrator", help="session id of the orchestrating session (child threads)")
        p.add_argument("--refresh", action="store_true", help="re-normalise events that are already in the store (after a tool fix)")
        if name == "sync":
            p.add_argument("--also", action="append", default=[], help="extra store dirs to include when rendering")
            p.add_argument("--out", default=os.path.join("transcripts", "local", "transcript.html")); p.add_argument("--title", default="Session transcript")
    p = sub.add_parser("render")
    p.add_argument("--store-dir", action="append", default=None); p.add_argument("--out", default=os.path.join("transcripts", "local", "transcript.html"))
    p.add_argument("--title", default="Session transcript")
    p = sub.add_parser("stats"); p.add_argument("--store-dir", action="append", default=None)
    a = ap.parse_args(argv)
    if a.cmd in ("ingest", "sync"):
        cmd_ingest(a)
    if a.cmd == "sync":
        render_html(collect([a.store_dir] + a.also), a.title, a.out)
    elif a.cmd == "render":
        render_html(collect(a.store_dir or [os.path.join("transcripts", "local"), os.path.join("transcripts", "shared")]), a.title, a.out)
    elif a.cmd == "stats":
        for th, (h, ev) in collect(a.store_dir or [os.path.join("transcripts", "local"), os.path.join("transcripts", "shared")]).items():
            kinds = {}
            for e in ev:
                kinds[e["k"]] = kinds.get(e["k"], 0) + 1
            print(th, h.get("label"), kinds)


if __name__ == "__main__":
    main()
