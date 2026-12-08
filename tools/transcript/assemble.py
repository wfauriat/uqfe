#!/usr/bin/env python3
"""assemble.py - build ONE chronological transcript of the whole project from every source we have.

    python3 tools/transcript/assemble.py --out transcripts/local/full_transcript.html [--sessions sessions.json]

Sources (all read-only; nothing is written next to them):
  * transcript stores        transcripts/local/*.jsonl, transcripts/shared/*.jsonl   (transcript.py format)
  * Claude Code session logs  ~/.claude/projects/<project>/<sid>.jsonl               (local CLI sessions not yet in a store)
  * Claude Code subagents     ~/.claude/projects/<project>/<sid>/subagents/agent-*.jsonl (+ .meta.json -> parent toolUseId)
  * Gemini Antigravity CLI    ~/.gemini/antigravity-cli/conversations/<id>.db        (SQLite, protobuf steps; decoded schemalessly)
  * git log                   commits listed per session / per gap

The session list (order is chronological, computed from the events) and the parent/child links are declared in SESSIONS below
(or in a JSON file given with --sessions), because they encode knowledge that is not in the logs themselves (which cloud
session orchestrated which worker, what a digest summarises...).

Output: one self-contained HTML (reuses transcript.py's sanitising, markdown and CSS) with
  * sessions in chronological order, gaps and git commits between them,
  * child sessions (orchestrated cloud workers, Claude Code sub-agents) folded in at the call that spawned them,
  * "my prompts only" view, per-turn folding of assistant turns, search, local-time toggle,
  * the sanitised data embedded (transcript.py --source FILE.html can recover the stores).
"""
import argparse, base64, datetime as dt, html, json, os, re, sqlite3, subprocess, sys, zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import transcript as T  # noqa: E402

CLAUDE_PROJ = os.path.join(os.environ.get("CLAUDE_CONFIG_DIR", os.path.expanduser("~/.claude")), "projects")
GEMINI_CONV = os.path.expanduser("~/.gemini/antigravity-cli/conversations")

# ----------------------------------------------------------------------------- session catalogue
# kind: store (thread of a store file, optionally restricted to one sid) | claude (raw CLI log) | gemini (Antigravity db) | digest
# children: list of {"kind": ..., "at": <tool_use id in the parent> | "create_session"}; subagents are discovered automatically.
SESSIONS = [
    {"key": "cloud-orchestrator", "kind": "store", "store": "local/main.jsonl", "sid": "f2741cae-c8a0-5978-82ab-e86a0c8f40ff",
     "platform": "Claude Code · cloud (claude.ai/code)",
     "label": "Scoping, toy solver, benchmarks, PLAN v0.2, transcript tool; orchestration of the UQ-library worker",
     "children": [{"kind": "store", "store": "shared/uq-wrapper.jsonl", "at": "create_session",
                   "platform": "Claude Code · cloud worker session"}]},
    {"key": "local-s1s2", "kind": "store", "store": "local/main.jsonl", "sid": "9b679486-f13c-4840-911c-308aeb408b88",
     "platform": "Claude Code · local CLI", "label": "U4/U5 integration probe on real solver data; S1-S2 (ufe package, DFG benchmark)"},
    {"key": "local-s3", "kind": "store", "store": "local/main.jsonl", "sid": "16a5156f-c56d-4547-b8e1-4c14634ad314",
     "platform": "Claude Code · local CLI", "label": "S3: Newton solver, sensitivities, linear stability"},
    {"key": "gemini-s5s6", "kind": "gemini", "id": "1d181e58-9b36-4b32-9d74-88cb4660cdc6",
     "platform": "Gemini · Antigravity CLI", "note": "Decoded from the Antigravity CLI conversation database (protobuf steps): prompts, replies, tool calls and results; the model's thought summaries are omitted.",
     "label": "S5-S6: phase-invariant QoIs, ufe.uq adapter, M3 steady study (branch feat/s5-s6)"},
    {"key": "gemini-s4", "kind": "gemini", "id": "9f8c692c-0967-4dde-b878-83e91ccde049",
     "platform": "Gemini · Antigravity CLI", "note": "Decoded from the Antigravity CLI conversation database (protobuf steps): prompts, replies, tool calls and results; the model's thought summaries are omitted.",
     "label": "S4: case spec, tag registry, template mesh and harmonic morphing"},
    {"key": "local-gemini-review", "kind": "claude", "id": "b66c54d9-0b5f-453f-9e85-406011352bbc",
     "platform": "Claude Code · local CLI", "label": "Look at the Gemini S4 work (short; continued in the cloud)"},
    {"key": "cloud-s4-verif", "kind": "digest", "store": "shared/s4-s6-verification-campaign.jsonl",
     "platform": "Claude Code · cloud (digest only)", "label": "S4 verification, theory update for S4-S6, joint campaign set-up"},
    {"key": "cloud-campaign-viewer", "kind": "store", "store": "shared/main-cloud-campaign-viewer.jsonl",
     "platform": "Claude Code · cloud (claude.ai/code)", "label": "Joint campaign analysis, renderer, interactive viewer",
     "digest": "shared/campaign-analysis-viewer.jsonl"},
    {"key": "cloud-u6", "kind": "store", "store": "shared/u6-robust-optimisation.jsonl",
     "platform": "Claude Code · cloud (claude.ai/code)", "label": "U6 robust optimisation (spec, U6a, U6b, U6-I cylinder study)"},
    {"key": "cloud-theory-v2", "kind": "store", "store": "shared/theory-companion-v2.jsonl",
     "platform": "Claude Code · cloud (claude.ai/code)", "label": "Theory companion v2 (curated LaTeX, UQ-side mathematics)"},
    {"key": "local-kill", "kind": "claude", "id": "84409d3e-af46-4695-b569-14a8a77145fc",
     "platform": "Claude Code · local CLI", "label": "Housekeeping: stop running python workers"},
    {"key": "local-transcript", "kind": "claude", "id": "82c42403-ac6a-456f-b06a-c15b32e58c40",
     "platform": "Claude Code · local CLI", "label": "Full-transcript reconstruction (this tool)", "optional": True},
]


# ----------------------------------------------------------------------------- protobuf (schemaless)
def _varint(b, i):
    r = s = 0
    while True:
        c = b[i]; i += 1; r |= (c & 0x7f) << s; s += 7
        if c < 0x80:
            return r, i


def _pb_parse(b):
    out, i, n = [], 0, len(b)
    try:
        while i < n:
            k, i = _varint(b, i); f, wt = k >> 3, k & 7
            if f == 0:
                return None
            if wt == 0:
                v, i = _varint(b, i)
            elif wt == 1:
                v = b[i:i + 8]; i += 8
            elif wt == 5:
                v = b[i:i + 4]; i += 4
            elif wt == 2:
                L, i = _varint(b, i)
                if i + L > n:
                    return None
                v = b[i:i + L]; i += L
            else:
                return None
            out.append((f, wt, v))
        return out if i == n else None
    except IndexError:
        return None


def pb_walk(b, path=(), depth=0):
    """Yield (path, value) for every int and every UTF-8 text leaf (bytes that are mostly printable are taken as text)."""
    for f, wt, v in _pb_parse(b) or []:
        p = path + (f,)
        if wt == 0:
            yield p, v
        elif wt == 2:
            sub = _pb_parse(v) if (v and depth < 30) else None
            try:
                txt = v.decode("utf-8")
            except UnicodeDecodeError:
                txt = None
            printable = txt is not None and sum(ch.isprintable() or ch in "\n\t\r" for ch in txt) / max(1, len(txt)) > 0.95
            if printable and (sub is None or (len(txt) > 2 and txt[:1].isprintable())):
                yield p, txt
            elif sub is not None:
                yield from pb_walk(v, p, depth + 1)


# ----------------------------------------------------------------------------- Gemini Antigravity -> events
GEM_NAMES = {"run_command": "Bash", "read_file": "Read", "edit_file": "Edit", "write_file": "Write"}
GEM_KEYS = {"CommandLine": "command", "toolSummary": "description", "Path": "file_path", "TargetFile": "file_path",
            "AbsolutePath": "file_path", "Target": "old_string", "Replacement": "new_string", "Content": "content"}


FILE_LINK = re.compile(r"\[([^\]\n]+)\]\(file://[^)\s]+\)")


def gem_text(s):
    """Gemini links local files as [name](file:///abs/path): keep the name only (no local paths, renders cleanly)."""
    return T.clean_text(FILE_LINK.sub(r"\1", s))


def _ts(sec, nanos=0):
    return dt.datetime.fromtimestamp(sec + nanos / 1e9, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def gemini_events(db_path, sid):
    con = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
    ev = []
    for idx, stype, payload in con.execute("select idx, step_type, step_payload from steps order by idx"):
        leaves = list(pb_walk(payload or b""))
        get = lambda p: next((v for q, v in leaves if q == p), None)  # noqa: E731
        sec = get((5, 1, 1))
        if sec is None:
            continue
        ts = _ts(sec, get((5, 1, 2)) or 0)
        base = f"gem-{sid[:8]}-{idx}"
        if stype == 14:                                                   # user input
            text = get((19, 2))
            if text:
                ev.append(dict(id=base, sid=sid, ts=ts, k="user", who="human", text=gem_text(text),
                               src={"client": "antigravity-cli"}))
        elif stype == 15:                                                 # model turn: text + tool calls (thought summary 20.3 dropped)
            text = get((20, 1))
            if text and text.strip():
                ev.append(dict(id=base + ":t", sid=sid, ts=ts, k="text", text=gem_text(text)))
            calls, cur = [], None
            for q, v in leaves:
                if q == (20, 7, 1):
                    cur = {"tid": v}; calls.append(cur)
                elif q == (20, 7, 2) and cur is not None:
                    cur["name"] = v
                elif q == (20, 7, 3) and cur is not None:
                    cur["args"] = v
            for j, c in enumerate(calls):
                try:
                    args = json.loads(c.get("args") or "{}")
                except json.JSONDecodeError:
                    args = {"raw": c.get("args")}
                name = c.get("name", "?")
                inp = {GEM_KEYS.get(k, k): v for k, v in args.items()} if name in GEM_NAMES else args
                ev.append(dict(id=f"{base}:c{j}", sid=sid, ts=ts, k="call", tid=c["tid"], name=name,
                               input=T.clean_obj(inp)))
        elif stype == 132:                                                # tool result
            tid = get((5, 4, 1))
            out = get((140, 2, 1)) or ""
            done = get((5, 8, 1))
            m = re.search(r"exited with code (\d+)", out)
            ev.append(dict(id=base, sid=sid, ts=_ts(done, get((5, 8, 2)) or 0) if done else ts, k="result", tid=tid,
                           text=T.redact(T.clip(out.strip())), err=bool(m and m.group(1) != "0"), images=0, bytes=len(out)))
        elif stype == 101:                                                # background task notification
            text = get((114, 4, 4)) or get((114, 1)) or ""
            title = get((114, 2, 1)) or "Background task notification"
            ev.append(dict(id=base, sid=sid, ts=ts, k="note", title=f"Task notification: {title}", text=T.redact(T.clip(text, (1500, 500)))))
        elif stype == 17:                                                 # error
            ev.append(dict(id=base, sid=sid, ts=ts, k="note", title="Error", text=T.redact(get((24, 3, 2)) or "error")))
    for n, e in enumerate(ev, 1):
        e["n"] = n
    return ev


# ----------------------------------------------------------------------------- Claude Code raw logs / subagents
def claude_events(path, header, sidechain=False):
    recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if sidechain:
        recs = [dict(r, isSidechain=False) for r in recs]
    ev = T.normalise(recs, header)
    for n, e in enumerate(ev, 1):
        e["n"] = n
    return ev


def find_project_dir(repo):
    d = os.path.join(CLAUDE_PROJ, re.sub(r"[^A-Za-z0-9]", "-", os.path.abspath(repo)))
    return d if os.path.isdir(d) else None


def subagents(proj_dir, sid):
    """{parent toolUseId: (meta, events)} for one parent session."""
    out = {}
    if not proj_dir:
        return out
    for meta_p in sorted(glob_(os.path.join(proj_dir, sid, "subagents", "*.meta.json"))):
        meta = json.load(open(meta_p))
        log = meta_p[:-len(".meta.json")] + ".jsonl"
        if os.path.exists(log) and meta.get("toolUseId"):
            out[meta["toolUseId"]] = (meta, claude_events(log, {"default_user": "orchestrator"}, sidechain=True))
    return out


def glob_(p):
    import glob
    return glob.glob(p)


# ----------------------------------------------------------------------------- loading the catalogue
def load(spec, repo, proj_dir):
    """-> dict(thread, header, events, sid, ...) or None if the source is missing."""
    tdir = os.path.join(repo, "transcripts")
    kind = spec["kind"]
    if kind in ("store", "digest"):
        p = os.path.join(tdir, spec["store"])
        if not os.path.exists(p):
            return None
        h, ev = T.load_store(p)
        if spec.get("sid"):
            ev = [e for e in ev if e.get("sid") == spec["sid"]]
        h = dict(h)
        sid = spec.get("sid") or (h.get("sessions") or [None])[0]
    elif kind == "claude":
        p = os.path.join(proj_dir or "", spec["id"] + ".jsonl")
        if not os.path.exists(p):
            return None
        h = {"default_user": "human"}
        ev, sid = claude_events(p, h), spec["id"]
    elif kind == "gemini":
        p = os.path.join(GEMINI_CONV, spec["id"] + ".db")
        if not os.path.exists(p):
            return None
        h = {"default_user": "human", "assistant_label": "Assistant (Gemini)"}
        ev, sid = gemini_events(p, spec["id"]), spec["id"]
    else:
        raise ValueError(kind)
    h["thread"] = spec["key"]
    if spec.get("sid") or "note" in spec:          # a store split by session: its header note describes all segments
        h["note"] = spec.get("note", "")
    h.setdefault("label", spec.get("label", spec["key"]))
    if spec.get("label"):
        h["label"] = spec["label"]
    ts = [e["ts"] for e in ev if e.get("ts")]
    return dict(spec=spec, thread=spec["key"], header=h, events=ev, sid=sid,
                t0=min(ts) if ts else None, t1=max(ts) if ts else None)


# ----------------------------------------------------------------------------- rendering hooks
CHILDREN = {}            # tool_use id -> list of html blocks to fold in at that call
_orig_render_call = T.render_call
_orig_call_body = T.call_body


def call_body(name, inp):
    return _orig_call_body(GEM_NAMES.get(name, name), inp)


def render_call(c, res, header):
    name, inp = c["name"], c["input"]
    kids = "".join(CHILDREN.get(c.get("tid"), []))
    if name in ("Agent", "Task"):
        t = f'{T.fmt_time(c["ts"])} · {T.dur(c["ts"], res["ts"]) if res else "?"}'
        meta = {k: v for k, v in inp.items() if k != "prompt"}
        return (f'<details class="orch agent" open><summary><span class="tn">SUB-AGENT</span> '
                f'{html.escape(str(inp.get("subagent_type", "agent")))}: {html.escape(str(inp.get("description", "")))}'
                f'<span class="t">{t}</span></summary><div class="orchbody">'
                f'<details class="meta"><summary>prompt sent to the sub-agent</summary><div class="md">{T.md(inp.get("prompt") or "")}</div>'
                f'{T.pre(json.dumps(meta, indent=1, ensure_ascii=False))}</details>'
                f'<details class="meta"><summary>result returned to the parent</summary>{T.render_result(res)}</details>{kids}</div></details>')
    out = _orig_render_call(c, res, header)
    if kids:
        out = out[:-len("</div></details>")] + kids + "</div></details>" if out.endswith("</div></details>") else out + kids
    return out


T.call_body, T.render_call = call_body, render_call
T.ORCH_TOOLS.setdefault("Agent", "prompt")   # makes render_thread flush Agent calls out of the folded tool group


def child_block(kind_label, title, thread, header, events):
    body, n = T.render_thread(thread, header, events)
    ts = [e["ts"] for e in events if e.get("ts")]
    span = f'{T.fmt_time(min(ts))} → {T.fmt_time(max(ts))} · {T.dur(min(ts), max(ts))}' if ts else ""
    ncalls = sum(1 for e in events if e["k"] == "call")
    note = header.get("note") or ""
    return (f'<details class="child"><summary><span class="tn">{html.escape(kind_label)}</span> {html.escape(title)} '
            f'<span class="chip">{n} turns · {ncalls} tool calls</span><span class="t">{span}</span></summary>'
            f'<div class="childbody">{"<p class=tnote>" + html.escape(note) + "</p>" if note else ""}{body}</div></details>')


def digest_html(events, title="Session digest"):
    cards = []
    for e in events:
        data = e.get("data")
        cards.append(f'<article class="turn assistant digest"><header><span class="who">{html.escape(e.get("title", "note"))}</span>'
                     f'<span class="t">{T.fmt_time(e["ts"])}</span></header><div class="md">{T.md(e.get("text", ""))}</div>'
                     + (f'<details class="meta"><summary>data</summary>{T.pre(json.dumps(data, indent=1, ensure_ascii=False))}</details>' if data else "")
                     + "</article>")
    return "".join(cards)


# ----------------------------------------------------------------------------- git
def git_commits(repo):
    try:
        out = subprocess.run(["git", "-C", repo, "log", "--all", "--format=%h%x1f%aI%x1f%an%x1f%s"],
                             capture_output=True, text=True, check=True).stdout
    except Exception:
        return []
    cs = []
    for l in out.splitlines():
        h, d, a, s = l.split("\x1f", 3)
        u = dt.datetime.fromisoformat(d).astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
        cs.append(dict(h=h, ts=u, author=a, subject=s))
    return sorted(cs, key=lambda c: c["ts"])


def commits_html(cs, label):
    if not cs:
        return ""
    lis = "".join(f'<li><code>{c["h"]}</code> {T.fmt_time(c["ts"])} <span class="chip">{html.escape(c["author"])}</span> '
                  f'{html.escape(T.redact(c["subject"]))}</li>' for c in cs)
    return f'<details class="commits"><summary>{len(cs)} git commit{"s" if len(cs) > 1 else ""} {label}</summary><ul>{lis}</ul></details>'


# ----------------------------------------------------------------------------- page
EXTRA_CSS = """
nav.toc{max-width:980px;margin:10px auto 0;padding:0 20px;font-size:13px}nav.toc ol{padding-left:1.6em;margin:.3em 0}nav.toc li{margin:2px 0}
nav.toc a{color:var(--acc);text-decoration:none}nav.toc .pl{color:var(--mut)}
section.session{margin-top:34px}section.session>h2{margin:0 0 2px;font-size:20px}section.session>h2 .num{color:var(--mut);font-weight:400;margin-right:6px}
.smeta{font-size:12.5px;color:var(--mut);margin-bottom:8px;display:flex;flex-wrap:wrap;gap:6px 12px;align-items:center}
.pf{border-radius:10px;padding:0 8px;font-size:12px;border:1px solid var(--line)}.pf-gemini{background:#e8f4ea;border-color:#9fd0a8}
.pf-cloud{background:#eaf0fb;border-color:#a9c1ea}.pf-local{background:#fbf1e4;border-color:#e6c48f}.pf-digest{background:var(--code)}
@media(prefers-color-scheme:dark){.pf-gemini{background:#173021;border-color:#2f6b40}.pf-cloud{background:#18243a;border-color:#2f4a7a}.pf-local{background:#33260f;border-color:#6d5223}}
.gap{text-align:center;font-size:12.5px;color:var(--mut);margin:26px 0 0;border-top:2px dotted var(--line);padding-top:6px}
.gap details.commits{text-align:left;display:inline-block}
details.commits{font-size:12.5px;color:var(--mut);margin:4px 0 10px}details.commits ul{margin:.3em 0;padding-left:1.3em}
details.child{border:1px dashed var(--orcb);border-radius:8px;padding:6px 10px;margin:8px 0;background:var(--bg)}
details.child>summary{font-size:13px;display:flex;gap:8px;align-items:baseline}details.child>summary .tn{background:var(--orcb)}
.childbody{margin-top:6px}details.agent .tn{background:#cfe3d4}@media(prefers-color-scheme:dark){details.agent .tn{background:#2d5236}}
article.digest{border-style:dashed}
article.assistant>header{cursor:pointer}article.assistant.folded>:not(header){display:none}article.assistant.folded{padding-bottom:4px}
article.assistant.folded>header::after{content:"… folded (click to unfold)";color:var(--mut);font-style:italic}
body.prompts-only article.turn:not(.who-human),body.prompts-only .segment,body.prompts-only details.commits,body.prompts-only details.child,
body.prompts-only details.digest,body.prompts-only .tnote{display:none!important}
body.prompts-only article.who-human{margin-left:0;cursor:pointer}body.prompts-only article.who-human:hover{outline:2px solid var(--acc)}
body.prompts-only.with-cmd article.who-command{display:block!important;margin-left:0}
.pcount{color:var(--mut);font-size:12px;margin-left:4px}
"""
EXTRA_JS = """
const toggleFold=(a,f)=>a.classList.toggle('folded',f);
qa('article.assistant>header').forEach(h=>h.onclick=e=>{if(e.target.closest('a,summary'))return;toggleFold(h.parentElement)});
q('#foldall').onclick=()=>qa('article.assistant').forEach(a=>toggleFold(a,true));
q('#unfoldall').onclick=()=>qa('article.assistant').forEach(a=>toggleFold(a,false));
q('#prompts').onchange=e=>document.body.classList.toggle('prompts-only',e.target.checked);
q('#withcmd').onchange=e=>document.body.classList.toggle('with-cmd',e.target.checked);
qa('article.who-human').forEach(a=>a.addEventListener('click',e=>{if(!document.body.classList.contains('prompts-only')||e.target.closest('a'))return;
  q('#prompts').checked=false;document.body.classList.remove('prompts-only');a.scrollIntoView({block:'start'});window.scrollBy(0,-70)}));
"""


def pf_class(platform):
    p = platform.lower()
    return "pf-digest" if "digest" in p else "pf-gemini" if "gemini" in p else "pf-cloud" if "cloud" in p else "pf-local"


def build(repo, out, title, include_optional=True, sessions=SESSIONS):
    proj = find_project_dir(repo)
    commits = git_commits(repo)
    loaded, all_threads = [], {}
    for spec in sessions:
        if spec.get("optional") and not include_optional:
            continue
        s = load(spec, repo, proj)
        if s is None or not s["events"]:
            print(f"  skip {spec['key']}: source not found / empty", file=sys.stderr)
            continue
        loaded.append(s)
    loaded.sort(key=lambda s: s["t0"])

    # children: orchestrated cloud workers + Claude Code sub-agents
    for s in loaded:
        for ch in s["spec"].get("children", []):
            c = load(dict(ch, key=s["thread"] + "--" + os.path.basename(ch["store"]).split(".")[0], label=None), repo, proj)
            if not c:
                continue
            c["header"].setdefault("label", c["thread"])
            at = ch["at"]
            if at == "create_session":
                at = next((e["tid"] for e in s["events"] if e["k"] == "call" and e["name"].endswith("create_session")), None)
            CHILDREN.setdefault(at, []).append(child_block("CHILD SESSION", f'{ch.get("platform", "")}: {c["header"].get("label")}',
                                                           c["thread"], c["header"], c["events"]))
            all_threads[c["thread"]] = (c["header"], c["events"])
            s.setdefault("n_children", 0); s["n_children"] = s.get("n_children", 0) + 1
        if s["spec"]["kind"] in ("store", "claude") and s.get("sid"):
            for tid, (meta, evs) in subagents(proj, s["sid"]).items():
                th = f'{s["thread"]}--agent-{tid[-8:]}'
                h = {"thread": th, "label": meta.get("description", "sub-agent"), "default_user": "orchestrator",
                     "user_label": "Parent session (Claude)", "assistant_label": f'Sub-agent ({meta.get("agentType", "?")}, {meta.get("model", "?")})',
                     "note": f'Sub-agent spawned by the parent session ({meta.get("requestShape", "")}); its "user" turns are the parent\'s messages.'}
                CHILDREN.setdefault(tid, []).append(child_block("SUB-AGENT TRANSCRIPT", h["label"], th, h, evs))
                all_threads[th] = (h, evs)
                s["n_children"] = s.get("n_children", 0) + 1

    secs, toc, prev_end, used = [], [], None, set()
    tot_turns = tot_calls = tot_prompts = 0
    for i, s in enumerate(loaded, 1):
        spec, h, ev = s["spec"], s["header"], s["events"]
        if prev_end:
            gap_cs = [c for c in commits if prev_end < c["ts"] < s["t0"] and c["h"] not in used]
            used.update(c["h"] for c in gap_cs)
            secs.append(f'<div class="gap">{T.dur(prev_end, s["t0"]) if s["t0"] > prev_end else "overlaps the previous session"}'
                        f' between sessions{commits_html(gap_cs, "in between")}</div>')
        in_cs = [c for c in commits if s["t0"] <= c["ts"] <= s["t1"] and c["h"] not in used]
        used.update(c["h"] for c in in_cs)
        if spec["kind"] == "digest":
            body, n = digest_html(ev), 0
            note = (h.get("note") or "") + " No conversation log of this session is available: what follows is the digest the session wrote itself."
        else:
            body, n = T.render_thread(spec["key"], h, ev)
            note = h.get("note") or ""
        if spec.get("digest"):
            dh, dev = T.load_store(os.path.join(repo, "transcripts", spec["digest"]))
            if dev:
                body += (f'<details class="digest child"><summary><span class="tn">DIGEST</span> {html.escape(dh.get("label", ""))}</summary>'
                         f'<div class="childbody">{digest_html(dev)}</div></details>')
                all_threads[spec["key"] + "--digest"] = (dh, dev)
        prompts = sum(1 for e in ev if e["k"] == "user" and e.get("who") == "human")
        ncalls = sum(1 for e in ev if e["k"] == "call")
        tot_turns += n; tot_calls += ncalls; tot_prompts += prompts
        sid = s.get("sid") or ""
        meta = (f'<span class="pf {pf_class(spec["platform"])}">{html.escape(spec["platform"])}</span>'
                f'<span>{T.fmt_time(s["t0"])} → {T.fmt_time(s["t1"])} ({T.dur(s["t0"], s["t1"])})</span>'
                f'<span>{prompts} prompt{"s" if prompts != 1 else ""} · {ncalls} tool calls'
                + (f' · {s["n_children"]} folded child session(s)' if s.get("n_children") else "") + "</span>"
                + (f'<span>session <code>{html.escape(sid[:13])}…</code></span>' if sid else ""))
        secs.append(f'<section class="session" id="{spec["key"]}"><h2><span class="num">#{i}</span>{html.escape(h["label"])}</h2>'
                    f'<div class="smeta">{meta}</div>' + (f'<p class="tnote">{html.escape(note)}</p>' if note else "")
                    + commits_html(in_cs, "during this session") + body + "</section>")
        toc.append(f'<li><a href="#{spec["key"]}">{html.escape(h["label"])}</a> <span class="pl">· {html.escape(spec["platform"])} · '
                   f'{s["t0"][:16].replace("T", " ")} UTC · {prompts} prompts</span></li>')
        prev_end = max(prev_end or "", s["t1"])
        all_threads[spec["key"]] = (h, ev)

    blob = base64.b64encode(zlib.compress(json.dumps(
        {"schema": T.SCHEMA, "threads": {k: {"header": hh, "events": ee} for k, (hh, ee) in all_threads.items()},
         "timeline": [s["thread"] for s in loaded]}, ensure_ascii=False).encode("utf-8"), 9)).decode("ascii")
    gen = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    span = f'{loaded[0]["t0"][:16].replace("T", " ")} → {max(s["t1"] for s in loaded)[:16].replace("T", " ")} UTC'
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title><style>{T.CSS}{EXTRA_CSS}</style></head><body>
<header class="top"><h1>{html.escape(title)}</h1><span class="stats">{len(loaded)} sessions · {tot_prompts} prompts · {tot_turns} turns · {tot_calls} tool calls (top level) · {span} · generated {gen}</span>
<input id="search" type="search" placeholder="filter turns…">
<label><input id="prompts" type="checkbox"> my prompts only</label><label><input id="withcmd" type="checkbox"> + slash commands</label>
<button id="foldall">fold assistant turns</button><button id="unfoldall">unfold</button>
<button id="expand">expand tools</button><button id="collapse">collapse tools</button>
<label><input id="hidetools" type="checkbox"> hide tool calls</label><label><input id="local" type="checkbox"> local time</label></header>
<nav class="toc"><strong>Sessions</strong> (chronological; child sessions and sub-agents are folded inside the session that spawned them)<ol>{"".join(toc)}</ol>
<em style="color:var(--mut)">sanitised: system context, images and reasoning omitted; long outputs clipped; e-mails redacted</em></nav>
<main>{"".join(secs)}</main>
<script type="application/x-transcript-store" id="store">{blob}</script><script>{T.JS}{EXTRA_JS}</script></body></html>"""
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    open(out, "w", encoding="utf-8").write(doc)
    print(f"assemble: {len(loaded)} sessions, {len(all_threads) - len(loaded)} folded child threads, {tot_prompts} prompts, "
          f"{tot_turns} turns, {tot_calls} tool calls -> {out} ({len(doc) // 1024} KB)")
    for s in loaded:
        print(f'  {s["t0"][:16]} → {s["t1"][11:16]}  {s["spec"]["platform"]:<38} {s["thread"]}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=".")
    ap.add_argument("--out", default=os.path.join("transcripts", "local", "full_transcript.html"))
    ap.add_argument("--title", default="Owned FE flow solver + UQ: full project transcript")
    ap.add_argument("--sessions", help="JSON file with a session catalogue replacing the built-in one")
    ap.add_argument("--no-optional", action="store_true", help="leave out sessions marked optional (e.g. the transcript session itself)")
    a = ap.parse_args(argv)
    sessions = json.load(open(a.sessions)) if a.sessions else SESSIONS
    build(a.repo, a.out, a.title, include_optional=not a.no_optional, sessions=sessions)


if __name__ == "__main__":
    main()
