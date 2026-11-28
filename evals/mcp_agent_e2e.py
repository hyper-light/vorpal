#!/usr/bin/env python3
"""End-to-end agent benchmark behind the README's "What that costs end to end" table.

Eight questions x three arms (grep/read only; vorpal MCP tools only; vorpal with the shell
allowed) on Claude Code at `--effort high`, for each model in --models (default opus). Four
questions are graph-shaped (callers, callees, reach) and four are text-shaped (a literal
string, an environment variable, a flag), where grep is the natural tool. Every question has
an answer key written from the source, not from vorpal's output (see KEYS below); each run's
answer is graded against it.

Per cell, RUNS runs (default 4). Cost on Opus is dominated by the prompt-cache
WRITE of the prefix (system prompt, tool schemas, MCP instructions; 1-hour TTL at twice the
input price), and that prefix is shared by every question of one model+arm+corpus group, so
only the first run of a group in a fresh hour is cold; every later run is warm. The harness
marks the first run of each group `cold_intent`, interleaves the arms run by run (so load drift
on a shared machine falls on every arm alike; before 2026-11-26's Sonnet half each arm ran its
group back to back), and records
every run's usage classes (cache_creation / cache_read / input / output), billed cost, turns,
wall, the machine's 1-minute load average at the start (wall depends on it; the other columns
do not), tool calls, grade, and stream-json transcript. A run is FULLY cold only when its first
turn's cache_read is 0, which needs no Claude Code run on the machine for the previous hour
(static prefix blocks are shared across arms). Effort is pinned with the --effort flag:
CLAUDE_EFFORT is a variable Claude Code EXPORTS to hooks and Bash, not one it reads
(2026-09-06 finding).

Every run is isolated from the machine's Claude Code configuration: `--setting-sources ""`
keeps user and project settings, CLAUDE.md files, memory, hooks and skills out of the agent
(without it the repo corpus listed vorpal's own `.claude/skills` in every arm, grep included,
and the runner's personal config added ~7.7 K tokens per turn), `--strict-mcp-config` keeps
only the arm's MCP servers, and `--no-session-persistence` keeps the runs out of the session
history.

    python3 evals/mcp_agent_e2e.py <out-dir> [grep,mcp,cli] [--runs N] [--models opus,sonnet]
                                   [--not-before <unix epoch>] [--only <corpus>:<question-key>]
                                   [--regrade]

--regrade runs nothing: it re-derives every row's grade, refused calls and non-vorpal shell
segments from the row's saved transcript (after a key or detector fix), then re-summarizes.

Paths: VORPAL_BIN (default ~/.local/bin/vorpal; the cli arm's shell allowlist names it),
VORPAL_E2E_REPO + VORPAL_E2E_REPO_INDEX (default this checkout and its .vorpal/index),
VORPAL_E2E_KERNEL + VORPAL_E2E_KERNEL_INDEX (default ~/Projects/linux and its .vorpal/index).
The keys hold for vorpal at 4ec6804 and Linux at 1590cf032971; another tree needs new keys.
Results append to <out-dir>/results.json (one row per run); <out-dir>/summary.json holds the
per-cell table (`cells`) and the per-shape pools the README's table reports (`pooled`).
Recorded runs: docs/wip/BENCHMARKS.md and evals/results/agent-e2e/."""
import json, os, re, statistics, subprocess, sys, time, pathlib

args = sys.argv[1:]
FLAGS = ("--runs", "--not-before", "--only", "--models")
def flag(name, default=None):
  return args[args.index(name) + 1] if name in args else default
REGRADE = "--regrade" in args
RUNS = 0 if REGRADE else int(flag("--runs", "4"))
NOT_BEFORE = float(flag("--not-before", "0"))
ONLY = flag("--only")  # "<corpus>:<question-key>"
MODELS = flag("--models", "opus").split(",")
pos = [a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or args[i - 1] not in FLAGS)]
S = pathlib.Path(pos[0]); S.mkdir(parents=True, exist_ok=True)
ARMS = pos[1].split(",") if len(pos) > 1 else ["grep", "mcp", "cli"]
VORPAL = os.path.expanduser(os.environ.get("VORPAL_BIN", "~/.local/bin/vorpal"))
HERE = str(pathlib.Path(__file__).resolve().parent.parent)
REPO = os.environ.get("VORPAL_E2E_REPO", HERE)
KERNEL = os.environ.get("VORPAL_E2E_KERNEL", os.path.expanduser("~/Projects/linux"))
CORPORA = {
  "repo": (REPO, os.environ.get("VORPAL_E2E_REPO_INDEX", f"{REPO}/.vorpal/index")),
  "kernel": (KERNEL, os.environ.get("VORPAL_E2E_KERNEL_INDEX", f"{KERNEL}/.vorpal/index")),
}

# (corpus, key, question, shape, required). `required` is the answer key: every entry must
# appear in the answer as a whole identifier or file name for the run to count as correct.
# Graph-shaped keys name the functions (from reading the source at the pinned commits);
# text-shaped keys name the files or the function holding the literal (from `git grep`).
# Line numbers are asked for but not graded, and extra items are not penalized.
QUESTIONS = [
  ("repo", "callers_tool_result", "Who calls `tool_result`? List every caller with its file and the line of the call.", "graph",
   # crates/mcp/src/router.rs:171 in tools_call_multi; crates/mcp/src/server.rs:399 in
   # Server's Handler::call_tool. postings_heal.rs mentions it only inside a string literal.
   ["tools_call_multi", "call_tool", "router.rs", "server.rs"]),
  ("repo", "reaches_run_install", "What does `run_install` reach through calls? List the functions it reaches (direct and transitive) with their files.", "graph",
   # crates/cli/src/mcp_install.rs: server_entry, targets, render_json and render_toml
   # directly; claude_desktop_config through the struct literal in targets.
   ["server_entry", "targets", "render_json", "render_toml", "claude_desktop_config"]),
  ("kernel", "callers_vfs_read", "Who calls `vfs_read`? List every caller with its file and the line of the call.", "graph",
   # fs/exec.c:828 read_code; fs/read_write.c:716 ksys_read and :764 ksys_pread64.
   ["read_code", "ksys_read", "ksys_pread64"]),
  ("kernel", "callees_vfs_read", "What does `vfs_read` call directly? List the callees with the line of each call.", "graph",
   # fs/read_write.c:554-582: the five function calls (access_ok and unlikely are macros,
   # f_op->read an indirect call; none of them is required).
   ["rw_verify_area", "new_sync_read", "fsnotify_access", "add_rchar", "inc_syscr"]),
  ("repo", "env_no_autowarm", "Which non-test source files under crates/ read the environment variable `VORPAL_NO_AUTOWARM`? List each file and the line that reads it.", "text",
   # crates/index/src/autowarm.rs:88, crates/index/src/trigrams.rs:492,
   # crates/mcp/src/server.rs:382; every other mention sets it in a test.
   ["autowarm.rs", "trigrams.rs", "server.rs"]),
  ("repo", "msg_enrolled_source", "Which function produces the error message `is not the enrolled source of project`? Give its file and the function's name.", "text",
   # crates/mcp/src/router.rs:161, inside tools_call_multi.
   ["tools_call_multi", "router.rs"]),
  ("kernel", "msg_kernel_panic", "Which function prints the message `Kernel panic - not syncing`? Give its file and the function's name.", "text",
   # kernel/panic.c:640 (and the :757 end marker), both inside vpanic.
   ["vpanic", "panic.c"]),
  ("kernel", "files_gfp_nofail_ext4", "Which files under fs/ext4 use the `__GFP_NOFAIL` allocation flag? List the files.", "text",
   ["extents.c", "extents_status.c", "mballoc.c", "page-io.c", "super.c"]),
]
SUFFIX = {
  "grep": " Use only Grep, Glob, Read (and rg/grep through Bash). Do not use any MCP tool. Reply with the answer only.",
  "mcp":  " Use the vorpal MCP tools. Reply with the answer only.",
  "cli":  " Use vorpal — its MCP tools or the vorpal CLI through the shell, whichever is cheaper. Reply with the answer only.",
}

# Shell commands that read the corpus without vorpal, denied in the cli arm.
SHELL_READERS = ("grep", "egrep", "fgrep", "rg", "ag", "find", "fd", "cat", "head", "tail", "sed", "awk",
                 "less", "more", "ls", "git", "xargs", "wc", "nl", "strings", "od")

def foreign_commands(command):
  """The segments of a shell command line that run something other than vorpal."""
  out = []
  command = re.sub(r"\d*>&\d+|&>>?|\d*>>?\s*\S+|<\s*\S+", " ", command)  # redirections are not commands
  for segment in re.split(r"\|\||&&|[;|&\n]", command):
    words = segment.strip().split()
    while words and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", words[0]):  # leading VAR=value
      words = words[1:]
    # any executable named vorpal, however its path is spelled (`$V/bin/vorpal` after `V=...`)
    if words and os.path.basename(words[0]) != "vorpal" and words[0] != VORPAL and not re.fullmatch(r"\d*>.*|2>&1", words[0]):
      out.append(words[0])
  return out

def grade(answer, required):
  """Whole-identifier matches only, so `ksys_read` is not satisfied by `ksys_readahead`."""
  found = [r for r in required if re.search(r"(?<![A-Za-z0-9_])" + re.escape(r) + r"(?![A-Za-z0-9_])", answer)]
  return {"correct": len(found) == len(required), "found": len(found), "required": len(required),
          "missing": [r for r in required if r not in found]}

def mcp_config(corpus, index):
  p = S / f"mcp-{corpus}.json"
  p.write_text(json.dumps({"mcpServers": {"vorpal": {"command": VORPAL, "args": ["mcp", "--index", index]}}}))
  return str(p)
EMPTY = S / "mcp-empty.json"; EMPTY.write_text(json.dumps({"mcpServers": {}}))
RESULTS = S / "results.json"
rows = json.loads(RESULTS.read_text()) if RESULTS.exists() else []

def parse_stream(stdout):
  """What a row takes from one run's stream-json: tool calls, the final answer, per-turn usage,
  shell commands, refused calls, and the shell segments that ran something other than vorpal
  (refused calls excluded). Shared by live runs and --regrade."""
  calls, result, answer, per_turn, shell, denied = [], None, "", [], [], 0
  bash_calls, refused_ids = {}, set()  # Bash tool_use id -> command; ids whose call was refused
  for line in stdout.splitlines():
    try: ev = json.loads(line)
    except Exception: continue
    if ev.get("type") == "assistant":
      m = ev.get("message")
      if isinstance(m, dict):
        u = m.get("usage") or {}
        per_turn.append({k: u.get(k) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")})
        for block in m.get("content", []) or []:
          if isinstance(block, dict) and block.get("type") == "tool_use":
            name = block.get("name", ""); inp = block.get("input", {})
            brief = name
            if name == "ToolSearch": brief = f"ToolSearch({inp.get('query','')})"
            elif name.startswith("mcp__vorpal__"): brief = name.replace("mcp__vorpal__", "") + (f"({inp.get('relation')})" if inp.get("relation") else "") + (f"[format={inp.get('format')}]" if inp.get("format") else "")
            elif name == "Bash":
              brief = "Bash(" + str(inp.get("command", ""))[:160] + ")"
              shell.append(str(inp.get("command", "")))
              bash_calls[block.get("id")] = str(inp.get("command", ""))
            calls.append(brief)
          elif isinstance(block, dict) and block.get("type") == "text":
            answer = block.get("text", "")
    elif ev.get("type") == "user":
      m = ev.get("message")
      for block in (m.get("content", []) or []) if isinstance(m, dict) else []:
        if isinstance(block, dict) and block.get("type") == "tool_result" and block.get("is_error"):
          text = json.dumps(block.get("content", ""))
          if "requires approval" in text or "has been denied" in text:
            denied += 1
            refused_ids.add(block.get("tool_use_id"))
    elif ev.get("type") == "result":
      result = ev
  foreign = sorted({c for i, s in bash_calls.items() if i not in refused_ids for c in foreign_commands(s)})
  return calls, result, answer, per_turn, shell, denied, foreign

def run(model, corpus, key, question, required, arm, run_idx, cold_intent):
  cwd, index = CORPORA[corpus]
  cmd = ["claude", "-p", question + SUFFIX[arm], "--model", model, "--effort", "high", "--output-format", "stream-json", "--verbose",
         "--setting-sources", "", "--no-session-persistence", "--strict-mcp-config"]
  if arm == "grep":
    cmd += ["--mcp-config", str(EMPTY), "--allowedTools", "Grep,Glob,Read,Bash(rg:*),Bash(grep:*)", "--disallowedTools", "Edit,Write,Agent"]
  elif arm == "mcp":
    cmd += ["--mcp-config", mcp_config(corpus, index), "--allowedTools", "mcp__vorpal", "--disallowedTools", "Grep,Glob,Read,Bash,Edit,Write,Agent"]
  else:
    # The fast-path note names the daemon's own executable by absolute path, so the shell
    # allowlist must match that spelling too — `Bash(vorpal:*)` alone denies the command.
    # Claude Code auto-approves read-only shell commands (grep, head, ...) outside the
    # allowlist, so without the deny list this arm can fall back to grep through the shell.
    cmd += ["--mcp-config", mcp_config(corpus, index), "--allowedTools", f"mcp__vorpal,Bash(vorpal:*),Bash({VORPAL}:*)",
            "--disallowedTools", "Grep,Glob,Read,Edit,Write,Agent," + ",".join(f"Bash({c}:*)" for c in SHELL_READERS)]
  load_1m = os.getloadavg()[0]  # wall depends on machine load; turns, tokens and cost do not
  t0 = time.time()
  try:
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)
    stdout, stderr, rc = proc.stdout, proc.stderr, proc.returncode
  except subprocess.TimeoutExpired as e:
    stdout = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
    stderr, rc = "timeout after 600 s", None
  wall = time.time() - t0
  calls, result, answer, per_turn, shell, denied, foreign = parse_stream(stdout)
  usage = (result or {}).get("usage", {}) or {}
  cc, cr, ci, co = (usage.get(k, 0) or 0 for k in ("cache_creation_input_tokens", "cache_read_input_tokens", "input_tokens", "output_tokens"))
  row = {"model_alias": model, "corpus": corpus, "question": key, "arm": arm, "run": run_idx, "cold_intent": cold_intent,
         "turns": (result or {}).get("num_turns"), "ts": sum(1 for c in calls if c.startswith("ToolSearch")),
         "tokens": ci + cr + cc, "cache_create": cc, "cache_read": cr, "input": ci, "output": co,
         "cost": (result or {}).get("total_cost_usd"), "wall_s": round(((result or {}).get("duration_ms") or wall * 1000) / 1000, 1),
         "models": sorted(((result or {}).get("modelUsage") or {}).keys()), "calls": calls, "per_turn": per_turn,
         "rc": rc, "answer": answer[:4000], "grade": grade(answer, required), "error": (result or {}).get("is_error"),
         # foreign_shell: non-vorpal commands in shell calls that RAN (refused calls excluded)
         "shell": shell, "foreign_shell": foreign if arm != "grep" else [],
         "denied_calls": denied, "load_1m": round(load_1m, 1),
         "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0))}
  stem = f"{model}-{corpus}-{key}-{arm}-run{run_idx}"
  (S / f"{stem}.stream.jsonl").write_text(stdout)
  if stderr: (S / f"{stem}.stderr").write_text(stderr)
  return row

def spread(values):
  """Median with the observed range: with a handful of runs per cell, an interval would claim
  more than the sample holds, so the table shows every run's span instead."""
  vs = [v for v in values if v is not None]
  if not vs: return None
  return {"median": statistics.median(vs), "min": min(vs), "max": max(vs), "n": len(vs)}

if REGRADE:
  keys = {(c, key): required for c, key, q, shape, required in QUESTIONS}
  for row in rows:
    stem = f"{row.get('model_alias', 'opus')}-{row['corpus']}-{row['question']}-{row['arm']}-run{row['run']}"
    _, _, answer, _, _, denied, foreign = parse_stream((S / f"{stem}.stream.jsonl").read_text())
    row["grade"] = grade(answer, keys[(row["corpus"], row["question"])])
    row["denied_calls"] = denied
    row["foreign_shell"] = foreign if row["arm"] != "grep" else []
  RESULTS.write_text(json.dumps(rows, indent=1))
  print(f"regraded {len(rows)} rows from their transcripts")

if NOT_BEFORE:
  while time.time() < NOT_BEFORE:
    time.sleep(min(30, NOT_BEFORE - time.time()))
# Arms interleave run by run: on a shared machine the load drifts over a long run, and running
# the arms one after another hands that drift to whichever arm ran first (2026-11-26: the 1-minute
# load fell from ~82 under the grep arm to ~16 under the cli arm). Each arm's prefix stays cached
# across the interleave (1-hour TTL), so warm runs stay warm.
for model in MODELS:
  for corpus in ("repo", "kernel"):
    opened = set()  # arms whose model+arm+corpus group has had its first run
    for c, key, q, shape, required in QUESTIONS:
      if c != corpus: continue
      if ONLY and f"{c}:{key}" != ONLY: continue
      start = {}
      for arm in ARMS:
        done = [x["run"] for x in rows if x.get("model_alias", "opus") == model and x["corpus"] == c and x["question"] == key and x["arm"] == arm]
        start[arm] = (max(done) + 1) if done else 1  # appending to an existing results.json continues the numbering
      for i in range(RUNS):
        for arm in ARMS:
          r = start[arm] + i
          cold_intent = arm not in opened and r == 1
          row = run(model, corpus, key, q, required, arm, r, cold_intent); rows.append(row)
          RESULTS.write_text(json.dumps(rows, indent=1))
          g = row["grade"]
          print(f"{model:6} {corpus:6} {key:22} {arm:4} run{r} {'COLD' if cold_intent else 'warm'} {'RIGHT' if g['correct'] else 'WRONG'} {g['found']}/{g['required']} turns={row['turns']} tokens={row['tokens']:,} cost={row['cost']} wall={row['wall_s']} load={row['load_1m']} models={row['models']} calls={' | '.join(row['calls'])}", flush=True)
          opened.add(arm)

# summary: per (model, question, arm), correct count over every run; turns, tokens, cost and
# wall over the warm runs, as median and observed range.
fmt = lambda s, f="{}": "-" if not s else (f.format(s["median"]) + " [" + f.format(s["min"]) + "–" + f.format(s["max"]) + "]")
summary = []
print("\n== summary (this invocation's models and arms) ==")
for model in MODELS:
  for c, key, q, shape, required in QUESTIONS:
    for arm in ARMS:
      cell = [r for r in rows if r.get("model_alias", "opus") == model and r["corpus"] == c and r["question"] == key and r["arm"] == arm]
      if not cell: continue
      warm = [r for r in cell if not r["cold_intent"]]
      cold = [r for r in cell if r["cold_intent"]]
      right = sum(1 for r in cell if (r.get("grade") or {}).get("correct"))
      entry = {"model_alias": model, "models": sorted({m for r in cell for m in r["models"]}), "corpus": c, "question": key, "shape": shape, "arm": arm,
               "runs": len(cell), "correct": right, "missing": sorted({m for r in cell for m in (r.get("grade") or {}).get("missing", [])}),
               "foreign_shell_runs": sum(1 for r in cell if r.get("foreign_shell")), "denied_calls": sum(r.get("denied_calls", 0) for r in cell),
               "warm": {k: spread([r.get(k) for r in warm]) for k in ("turns", "tokens", "cost", "wall_s", "load_1m")},
               "cold_cost": cold[0]["cost"] if cold else None, "cold_cache_create": cold[0]["cache_create"] if cold else None}
      summary.append(entry)
      w = entry["warm"]
      print(f"{model:6} {c:6} {key:22} {arm:4} correct {right}/{len(cell)}  warm n={len(warm)} turns {fmt(w['turns'])} tokens {fmt(w['tokens'], '{:,.0f}')} cost {fmt(w['cost'], '{:.3f}')} wall {fmt(w['wall_s'], '{:.1f}')}"
            + (f"  missing {entry['missing']}" if entry["missing"] else "")
            + (f"  non-vorpal shell in {entry['foreign_shell_runs']} runs" if entry["foreign_shell_runs"] else "")
            + (f"  {entry['denied_calls']} denied calls" if entry["denied_calls"] else ""))
# The README's table: each model x question shape x arm, pooling that shape's questions.
pooled = []
print("\n== pooled by question shape ==")
for model in MODELS:
  for shape in ("graph", "text"):
    keys = {(c, key) for c, key, q, sh, required in QUESTIONS if sh == shape}
    for arm in ARMS:
      cell = [r for r in rows if r.get("model_alias", "opus") == model and (r["corpus"], r["question"]) in keys and r["arm"] == arm]
      if not cell: continue
      warm = [r for r in cell if not r["cold_intent"]]
      right = sum(1 for r in cell if (r.get("grade") or {}).get("correct"))
      entry = {"model_alias": model, "shape": shape, "arm": arm, "runs": len(cell), "correct": right,
               "warm": {k: spread([r.get(k) for r in warm]) for k in ("turns", "tokens", "cost", "wall_s", "load_1m")}}
      pooled.append(entry)
      w = entry["warm"]
      print(f"{model:6} {shape:5} {arm:4} correct {right}/{len(cell)}  turns {fmt(w['turns'])} tokens {fmt(w['tokens'], '{:,.0f}')} cost {fmt(w['cost'], '{:.3f}')} wall {fmt(w['wall_s'], '{:.1f}')} load {fmt(w['load_1m'], '{:.0f}')}")
(S / "summary.json").write_text(json.dumps({"cells": summary, "pooled": pooled}, indent=1))
