<p align="center">
  <a href="docs/assets/brand/vorpal-blade-preview.png">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/vorpal-blade-dark.svg">
      <source media="(prefers-color-scheme: light)" srcset="docs/assets/brand/vorpal-blade-light.svg">
      <img src="docs/assets/brand/vorpal-blade-light.svg" alt="Vorpal logo: the original blade and rounded hilt with floral engraving" width="54" height="90">
    </picture>
  </a>
</p>

<h1 align="center">vorpal</h1>
<p align="center"><em>Code analysis and search, swift and sharp.</em></p>

Vorpal indexes a codebase into a knowledge graph and answers questions about it: who calls
this, what implements that, where is the code that does X. It is one binary with 49
tree-sitter grammars compiled in, a structural search and rewrite engine built on [ast-grep],
hybrid semantic search, and an MCP server so coding agents can use all of it.

Point it at a repository:

```console
$ vorpal index .
parsed 355 files (0 replayed from cache) → 9795 nodes; refs: 10619 resolved, 1508 ambiguous, 7748 external, 8826 masked
index: ./.vorpal/index

$ vorpal graph callers resolve_import_path
resolve [Method] ./crates/resolve/src/resolver.rs

$ vorpal graph implementors FileExtractor
OutlineExtractor [Struct] ./crates/ingest/src/outline_extractor.rs

$ vorpal search "stat manifest change detection"
0.0167  FileStat [Struct] ./crates/ingest/src/manifest.rs

$ vorpal mcp          # serve all of the above to agents over MCP (stdio)
```

*The output above is captured from running vorpal on its own repository.*

## Install

### Prebuilt binary (recommended)

Every [release](https://github.com/hyper-light/vorpal/releases) attaches one binary per
platform. Download it and make it executable; there is no archive to unpack.

```sh
# macOS (Apple Silicon); other platforms in the table below
curl -L -o vorpal https://github.com/hyper-light/vorpal/releases/latest/download/vorpal-macos-arm64
chmod +x vorpal && sudo mv vorpal /usr/local/bin/
vorpal --help
```

| Platform | Asset |
|---|---|
| macOS Apple Silicon | `vorpal-macos-arm64` |
| macOS Intel | `vorpal-macos-x64` |
| Linux x64 (glibc) | `vorpal-linux-x64` |
| Linux ARM64 (glibc) | `vorpal-linux-arm64` |
| Linux x64 (static/musl) | `vorpal-linux-x64-musl` |
| Linux ARM64 (static/musl) | `vorpal-linux-arm64-musl` |
| Windows x64 | `vorpal-windows-x64.exe` |
| Windows ARM64 | `vorpal-windows-arm64.exe` |

### npm (cross-platform, global CLI)

```sh
npm install -g @hyper-light/vorpal-cli   # installs the vorpal binary for your platform
```

### From source (any platform, Rust 1.98+)

```sh
git clone https://github.com/hyper-light/vorpal && cd vorpal
cargo build --release -p vorpal
sudo mv target/release/vorpal /usr/local/bin/   # or add to PATH
```

More detail (PATH setup, verifying, troubleshooting): **[docs/getting-started.md](docs/getting-started.md)**.

## Quickstart

Run from your project root and the defaults line up:

```console
$ cd my-project
$ vorpal index .                        # build ./.vorpal/index (incremental on re-runs)
$ vorpal search "parse http request"    # hybrid semantic search
$ vorpal graph callers handle_request   # who calls this?
```

> `vorpal index <dir>` writes to `<dir>/.vorpal/index`; `search` and `graph` read
> `./.vorpal/index` relative to your shell. Index `.` from the project root and they match.
> Otherwise pass `--index <dir>/.vorpal/index` to queries.

## Use it with an AI agent (MCP)

`vorpal mcp` is a [Model Context Protocol] server over stdio (revision 2026-07-28, with the
`initialize` handshake kept for older clients). It gives Claude, Codex, Cursor, and other
agents tools for callers, references, reachability, semantic and structural search, and
verbatim source. It builds the index if needed and keeps it current while it runs. What
it saves an agent against plain grep and read, in turns and tokens, is measured under
[How does it compare?](#how-does-it-compare).

The short route, from your project root, writes the config for every client it finds:

```sh
vorpal mcp install            # or --client claude-code|claude-desktop|codex|cursor|vscode|windsurf
```

By hand:

**Claude Code**
```sh
claude mcp add vorpal -- vorpal mcp --index /abs/path/to/project/.vorpal/index
```

**Claude Desktop**, in your MCP config:
```json
{
  "mcpServers": {
    "vorpal": { "command": "vorpal", "args": ["mcp", "--index", "/abs/path/to/project/.vorpal/index"] }
  }
}
```

**Codex CLI**, in `~/.codex/config.toml`:
```toml
[mcp_servers.vorpal]
command = "vorpal"
args = ["mcp", "--index", "/abs/path/to/project/.vorpal/index"]
```

**Cursor and other JSON clients** use the same `mcpServers` block as Claude Desktop (Cursor reads
it from `.cursor/mcp.json`).

> Use an absolute index path: MCP clients launch the server without a working directory. If
> `vorpal` is not on the client's `PATH`, use the binary's absolute path as `command`.
> Claude Code loads each MCP tool's schema in a turn of its own the first time a tool is
> used; the trade-offs of keeping them resident are in [docs/mcp.md](docs/mcp.md).

What an agent does with it: it asks `graph` who calls `vfs_read` and gets the three
callers as resolved edges with their call-site lines, in one call. `snippet` returns a
definition's body, verified against the file; `reachable` what it reaches; `search` finds a
definition from a name or a description; `text_search` is grep with the enclosing symbol on
every line; `code_search` runs an ast-grep pattern over the tree in tens of milliseconds,
because a trigram index says which files can match. Every answer is the complete set at the
grade its rows state, so none of them needs a grep to confirm it. What that saves against
grep and read is measured under [How does it compare?](#how-does-it-compare): on the kernel
a callers question is 0.12 ms and three records against 0.96 s of rescanning 75,954 files and
13 lines to sift, and the callers question that takes Claude Code three to six turns with grep
takes three over MCP or two via the CLI.

Tools that return records page with cursors and take `format: "lean" | "toon" | "ids"`;
`graph` callers and callees rows carry the call-site line, so "who calls X" and "what does X
call" are one call each. The whole listing stays under 12 KB on the wire (a test gates it),
because a client either loads each schema in a model turn or carries the listing in every
turn; the server's instructions also carry the CLI one-liner for its index, so a client with
a shell can answer a single lookup in two turns with no schema load. `--profile
scout|local|analysis|full` limits the tool set for read-only agents. The tool list and the
wire contract: **[docs/mcp.md](docs/mcp.md)**.

## Filtering

Every query can be limited to part of the codebase. Pass `--within` on the command line,
or `within` over MCP, and the answer only includes matches under that path. Everything
else is counted, so you can see how much was excluded.

Here is how that plays out on the Linux kernel.

Suppose you want to see every place ext4 calls `kmalloc`. Across the whole kernel there
are 2,440 callers, far more than you want to read. Limit the answer to the ext4 directory:

```console
$ vorpal graph callers kmalloc --all --within fs/ext4
records[14]:name	kind	path	grade	class	exported	id	site	site_line
root: ~/linux/fs/ext4/
  ext4_fc_snapshot_inode	Function	fast_commit.c	heuristic	source	F	2355993	snap = kmalloc(struct_size(snap, inode_buf, inode_len), GFP_NOFS);	1138
  ext4_acl_to_disk	Function	acl.c	heuristic	source	F	2745841	ext_acl = kmalloc(sizeof(ext4_acl_header) + acl->a_count *	98
  ext4_get_acl	Function	acl.c	heuristic	source	T	2745842	value = kmalloc(retval, GFP_NOFS);	167
  ...
outside scope: 2426 rows not listed
```

You get the 14 callers inside ext4, each with its file and line number, and a note that
2,426 callers elsewhere were left out.

An agent using vorpal over MCP asks the same way:

```json
{ "relation": "callers", "name": "kmalloc", "all": true, "within": "fs/ext4" }
```

It receives the 14 rows plus `outsideScope: 2426`. Filtering matters more for agents than
for people. An unfiltered page of 100 callers is 22 KB of JSON, and an agent that reads
it usually starts poking at code in `drivers/` that has nothing to do with the task.

You can exclude paths as well as include them, and drop test files:

```console
$ vorpal graph callers kmalloc --all --within fs --except fs/ext4 --no-tests
records[100]:name	kind	path	grade	class	exported	id	site	site_line
root: ~/linux/fs/
  load_elf_phdrs	Function	binfmt_elf.c	heuristic	source	F	342930	elf_phdata = kmalloc(size, GFP_KERNEL);	540
  load_elf_binary	Function	binfmt_elf.c	heuristic	source	F	342941	elf_interpreter = kmalloc(elf_ppnt->p_filesz, GFP_KERNEL);	894
  ...
outside scope: 2031 rows not listed
```

This covers all of `fs/` except ext4 and skips anything that looks like a test. Over MCP
the same request uses a `scope` object. Its `classes` field chooses which kinds of file
to keep: source, test, vendored, or generated.

```json
{ "relation": "callers", "name": "kmalloc", "all": true,
  "scope": { "within": ["fs"], "except": ["fs/ext4", "fs/btrfs"], "classes": ["source"] } }
```

You can also filter by what changed. This asks for callers of `kmalloc` in the files
modified by the last three commits:

```json
{ "relation": "callers", "name": "kmalloc", "all": true, "scope": { "changed_since": "HEAD~3" } }
```
```json
{ "total": 3, "outsideScope": 2437, "scope": { "changedSince": "HEAD~3", "changedFiles": 38 },
  "records": [ { "name": "alloc_pvd", "path": "block/partitions/aix.c", "site_line": 118 },
               { "name": "alloc_lvn", "path": "block/partitions/aix.c", "site_line": 143 },
               { "name": "bio_kmalloc", "path": "block/bio.c", "site_line": 641 } ] }
```

Three callers, all in `block/`. `changed_since` accepts any git ref. Use `"worktree"` for
files with uncommitted changes.

An agent does not need to repeat the filter on every call. It can set one for the whole
session with the `scope` tool:

```json
{ "within": ["fs"], "classes": ["source"] }
```

After that, every search and graph query stays inside `fs/` until the agent clears the
filter with `scope { "clear": true }`, or passes `within: []` to go outside it for a
single call. To prevent an agent from widening out of its assigned area, lock the session
scope with `scope { "within": ["fs"], "lock": true }` (a one-way ratchet that can narrow
further but never widen or clear), or enforce an immutable operator/harness ceiling via
`VORPAL_SCOPE_POLICY` or `<index_dir>/scope.policy.json`. Claude Code passes its
workspace roots to vorpal automatically, so an agent opened in a subdirectory starts out
filtered to that subdirectory.

Two more filters are useful when you are reading code rather than changing it.

`reachable` follows calls outward from a function. By default it goes one hop and tells
you how much more there is:

```json
{ "name": "vfs_read", "direction": "out" }
```
```json
{ "total": 7, "frontier": 8, "maxDepth": 1,
  "records": [ { "name": "rw_verify_area", "path": "fs/read_write.c", "depth": 1 },
               { "name": "new_sync_read", "path": "fs/read_write.c", "depth": 1 }, ... ] }
```

`vfs_read` calls seven functions directly, and eight more sit one hop further out. Raise
`max_depth` to go further, or set it to 0 for the whole call tree.

`@dir` limits the answer to the directory a function lives in, which is a quick way to
see how it is used locally:

```console
$ vorpal graph callers vfs_read --within @dir
records[3]:name	kind	path	grade	class	exported	id	site	site_line
root: ~/linux/fs/
  ksys_read	Function	read_write.c	exact	source	T	1854879	ret = vfs_read(fd_file(f), buf, count, ppos);	716
  ksys_pread64	Function	read_write.c	exact	source	T	1854881	return vfs_read(fd_file(f), buf, count, &pos);	764
  read_code	Function	exec.c	constrained	source	T	7606224	ssize_t res = vfs_read(file, (void __user *)addr, len, &pos);	828
```

`@file` does the same for the function's own file, and `@package` for the package it
belongs to; all three also work in `except`, and path entries accept iterative globs such
as `**/*.rs`.

Search works the same way. Asking for three results inside `fs/ext4` gives you three
results from ext4, not three results from the whole tree with the rest filtered out:

```console
$ vorpal search "read file into user buffer" -k 3 --within fs/ext4
0.0167  ~/linux/fs/ext4/xattr_user.c [File] ~/linux/fs/ext4/xattr_user.c
0.0164  ext4_xattr_user_list [Function] ~/linux/fs/ext4/xattr_user.c
0.0161  ext4_xattr_user_get [Function] ~/linux/fs/ext4/xattr_user.c
```

`text_search`, `code_search`, `structural_search`, `rule_search`, `data_flow`,
`dead_code`, `node`, `snippet`, and `mentions: true` accept and enforce the same filters.
You can also filter by symbol kind (`"kinds": ["Function", "Method"]`, `"except_kinds"`),
file class exclusions (`"exclude_classes": ["test", "generated"]`), or language
(`"langs": ["rust", "python"]`), and replies include an `outsideScopeByDir` breakdown
alongside `outsideScope`. On the command line the same filters are `--within`, `--except`,
`--no-tests`, `--class`, and `--changed-since`; the Node and Python bindings take them as
a `scope` option or keyword arguments ([docs/typescript.md](docs/typescript.md),
[docs/python.md](docs/python.md)).

A few things stay true no matter what you filter. The filter only changes which rows
come back, not how the graph is walked, so a caller that is only reachable through an
excluded file is still found. A filter path that does not exist is an error rather than a
silent empty result. Every reply includes a `radius` field with the number of files and
directories the session has touched so far, which is a useful check on an agent that has
wandered.

Filtering also cuts work on graph, text, and structural queries, because they only visit
the filtered part of the tree (hybrid search over-fetches to fill `k` inside the scope).
Kernel index, one warm daemon, medians of 20 calls (**v0.12.0**, `fc1fe41`, 2026-12-18):

| Query | Whole tree | Within `fs` | Within `fs/ext4` |
|---|---:|---:|---:|
| `graph callers kmalloc`, page of 100 | 46.8 ms, 22.5 KB | 10.0 ms | **3.0 ms**, 5.0 KB |
| `search "read file into user buffer"`, k = 8 | 3.4 ms | 3.3 ms | **2.2 ms** |
| `text_search kmalloc\(` | 23.9 ms, 3,390 matches | 4.4 ms, 490 matches | **1.3 ms**, 15 matches |
| `code_search kmalloc($A, $B)`, k = 10 | 29.6 ms | 13.0 ms | **10.1 ms** |

The full list of filter options is in [docs/mcp.md](docs/mcp.md#scope-rings-and-radius).

## Language packages

The pattern engine and index API are also available as libraries:

```sh
pip install vorpal-py                    # Python  → import vorpal_py
npm install @hyper-light/vorpal-node     # Node.js (native)
npm install @hyper-light/vorpal-wasm     # browser / portable
```

→ **[Python quickstart](docs/python.md)** · **[TypeScript/JS quickstart](docs/typescript.md)**

## CLI reference

| Command | What it does |
|---|---|
| `vorpal index [src] [--out DIR] [--verify]` | Build/refresh the knowledge-graph index |
| `vorpal search <query> [-k N] [--index DIR]` | Hybrid (name + semantic + graph) search |
| `vorpal graph <verb> [name] [--index DIR]` | `callers` `callees` `refs` `importers` `implementors` `typeusers` `similar` `observed` `node` `reachable` `flows` `snippet` `schema` `dead` `coverage` `impact` `diff` `architecture` |
| `vorpal query '<cypher>' [--index DIR]` | Cypher-shaped read-only graph queries (`MATCH … WHERE … RETURN … LIMIT`) |
| `vorpal run -p <pattern> [-l lang] [-r fix]` | One-off structural search/rewrite (default command) |
| `vorpal scan [-r rule.yml] [--format github]` | Run configured YAML rules across a project |
| `vorpal outline [paths] [--view signatures]` | File structure: symbols, members, imports/exports |
| `vorpal enable semantic-f16\|semantic-f32` · `disable` · `tune --queries FILE` | Install the neural encoder (274 MB / 547 MB); or measure every ranking tier on your own labelled queries and enable what wins |
| `vorpal mcp [--index DIR]` | Serve the MCP server over stdio |
| `vorpal test` · `new` · `lsp` · `grammars` · `completions` | Rule testing, scaffolding, LSP, grammar list, shell completions |

Every command with examples: **[docs/getting-started.md](docs/getting-started.md)**.

## Performance

Numbers below are release builds on an Apple M5 Max (18 cores, 128 GB, macOS 26.4.1,
rustc 1.98.0). The 16-cell search-quality table (`evals/results/searcheval/readme/`) was
re-measured 2026-12-18 with **v0.12.1** (`fc361f6`). The daemon query-latency / memory /
disk table, one-shot CLI times, filtering table, 15-repo `index17` table, kernel edit
lanes, daemon save latency, large-file walk-splice table, structural search table,
`vorpal scan` vs `ripgrep` table, per-call MCP vs `rg + read` table, and the 240-run
Opus 5.5 + Sonnet 5.5 agent cost table (`evals/results/agent-e2e/2026-12-18/`) were
measured 2026-12-18 with **v0.12.0** (`fc1fe41`; `v0.12.1` is patch-identical in runtime
hot paths, adding Windows MSVC stubs, Ubuntu git-config test isolation, and checkout-path
invariance). The tgrep 102-query text-search row and tgrep / `codebase-memory-mcp`
comparison tables are from their pinned dates (`2026-09-07` / `2026-09-14`, noted inline).
Every dataset is pinned by commit.

Times are wall-clock for the whole CLI invocation, process start included. Cold times are
the best of three runs. Historical baseline runs (`v0.8.4` / `v0.9.0`) waited for an 88 %
CPU-idle quiet gate; the 2026-12-18 **v0.12.0** multi-core suites (`index17`, kernel edit
lanes, daemon save latency, `vorpal scan`, `if ($C) return $X;`) ran on a shared machine
(`load1` 7.5–27.2, `not_quiet: true`), so their wall times are conservative upper bounds
against an idle host (historical quiet-gate figures are cited beside them and in
`docs/wip/BENCHMARKS.md`), while file/node counts, peak RSS, disk footprints, warm
single-threaded latency, and interleaved agent E2E accuracy/turns/tokens/cost are
unaffected.

Indexing always builds the full graph: calls, imports, types, data flow, near-clone
pairs, request-to-route links, co-change history. Each number covers the whole product,
not a symbol table. Method and history: `docs/wip/BENCHMARKS.md`.

### How long does indexing take?

```
vorpal index <source-tree> --out <index-dir>
```

| Linux kernel @ `1590cf032971` (75,954 files parsed of 94,843 tracked, ~30 M LOC) | v0.12.0 (`fc1fe41`)* |
|---|---|
| Cold index → **8,894,236 nodes** (`3.0–3.1 GB` RSS, `5.04 GB` disk) | **13.9 s** (`14.7 s` best-of-3 under load; `8.1 s` / `6.1 GB` v0.9.0 quiet) |
| Edit a function body, re-index | **0.53 s** (`1.47 s` phase-traced; `0.4 s` v0.9.0 quiet) |
| Edit a comment only | **0.55 s** (`1.52 s` phase-traced; `0.2 s` v0.9.0 quiet) |
| Add a function | **1.17 s** (`6.40 s` phase-traced; `0.9 s` v0.9.0 quiet) |
| `touch` one file (content unchanged) | **0.42 s** (`0.2 s` v0.9.0 quiet) |
| Nothing changed | **0.15 s** (`0.13 s` v0.9.0 quiet) |

The edit rows are medians of three saves to `fs/read_write.c` on a scratch copy of the
kernel (`evals/edit_classes.py`; untraced restore timings beside phase-traced `wall_s`
under shared host load). A body edit or a comment change replays only that file against
the carried graph. Adding a definition takes the defs-changed compose: the changed file is
re-resolved against the carried include graph and the definitions it affects are patched
in place, and the result is checked to equal a from-scratch build of the same tree.

Fifteen other repositories, shallow-cloned at their pinned commits and profiled on
**v0.12.0** (`fc1fe41`, best of 3 cold / median of 3 unchanged, under shared host load\*).
"Files parsed" counts files a grammar handled, not everything tracked; the kernel row uses
the same rule.

| Repo | Language | Files parsed | Nodes | Cold (v0.12.0\*) | Unchanged | Peak RSS | Cold disk |
|---|---|---:|---:|---:|---:|---:|---:|
| llvm/llvm-project `d37814473` | C++ | 86,124 | 1,495,352 | 12.86 s | 0.40 s | 1.88 GB | 1.43 GB |
| ziglang/zig `738d2be9` | Zig | 17,025 | 1,092,205 | 8.52 s | 0.04 s | 2.16 GB | 0.57 GB |
| JetBrains/kotlin `9f27f51dd` | Kotlin | 75,448 | 801,099 | 8.54 s | 0.47 s | 1.07 GB | 0.68 GB |
| kubernetes/kubernetes `bce953e8` | Go | 26,641 | 692,828 | 2.36 s | 0.11 s | 0.94 GB | 0.50 GB |
| dotnet/roslyn `4cac4334` | C# | 19,522 | 491,078 | 2.23 s | 0.10 s | 1.28 GB | 0.34 GB |
| rust-lang/rust `5db7f4be8` | Rust | 41,607 | 464,193 | 2.94 s | 0.10 s | 1.63 GB | 0.35 GB |
| WordPress/WordPress `c195362` | PHP | 4,195 | 286,824 | 1.80 s | 0.02 s | 2.12 GB | 0.15 GB |
| apache/spark `06539777` | Scala | 11,512 | 254,937 | 1.95 s | 0.08 s | 0.83 GB | 0.24 GB |
| apache/kafka `6e4c555`¹ | Java | 7,246 | 209,131 | 0.7 s | 0.04 s | — | — |
| vercel/next.js `483f8420` | TS/JS | 27,216 | 204,803 | 1.17 s | 0.28 s | 0.56 GB | 0.13 GB |
| ghc/ghc `44d7788f` | Haskell | 15,837 | 178,486 | 1.29 s | 0.05 s | 0.62 GB | 0.11 GB |
| python/cpython `b86a41cbf63` | Python/C | 3,841 | 163,712 | 1.00 s | 0.02 s | 0.76 GB | 0.16 GB |
| rails/rails `4130768` | Ruby | 3,952 | 66,972 | 0.38 s | 0.03 s | 0.49 GB | 0.07 GB |
| neovim/neovim `d423675`¹ | C/Lua | 1,476 | 40,507 | 0.2 s | 0.01 s | — | — |
| vuejs/core `d63616c` | Vue/TS | 626 | 11,220 | 0.14 s | 0.01 s | 0.14 GB | 0.01 GB |

This repository (`fc1fe41`, **v0.12.0**): **1,968** files parsed of 2,959 tracked →
**85,733 nodes**, **0.76 s** cold best-of-3 (`0.84 s` single-run, **0.74–0.75 GB** peak RSS,
**0.08 GB** cold generation), **0.02 s** unchanged — over **10× faster and 15× lower peak
RSS** than v0.11.0 (`8.5 s`, `12.0 GB` RSS, `0.86 GB` disk) because 31-grammar static
data-table exclusion (`data_tables.rs`) skips giant generated tree-sitter parse tables
across the 49 vendored grammars.

Disk & memory: the kernel cold generation is **5.04 GB**, most of it a parsed-product
cache that makes the sub-second edits above possible; warming the search tiers on top
brings the full index to **8.85 GB** default / **9.60 GB** learned / **10.50 GB** with the
neural encoder and dense sidecars (table below). The previous generation is kept until the
next commit, then swept. Indexer peak RSS on the kernel dropped in half from `6.0 GB`
(v0.11.0) to **3.0–3.1 GB** (v0.12.0).

\* Shared host load (`load1` 7.5–27.2, `not_quiet: true`) during the 2026-12-18 `v0.12.0`
multi-core sweep; quiet-gate v0.8.4 reference times (e.g., `llvm-project 7.3 s`, `zig
5.6 s`, `kotlin 2.5 s`, `kubernetes 1.9 s`) are in `docs/wip/BENCHMARKS.md`.
¹ `apache/kafka 6e4c555` and `neovim/neovim d423675` returned HTTP 422 from GitHub on
2026-12-18 re-clone, so their v0.8.4 pinned rows are kept unchanged. To re-run a pinned
row, fetch by full SHA (`git fetch --depth 1 origin <sha>`); GitHub refuses abbreviated
SHAs.

### Does it stay current while I edit?

Yes. `vorpal mcp` watches the tree and re-indexes changed files as you save. Changes
apply incrementally, including to the semantic-search tier, so a save never re-parses the
tree. Round trips measured from the client side on a warm kernel daemon (**v0.12.0**,
`fc1fe41`, 2026-12-18); the save rows are medians of seven saves to `fs/read_write.c` on a
scratch copy of the kernel, polled every 20 ms until the daemon's answer showed the edit
(each save commits a new generation):

| Operation | Time |
|---|---|
| Graph query (`graph`, `node`, …) | **0.22 ms** (`0.12 ms` `callers vfs_read`) |
| Hybrid search (default tier, BM25 gated on; per-tier table below) | **5.5 ms** |
| Server start → answering queries on an existing index | immediate |
| First search after start (ranking tier warm-up, once) | **19.4 ms** (`postings.bin` v10 mmap, down from `0.31 s`) |
| Save a file → answers include the change (`v0.12.0`, shared load) | **1.5 s** steady / 1.68 s all-7 (new function) · **2.55 s** steady / 2.89 s all-7 (body edit) *(v0.10.0 quiet: 1.3 s / 2.2 s)* |

After a save commits, the daemon rebuilds the committed generation's name index in the
background (about 4 s on the kernel). A name search in that window takes the exact scan
over every name instead, 150 ms on the kernel, and ranks the same.

Repositories with multi-megabyte source files get two compounding optimizations in a
long-lived process (the MCP daemon, a watch loop, an SDK server calling `indexBuild` per
save): 31-grammar static data-table exclusion skips giant generated parse tables up front,
and files over 1 MiB keep their parse state so a save re-parses only the changed region
and re-walks only the edited definition. Measured on **v0.12.0** (`fc1fe41`, 2026-12-18,
8 rounds; every round checked byte-for-byte against a full re-extraction):

| Edited file (per save) | Fresh | Tree cache only (rounds 2–8) | + walk splice (rounds 2–8) |
|---|---:|---:|---:|
| 54 MB generated C (`tree-sitter-julia` parser) | 266–304 ms | 223–267 ms (prime 307 ms) | **232–254 ms** (prime 298 ms) |
| 17 MB generated C (`tree-sitter-cpp` parser) | 85–93 ms | 74–85 ms (prime 102 ms) | **67–77 ms** (prime 104 ms) |
| 1.4 MB hand-written C (CPython `Parser/parser.c`) | 109–118 ms | 32–34 ms (prime 131 ms) | **7–8 ms** (prime 128 ms) |

Static data-table exclusion alone brought the 54 MB `julia` parser from `4.5 s` fresh
(v0.10.0) down to **`0.27–0.30 s`**, and the 17 MB `cpp` parser from `1.4 s` down to
**`0.09 s`**; on hand-written C (`Parser/parser.c`), walk splicing cuts saves from
`112 ms` fresh to **`7–8 ms`**. The granularity is the enclosing definition: an edit
inside one giant definition re-walks that definition. Walk splicing currently ships for C;
if any splice check fails, the file falls back to a full walk. One-shot CLI builds are
unaffected because nothing is retained unless a file is parsed again. `VORPAL_TREE_CACHE=0`
disables retention, `VORPAL_WALK_REUSE=0` disables only the splice; `_MIN` and `_BUDGET`
set the 1 MiB floor and the 256 MiB budget.

### How fast is structural search?

`code_search` and `structural_search` run an ast-grep pattern over the indexed tree. The
daemon keeps a trigram index of the source, so a pattern only visits files that contain
its literals. Inside a file it parses only the top-level statements that contain the
literal; the index records where each statement starts. A statement tree-sitter had to
recover from is parsed with its whole file, so the result is the same as parsing every
file whole. A test compares the two on fixtures, and every kernel row below was checked
the same way. `text_search` is grep over the same index; each line comes back with the
symbol it sits in.

Linux kernel (and CPython for the Python row), one warm daemon, median of 3 calls
(**v0.12.0**, `fc1fe41`, 2026-12-18):

| Query | Before the text index | Now (v0.12.0) |
|---|---:|---:|
| `code_search kmalloc($A, $B)`: 2,715 calls, each with its function | 4.3 s | **28.6 ms** warm (154 ms med incl. cold page-in) |
| `code_search kfree($A)`: 40,499 calls | — | **97.8 ms** |
| `structural_search kmalloc($A, $B)` | 4.1 s, stopped at 100 | **29.0 ms**, all 2,715 |
| `code_search $R = schedule_timeout($A)` (72 matches) | 4.4 s | **9.6 ms** |
| `code_search os.path.join($A, $B)` in Python (1,799 matches), repeat | — | **5.2 ms** (first call 247 ms) |
| `code_search if ($C) return $X;`: 381,811 matches, first call then repeat | — | 5.4 s, then **0.69 s** *(shared load; 3.3 s / 0.4 s v0.10.0 quiet)* |
| `text_search`, tgrep's 102-query suite, per query (v0.10.0) | — | **13 ms** (tgrep 21 ms, ripgrep about 1 s) |

Call patterns whose arguments are all metavariables, such as `f($A, $B)`, `f()`, or
`f($$$)`, need no parse at all. The index records every call with its argument count, so
the answer comes from the graph's own call references. Calls that tree-sitter had to
recover inside still go through the parser. A pattern run twice replays the unchanged
parts from a memo, so after an edit only the changed files are parsed again. The full
tables and the rules behind them are in `docs/wip/BENCHMARKS.md`.

The graph and the text index also answer two questions neither can alone. `graph` with
`mentions: true` lists every place a name appears in text outside the files the graph
already answered with, so an empty list before a rename means nothing was missed.
`text_search` with `symbol` searches one definition's source and nothing else.

### Is search any good?

```
vorpal search "socket buffer alloc" -k 10 --index <index-dir>
echo "semanticTier: learned" >> vorpalconfig.yml # train a ranking model on this corpus at the next index
vorpal enable semantic-f16                       # install the 274 MB neural encoder (or semantic-f32, 547 MB)
vorpal tune --queries my-queries.txt             # measure every tier on your queries; enable what wins
```

Out of the box, search fuses exact and token name matching, BM25 over symbol/body postings
(gated per corpus by paired warm-time self-probes), hashed name/signature/path embeddings,
graph in-degree, and a body list: when no definition name holds every query word, it
nominates definitions whose source does. Nothing to download. The body list reads the
trigram text tier, which the MCP daemon's warm builds; the one-shot CLI's background warm
skips it unless `VORPAL_TEXT_INDEX=1` is set. Two optional tiers sit on top:

- **Learned tier.** A ranking model trained from your own corpus while the index warms.
  No download. Raises every corpus below over the default tier. Select it with
  `semanticTier: learned` in `vorpalconfig.yml` (or `vorpal-index index --semantic-tier
  learned`).
- **Neural encoder.** CodeRankEmbed (MIT) reranks the top candidates at query time and
  embeds definitions in the background to power a dense channel alongside a distilled
  neural vocabulary bridge (`ann.vocab.dense` + `ann.distill`) and, at kernel scale, a
  Starling 2-bit RaBitQ+ dense HNSW graph (`ann.dense.graph`). Inference is **100 % CPU**:
  weights pack once into a zero-copy mmap Int8 cache (`model.vorpal.q8.<isa>.bin`, ~122 MiB)
  accelerated by NEON `i8mm`/`dotprod` on ARM64 and `AVX-512 VNNI`/`AVX2` on x86-64, with
  multi-depth Conformal Early Exit (`ann.exit.bin`) cutting redundant layers on confident
  candidates. The `f16` (274 MB) and `f32` (547 MB) downloads pack to the same Int8 runtime
  cache and rank identically; `f16` simply halves the download.

Graded retrieval on four corpora with the bundled labelled query sets (`xtask/labels/`:
57 / 56 / 56 / 55 queries across six classes from exact name to paraphrase; every grade cites
a source line in the `.evidence.md` files; NDCG@10 / MRR / recall@5; `cargo xtask
searcheval`). Every cell is a fresh build of its tier on 2026-12-18 with **v0.12.1**
(`fc361f6` — 31-grammar static data-table exclusion in `data_tables.rs`, Ruby/multi-language
outline & mixin inheritance extraction, `sketch.bin` v10 body-identifier extraction +
file-header inheritance, `postings.bin` v11 with checkout-path invariance, logarithmic
`rare_df_cap`, and starvation-gated soft-disjunction fallback, unit-normalized retrofitted
learned rows `identity-unit` + untruncated learned rerank + unified live query prep, and
10-minute warm dense budget), warmed
with the text tier; the `+ encoder (pre-fill)` column scores with `VORPAL_DENSE_CHANNEL=off`
(query-time reranker + vocabulary-gap bridge only), and `+ encoder (dense filled)` enables the
warm-filled dense channel. Per-query results are in `evals/results/searcheval/readme/`.

| Corpus (queries) | Default | + learned tier | + encoder (pre-fill) | + encoder (dense filled) |
|---|---:|---:|---:|---:|
| Linux kernel, 8.9 M defs (57) | 0.705 / 0.727 / 0.713¹ | 0.713 / 0.742 / 0.678¹ | 0.720 / 0.758 / 0.702¹ | **0.735 / 0.763 / 0.696**² |
| CPython, 164 K defs (56) | 0.672 / 0.662 / 0.714¹ | 0.717 / 0.703 / 0.723¹ | **0.758 / 0.761 / 0.777**¹ | 0.747 / 0.760 / 0.821 |
| Rails, 64 K defs (56) | 0.707 / 0.704 / 0.783¹ | 0.723 / 0.728 / 0.783¹ | 0.720 / 0.713 / 0.804¹ | **0.764 / 0.766 / 0.807** |
| This repo, 86 K defs (55) | 0.775 / 0.756 / 0.855¹ | 0.781 / 0.767 / 0.873¹ | **0.816 / 0.808 / 0.909**¹ | 0.815 / 0.803 / 0.900 |

Across the 16-cell matrix (mean **`0.742 / 0.745 / 0.784`**), `+ learned tier` beats
`Default` on every corpus (`+0.007` kernel, `+0.045` CPython, `+0.016` Rails, `+0.006`
this repo):

- **Linux kernel (8.9 M defs):** default reaches **`0.705 / 0.727 / 0.713`** (exact `1.000`,
  conjunctive `0.949`, subset `0.957`), learned climbs to **`0.713 / 0.742 / 0.678`**
  (`+0.007` NDCG@10 / `+0.016` MRR over default; conjunctive `0.992`), encoder pre-fill
  reaches **`0.720 / 0.758 / 0.702`**, and the 10-minute warm-capped dense channel reaches
  **`0.735 / 0.763 / 0.696`** (`+0.277` NDCG@10 and `+0.293` MRR over v0.11.0; descriptive
  `0.657`, paraphrase `0.483`).
- **CPython (164 K defs):** default reaches **`0.672 / 0.662 / 0.714`**, learned climbs
  **`+0.045`** NDCG@10 to **`0.717 / 0.703 / 0.723`** (`+0.041` MRR; descriptive `0.595`,
  conjunctive `0.849`), encoder pre-fill reaches **`0.758 / 0.761 / 0.777`**, and
  dense-filled reaches **`0.747 / 0.760 / 0.821`** (conjunctive `0.909`, descriptive `0.708`,
  Recall@5 `0.821`).
- **Rails (`72fd525d9c01`, 64 K defs):** Ruby class/module inheritance (`<`, `include`,
  `extend`, `prepend`) + body sketches lift default to **`0.707 / 0.704 / 0.783`**, learned
  to **`0.723 / 0.728 / 0.783`** (`+0.016` NDCG@10 / `+0.024` MRR), encoder pre-fill to
  **`0.720 / 0.713 / 0.804`**, and dense-filled to **`0.764 / 0.766 / 0.807`** (exact
  `1.000`, descriptive `0.900`, paraphrase `0.380`).
- **This repo (`fc361f6`, 86 K defs):** default reaches **`0.775 / 0.756 / 0.855`**, learned
  climbs to **`0.781 / 0.767 / 0.873`** (`+0.018` Recall@5), encoder pre-fill reaches
  **`0.816 / 0.808 / 0.909`**, and dense-filled reaches **`0.815 / 0.803 / 0.900`**
  (paraphrase `0.576` dense / `0.550` pre-fill).

Honest limits:

- **Paraphrase queries without inline prose.** Paraphrase retrieval now reaches `0.576` on
  this repo (`0.550` pre-fill), `0.483` on the kernel, `0.409` on Rails (learned), and
  `0.314` on CPython (`0.251` dense), but CPython's hardest paraphrases target C
  implementations whose explanations live in separate RST docs rather than inline comments.
- **Dense vs. pre-fill on doc-rich repos.** On CPython and this repo, pre-fill reranking
  edges out dense-filled on NDCG@10 (`0.758` vs `0.747` on CPython, `0.816` vs `0.815` on
  this repo) while dense-filled wins decisively on Linux (`0.735` vs `0.720`) and Rails
  (`0.764` vs `0.720`) and lifts CPython Recall@5 from `0.777` to `0.821`; `vorpal tune`
  measures each tier on your own queries and enables only what wins, and
  `<index>/dense.channel = off` opts out of the dense channel per index.

¹ Each tier runs a per-corpus BM25 self-probe (512 paired probes) and BM25F + fusion
self-calibration (`ann.bm25.calib` v3) at warm time. On 2026-12-18 (**v0.12.1**) the gate
enabled BM25 on every cell: kernel default (`81` wins / `70` losses) and learned
(`106 / 59`), CPython default (`51 / 54`) and learned (`74 / 57`), Rails default
(`42 / 40`) and learned (`48 / 50`), and this repo default (`66 / 35`) and learned
(`59 / 28`).

² Dense fill ran to completion within the 10-minute warm cap on this repo (`93 s` dense
warm, `7,118 / 7,118` eligible defs), Rails (`112 s`, `10,640 / 10,640`), and CPython
(`334 s`, `29,833 / 29,833`), and to the 10-minute cap (`--dense-budget-timeout 10m`,
`706 s` total dense warm, `58,609 / 721,552` eligible defs = `8.1 %`) on the kernel
(`ann.dense` + `ann.distill` student vectors + Starling 2-bit RaBitQ+ `ann.dense.graph`).

### How fast are queries, and what do they cost in memory?

One-shot CLI (`vorpal search -k 10`, process start plus index mmap, page cache warm,
**v0.12.0** `fc1fe41`, 2026-12-18): kernel **28.7 ms**, CPython **12.2 ms**, this repo
**8.8 ms**. Cold indexing (`/usr/bin/time -l`, warm FS cache): Linux kernel **13.94 s** at
**3.14 GB** Peak RSS (learned `14.81 s` / `2.95 GB`), CPython **1.00 s** at **0.76 GB**
(learned `0.89 s` / `0.75 GB`), Rails **0.43 s** at **0.49 GB**, this repo **0.84 s** at
**0.74 GB** (learned `0.76 s` / `0.74 GB` — down from `10.3–11.4 s` / `5.0 GB` before
static data-table exclusion). The daemon keeps the index warm and pre-warms `Searcher` +
encoder caches on MCP `initialize`. Measured on 2026-12-18 (**v0.12.0**) over 30 stdio
round trips per tool from a client process, with the server's resident memory sampled after
every call:

| Index · tier | Search median | Search p95 | First search | Graph query | Peak RSS |
|---|---:|---:|---:|---:|---:|
| Kernel · default | 5.5 ms | 33.3 ms | 19.4 ms | 0.22 ms | 1.00 GB |
| Kernel · learned | 5.5 ms | 35.7 ms | 21.9 ms | 0.22 ms | 0.61 GB |
| Kernel · learned + encoder | 10.0 ms³ (10.2 warm) | 155.1 ms (35.6 warm) | 208.3 ms cold / 48.3 ms warm⁴ | 0.22 ms | 1.07 GB (0.98 warm) |
| CPython · default | 1.3 ms | 3.8 ms | 23.9 ms | 0.27 ms | 132 MB |
| CPython · learned | 1.5 ms | 3.6 ms | 7.7 ms | 0.29 ms | 101 MB |
| CPython · learned + encoder | 2.9 ms³ (2.6 warm) | 56.5 ms (14.1 warm) | 163.8 ms cold / 32.1 ms warm | 0.34 ms (0.25 warm) | 343 MB (276 warm) |
| This repo · default | 1.3 ms | 1.6 ms | 13.0 ms | 0.21 ms | 82 MB |
| This repo · learned | 1.5 ms | 3.9 ms | 6.2 ms | 0.28 ms | 79 MB |
| This repo · learned + encoder | 2.4 ms³ (1.9 warm) | 75.7 ms (11.0 warm) | 163.5 ms cold / 26.8 ms warm | 0.36 ms (0.25 warm) | 262 MB (226 warm) |

³ Encoder medians cycle through a small query set, so repeat queries hit the session
embedding cache (`1.9–10.2 ms` warm daemon median). The cold first-search and p95 values
show the uncached CPU cost of encoding a brand-new query and reranking candidates
(`163.5–208.3 ms` cold, `26.8–48.3 ms` once `ann.rerank.cache` / `ann.exit.cache` warm);
`postings.bin` v10 zero-copy mmap keeps Linux daemon Peak RSS near or under `1.0 GB`
(`1.00 GB` default, `0.61 GB` learned, `1.07 GB` cold / `0.98 GB` warm encoder). Graph
queries never touch the encoder. Both `semantic-f16` and `semantic-f32` quantize once into
the same zero-copy mmap Int8 weight cache (`model.vorpal.q8.<isa>.bin`, ~122 MiB), so they
have the same runtime memory and latency. Encoder rows include the warm-time dense fill
(complete on CPython, Rails, and this repo; 10-minute cap on the kernel).

⁴ Weights and index already in the page cache (cold-page-in first-pass figures are in
`docs/wip/BENCHMARKS.md`). The first process after a reboot pays a one-time page-in, about
4.8 s on the kernel (measured for v0.7.1).

Index on disk (one committed generation with its parsed-product cache and the warmed
search tiers, **v0.12.0**, 2026-12-18): kernel **8.85 GB** default / **9.60 GB** learned /
**10.50 GB** with encoder and dense sidecars (`10.49 GB` clean; `ann.distill`, Starling
2-bit RaBitQ+ `ann.dense.graph`, `ann.dense`, `ann.vocab.dense`, `ann.exit.bin`); CPython
**267 / 389 / 471 MB** (`467 MB` clean); Rails **181 / 230 / 264 MB** (`259 MB` clean);
this repo **132 / 185 / 206 MB** (`205 MB` clean, down from `923 / 974 / 995 MB`). Encoder
weights: 274 MB (`f16`) or 547 MB (`f32`) plus the ~122 MiB Int8 mmap cache, stored once
under `~/.vorpal/models`.

### How does it compare?

**Against text search.** Structural scan of the Linux kernel (63,775 C files):

```
vorpal scan --rule rule.yml ~/linux     # kind: call_expression + regex: kmalloc
rg 'kmalloc\(' -t c ~/linux             # comparison
```

| Tool | Time (v0.12.0, shared load) | What you get |
|---|---|---|
| `vorpal scan` | 2.5 s (4.5 s first run; `1.8 s / 3.1 s` v0.11.0 quiet) | 6,819 `call_expression` nodes whose text matches `kmalloc` |
| `ripgrep` | 1.0 s (`0.97 s` best; `0.8 s` v0.11.0 quiet) | 3,387 text lines containing `kmalloc(` |

The rule matches any call expression containing the pattern, so it also returns
`kmalloc_array(...)`, `devm_kmalloc(...)`, and every outer call that wraps one; an earlier
version of this row reported 42.6k matches from a broader rule. AST-matching 63,775 files
costs about 2.5× a text grep once the parsed products are banked, ~4.5× on the first run
which parses everything (measured 2026-12-18, **v0.12.0** under `load1 = 15.3–16.3`).

**Against an agent's built-in tools.** An agent already has grep and read, so we
measured vorpal against them, on this repo and on the Linux kernel, with the **v0.12.0**
(`fc1fe41`) binary on 2026-12-18. Each row asks one question of a warm vorpal daemon (one
MCP call, median of five after a first call) and of the ripgrep-plus-read pipeline behind
Claude Code's Grep and Read tools. Wall time is the tool's own work. The last column is
what the model then has to read.

| Question | vorpal | rg + read | Output the model reads |
|---|---:|---:|---|
| This repo: callers of `tool_result` | 0.12 ms | 15.4 ms | 2 records (619 B) with call sites vs 4 text lines (408 B) |
| This repo: callees of `tool_result` | 0.23 ms | no equivalent | 9 records (2.2 KB) with call sites |
| This repo: what `run_install` reaches | 0.04 ms, 1 call | 6.5 ms, `rg -A 75` | 5 records (1.2 KB) vs 76 lines (3.0 KB) |
| This repo: source of `render_toml` | 0.06 ms | 43.5 ms, 2 commands | verified body (2.3 KB) vs 58 lines (1.7 KB) |
| This repo: search `'stdio pump reader thread'` | 1.32 ms | 16.6 ms | 5 ranked records (1.2 KB) vs 2 lines (244 B) |
| Kernel: callers of `schedule_timeout_interruptible` (page of 100) | 3.81 ms | 979 ms | 100 resolved records (22.8 KB) vs 164 lines (13.5 KB) |
| Kernel: callers of `vfs_read` | 0.12 ms | 957 ms | 3 records (823 B) with call sites vs 13 lines (1.2 KB) |
| Kernel: callees of `vfs_read` | 0.29 ms | 985 ms, then the body | 7 records (1.6 KB) with call sites vs 41 lines (1.8 KB) |
| Kernel: find `schedule_timeout` | 0.04 ms | 990 ms | 1 record (379 B) vs 1 line (89 B) |
| Kernel: source of `vfs_read` | 0.36 ms | 1,025 ms, then a read | verified body (1.3 KB) vs 42 lines (1.1 KB) |
| Kernel: what `vfs_read` reaches, depth 2 | 0.22 ms | no equivalent | 3 exact records (832 B) |

On a small repo both are far under a model turn; the difference is round trips. On the
kernel, every grep rescans 75,954 files (~1 s) while the graph answers in microseconds to
milliseconds. Grep's lines also include definitions, comments, and macros the model has to
sift; the graph returns resolved call edges with their grades.

A name with several definitions comes back as a list of candidates, not a merged answer.
`kmalloc` has six in the kernel tree, and its macro form resolves no call edges at all,
so an earlier version of this table that counted those six as callers was wrong.

The first call in a fresh daemon pays a cold open plus the tree revalidation sweep:
103 ms on this repo, 524 ms on the kernel (v0.12.0; 226 ms cached / 2.8 s cold metadata
on earlier quiet runs). A kernel tree that changed since its generation pays a rebuild on
that first call instead (9.4 s measured with v0.8.2).

Claude Code hands the model a tool's `structuredContent` as compact JSON and drops the
text block (checked in the 2.1.261, 2.1.332, and 2.1.352 transcripts), so `format` shapes
what the model reads through the structured half. For the three callers of `vfs_read` that
is 823 B by default (lean: name, kind, path, grade, the call site with its line, and the
scope and radius fields) and 405 B with `format: ids`; each page puts its common directory
in one `base` field. `toon` only rewrites the text half, which this client never shows.

**What that costs end to end.** We asked Claude Code 2.1.352 eight questions three ways,
on Opus 5.5 (`claude-opus-5-5`) and Sonnet 5.5 (`claude-sonnet-5-5`) at `--effort high`,
five times each: 240 runs on 2026-12-18 with **v0.12.0** (`fc1fe41`). Four questions are
graph-shaped: who calls `tool_result`, what `run_install` reaches, who calls `vfs_read`,
and what `vfs_read` calls. Four are text-shaped, where grep is the natural tool: which
non-test files read `VORPAL_NO_AUTOWARM`, which function produces an error message, which
function prints `Kernel panic - not syncing`, and which ext4 files use `__GFP_NOFAIL`.
Half are on this repo at `fc1fe41`, half on the kernel at `1590cf032971`. The arms:

- grep + read: Grep, Glob, and Read. Claude Code also runs read-only shell commands
  without asking, and the model used `rg`, `grep`, `sed`, and `awk` that way in 21 of 80
  runs (Opus 16, Sonnet 5; 6 denied shell calls).
- vorpal MCP tools, as Claude Code ships them. Schemas are deferred, so the first use of
  each tool costs a `ToolSearch` turn (0 denied calls, 0 foreign shell runs).
- vorpal MCP or CLI, whichever the model picks. The server's instructions carry the exact
  command for its index, and the shell tool is never deferred; allow the executable by the
  path the server prints, for example `Bash(/path/to/vorpal:*)`. The shell's other
  read-only commands (grep, rg, sed, awk, cat, head, …) are denied in this arm, or it would
  measure grep. That refused only 2 shell calls over 80 runs (Opus 2, Sonnet 0 — down from
  59 in v0.11.0), with **0** foreign shell pipes.

Each answer is graded against a key written from the source: the functions or files a
correct answer must name. Each run is isolated from the machine's Claude Code
configuration (`--setting-sources ""`, `--strict-mcp-config`). Without that, every run,
grep's included, carried the runner's personal settings and this repo's nine vorpal
skills: 7.7 K more tokens a turn. The table pools each shape's four questions: correct runs
over all runs, then the median and range over the warm runs. Tokens count everything the
model processed, cache reads included; cost is what the API billed. Summary and sanitized
240-run log: `evals/results/agent-e2e/2026-12-18/`.

| Model | Questions | Tools | Correct | Turns | Tokens | Cost | Wall |
|---|---|---|---:|---:|---:|---:|---:|
| Opus 5.5 | graph | grep + read | 20/20 | 3 (3–9) | 72 K | $0.065 ($0.020–0.189) | 7.2 s |
|  |  | vorpal MCP | **20/20** | 3 (3–5) | **52 K** | **$0.023** ($0.014–0.123) | **6.0 s** |
|  |  | vorpal MCP or CLI | **20/20** | **2** (2–4) | **38 K** | **$0.015** ($0.012–0.121) | **5.3 s** |
|  | text | grep + read | 20/20 | 3 (2–6) | 70 K | $0.041 ($0.011–0.150) | 7.1 s |
|  |  | vorpal MCP | **20/20** | 4 (3–4) | **63 K** | **$0.029** ($0.017–0.135) | **6.2 s** |
|  |  | vorpal MCP or CLI | **20/20** | 3 (2–4) | **52 K** | **$0.031** ($0.011–0.124) | **6.2 s** |
| Sonnet 5.5 | graph | grep + read | 17/20 | 3 (2–6) | 68 K | $0.025 ($0.011–0.070) | 5.9 s |
|  |  | vorpal MCP | **20/20** | 3 (3–3) | **52 K** | **$0.010** ($0.008–0.060) | **5.7 s** |
|  |  | vorpal MCP or CLI | **20/20** | **2** (2–2) | **38 K** | **$0.007** ($0.006–0.054) | **4.7 s** |
|  | text | grep + read | 20/20 | 4 (2–7) | 75 K | $0.017 ($0.006–0.074) | 5.7 s |
|  |  | vorpal MCP | **20/20** | 4 (3–4) | **63 K** | **$0.011** ($0.008–0.067) | 5.7 s |
|  |  | vorpal MCP or CLI | **20/20** | **2.5** (2–3) | **47 K** | **$0.009** ($0.005–0.062) | **4.4 s** |

All 240 runs — both Opus and Sonnet — interleaved the three arms run by run at even
machine load (median 1-minute load average 8.9 to 9.1 across every arm), so wall times are
directly comparable. Turns, tokens, and cost do not depend on load. Each turn re-reads the
whole context, about 15 K tokens here, so the turn count sets the token column.

What the runs show:

- **160/160 (100 %) accuracy across every Vorpal arm — both v0.11.0 call-graph gaps are
  resolved.** In v0.11.0, Vorpal missed two graph questions (`47/80` combined) because
  `run_install → claude_desktop_config` (inside a struct literal) and `vfs_read`'s three
  inline header callees (`fsnotify_access`, `add_rchar`, `inc_syscr`) were missing from the
  graph. In v0.12.0 both edges are resolved (`claude_desktop_config` `exact` at depth 2;
  all three inline helpers `constrained`), so **every single Vorpal arm scored 20/20 on
  graph and 20/20 on text (160/160 overall)**. Conversely, on kernel `callers` of
  `vfs_read`, **Sonnet with grep + read missed 3/5 runs** (omitting `read_code` in two runs
  and all three callers in one), whereas Vorpal returned all three resolved callers in one
  lookup (`5/5` on both MCP and CLI).
- **2.5×–4.3× cheaper on graph questions, with half the tokens:** Opus pays **$0.015**
  (CLI) and **$0.023** (MCP) against **$0.065** for grep + read (on `callers_vfs_read`:
  $0.013 CLI / $0.019 MCP in 4.5–5.0 s vs $0.087 / 11.3 s grep); Sonnet pays **$0.007**
  (CLI) and **$0.010** (MCP) against **$0.025** for grep + read (on `callers_vfs_read`:
  $0.006 CLI / $0.009 MCP at 5/5 vs $0.054 at 2/5). One single-cell loss: on Opus
  `reaches_run_install`, extra depth/snippet checks made Vorpal cost $0.049–0.056 vs $0.027
  for grep (while Sonnet beat grep at $0.014 CLI / $0.018 MCP vs $0.036).
- **1.4×–1.8× cheaper on text questions despite a conservative detached-index penalty:**
  Because this run pointed at detached `--index` directories without an enrolled source
  root, passing relative `--within` scopes (`fs/ext4` on `__GFP_NOFAIL` and `crates` on
  `VORPAL_NO_AUTOWARM`) triggered +1 retry turn with an absolute path on all 40 runs of
  those two questions (making grep cheaper on `__GFP_NOFAIL`: $0.011 Opus / $0.006 Sonnet
  in 2 turns vs $0.022–0.028 / $0.009–0.011 on Vorpal). Even with that extra turn, both
  Vorpal arms still beat grep + read on pooled tokens, cost, and wall time on both models
  ($0.029 MCP / $0.031 CLI vs $0.041 grep on Opus; $0.011 MCP / $0.009 CLI vs $0.017 grep
  on Sonnet).
- **Cold-prefix runs.** The first ask of a corpus also writes the prompt prefix to the
  cache. Measured once per model, arm, and corpus (note static prefix blocks were
  server-warm on `t0`, so `t0` carried both `6.8–11.5 K` cache writes and `7.4–11.2 K`
  cache reads), that run cost **$0.16–$0.20** on grep, **$0.08–$0.11** on MCP, and
  **$0.08–$0.11** on MCP or CLI with Opus; **$0.08–$0.09**, **$0.04–$0.06**, and
  **$0.04–$0.05** with Sonnet. Grep's first runs also write the file contents they read at
  the cache-write price.

Earlier versions of this table — including the 2026-11-28 v0.11.0 run
(`evals/results/agent-e2e/2026-11-28/`), the 2026-11-26 v0.10.2 run
(`evals/results/agent-e2e/2026-11-26/`), and the 2026-09-06 v0.8.3 ungraded run back to the
27-tool surface that took 8 turns and 161 K tokens on the kernel callers question — are in
`docs/wip/BENCHMARKS.md`.

**Against tgrep.** [tgrep] (1.0.4) is a trigram-indexed grep with a server. You run
`tgrep index .`, then `tgrep serve .`, and each `tgrep <pattern> .` connects to the
server. The vorpal equivalent is `vorpal index .`, one `vorpal mcp` daemon, and one call
per question. Both tools were built from source and run on the same checkouts: the
index rows on 2026-09-07, the query and save rows again on 2026-09-14 with v0.10.0. tgrep's
index rows are medians of three builds timed with `/usr/bin/time -l`; vorpal's are the
indexing table's. The driver is `evals/tgrep_bench.py`.

| | tgrep | vorpal |
|---|---|---|
| **Linux kernel**, cold index | 8.2 s, 0.31 GB RSS, 1.0 GB on disk, 94,719 files | 8.1 s, 6.1 GB RSS, 4.8 GB on disk, 75,954 files parsed into 8.9 M nodes |
| **CPython**, cold index | 0.54 s, 0.14 GB, 74 MB | 0.9 s, 0.7 GB, 160 MB |
| **This repo**, cold index (49 vendored grammars) | 0.69 s, 0.26 GB, 28 MB | 6.9 s, 11.6 GB, 860 MB |
| tgrep's 102-query kernel suite, median per query | 21 ms, text lines | `text_search` **13 ms**, lines with their symbol; `search` **0.8 ms**, ranked definitions |
| Every call of `kmalloc` in the kernel | 26 ms, 3,387 lines matching `kmalloc\(` | `code_search kmalloc($A, $B)` **31 ms**, 2,715 two-argument calls with their functions |
| Callers of `vfs_read` | 7.9 ms, 13 lines | `graph callers` 0.13 ms, 3 call edges with their sites |
| Save a file, then ask again (kernel clone) | 4.4 s | 1.3 s with `fseventsd` idle; 4.3 s on 2026-09-07 with it at a core |

tgrep indexes bytes, so it builds faster, uses far less memory, and takes any regex. A
grep question over the kernel costs about 20 ms with either tool. vorpal's answers carry
more: a call matched with its argument count and the function it sits in, a caller as a
resolved edge, a definition ranked among definitions. `text_search` returns the same
lines an exhaustive scan would; this was checked on every query in the suite.

[tgrep]: https://github.com/microsoft/tgrep

**Against the nearest tool.** [codebase-memory-mcp] (cbm) is also a single local binary
with tree-sitter parsing, a typed code graph, BM25, a Cypher subset, and an MCP server, so
the same corpora, labelled queries, and metrics run against both. This table was measured
2026-09-07 with cbm `997d087` built from source, on the same checkouts and machine. cbm
ran in its `full` mode, the only mode with semantic edges, through its scriptable `cli`;
its memory is peak RSS over the whole process tree, sampled every 50 ms. Search rows use
the label files as they stood then (54 / 54 / 55 queries, before the five restored ones
the quality table above includes) and the same NDCG@10 / MRR / recall@5 math; cbm's
`search_graph` in BM25 mode, vorpal's default tier.

| | vorpal | codebase-memory-mcp |
|---|---|---|
| **Linux kernel** cold index (75,954 files) | **8.1 s**, 8.89 M nodes, 6.1 GB peak RSS, 4.8 GB on disk | 296 s, 8.53 M nodes / 16.0 M edges, 30.8 GB peak RSS, 15.8 GB SQLite |
| Kernel, nothing changed | **0.13 s** | 14.2 s |
| **CPython** cold index (3,841 files) | **0.9 s**, 162,945 nodes, 0.7 GB, 160 MB | 38.5 s, 136,118 nodes, 6.5 GB, 632 MB |
| CPython, nothing changed | 0.02 s | 5.2 s |
| **This repo** cold index (49 vendored grammars) | **6.9 s**, 80,611 nodes, 11.6 GB, 860 MB | 43.1 s, 67,797 nodes, 31.8 GB, 297 MB |
| This repo, nothing changed | 0.02 s | 5.4 s |
| Search, kernel labels (NDCG@10 / MRR / recall@5) | **0.329 / 0.327 / 0.358** | 0.218 / 0.188 / 0.293 |
| Search, CPython labels | **0.306 / 0.291 / 0.333** | 0.200 / 0.205 / 0.222 |
| Search, this repo's labels | 0.402 / 0.395 / 0.445 | **0.462 / 0.466 / 0.473** |
| One search, one-shot CLI (kernel) | **0.15 s** (daemon: 0.7 ms) | 5.6 s |
| Callers of a symbol, one-shot CLI (kernel) | **0.01 s** (daemon: 0.1 ms) | 3.6 to 4.1 s |
| Ranking tiers | default, learned (trained per corpus), neural encoder rerank (f16/f32), per-index `tune` | BM25, regex, static per-token vectors |
| Languages | 49 grammars | 162 grammars |
| Determinism | byte-identical generations, incremental = scratch (release-gated) | not claimed |

cbm ships 162 grammars to vorpal's 49, and its BM25 ranked this repo's labels higher than
vorpal's default tier on that checkout. On 2026-12-18 (**v0.12.1**, `fc361f6`) vorpal's
default tier scores 0.775 / 0.756 / 0.855, its learned tier 0.781 / 0.767 / 0.873, and its
encoder tier 0.816 / 0.808 / 0.909 pre-fill (0.815 / 0.803 / 0.900 dense-filled) on the
same labels (table above); cbm has not been re-run on that tree. On the kernel and CPython
labels vorpal's default tier ranks higher. cbm's memory use reflects its RAM-first
indexing design.

[codebase-memory-mcp]: https://github.com/DeusData/codebase-memory-mcp

### Is the output deterministic?

Yes. Indexing the same tree twice produces byte-identical output: two independent cold
builds commit the same content-addressed generation on every corpus above. Incremental
builds converge to the same bytes as from-scratch builds; a release-gated battery checks
scratch determinism plus six edit shapes across three repositories, and the kernel's
one-shot edit is verified to the same generation id.

## What it does

- **Structural search and rewrite.** Match code by AST pattern instead of regex:
  `vorpal run -p 'console.log($ARG)'`. YAML rules, project scanning, rule testing, LSP,
  and interactive rewrite come from the ast-grep engine.
- **A code knowledge graph.** Every definition is a node; `calls`, `imports`,
  `implements`, `of_type`, `references`, and containment are edges, all derived from the
  AST rather than substring matching.
- **Resolution you can audit.** References resolve with scope precedence and a
  confidence label. Anything that cannot be resolved is counted and reported, not guessed.
- **Hybrid search.** One query fuses exact and token name matching, embedding
  similarity, and graph in-degree (reciprocal rank fusion), with per-channel provenance
  on every hit.
- **Incremental by construction.** Per-file extraction is cached; a re-index re-parses
  only what changed and always re-links the whole graph, so renames and deletions never
  leave stale nodes.
- **49 languages** in one binary. No plugins to install.

## Supported languages

All **49** grammars are compiled into the binary: Astro, Bash, C, C++, C#, CMake, CSS, Dart,
Dockerfile, Elixir, Erlang, Go, GraphQL, Haskell, HCL/Terraform, HTML, INI, Java, JavaScript,
JSDoc, JSON, Julia, Kotlin, Lua, Make, Markdown, Nix, Objective-C, OCaml, Perl, PHP,
PowerShell, Protobuf, Python, R, Ruby, Rust, Scala, Solidity, SQL, Svelte, Swift, TOML, TSX,
TypeScript, Vue, XML, YAML, Zig. Vue, Svelte, and Astro single-file components are parsed with the embedded
script, style, and frontmatter grammars. The relations each language supports are in the
**[language matrix](docs/LANGUAGES.md)**. Anything not extracted is absent, not guessed.

## Documentation

| Doc | What's in it |
|---|---|
| [Getting started](docs/getting-started.md) | Install, first index, every CLI command with examples |
| [MCP setup](docs/mcp.md) | Connect vorpal to Claude, Codex, or any MCP client; the tool reference |
| [Python](docs/python.md) · [TypeScript/JS](docs/typescript.md) | Library quickstarts (patterns + index API) |
| [Supported languages](docs/LANGUAGES.md) | The full matrix of what each of the 49 grammars extracts |
| [Architecture](docs/wip/ARCHITECTURE.md) | Storage format, memory model, concurrency, scaling roadmap |
| [Index format](docs/INDEX_FORMAT.md) | On-disk compatibility & migration policy |

## How it works

```
parse (tree-sitter, 49 grammars)
  → extract   definitions (YAML outline rules) + references (AST walk: calls/imports/types/impl)
  → intern    blake3 path-qualified identity → dense node ids (dedup, incremental skip)
  → store     columnar node segment (mmap, checksummed) + string heap + edge lists
  → resolve   scope-precedence, confidence-labeled; approximate edges labeled, never faked
  → link      resolved references become graph edges (CSR/CSC, both directions)
  → query     name / graph / transitive closure / hybrid RRF search
```

Four rules hold throughout. Prefilters may only skip work that provably cannot match.
Incrementality caches extraction, not conclusions, so the graph re-links from complete
inputs every run. Edges are created only on grammar-proven evidence. Builds are
deterministic. Design and the scaling roadmap: **[docs/wip/ARCHITECTURE.md](docs/wip/ARCHITECTURE.md)**.

## Contributing / development

```sh
cargo build -p vorpal            # the main binary
cargo test --workspace           # full suite
cargo clippy --workspace --all-targets -- -D warnings
```

Workspace layout, the extraction pipeline, and how to add a language are in
[docs/wip/ARCHITECTURE.md](docs/wip/ARCHITECTURE.md).

## Acknowledgements

Vorpal's structural search engine began as [ast-grep] by [Herrington Darkholme] and
contributors. The knowledge graph, semantic search, and MCP layers are original to vorpal.

## License

MIT — © 2026 Ada Lundhe; portions © 2022 Herrington Darkholme (ast-grep). See [LICENSE](LICENSE).

[ast-grep]: https://github.com/ast-grep/ast-grep
[Herrington Darkholme]: https://github.com/HerringtonDarkholme
[Model Context Protocol]: https://modelcontextprotocol.io
