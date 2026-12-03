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
a callers question is 0.15 ms and three records against 0.8 s of rescanning 75,954 files and
13 lines to sift, and the callers question that takes Claude Code five turns with grep
takes three.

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
{ "total": 4, "frontier": 3, "maxDepth": 1,
  "records": [ { "name": "rw_verify_area", "path": "fs/read_write.c", "depth": 1 },
               { "name": "new_sync_read", "path": "fs/read_write.c", "depth": 1 }, ... ] }
```

`vfs_read` calls four functions directly, and three more sit one hop further out. Raise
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
Kernel index, one warm daemon, medians of 20 calls (v0.11.0):

| Query | Whole tree | Within `fs` | Within `fs/ext4` |
|---|---:|---:|---:|
| `graph callers kmalloc`, page of 100 | 54 ms, 22 KB | 13 ms | **3.7 ms**, 4.9 KB |
| `search "read file into user buffer"`, k = 8 | 12 ms | 20 ms | 21 ms |
| `text_search kmalloc\(` | 25 ms, 1,000-line cap | 5.0 ms, 490 lines | **1.5 ms**, 15 lines |
| `code_search kmalloc($A, $B)`, k = 10 | 33 ms | 13 ms | **10.8 ms** |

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
rustc 1.98.0). The filtering table, search-quality table, daemon query-latency / memory /
disk table, `vorpal scan` vs `ripgrep` table, per-call MCP vs `rg + read` table, and the
240-run agent cost table were re-measured 2026-11-28 with **v0.11.0** (`25cb957`); raw
search-quality and agent-E2E results are in `evals/results/`. The save rows, the
large-file walk-splice table, the structural and text search table, and the tgrep
query/save rows are from v0.10.0 on 2026-09-14 and 15. The quiet-gate cold-index rows for
the kernel, CPython, and this repo, the edit lanes, and the cold-build rows of the tool
comparisons are from v0.9.0 on 2026-09-07 (a v0.11.0 cold-index re-check under shared
machine load is in `docs/wip/BENCHMARKS.md`); the other fifteen index rows are from v0.8.4
on 2026-09-05 and 06. Every dataset is pinned by commit. One quiet-gate cold-index number
per corpus appears throughout: the one in the indexing table.

Times are wall-clock for the whole CLI invocation, process start included. Cold times are
the best of three runs. Every run waited for a quiet machine: two consecutive one-second
`top` samples at least 88 % idle, with nothing above half a core except `WindowServer`
and `fseventsd`. `fseventsd` runs at a full core while an index build streams file
events, so its load is recorded beside each result. The 2026-09-14 rows were taken with
the gate at 84 % idle and Docker's virtual machine counted as a third baseline daemon: two
Kubernetes-in-Docker clusters another project keeps up hold it at about a core and a half
at rest, so 88 % never came. Those are round-trip rows a resting virtual machine does not
move; the sample each row was taken under is in the driver's output.

Indexing always builds the full graph: calls, imports, types, data flow, near-clone
pairs, request-to-route links, co-change history. Each number covers the whole product,
not a symbol table. Method and history: `docs/wip/BENCHMARKS.md`.

### How long does indexing take?

```
vorpal index <source-tree> --out <index-dir>
```

| Linux kernel @ `1590cf032971` (75,954 files parsed of 94,843 tracked, ~30 M LOC) | |
|---|---|
| Cold index → **8,891,771 nodes** | **8.1 s** |
| Edit a function body, re-index | **0.4 s** |
| Edit a comment only | 0.2 s |
| Add a function | 0.9 s |
| `touch` one file (content unchanged) | 0.2 s |
| Nothing changed | **0.13 s** |

The edit rows are medians of three saves to `fs/read_write.c`. A body edit or a comment
change replays only that file against the carried graph. Adding a definition takes the
defs-changed compose: the changed file is re-resolved against the carried include graph
and the definitions it affects are patched in place, and the result is checked to equal a
from-scratch build of the same tree. Same-day control on the cold row, interleaved
under the same gate: the installed 0.8.0 binary 8.6 s. A run earlier the same day read
10.6 s for both while a git process held 40 % of a core; the slow day is the machine, not
the code, and both runs are in `docs/wip/BENCHMARKS.md`.

Fifteen other repositories, shallow-cloned at the pinned commit. "Files parsed" counts
files a grammar handled, not everything tracked; the kernel row uses the same rule.

| Repo | Language | Files parsed | Nodes | Cold | Unchanged |
|---|---|---:|---:|---:|---:|
| llvm/llvm-project `d37814473` | C++ | 86,124 | 1,444,028 | 7.3 s | 0.34 s |
| ziglang/zig `738d2be9` | Zig | 17,025 | 1,085,567 | 5.6 s | 0.04 s |
| JetBrains/kotlin `9f27f51dd` | Kotlin | 75,448 | 795,719 | 2.5 s | 0.43 s |
| kubernetes/kubernetes `bce953e8` | Go | 26,641 | 692,828 | 1.9 s | 0.09 s |
| dotnet/roslyn `4cac4334` | C# | 19,522 | 490,284 | 1.9 s | 0.08 s |
| rust-lang/rust `5db7f4be8` | Rust | 41,607 | 464,064 | 2.5 s | 0.09 s |
| WordPress/WordPress `c195362` | PHP | 4,195 | 286,824 | 1.7 s | 0.02 s |
| apache/spark `06539777` | Scala | 11,512 | 253,753 | 1.5 s | 0.06 s |
| apache/kafka `6e4c555` | Java | 7,246 | 209,131 | 0.7 s | 0.04 s |
| vercel/next.js `483f8420` | TS/JS | 27,216 | 204,754 | 0.9 s | 0.25 s |
| ghc/ghc `44d7788f` | Haskell | 15,837 | 178,259 | 0.6 s | 0.05 s |
| python/cpython `b86a41cbf63` | Python/C | 3,841 | 162,945 | 0.9 s | 0.02 s |
| rails/rails `4130768` | Ruby | 3,952 | 49,635 | 0.3 s | 0.03 s |
| neovim/neovim `d423675` | C/Lua | 1,476 | 40,507 | 0.2 s | 0.01 s |
| vuejs/core `d63616c` | Vue/TS | 626 | 11,191 | 0.1 s | 0.01 s |

This repository: 1,917 files parsed of 2,889 tracked → 80,611 nodes, 6.9 s cold¹, 0.02 s
unchanged (at `25cb957` in v0.11.0: 1,956 files parsed → 82,755 nodes, 0.02 s unchanged;
8.5 s cold under shared load). The vendored tree-sitter runtime and 49 grammars are
included in that count.

Disk: the kernel index is a 4.8 GB generation of 236 files, most of it a parsed-product
cache that makes the sub-second edits above possible; the search tiers a daemon warms on
top of it add 3.4 GB default / 4.3 GB learned / 5.0 GB with the neural encoder and dense
sidecars (table below). The previous generation is kept until the next commit, then swept.
Indexer peak RSS on the kernel: 6.0 GB (v0.11.0; 6.1 GB in v0.9.0); a batch build keeps
freed pages until it exits, which costs about 0.3 GB of that and saves 1.7 M page faults.

¹ One 33 MB generated `parser.c` sets the floor; everything else parses in parallel
underneath it. To re-run a pinned row, fetch by the full SHA
(`git fetch --depth 1 origin <sha>`); GitHub refuses abbreviated ones.

### Does it stay current while I edit?

Yes. `vorpal mcp` watches the tree and re-indexes changed files as you save. Changes
apply incrementally, including to the semantic-search tier, so a save never re-parses the
tree. Round trips measured from the client side on a warm kernel daemon; the save rows
are medians of seven saves to `fs/read_write.c` on a scratch copy of the kernel, polled
every 20 ms until the daemon's answer showed the edit (range 1.3–2.7 s; each save commits
a new generation):

| Operation | Time |
|---|---|
| Graph query (`graph`, `node`, …) | **0.34 ms** (0.15 ms `callers vfs_read`) |
| Hybrid search (default tier, BM25 gated on; per-tier table below) | **4.7 ms** |
| Server start → answering queries on an existing index | immediate |
| First search after start (ranking tier warm-up, once) | 0.31 s |
| Save a file → answers include the change (v0.10.0) | **1.3 s** (a new function) · 2.2 s (a body edit) |

After a save commits, the daemon rebuilds the committed generation's name index in the
background (about 4 s on the kernel). A name search in that window takes the exact scan
over every name instead, 150 ms on the kernel, and ranks the same.

Repositories with multi-megabyte source files get one more optimization in a long-lived
process (the MCP daemon, a watch loop, an SDK server calling `indexBuild` per save):
files over 1 MiB keep their parse state, so a save re-parses only the changed region and
re-walks only the edited definition. The result is checked byte-for-byte against a full
re-extraction on every row below.

| Edited file (per save) | Fresh | Incremental parse | + walk splice |
|---|---:|---:|---:|
| 54 MB generated C (`tree-sitter-julia` parser), edit between definitions | 4.5 s | 2.1 s | **0.7 s** |
| 54 MB generated C, edit *inside* its single 43 MB parse-table definition | 4.5 s | 2.1 s | **1.9 s** |
| 17 MB generated C (`tree-sitter-cpp` parser), edit near the top | 1.4 s | 0.66 s | **0.21 s** |
| 17 MB generated C, edit in the middle | 1.4 s | 0.66 s | **0.50 s** |
| 1.4 MB hand-written C (CPython `Parser/parser.c`) | 112 ms | 41 ms | **17 ms** |

The granularity is the enclosing definition: an edit inside one giant definition
re-walks that definition. Walk splicing currently ships for C; if any splice check fails,
the file falls back to a full walk. One-shot CLI builds are unaffected because nothing
is retained unless a file is parsed again. `VORPAL_TREE_CACHE=0` disables retention,
`VORPAL_WALK_REUSE=0` disables only the splice; `_MIN` and `_BUDGET` set the 1 MiB floor
and the 256 MiB budget.

### How fast is structural search?

`code_search` and `structural_search` run an ast-grep pattern over the indexed tree. The
daemon keeps a trigram index of the source, so a pattern only visits files that contain
its literals. Inside a file it parses only the top-level statements that contain the
literal; the index records where each statement starts. A statement tree-sitter had to
recover from is parsed with its whole file, so the result is the same as parsing every
file whole. A test compares the two on fixtures, and every kernel row below was checked
the same way. `text_search` is grep over the same index; each line comes back with the
symbol it sits in.

Linux kernel, one daemon, median of 3 calls:

| Query | Before the text index | Now |
|---|---:|---:|
| `code_search kmalloc($A, $B)`: 2,715 calls, each with its function | 4.3 s | **31 ms** |
| `code_search kfree($A)`: 40,499 calls | — | **92 ms** |
| `structural_search kmalloc($A, $B)` | 4.1 s, stopped at 100 | **30 ms**, all 2,715 |
| `code_search $R = schedule_timeout($A)` | 4.4 s | **10 ms** |
| `code_search os.path.join($A, $B)` in Python, second call | — | **2 ms** |
| `code_search if ($C) return $X;`: 381,811 matches, first call then a repeat | — | 3.3 s, then **0.4 s** |
| `text_search`, tgrep's 102-query suite, per query | — | **13 ms** (tgrep 21 ms, ripgrep about 1 s) |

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
searcheval`). Every cell is a fresh build of its tier on 2026-12-03 on `main` (31-grammar
static data-table exclusion in `data_tables.rs`, Ruby/multi-language outline & mixin
inheritance extraction, `sketch.bin` v8 body-identifier extraction + file-header
inheritance, `postings.bin` v10 with logarithmic `rare_df_cap` + starvation-gated
soft-disjunction fallback, and 10-minute warm dense budget), warmed with the text tier; the
`+ encoder (pre-fill)` column scores with `VORPAL_DENSE_CHANNEL=off` (query-time reranker +
vocabulary-gap bridge only), and `+ encoder (dense filled)` enables the warm-filled dense
channel. Per-query results are in `evals/results/searcheval/readme/`.

| Corpus (queries) | Default | + learned tier | + encoder (pre-fill) | + encoder (dense filled) |
|---|---:|---:|---:|---:|
| Linux kernel, 8.9 M defs (57) | 0.705 / 0.727 / 0.713¹ | 0.706 / 0.730 / 0.678¹ | 0.720 / 0.758 / 0.702¹ | **0.735 / 0.763 / 0.696**² |
| CPython, 163 K defs (56) | 0.672 / 0.662 / 0.714¹ | 0.712 / 0.696 / 0.741¹ | **0.759 / 0.763 / 0.795**¹ | 0.747 / 0.760 / 0.821 |
| Rails, 70 K defs (56) | 0.707 / 0.704 / 0.783¹ | 0.722 / 0.728 / 0.783¹ | 0.721 / 0.714 / 0.804¹ | **0.766 / 0.766 / 0.807** |
| This repo, 86 K defs (55) | 0.776 / 0.758 / 0.836¹ | 0.778 / 0.764 / 0.836¹ | **0.819 / 0.808 / 0.909**¹ | 0.814 / 0.801 / 0.909 |

Across the 16-cell matrix (mean **`0.741 / 0.744 / 0.783`**, **`+0.021 / +0.014 / +0.029`**
over 2026-12-01), `+ learned tier` beats `Default` on every corpus:

- **Linux kernel (8.9 M defs):** default reaches **`0.705 / 0.727 / 0.713`** (exact `1.000`,
  conjunctive `0.949`, subset `0.957`), learned reaches **`0.706 / 0.730 / 0.678`**
  (conjunctive `0.992`), encoder pre-fill reaches **`0.720 / 0.758 / 0.702`**, and the
  10-minute warm-capped dense channel climbs to **`0.735 / 0.763 / 0.696`** (`+0.277`
  NDCG@10 and `+0.293` MRR over v0.11.0; descriptive `0.657`, paraphrase `0.483`).
- **CPython (163 K defs):** default reaches **`0.672 / 0.662 / 0.714`** (`+0.012` NDCG@10 /
  `+0.035` Recall@5 over 2026-12-01), learned climbs to **`0.712 / 0.696 / 0.741`** (`+0.021`
  NDCG@10), encoder pre-fill reaches **`0.759 / 0.763 / 0.795`**, and dense-filled reaches
  **`0.747 / 0.760 / 0.821`** (conjunctive `0.909`, descriptive `0.708`).
- **Rails (70 K defs, `72fd525d9c01`):** Ruby class/module inheritance (`<`, `include`,
  `extend`, `prepend`) + body sketches lift default to **`0.707 / 0.704 / 0.783`**, learned
  to **`0.722 / 0.728 / 0.783`**, encoder pre-fill to **`0.721 / 0.714 / 0.804`**, and
  dense-filled to **`0.766 / 0.766 / 0.807`** (exact `1.000`, descriptive `0.908`,
  paraphrase `0.380`).
- **This repo (86 K defs):** default reaches **`0.776 / 0.758 / 0.836`**, learned reaches
  **`0.778 / 0.764 / 0.836`**, encoder pre-fill reaches **`0.819 / 0.808 / 0.909`**, and
  dense-filled reaches **`0.814 / 0.801 / 0.909`** (paraphrase `0.573` dense / `0.551`
  pre-fill, Recall@5 `0.909`).

Honest limits:

- **Paraphrase queries without inline prose.** Paraphrase retrieval now reaches `0.573` on
  this repo (`0.551` pre-fill), `0.483` on the kernel, `0.409` on Rails (learned), and
  `0.314` on CPython (`0.251` dense), but CPython's hardest paraphrases target C
  implementations whose explanations live in separate RST docs rather than inline comments.
- **Dense vs. pre-fill on doc-rich repos.** On CPython and this repo, pre-fill reranking
  edges out dense-filled on NDCG@10 (`0.759` vs `0.747` on CPython, `0.819` vs `0.814` on
  this repo) while dense-filled wins decisively on Linux (`0.735` vs `0.720`) and Rails
  (`0.766` vs `0.721`) and matches or beats Recall@5 everywhere; `vorpal tune` measures each
  tier on your own queries and enables only what wins, and `<index>/dense.channel = off` opts
  out of the dense channel per index.

¹ Each tier runs a per-corpus BM25 self-probe (512 paired probes) and BM25F + fusion
self-calibration (`ann.bm25.calib` v2) at warm time. On 2026-12-03 the gate enabled BM25 on
every cell: kernel default (`81` wins / `70` losses) and learned (`102 / 65`), CPython
default (`51 / 53`) and learned (`75 / 57`), Rails default (`42 / 40`) and learned
(`49 / 48`), and this repo default (`62 / 41`) and learned (`51 / 38`).

² Dense fill ran to completion within the 10-minute warm cap on this repo (`87 s` total
warm), Rails (`100 s`), and CPython (`320 s`), and to the 10-minute cap
(`--dense-budget-timeout 10m`, `848 s` total warm) on the kernel (`ann.dense` + `ann.distill`
student vectors + Starling 2-bit RaBitQ+ `ann.dense.graph`).

### How fast are queries, and what do they cost in memory?

One-shot CLI (`vorpal search`, process start plus index mmap, page cache warm, 2026-12-03):
kernel **29.5 ms** (`0.030 s`), CPython **17.9 ms** (`0.018 s`), this repo **10.8 ms**
(`0.011 s`). Cold indexing on 2026-12-03: Linux kernel **13.4–14.0 s** at **3.0–3.1 GB**
Peak RSS, CPython **1.26–1.61 s** at **0.73–0.75 GB**, Rails **0.40–0.63 s** at **0.49 GB**,
this repo **0.80–0.90 s** at **0.67–0.73 GB** (down from `10.3–11.4 s` / `5.0 GB` via static
data-table exclusion). The daemon keeps the index warm and pre-warms `Searcher` + encoder
caches on MCP `initialize`. Measured on 2026-12-03 over 30 stdio round trips per tool from a
client process, with the server's resident memory sampled after every call:

| Index · tier | Search median | Search p95 | First search | Graph query | Peak RSS |
|---|---:|---:|---:|---:|---:|
| Kernel · default | 8.2 ms | 216.1 ms | 629.7 ms | 0.18 ms | 0.97 GB |
| Kernel · learned | 7.8 ms | 36.5 ms | 100.9 ms | 0.19 ms | 0.62 GB |
| Kernel · learned + encoder | 10.8 ms³ | 275.6 ms (37.9 warm) | 170.6 ms cold / 74.8 ms warm⁴ | 0.24 ms | 1.07 GB (0.99 warm) |
| CPython · default | 1.5 ms | 4.6 ms | 9.8 ms | 0.28 ms | 132 MB |
| CPython · learned | 1.5 ms | 3.9 ms | 9.2 ms | 0.24 ms | 104 MB |
| CPython · learned + encoder | 2.2 ms³ | 52.6 ms (11.1 warm) | 141.0 ms cold / 22.6 ms warm | 0.19 ms | 344 MB (281 warm) |
| This repo · default | 1.3 ms | 1.8 ms | 7.3 ms | 0.20 ms | 82 MB |
| This repo · learned | 1.8 ms | 8.6 ms | 10.0 ms | 0.24 ms | 80 MB |
| This repo · learned + encoder | 2.5 ms³ | 53.5 ms (12.1 warm) | 53.9 ms cold / 23.2 ms warm | 0.27 ms | 265 MB (233 warm) |

³ Encoder medians cycle through a small query set, so repeat queries hit the session
embedding cache (`2.2–10.8 ms` warm daemon median). The cold first-search and p95 values show
the uncached CPU cost of encoding a brand-new query and reranking candidates (`53.9–170.6 ms`
cold, `22.6–74.8 ms` once `ann.rerank.cache` / `ann.exit.cache` warm); `postings.bin` v10
zero-copy mmap keeps Linux daemon Peak RSS near or under `1.0 GB` (`0.97 GB` default,
`0.62 GB` learned, `1.07 GB` cold / `0.99 GB` warm encoder). Graph queries never touch the
encoder. Both `semantic-f16` and `semantic-f32` quantize once into the same zero-copy mmap
Int8 weight cache (`model.vorpal.q8.<isa>.bin`, ~122 MiB), so they have the same runtime
memory and latency. Encoder rows include the warm-time dense fill (complete on CPython, Rails,
and this repo; 10-minute cap on the kernel).

⁴ Weights and index already in the page cache. The first process after a reboot pays a
one-time page-in, about 4.8 s on the kernel (measured for v0.7.1).

Index on disk (one committed generation with its parsed-product cache and the warmed
search tiers, 2026-12-03): kernel **8.85 GB** default / **9.57 GB** learned / **10.46 GB**
with encoder and dense sidecars (`ann.distill`, Starling 2-bit RaBitQ+ `ann.dense.graph`,
`ann.dense`, `ann.vocab.dense`, `ann.exit.bin`); CPython **267 / 388 / 467 MB**; this repo
**132 / 185 / 207 MB** (down from `923 / 974 / 995 MB`). Encoder weights: 274 MB (`f16`) or
547 MB (`f32`) plus the ~122 MiB Int8 mmap cache, stored once under `~/.vorpal/models`.

### How does it compare?

**Against text search.** Structural scan of the Linux kernel (63,775 C files):

```
vorpal scan --rule rule.yml ~/linux     # kind: call_expression + regex: kmalloc
rg 'kmalloc\(' -t c ~/linux             # comparison
```

| Tool | Time | What you get |
|---|---|---|
| `vorpal scan` | 1.8 s (3.1 s the first time) | 6,819 `call_expression` nodes whose text matches `kmalloc` |
| `ripgrep` | 0.8 s | 3,387 text lines containing `kmalloc(` |

The rule matches any call expression containing the pattern, so it also returns
`kmalloc_array(...)`, `devm_kmalloc(...)`, and every outer call that wraps one; an earlier
version of this row reported 42.6k matches from a broader rule. AST-matching 63,775 files
costs about twice a text grep once the parsed products are banked, four times on the
first run, which parses everything (measured 2026-11-28, v0.11.0).

**Against an agent's built-in tools.** An agent already has grep and read, so we
measured vorpal against them, on this repo and on the Linux kernel, with the **v0.11.0**
(`25cb957`) binary on 2026-11-28. Each row asks one question of a warm vorpal daemon (one
MCP call, median of five after a first call) and of the ripgrep-plus-read pipeline behind
Claude Code's Grep and Read tools. Wall time is the tool's own work. The last column is
what the model then has to read.

| Question | vorpal | rg + read | Output the model reads |
|---|---:|---:|---|
| This repo: callers of `tool_result` | 0.11 ms | 18 ms | 2 records with call sites vs 4 text lines |
| This repo: callees of `tool_result` | 0.34 ms | no equivalent | 9 records with call sites |
| This repo: what `run_install` reaches | 0.11 ms, 1 call | 8.5 ms, `rg -A 75` | 4 records vs 76 lines (3 KB) |
| This repo: source of `render_toml` | 0.10 ms | 47 ms, 2 commands | verified body vs 58 lines |
| Kernel: callers of `schedule_timeout_interruptible` (page of 100) | 3.4 ms | 864 ms | 100 of 140 resolved records (23 KB) vs 164 lines (13 KB) |
| Kernel: callers of `vfs_read` | 0.15 ms | 798 ms | 3 records with call sites vs 13 lines |
| Kernel: callees of `vfs_read` | 0.14 ms | 803 ms, then the body | 4 records with call sites vs 41 lines |
| Kernel: find `schedule_timeout` | 0.07 ms | 812 ms | 1 record vs 1 line |
| Kernel: source of `vfs_read` | 0.11 ms | 861 ms, then a read | verified body vs 42 lines |
| Kernel: what `vfs_read` reaches, depth 2 | 0.15 ms | no equivalent | 3 records |

On a small repo both are far under a model turn; the difference is round trips. On the
kernel, every grep rescans 75,954 files (0.8 to 0.9 s) while the graph answers in
microseconds to milliseconds. Grep's lines also include definitions, comments, and macros
the model has to sift; the graph returns resolved call edges with their grades.

A name with several definitions comes back as a list of candidates, not a merged answer.
`kmalloc` has six in the kernel tree, and its macro form resolves no call edges at all,
so an earlier version of this table that counted those six as callers was wrong.

The first call in a fresh daemon pays a cold open plus the tree revalidation sweep:
111 ms on this repo, 0.23 s on the kernel with the tree's metadata cached, 2.8 s once
when it was not (v0.8.3). A kernel tree that changed since its generation pays a rebuild on that
first call instead (9.4 s measured with v0.8.2).

Claude Code hands the model a tool's `structuredContent` as compact JSON and drops the
text block (checked in the 2.1.261 transcripts and again in 2.1.332's), so `format` shapes what the model reads
through the structured half. For the three callers of `vfs_read` that is 819 B by default
(lean: name, kind, path, grade, the call site with its line, and the scope and radius
fields) and 405 B with `format: ids`; each page puts its common directory in one `base` field. `toon` only
rewrites the text half, which this client never shows.

**What that costs end to end.** We asked Claude Code 2.1.332 eight questions three ways,
on Opus 5.5 and Sonnet 5.5 at `--effort high`, five times each: 240 runs on 2026-11-28 with
**v0.11.0** (`25cb957`). Four questions are graph-shaped: who calls `tool_result`, what
`run_install` reaches, who calls `vfs_read`, and what `vfs_read` calls. Four are
text-shaped, where grep is the natural tool: which non-test files read
`VORPAL_NO_AUTOWARM`, which function produces an error message, which function prints
`Kernel panic - not syncing`, and which ext4 files use `__GFP_NOFAIL`. Half are on this
repo at `25cb957`, half on the kernel. The arms:

- grep + read: Grep, Glob, and Read. Claude Code also runs read-only shell commands
  without asking, and the model used `rg`, `grep`, `sed`, and `awk` that way in 16 of 80
  runs (Opus 13, Sonnet 3).
- vorpal MCP tools, as Claude Code ships them. Schemas are deferred, so the first use of
  each tool costs a `ToolSearch` turn.
- vorpal MCP or CLI, whichever the model picks. The server's instructions carry the exact
  command for its index, and the shell tool is never deferred; allow the executable by the
  path the server prints, for example `Bash(/path/to/vorpal:*)`. The shell's other
  read-only commands (grep, rg, sed, awk, cat, head, …) are denied in this arm, or it would
  measure grep. That refused 59 of the model's shell calls over 80 runs (Opus 20, Sonnet
  39); in 2 of 80 runs (`sonnet`, ext4 `__GFP_NOFAIL`), `vorpal run` was piped through
  `cut | sort -u` to deduplicate filenames.

Each answer is graded against a key written from the source: the functions or files a
correct answer must name. Each run is isolated from the machine's Claude Code
configuration (`--setting-sources ""`, `--strict-mcp-config`). Without that, every run,
grep's included, carried the runner's personal settings and this repo's nine vorpal
skills: 7.7 K more tokens a turn. The table pools each shape's four questions: correct runs
over all runs, then the median and range over the warm runs. Tokens count everything the
model processed, cache reads included; cost is what the API billed. Raw rows and the
per-question table: `evals/results/agent-e2e/2026-11-28/`.

| Model | Questions | Tools | Correct | Turns | Tokens | Cost | Wall |
|---|---|---|---:|---:|---:|---:|---:|
| Opus 5.5 | graph | grep + read | 20/20 | 3 (2–6) | 72 K | $0.037 ($0.014–0.150) | 8.2 s |
|  |  | vorpal MCP | 13/20 | 3 (3–5) | 56 K | $0.024 ($0.016–0.107) | 6.1 s |
|  |  | vorpal MCP or CLI | 14/20 | 2 (2–4) | 41 K | $0.020 ($0.012–0.096) | 6.5 s |
|  | text | grep + read | 20/20 | 3 (2–5) | 67 K | $0.035 ($0.011–0.117) | 6.3 s |
|  |  | vorpal MCP | 20/20 | 3 (3–3) | 52 K | $0.028 ($0.014–0.122) | 6.1 s |
|  |  | vorpal MCP or CLI | 20/20 | 4 (3–6) | 77 K | $0.056 ($0.026–0.124) | 8.0 s |
| Sonnet 5.5 | graph | grep + read | 15/20 | 3 (2–6) | 63 K | $0.043 ($0.010–0.070) | 9.9 s |
|  |  | vorpal MCP | 10/20 | 3 (3–3) | 51 K | $0.010 ($0.008–0.051) | 7.8 s |
|  |  | vorpal MCP or CLI | 10/20 | 2 (2–3) | 36 K | $0.008 ($0.006–0.047) | 7.3 s |
|  | text | grep + read | 20/20 | 3.5 (2–5) | 70 K | $0.014 ($0.006–0.057) | 8.7 s |
|  |  | vorpal MCP | 20/20 | 3 (3–3) | 52 K | $0.010 ($0.006–0.060) | 8.1 s |
|  |  | vorpal MCP or CLI | 18/20 | 6 (4–10) | 128 K | $0.039 ($0.016–0.100) | 16.8 s |

All 240 runs — both Opus and Sonnet — interleaved the three arms run by run at even
machine load (median 1-minute load average 17 to 22 across every arm), so wall times are
directly comparable. Turns, tokens, and cost do not depend on load. Each turn re-reads the
whole context, about 15 K tokens here, so the turn count sets the token column.

What the runs show:

- **Graph completeness cuts both ways.** Two graph questions have answers partly outside
  the call graph: `run_install` reaches `claude_desktop_config` through a call inside a
  struct literal, and `vfs_read` calls three inline helpers (`fsnotify_access`,
  `add_rchar`, `inc_syscr`) that the resolver does not record as edges. No vorpal run
  opened `run_install`'s body (0/20); on `vfs_read` callees, Opus passed 4/5 via CLI (by
  calling `vorpal graph snippet`) and 3/5 via MCP (1 via `snippet`, 2 by recalling the
  inline helpers from memory while flagging the missing edges), while Sonnet trusted the
  graph alone (0/10). Conversely, on kernel `callers` of `vfs_read`, **Sonnet with grep +
  read missed all 5/5 runs**: Grep found the three call-site lines, and Sonnet answered
  without opening the files (omitting the enclosing function names in 2 runs and guessing
  `read_code` wrong from memory in 3), whereas vorpal returned all three resolved enclosing
  callers in one lookup (5/5 on both MCP and CLI).
- **On callers questions, vorpal is right every time at a fraction of grep's cost and
  wall time:** Opus on the kernel pays $0.013 (CLI) and $0.023 (MCP) in 4.8–5.0 s against
  $0.080 and 10.5 s for grep; Sonnet on this repo pays $0.006–0.009 against $0.036 for
  grep, and on the kernel $0.006–0.008 (5/5) against $0.051 (0/5).
- **On the text questions, vorpal MCP is 20/20 and cheaper and faster than grep + read on
  both models** ($0.028 / 6.1 s vs $0.035 / 6.3 s on Opus; $0.010 / 8.1 s vs $0.014 / 8.7 s
  on Sonnet, always 3 turns). The MCP-or-CLI arm costs most on both ($0.056 Opus, $0.039
  Sonnet, plus 2 Sonnet misses on `vpanic` where it checked `panic()` instead): after a
  vorpal shell command the model reaches for `| grep` or `| head`, gets refused, and
  retries.
- **Cold-prefix runs.** The first ask of an hour also writes the prompt prefix to the
  cache. Measured once per model, arm, and corpus, that run cost $0.17 to $0.20 on grep,
  $0.08 to $0.11 on MCP, and $0.07 to $0.10 on MCP or CLI with Opus; $0.08 to $0.09,
  $0.04 to $0.05, and $0.04 to $0.09 with Sonnet. Grep's first runs also write the file
  contents they read at the cache-write price.

Earlier versions of this table — including the 2026-11-26 v0.10.2 run (`evals/results/agent-e2e/2026-11-26/`)
and the 2026-09-06 v0.8.3 ungraded run, back to the 27-tool surface that took 8 turns and
161 K tokens on the kernel callers question — are in `docs/wip/BENCHMARKS.md`.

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
vorpal's default tier on that checkout. On 2026-12-03 vorpal's default tier scores
0.776 / 0.758 / 0.836 and its encoder tier 0.819 / 0.808 / 0.909 pre-fill
(0.814 / 0.801 / 0.909 dense-filled) on the same labels (table above); cbm has not been
re-run on that tree. On the kernel and CPython labels vorpal's default tier ranks higher.
cbm's memory use reflects its RAM-first indexing design.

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
