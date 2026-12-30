# MinSync

[English](README.md) | [한국어](README.ko.md)

![MinSync turns changed files into searchable vector chunks](assets/minsync-flow.svg)

MinSync is a manifest-based incremental vector database indexing CLI for text files. It does not need git: it tracks `mtime`, file size, and SHA-256 content hashes in `.minsync/`, re-embeds only changed chunks, sweeps stale chunks, and keeps a local LanceDB index ready for semantic search.

## Why MinSync

- **Git-free change detection**: works in any directory, including generated workspaces and agent sandboxes.
- **Incremental embeddings**: unchanged text is not chunked or embedded again.
- **Crash-safe state**: cursor updates happen only after processing completes.
- **Deterministic chunk IDs**: IDs derive from source, path, schema, content hash, and duplicate index.
- **Rust native**: a single CLI with chonkie-core chunking built in.
- **Text-only by design**: PDF, DOCX, XLSX, and other binary formats are treated as empty because MinSync does no extraction. Add them to `.minsyncignore`. The one exception is a multimodal embedder, which also indexes images, audio and video directly ([below](#images-audio-and-video)).

## Contents

- [Install](#install)
- [Usage](#usage)
- [How it works](#how-it-works)
- [Chunkers](#chunkers)
- [Vector store](#vector-store)
- [Sparse retrieval (SPLADE)](#sparse-retrieval-splade)
- [Embedding network reliability](#embedding-network-reliability)
- [Local embeddings](#local-embeddings)
- [.minsyncignore](#minsyncignore)
- [Development](#development)

## Install

Recommended install path:

```bash
curl -fsSL https://raw.githubusercontent.com/NomaDamas/MinSync/main/scripts/install.sh | sh
```

The installer asks whether to star the repository with `gh repo star NomaDamas/MinSync`. If `gh` is unavailable or not authenticated, it continues without failing.

Direct Cargo install:

```bash
cargo install minsync
```

From source:

```bash
git clone https://github.com/NomaDamas/MinSync.git
cd MinSync
cargo build --release
```

The in-process models (dense embedder and SPLADE) run on Metal on macOS, with Accelerate for CPU matmuls. All model inference is done by [im-not-llm](https://github.com/NomaDamas/im-not-llm) (`inl-text`, `inl-sparse`, `inl-server`); MinSync adapts its engines and does no inference of its own. Other platforms run on the CPU by default; opt into a faster backend at build time:

```bash
cargo build --release --features cuda   # NVIDIA GPU, needs the CUDA toolkit; device "auto" picks GPU 0
cargo build --release --features mkl    # Intel MKL BLAS for x86_64 CPUs
```

MinSync embeds in-process with [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) by default. No API key, TEI server, or Hugging Face gate is required. The first `minsync sync` downloads the model into the local cache.

No dense model at all? Build a sparse-only workspace, which needs no dense embedder, API key or embedding server (the sparse encoder still has its own small model, see [Sparse retrieval (SPLADE)](#sparse-retrieval-splade)):

```bash
minsync init --embedder none
minsync sync                          # chunks + sparse vectors + BM25 index; no dense vectors
minsync query "exact terms"           # --mode defaults to sparse in this workspace
```

Zero ML models at all (for low-spec PCs)? `minsync init` automatically probes your RAM, CPU cores, and GPU/Apple Silicon and picks a safe local stack without overwhelming desktop apps (`< 16 GiB RAM` → BM25 only; `16–23 GiB RAM` or no CUDA GPU → SPLADE + BM25; `Apple Silicon ≥ 24 GiB` or `NVIDIA CUDA ≥ 8 GB VRAM + ≥ 16 GiB RAM` → Dense + SPLADE + BM25). You can always override each retriever independently:

```bash
minsync init --embedder none --sparse none --language multilingual
minsync sync                          # pure Rust, offline, zero ML inference
minsync query "환불 정책"              # --mode defaults to bm25; EN/KO/JA/ZH/AR supported
```

`--embedder none` stores a 1-float placeholder dense vector per chunk (the LanceDB schema requires the column) and never builds an ANN index, so dense search (`--vector` / `--mode vector`) is unavailable; `minsync check` skips the dense embedder probe (and skips the sparse probe when `--sparse none`). To add dense or sparse search later, update `.minsync/config.toml` or re-run `minsync init --force` and re-sync.

For OpenAI embeddings instead:

```bash
export OPENAI_API_KEY="sk-..."
minsync init --embedder openai:text-embedding-3-small
```

## Quick Start

```bash
minsync init                          # initialize .minsync/ (auto-picks retrievers for this PC)
minsync sync                          # index changed files incrementally
minsync sync --full                   # rebuild from scratch
minsync query "search text" --vector --k 5                  # dense only (alias: --dense)
minsync query "exact terms" --sparse --k 5                  # SPLADE only
minsync query "exact terms" --bm25 --k 5                    # multilingual Okapi BM25 only
minsync query "search text" --vector --bm25 --k 5           # dense + bm25 (RRF)
minsync query "search text" --sparse --bm25 --k 5           # sparse + bm25 (RRF)
minsync query "search text" --vector --sparse --bm25 --k 5  # all 3 (RRF + per-retriever LTR scores/ranks)
minsync query "search text" --sparse=false --k 5            # all configured retrievers except sparse
minsync watch                         # initial sync, then re-index on file changes
minsync watch --watch-on-sync-error   # stay alive and retry after initial sync errors
minsync status                        # sync state
minsync check                         # health check; exit 5 if the embedder fails, 4 if the vector store fails (the report is still printed)
minsync verify --fix                  # consistency check + repair
minsync optimize                      # compact + re-index + prune the store
```

`minsync watch` performs an initial sync before waiting for filesystem events.
By default, an initial embedding or vector-store error stops the command,
matching `minsync sync` fail-fast behavior. Use
`--watch-on-sync-error` to keep the watcher alive and retry on later file
events; failures remain visible in the log and the cursor advances only after
a later sync succeeds.

Sync output reports file-level changes separately from chunk-level storage
effects: `files added/modified/deleted` describes source files, while
`chunks inserted/reused/removed` describes content-addressed index rows.
JSON sync output also reports `files_checked`, `elapsed_seconds`,
`freshness_check_only`, and `query_ready`. An unchanged incremental sync
uses a conservative metadata fingerprint to skip hashing unchanged files,
then returns without reading, chunking, embedding, writing, flushing, or
rebuilding index rows; its elapsed time therefore measures freshness-check
cost. Changed and
full syncs include indexing and LanceDB maintenance in their elapsed time.
For a local, credential-free comparison, run `cargo run --quiet -- sync
--format json` twice, edit one tracked text file and run it again, then run
`cargo run --quiet -- sync --full --format json`. Query process startup is
outside this sync measurement.

Run the checked-in credential-free scale benchmark with:

```bash
cargo test --test issue_41_benchmark -- --nocapture
```

It generates the same local corpus at 1x, 2x, 4x, and 8x, reports full,
unchanged, and changed-file sync milliseconds, and reports p50/p95 for sparse,
vector, and hybrid retrieval. The benchmark intentionally uses the in-memory
store, so its query timings measure retrieval scaling separately from LanceDB
index maintenance; the LanceDB ANN threshold and unindexed-delta behavior
are covered by the live index tests. Timing values are observations, not a
machine-specific latency SLO.

Sparse encoding is configured under `[sparse]` in `.minsync/config.toml`; see
[Sparse retrieval (SPLADE)](#sparse-retrieval-splade) for the providers, config
keys, and the upgrade path from a BM25-era index.

## How It Works

MinSync scans your directory, compares each text file to the manifest, chunks changed content once, and stores the same stable chunk IDs for dense and sparse retrieval in LanceDB. Stale rows are removed by mark-and-sweep. Vector mode embeds the query densely, sparse mode encodes the query with the sparse encoder and ranks chunks by the inner product over their sparse term weights, and hybrid mode fuses both rankings with deterministic reciprocal rank fusion (RRF, `k=60`).

Sparse term weights live in the same LanceDB table as nullable list columns
(`sparse_indices`, `sparse_values`) plus a `sparse_model` tag column; sparse
search is an exact top-k inner product, answered from the
[sparse inverted index](#sparse-inverted-index) beside the table when one
describes it and by a scan over those columns otherwise.

State lives in `.minsync/`:

| File | Purpose |
|---|---|
| `config.toml` | collection, chunker, embedder, sparse encoder, vector store, normalization |
| `manifest.json` | last known file metadata and content hashes |
| `cursor.json` | last completed processing point |
| `txn.json` | in-progress transaction marker |
| `progress.jsonl` | files already committed by an interrupted sync (resume log); see [Incremental core](docs/INCREMENTAL_CORE.md) |
| `lock` | process lock |

Delete `.minsync/` to start fresh.

### Freshness checks

After the first completed sync, MinSync uses the persisted file metadata
fingerprint as a conservative fast path. On Unix this fingerprint includes
size, modification time, change time, device, and inode, so unchanged files
reuse their manifest hash without reading their contents. A replacement that
keeps the same size and restores the modification time still changes the
fingerprint through the filesystem change time and is rehashed.

Manifests written by older versions, platforms without the required metadata,
and explicit `minsync sync --full` scans conservatively hash file contents.
The fast path is not a second freshness owner: the manifest remains the only
source of content hashes, and a fingerprint mismatch always falls back to
SHA-256. Filesystem writers that mutate content after metadata is observed
remain subject to the normal concurrent-write race; run `--full` when an
authoritative rescan is required.

### Unreadable entries

A directory or file the scan cannot read
(`EACCES`, `EPERM`, `EIO`, `EBUSY`, `ETIMEDOUT`, `ESTALE`, symlink loops, ...)
no longer aborts the scan: it is skipped and reported in the sync summary's
`scan_errors` list (`path`, `kind` = `transient` or `permanent`, `error`) with
one warning per entry. A path that vanished mid-scan (`ENOENT`, `ENOTDIR`) is
treated as deleted. `status` and `verify` apply the same rule, so
`verify --fix` never removes chunks of an unreadable path.

With `[sync] on_file_error = "skip"` (default) each unreadable entry is also
listed in `files_failed` (stage `read`), so the run is `partial` and exits with
code 6; with `"fail"` the sync aborts at the first one, naming its path.

**Guarantee:** an entry that errored is *unknown*, never *deleted*. Its
previously indexed chunks are kept, including during `--full` sweeps, until a
later scan can read the path again (or confirms it is gone). If the root
directory itself is unreadable the sync still fails, since nothing can be said
about any file.

### Concurrent syncs

`minsync sync` holds `.minsync/lock` while it runs. A second `sync` fails at once with exit code `3` and names the holder:

```text
Error: another sync is in progress (pid 12345, started 2026-10-15T10:00:00Z, `minsync sync --full`)
```

With `--format json`, the same details are also printed to stdout as `{"error": {"code": "lock_failed", "message": "...", "holder": {"pid": 12345, "started_at": "...", "command": "minsync sync --full"}}}`. `--wait` waits for the lock instead; `--wait-timeout <SECS>` (which implies `--wait`) gives up after that many seconds with the same error. The lock is released when its holder exits, even if it is killed, so a holder that no longer runs never blocks the next `sync`.

The lock file holds that JSON object. Lock files written by older versions hold a bare pid, which is still reported.

## Chunkers

| id | Strategy | Boundary stability under edits |
|---|---|---|
| `recursive` | paragraph to sentence to line splits merged to a size budget | an edit near the top of a file can shift downstream boundaries |
| `chonkie` | delimiter/size-based chonkie-core chunking | same drift caveat as `recursive` |
| `cdc` | content-defined chunking with FastCDC-style rolling hash | small edits usually affect only nearby chunks |
| `line-cdc` (default) | content-defined cuts at line ends, sized in tokens to what the embedder and the sparse encoder take whole | an edit changes only the chunks holding edited lines |

The `recursive` chunker splits on paragraph breaks, sentence delimiters
(`. `, `? `, `! `), and line breaks, then merges those pieces up to
`chunker.options.max_chunk_size`. The configured size is a hard cap for
ordinary delimiter-based text, for delimiter-less lines, and for table chunks:
overlong content is split at character boundaries with a warning that includes
the original length.

Contiguous Markdown table lines (optional leading whitespace, beginning with
`|` and containing another `|`) are treated as one table block. A valid table
header and separator stay together with data rows, and table chunks are
split only between rows when a row fits. When a table needs multiple chunks,
every chunk after the first repeats the header and separator rows. If a single
row plus its repeated header (or the header alone) exceeds the cap, that chunk
is split at character boundaries so no chunk ever exceeds `max_chunk_size`; the
split pieces are no longer valid table fragments. A warning is also emitted
when a table boundary is selected.

The `line-cdc` chunker cuts only at line ends. Whether a line ends a chunk is
decided by a hash of that line's own content, so inserting or editing lines
changes only the chunks that hold them: the boundaries after them stay where
they were, and their chunks are not embedded again. A cut is more likely the
more tokens the line holds, four times as likely after a blank line, a sentence
end, or before a heading or table, and a quarter as likely after a heading or a
line that wraps mid-sentence. Chunks gather around half the budget.

Its budget is in tokens: 90% of the dense embedder's and of the sparse
encoder's `max_length`, less their passage prefixes, whichever is smaller
(1840 with the defaults), and at most `max_chunk_size`, which counts tokens for
this chunker. Tokens are counted with a cheap upper bound per char: Hangul
syllables 1.5, ASCII letters 0.5, digits and punctuation 1, ids, URLs and
base64 1, any other char 1 per UTF-8 byte. With a remote (`openai:`, `tei:`)
embedder Hangul counts 2, as its context guard does, so the guard never cuts a
chunk. Only a line that alone exceeds the budget is cut inside, at its last
sentence end or space that fits. In a Markdown table, every chunk that
holds rows starts them with the header and separator rows, and a chunk never
ends between the separator and the first row.

`minsync init` uses `line-cdc` unless told otherwise. To pick another chunker at init time:

```bash
minsync init --chunker cdc
```

Or edit `.minsync/config.toml`:

```toml
[chunker]
id = "cdc"
```

Switching the chunker changes the chunk schema, so run `minsync sync --full` afterwards.

A workspace created by an earlier version keeps the chunker its `config.toml`
names, so upgrading never changes how an existing index is chunked.

### Heading context

With `heading_context` on, every chunk starts with one line naming the file it
came from and, for Markdown files (`.md`, `.markdown`, `.mdx`), the headings
it sits under:

```toml
[chunker.options]
heading_context = true
```

```text
docs/guide.md > Install > macOS
Use Homebrew to install the CLI ...
```

The line is part of the chunk text: the stored row, the dense embedder and
the sparse encoder all read exactly the same text, and `minsync query` returns
it with the line in front. The same string is the chunk's `heading_path`, so a
consumer can strip `heading_path + "\n"` to get the body. The trail is the
headings in effect where the chunk starts; a chunk that opens with a heading
names only that heading's parents. `#` lines in fenced code and in other file
types are not headings, so a `.py` or `.txt` chunk gets just its path.

One eighth of `max_chunk_size` is reserved for the line, so a chunk with its
context still never exceeds the cap. A trail too long for that room drops its
outermost headings first, then the end of the path. Renaming a file changes
the text of all its chunks, so they are embedded again, and identical files at
two paths no longer share vectors. The option is part of
the chunk schema (`recursive+heading`, ...): run `minsync sync --full` after
turning it on or off.

`minsync init` turns heading context on for new workspaces. A `config.toml`
that does not have the key means off, so a workspace created by an earlier
version is chunked as before. Set `heading_context = false` to turn it off
again.

## Vector Store

MinSync stores vectors in embedded LanceDB by default:

```toml
[vectorstore]
id = "lancedb"

[vectorstore.options]
dimension = 1024
index_build_threshold = 256
index_optimize_delta_threshold = 10000
```

`minsync init` sets `dimension` automatically for known embedders. For other models, set `dimension` to match your embedder:

| Embedder | Dimension |
|---|---:|
| `native:Qwen/Qwen3-Embedding-0.6B` (default) | 1024 |
| `native:google/embeddinggemma-2` | 768 |
| `tei:google/embeddinggemma-300m` | 768 |
| `openai:text-embedding-3-small` | 1536 |
| `tei:intfloat/multilingual-e5-small` | 384 |
| `tei:BAAI/bge-m3` | 1024 |

MinSync builds an IVF-HNSW-SQ ANN index after `index_build_threshold` rows and incrementally optimizes unindexed deltas after `index_optimize_delta_threshold` rows. These thresholds are tuning knobs, not capacity limits.

Agents adding another vector store should implement the `VectorStore` trait and wire the new id through `create_vectorstore`. See `docs/EXTENDING.md` and `skills/minsync/SKILL.md` for the agent-facing extension checklist.

### Write path, checkpoints and `optimize`

A sync writes files in batches of `[sync] batch_files` (default 25). Per batch it does one id-only existence check, one embedding call, one metadata update for reused chunks, one append for new chunks and one stale-chunk sweep, so the commit count is independent of how many files are in the batch. It keeps BTree indexes on `id` and `path` so these filters stay index lookups, and every `[sync] checkpoint_every_files` files (default 50) compacts fragments (once there are at least `compact_fragment_threshold`, default 64) and prunes old versions. A running sync logs `sync progress` at each checkpoint. A crash redoes at most one batch.

Every committed batch is searchable right away, including during the first sync: `minsync query` answers from the batches committed so far (files not reached yet are simply not found) while `.minsync/txn.json` marks a first sync as running or interrupted. Before any sync has started, `query` still fails with `never synced`.

```toml
[sync]
batch_files = 25              # files per store commit; 1 = per-file commits
checkpoint_every_files = 50   # 0 disables mid-sync checkpoints
max_file_bytes = 67108864     # 64 MiB per file; 0 disables the size guard

[vectorstore.options]
compact_fragment_threshold = 64
```

`minsync optimize` runs only compact + re-index + prune (no embedding, no file reads) to repair a store that earlier interrupted syncs left fragmented.

### Sparse inverted index

A sparse query scores a chunk only if it shares a term with the query. The
inverted index keeps, per term, the chunks that hold it and their weights, so
a query reads the posting lists of its own terms (about 2% of all postings for
a 150-term SPLADE query) instead of every chunk. **The ranking is the full
scan's, not an approximation**: the same inner products, summed in the same
order, ties broken the same way. The index keeps each weight only as an 8-bit
bracket, so it cannot rank by itself; it names a small set of candidate chunks
(about 12 for `k = 10`, 1,200 for `k = 1000`) that provably contains the exact
top-`k`, and the candidates' exact vectors are read from the table and scored
with the scan's own loop. `index_state.sparse_indexed` says a sidecar describes
the current table, not that this particular query used it: broad queries and
unsupported filters still scan.

The index is one file, `sparse-index.inv`, beside the table
(`.minsync/store/`). It is a derived copy of the table's sparse columns and is
never the source of truth:

- `minsync sync` and `minsync optimize` write it at the end, once every row has
  a vector from the current model. A sync that finds nothing to do leaves the
  existing file alone.
- It records the table version it was built from. A query uses it only when the
  table is still at exactly that version (and model); any write makes it step
  aside, and the query scans until the next sync or `optimize` rebuilds it.
  Missing, truncated or damaged files fall back to the scan too, and so does
  an index written by an older release (its format differs): run
  `minsync optimize` once after upgrading.
  Structural damage is checked; the file has no checksum, so arbitrary
  bit flips are not guaranteed to be detected. Delete it and run `optimize`
  to rebuild a suspect sidecar from the table.
- It answers queries filtered to the workspace's own `source_id` (what
  `minsync query` sends); other filters scan. So does a `k` so large that the
  candidates would be more than a quarter of the table.
- It is rebuilt whole, not updated: a sync that changes even one file writes
  the file again, and so does an `optimize` that compacts or prunes, because
  that commits a new table version. A sync or an `optimize` that changes
  nothing does not (a second `optimize` took 0.24 s at 106k chunks and 1.6 s
  at 393k). The rebuild alone is 0.6 s at 21k chunks, 2.6 s at 106k and 38 s
  at 393k. A workspace that is edited all day (`minsync watch`) and is large
  enough for that to hurt can set `sparse_inverted_index = false` and keep the
  scan.
- Building holds at most `sparse_index_memory_postings` postings (8 bytes each)
  in memory and re-reads the sparse columns once per budget's worth of terms.

```toml
[vectorstore.options]
sparse_inverted_index = true          # false: never build, always scan; removes the file at the next flush
sparse_index_min_rows = 2000          # smaller tables are scanned
sparse_index_memory_postings = 32000000   # 256 MB of postings per build pass
```

Cost, measured on MIRACL (real KURE-Sparse-nano vectors, release build, Apple
silicon; MB = 10^6 bytes): 733 postings per Korean chunk and 1,163 per English
chunk. Build time and peak RSS are `minsync optimize` on a finished workspace
(the 21k row is the `flush` of the load tool, not `optimize`, so it has no
RSS). Query times are `LanceDbStore::query_sparse` on an open store, mean of
the test queries, candidates read back and rescored included.

| Chunks | Index file | At 8 B/posting | Build | Peak RSS of the build | Query: scan | Query: index |
|---:|---:|---:|---:|---:|---:|---:|
| 21,201 | 31 MB | 124 MB | 0.6 s | - | 71 ms | 1.9 ms |
| 106,005 | 155 MB | 620 MB | 2.6 s | 1.25 GB | 389 ms | 5.8 ms |
| 393,500 | 851 MB | 3,661 MB | 37.5 s | 1.56 GB | 1,883 ms | 23.4 ms |

The file takes about 2 bytes per posting: posting lists are stored as
bit-packed row-number gaps in blocks of 128, plus one byte per weight, 4x
smaller than 8 bytes per posting. Decoding and rescoring cost some time against
an uncompressed file (3.4 and 13.8 ms at 106k and 393k when postings took 8
bytes). Opening the store and answering one query, as each `minsync query`
process does (without loading the model), takes 3.7 / 9.3 / 28 ms with the
index. To reproduce, see `examples/sparse_store_bench.rs`,
`examples/sparse_inverted_bench.rs` and, for the proof that the answers equal
the scan's, `examples/sparse_index_verify.rs`.

### Machine-readable progress

A host app that spawns `minsync sync` can read progress as JSON lines instead of parsing human logs:

```bash
minsync sync --progress jsonl                       # events on stdout, human logs on stderr
minsync --format json sync --progress-file /tmp/p.jsonl  # events to a file, result stays on stdout
minsync sync --progress jsonl --progress-heartbeat-seconds 2
```

```jsonc
{"event":"start","total_files":12345,"resumed":42,"full":false,"dry_run":false,"sync_token":"…"}
{"event":"batch","processed":125,"total":12345,"path_first":"a/b.md","path_last":"a/c.md","elapsed_ms":3200}
{"event":"file_failed","path":"notes/broken.pdf","stage":"read","error":"io error: Permission denied (os error 13)"}
{"event":"heartbeat","processed":125,"total":12345,"elapsed_ms":8200}
{"event":"done","processed":12345,"total":12345,"files_processed":12303,"files_added":12000,"files_modified":303,"files_deleted":0,"files_resumed":42,"chunks_added":…,"files_failed":1,"partial":true,"elapsed_seconds":1234.5}
```

- `start` precedes the first batch; one `batch` per committed batch (`processed` includes resumed files); one `file_failed` per skipped file (see [Skipped files](#skipped-files)), as soon as it is known; `done` is the last event and carries `files_failed` and `partial`.
- `heartbeat` is sent only after `--progress-heartbeat-seconds` (default 5) without another event, from a dedicated thread, so a slow embedding call or store commit still produces a signal. A growing `processed` means slow; an unchanged one across heartbeats means stuck on the current batch.
- Dry runs and up-to-date runs emit `start` (`sync_token: null`) and `done` only.
- With `--progress jsonl`, the text summary moves to stderr and `--format json` prints the final result as one compact last line on stdout. Without the flags, output is unchanged.
- A sink that closes mid-run (host exited, disk full) is dropped with a warning and never fails the sync. An unopenable `--progress-file` fails before any work. A `--progress-file` inside `.minsync/` (it would overwrite state such as the resume log) or inside the indexed workspace without a matching `.minsyncignore` entry (it would be indexed as a source file) is rejected before the file is touched.

## Sparse retrieval (SPLADE)

MinSync supports learned-sparse retrieval with
[KURE-Sparse-nano](https://huggingface.co/nlpai-lab/KURE-Sparse-nano)
(Apache-2.0, 0.1B parameters). This is a real encoder, not a term-frequency
index: documents and queries run through the model to produce weighted term
vectors, and chunks are ranked by the inner product of those vectors.

Select the mode with `--mode`:

| Mode | Behavior |
|---|---|
| `vector` (default) | dense query embedding, ANN/HNSW search |
| `sparse` | sparse query encoding, exact top-k inner product (answered from the [sparse inverted index](#sparse-inverted-index) when one describes the table, by a scan otherwise) |
| `hybrid` | reciprocal-rank fusion of the dense and sparse rankings (`k=60`) |

The JSON result field for the sparse ranking is `sparse_rank`.

Sparse encoding is configured under `[sparse]` in `.minsync/config.toml`.
Defaults:

```toml
[sparse]
id = "native:nlpai-lab/KURE-Sparse-nano"
batch_size = 64
max_retries = 3
timeout_seconds = 60
query_prefix = "[Q] "
passage_prefix = "[D] "
device = "auto"                      # auto | cpu | metal | cuda | ane (native only); auto is the Neural Engine on Apple silicon
dtype = "auto"                       # f32 on cpu/metal/cuda, f16 on ane (native only)
max_length = 2048

# Optional, unset by default:
# per_batch_timeout_seconds = 120      # native only; defaults to timeout_seconds (at least 900 on CPU)
# max_batch_tokens = 1024             # native only; padded tokens (inputs x longest) per forward pass
# model_cache_dir = "~/.cache/im-not-llm/models"
# base_url = "http://localhost:8081"  # tei: only
```

Providers:

- `native:` runs the model in-process through [im-not-llm](https://github.com/NomaDamas/im-not-llm)'s `inl-sparse` engine (a ModernBERT masked-LM with ShiftedTopK SPLADE pooling, on candle). No Python and no ONNX runtime, so the CLI stays a single binary on macOS, Windows and Linux. The first use downloads the weights from Hugging Face into the model cache (299 MB; the model is held in memory as f32, about 600 MB).
- On Apple silicon the sparse encoder runs on the **Apple Neural Engine** by default (`inl-ane`, a Core ML package, fp16): about 350 MB resident instead of about 1.3 GB on Metal (measured with `footprint` on `inl serve`), at the cost of fp16 weights (cosine ≥ 0.998 to the fp32 reference), a one-time Core ML compile on first load, and speed: indexing a 129-file / 1,964-chunk tree took about 80 s on the Neural Engine vs about 36 s on Metal (peak 263 MB vs 1.4 GB). A `query` is a fresh process that loads only the one Core ML function a short query uses: about 0.4 s end to end (peak 88 MB), against about 0.24 s on Metal (1.2 GB); a running `minsync serve --sparse` answers in about 10 ms. Choose `device = "metal"` when latency matters more than memory. `device = "metal"`, `"cpu"` or `dtype = "f32"` keeps the candle path. Dense embedders use the Neural Engine only when you set `device = "ane"` under `[embedder]` (Qwen3-Embedding-0.6B: 184 MB vs 2.9 GB; EmbeddingGemma 2: 233 MB vs 2.0 GB; the first load compiles for about 2 to 4 minutes). A `device = "ane"` that cannot be honoured (no package for the model, a dtype other than f16, a non-Apple machine) is an error, never a silent fallback.
- `tei:` calls a Text Embeddings Inference server's `POST /embed_sparse`; `base_url` points at it.
- `native:` adopts a running sparse server automatically — another `minsync serve --sparse` or an `inl serve --sparse` from [im-not-llm](https://github.com/NomaDamas/im-not-llm) — with the same discovery rules as the dense embedder (`MINSYNC_SERVER=off` disables it). `minsync serve --sparse` serves TEI-compatible `POST /embed_sparse` and `GET /health` (kind `sparse`).

Model download: nothing to install by hand. The first sync (or query, or
`minsync serve --sparse`) fetches the model into `~/.cache/im-not-llm/models`
(`%LOCALAPPDATA%\im-not-llm\models` on Windows; `$INL_CACHE_DIR` overrides the
cache root and `$HF_HOME` the directory inside it) and says so
in the log, even when stderr is not a terminal. The weights are checked
against the sha256 the Hub names the file after; a damaged download (an
interrupted one that resumed on bad bytes, say) is discarded and fetched once
more. Once cached, no later run touches the network. `HF_ENDPOINT` selects a
mirror. For a machine that cannot reach the Hub, run any command once on a
connected machine and copy the folder `models--nlpai-lab--KURE-Sparse-nano`
from that cache to the same place on the other one; the model id recorded in
the index stays `nlpai-lab/KURE-Sparse-nano`.

Query-time encoding runs the same model on the query with the `query_prefix`;
there is no inference-free query mode. There is no `--language` flag on
`minsync init` and no `[lexical]` config table: an old `config.toml` that still
has `[lexical]` is silently ignored.

`minsync sync` encodes sparse vectors batch by batch, right after each batch's
dense commit, and finishes with a catch-up over every chunk still missing a
vector (chunks from before sparse retrieval, a model change, an interrupted
run). It is resumable and deduplicated by content hash, and a chunk the encoder
rejects is tried once per run. The model id is recorded in `.minsync/cursor.json` as `sparse_id` only
when every stored chunk holds a vector from that model. A sparse or hybrid
query against an index whose last sync left `sparse_id` unset or set to another
model (a changed `[sparse].id`, a sparse failure that left chunks unencoded, a
sync that ran without an encoder and added chunks) fails with a message to run
`minsync sync`; vector queries are unaffected. A file whose chunk the encoder
rejects is reported with stage `sparse` and retried by the next sync.

`minsync check` also probes the sparse encoder and reports `sparse_ok`. The
library exposes `MinSync::with_sparse_encoder(Arc<dyn SparseEncoder>)`; without
it a sync is dense-only and runs no sparse phase.

### Memory

Measured on Apple Silicon (peak footprint; the model is held as f32 and
memory-mapped from the 299 MB bf16 file):

| Process | Peak |
|---|---|
| `minsync query` / `sync` using a running `minsync serve --sparse` | 25-250 MB |
| `minsync query --mode sparse`, in-process | about 1.3 GB (Metal), 0.85 GB (CPU) |
| `minsync sync`, in-process, Metal | 1.4-1.6 GB, flat across a 5,203-chunk run |
| `minsync sync`, in-process, CPU | 0.9-1.0 GB |
| `minsync serve --sparse`, idle after load | about 1.1 GB |

The model weights are about 0.6 GB of that. The rest is scratch memory that
scales with the work done per forward pass. Two limits bound it:
`max_batch_tokens` (padded tokens per forward pass, default 1024) and a fixed
128-token block for the vocabulary projection and pooling (one token costs
about 200 KB there). Lower `max_batch_tokens` to trade a little throughput for
less memory. Sorting chunks by length before batching keeps throughput up at
small values. Set `MINSYNC_SERVER=off` to force in-process encoding.

### Limits of sparse retrieval

Measured on the corpora above (Apple Silicon, KURE-Sparse-nano):

- **Exact strings.** The model works on word pieces, so an identifier such as
  `ERR-48213`, a hash or a version string is not matched the way BM25 matches a
  token. Every document of the test carries one random identifier and the query
  is the identifier alone. With 300 such documents the right one is in the top
  1 / 5 / 10 for 26% / 53% / 66% of the queries (BM25: 100% / 100% / 100%; dense
  Qwen3-Embedding-0.6B: 2% / 9% / 14%; dense+sparse hybrid: 7% / 23% / 33%).
  With 3,000 such documents SPLADE drops to 6% / 22% / 29% while BM25 keeps
  97% / 100% / 100%. Use `grep` for exact lookups.
- **Corpus size.** Without the inverted index a `--mode sparse` query scores
  every stored chunk: 206 ms at 21k chunks and 508 ms at 106k, growing
  linearly. With the index (the default for tables of 2,000 chunks or more) it
  reads about 2% of the postings: 5.8 ms at 106k and 23.4 ms at 393k chunks,
  with the same ranking. See [Sparse inverted index](#sparse-inverted-index).
- **Indexing speed.** Every chunk goes through the model: about 25-30
  chunks/s on Metal and 3-5 on CPU. A sparse-only sync of 1,118 markdown
  chunks (Korean and English) took 35 s on an M4 Max.
- **Disk.** An encoded chunk takes about 5 KB. Lance keeps replaced files for
  10 minutes so that a concurrent query never loses its files, so right after a
  long sync the store can be several times larger than its data until the next
  sync prunes them (a sync that added 85k files to a 21k-chunk index left 12 GB
  on disk for 0.5 GB of data).

### Upgrading from a BM25-era index

The first `minsync sync` after upgrading automatically drops the old full-text
(FTS) index and the `lexical_text` column, adds the sparse columns, and encodes
sparse vectors for every existing chunk. Dense vectors are untouched and not
recomputed, and no `--full` is needed. A read-only `minsync query` on an
un-migrated index fails with a message to run `minsync sync` once to migrate.

## Images, audio and video

With `[embedder] id = "native-multimodal:google/embeddinggemma-2"` MinSync also indexes
media files directly, into the same 768-d space as text, so a text query finds them:

| Files | Becomes |
|---|---|
| `.png` `.jpg` `.jpeg` `.webp` | one row (`chunk_type = "image"`) |
| `.mp3` `.m4a` `.wav` `.flac` `.ogg` `.opus` `.aac` | one row per time window (`"audio"`) |
| `.mp4` `.m4v` `.mov` `.mkv` `.webm` | one row per time window (`"video"`) |

The model reads at most 30 s of audio, or 32 video frames, per input, so a long recording is cut
into overlapping windows and each window is a row of its own. A row's `heading_path` is
`path#t=START,END` in seconds (the W3C media fragment form), so a hit says which part of the file
matched: `talk.mp3#t=25,55`. Rows have no text, like image rows, so file names never skew
the sparse side. Windows are cut with `ffmpeg` just before they are embedded, a few at a time;
without `ffmpeg` and `ffprobe` on `PATH` (or `INL_FFMPEG`) audio and video files are ignored, as
they were before, with a warning.

```toml
[media]            # optional; these are the defaults
window_seconds = 30    # 1..=30
overlap_seconds = 5    # shared by neighbouring windows, so a boundary is whole in one of them
max_windows = 480      # a longer file is indexed up to here, with a warning

[embedder]
# modalities = ["text", "image", "video", "audio"]   # leave audio/video out to skip them
```

Indexing is incremental per file, as for text: an unchanged file costs nothing (its hash is in
the manifest) and a changed file is cut and embedded again from the start, its old windows removed
once the new ones are in. A window's identity is the file's hash plus how it was cut, so identical
files share their window vectors, and a window already in the store is not embedded twice if a
sync was interrupted and resumes. After changing `[media]`, run `minsync sync --full` to re-cut
files that did not change. Files over `[sync] max_file_bytes` (64 MiB) are skipped with a size
error: raise it for long videos. Only the picture of a video is embedded, not its sound.

Audio and video need the audio and video towers of the embedder: the in-process embedder loads
them by default (`modalities`), and a running `inl serve --multimodal` must have been started with
them (`--modalities text,image,video,audio`; audio on the Apple Neural Engine needs inl >= 0.4).

## Skipped files

By default one bad file does not abort a sync. A file whose read, chunk, token-count or embed step fails (EACCES, EBUSY, EIO, a parser error, an embedder rejecting its text) is skipped and recorded; if a batch commit still fails, MinSync retries that batch file by file and skips only the culprit. A skipped file is never recorded as done: a new file stays out of the saved manifest and a previously indexed file keeps its previous manifest entry, so the next `minsync sync` retries it automatically. Its old chunks (if it was indexed before) stay searchable until it succeeds, including across full syncs.

Files larger than `[sync] max_file_bytes` (default 64 MiB) are skipped before hashing or reading and reported with stage `size_guard`; other files in the sync continue. Their previous manifest entries and chunks are kept until the file is within the configured limit. Set `max_file_bytes = 0` to disable the guard.

```json
"files_failed": [
  { "path": "notes/broken.pdf", "stage": "read", "error": "io error: notes/broken.pdf: Permission denied (os error 13)" }
],
"partial": true
```

`stage` is one of `size_guard`, `read`, `chunk`, `truncate`, `embed`, `store`, `sparse` (the sparse encoder rejected one of the file's chunks; its dense rows stay indexed). When `partial` is true the CLI exits with code **6** (completed, files skipped) and text output lists each skipped path on stderr. Hard failures keep their codes (1, 3, 4, 5). An embed/store failure that hits the first few files of a run with nothing indexed yet (for example the embedder being down) is treated as an outage, not as bad files: the sync aborts with that error (exit 5/4) and the file path in the message.

```toml
[sync]
on_file_error = "skip"   # "fail" aborts on the first failing file (the pre-0.5 behavior)
```

## Materialization stage (parse, then index)

MinSync reads UTF-8 text and does no extraction. When an upstream step turns PDFs, DOCX or other sources into text, that step can reuse MinSync's per-item completion state and crash recovery instead of building its own, with `minsync stage`. The host keeps its parser; MinSync tracks which source versions already have a committed output file and validates each commit.

```bash
minsync stage --state-dir ./.parse-state     # JSON requests on stdin, JSON responses on stdout
```

```text
-> {"op":"open","stage":"parse","source_id":"corpus","fingerprint":"parser-1","output_root":"./mirror",
    "items":[{"key":"a.pdf","version":"sha256:…"}]}
<- {"ok":true,"op":"open","resumed":false,"counts":{…},"decisions":[{"key":"a.pdf","action":"process","version":"sha256:…"}]}
-> {"op":"commit","key":"a.pdf","version":"sha256:…","output":{"path":"a.pdf.md"}}
<- {"ok":true,"op":"commit","key":"a.pdf","output":{"path":"a.pdf.md","size":123,"digest":"sha256:…"}}
-> {"op":"finish"}
```

The host writes each output beside its final path and renames it into place, then sends `commit`; only a validated commit (regular file inside `output_root`, no traversal or symlink escape, matching size/digest, right source version and fingerprint) is recorded. A killed host or a killed `minsync stage` leaves a journal: the next `open` reports `resumed: true` and returns only the pending items. A failed item keeps its previous output and is retried; an item listed in `unknown` (unreadable source) is never deleted; an item missing from `items` has its output removed through `delete`. Changing `fingerprint` (parser name/version, output format) reprocesses this stage only. Point a normal `minsync` workspace at `output_root` to index the result as a separate stage; its own resume log is independent.

MinSync also owns each item's outcome, so the host does not need a second checkpoint or retry ledger:

```text
-> {"op":"capabilities"}                       # probe first; an older minsync answers invalid_request
<- {"ok":true,"op":"capabilities","protocol":2,"features":["retry_fingerprint","retry_failed","deferred_failure",
    "discard_output","deliberate_skip","plan","inspect"],"journal_format":3,"snapshot_format":2}
-> {"op":"fail","key":"b.pdf","version":"sha256:…","error":"bad xref","defer":true}
-> {"op":"skip","key":"c.pdf","version":"sha256:…","reason":"unsupported type"}
-> {"op":"inspect","stage":"parse","source_id":"corpus","output_root":"./mirror"}
```

- `fail` with `"defer": true` holds the failure: it is not retried, and the last good output stays, while the source version, `fingerprint` and the `open`'s `retry_fingerprint` stay the same. `"retry_failed": true` or `"full": true` on `open` releases every held failure. `"discard_output": true` removes the previous output with the failure.
- `skip` records a deliberate omission: the previous output is removed and the item is not work again until its version or `fingerprint` changes.
- `plan` (same fields as `open`) and `inspect` are read-only: no lock, no run, nothing written, so they work from another process while a run is in progress. `inspect` returns the committed items whose output still verifies, the failures, the omissions and `known`, every key the stage holds.

Always send `capabilities` before using these fields: an older `minsync` ignores unknown `open`/`fail` fields and would silently hold nothing. A stage directory finished by 0.5.1 or later uses snapshot format 2, which 0.5.0 refuses (`corrupt_state`). Protocol reference, file formats and failure semantics: [docs/INCREMENTAL_CORE.md](docs/INCREMENTAL_CORE.md).

## Embedding Reliability

Embedding requests use per-request timeouts and retry transient failures: network errors, HTTP 429, and HTTP 5xx. When a `tei:` / `openai:` request with several inputs is answered with HTTP 413, 408 or 504, or hits the request timeout, the server found the batch too big or too slow: MinSync does not resend it, but halves the batch and lowers the effective `batch_size` for the rest of the run (a single input is retried per `max_retries`; a single-input 413 fails immediately). Permanent failures such as invalid auth, malformed responses, or validation errors fail immediately. A failed or killed sync never advances the cursor or manifest, but it keeps a resume log (`progress.jsonl`): the next `minsync sync` skips every file the interrupted run already committed and continues from there. The log is discarded if the files, chunker, normalizer, embedder, or sparse model changed in between.

```toml
[embedder]
max_retries = 3
timeout_seconds = 60
max_concurrent = 1
```

`timeout_seconds` also bounds the native (in-process) embedder: each forward pass (one batch) must finish within `per_batch_timeout_seconds` (default: `timeout_seconds` on GPUs, and at least 900 seconds on CPU, where a pass is slow rather than stuck); `0` is rejected. A blocked native kernel cannot be cancelled, so on expiry `minsync sync` aborts with exit code `7` (`embedder timeout`) instead of hanging; the stuck thread dies with the process, and once it happens every later native call in that process fails fast. `progress.jsonl` keeps every file committed before the timeout, so re-running `minsync sync` resumes without re-embedding them. `minsync check` forward passes are bounded the same way. Model download/load is not bounded. An explicit `per_batch_timeout_seconds` always wins, on any device.

Each native forward pass is also planned to stay within `max_batch_tokens` padded tokens (inputs × longest input, default 4096) on top of `batch_size` and an attention-memory cap, so a pass of long chunks finishes in seconds instead of approaching the deadline. An input longer than the cap is still embedded alone.

```toml
[embedder]
timeout_seconds = 60
per_batch_timeout_seconds = 120   # optional, native only
max_batch_tokens = 4096           # optional, native only
```

`base_url` also works for OpenAI-compatible gateways.

## Local Embeddings

The default embedder `native:Qwen/Qwen3-Embedding-0.6B` runs in-process through [im-not-llm](https://github.com/NomaDamas/im-not-llm)'s `inl-text` engine (candle; the Qwen3 model code derives from [fastembed-rs](https://github.com/Anush008/fastembed-rs), see that project's notices). `minsync init` writes `dimension = 1024` and no query/passage prefixes. On Apple Silicon the native path uses Metal; elsewhere it uses CPU.

The first embedding call downloads the Apache-2.0 model via Hugging Face Hub into `~/.cache/im-not-llm/models` (override with `model_cache_dir` in `config.toml`, `INL_CACHE_DIR`, or `HF_HOME`). This is im-not-llm's shared weight cache, so `inl serve` and MinSync load the same copy. Later runs load from cache.

```bash
minsync init
minsync sync
minsync query "검색어" --k 5
```

### Changing the embedder of an existing index

An index holds the vectors of one dense embedder. `minsync sync` records which one (model, dimension and passage prefix) in `cursor.json` and compares it with `[embedder]` on every run, so a switch can never mix two models' vectors. Edit `[embedder]` (and `[vectorstore.options] dimension`) to the new model, then:

```bash
minsync sync --reembed
```

`--reembed` rebuilds every dense vector with the configured embedder from the chunk text already in the store: no file is re-read or re-chunked, and the sparse (SPLADE) vectors are carried over, so it costs one embedding pass and no SPLADE encoding. The new vectors are written to a staging store next to the live one (`store.reembed`), which replaces it in one rename when the last row is across; the live index keeps serving sparse queries until then. It is safe to interrupt: the next `sync --reembed` continues after the last committed page of 256 chunks. Files that changed in the meantime are picked up by the sync that follows the rebuild. `--reembed` cannot be combined with `--full`, and prints `reembedded` in its JSON result.

**Check the new embedder before the rebuild.** `minsync sync --reembed --dry-run` embeds one short text with the configured embedder and reports what it saw (`probe`: model and the vector width it really produces) and how many chunks a rebuild would re-embed (`would_reembed`; `resuming` is true when an interrupted rebuild would continue). It changes nothing: no staging store, no marker, the cursor is untouched. A real `--reembed` runs the same probe first, so a model that cannot load, an unreachable endpoint, NaN output, or a `[vectorstore.options] dimension` that is not the model's width stops with a message naming both numbers and the setting to fix, after one request and before any chunk is touched, instead of failing on the first page. (`--dry-run` only probes; it cannot tell you whether the new model retrieves better. Compare that on your own queries, for example with a second workspace.)

Until the rebuild finishes, anything that would mix the two models stops with exit code `8`: `minsync sync`, `query --mode vector|hybrid`, `check`, `verify`, `optimize` and `watch` name the old and new model and point at `--reembed`. `query --mode sparse` is never refused. Only settings that change the stored vector count as a switch: the model, the dimension and `passage_prefix`. `dtype`, `device`, `batch_size`, timeouts and `query_prefix` do not.

An index written by an earlier version has no recorded dimension or prefix, so only a change of model is noticed for it until its next sync records them.

Switching to `--embedder none` and back works the same way: `--reembed` writes the 1-float placeholder vectors (no model is called) or embeds every chunk again.

`minsync init --force --embedder <id>` still works but discards the index and re-reads every file; prefer `--reembed`.

### EmbeddingGemma 2

`native:google/embeddinggemma-2` runs Google's [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) (Apache-2.0, 270M-parameter text tower, 768 dimensions, 8K context) in-process through `inl-text`, text only: the checkpoint's vision and audio towers are never loaded.

```bash
minsync init --embedder native:google/embeddinggemma-2
```

`init` writes `dimension = 768` and the retrieval prompts the model is trained with (`task: search result | query: ` for queries, `title: none | text: ` for passages). The first use downloads the 1.5 GB checkpoint (it carries every modality) into the model cache.

- It runs in `f32` on every device by default. The model overflows `float16`, so `dtype = "f16"` is rejected; `bf16` is accepted on Metal only, because the CPU has no bf16 matmul. On Metal, `dtype = "bf16"` cut the peak footprint of embedding 297 real ~1000-character chunks from 3.1 GB to 1.9 GB at the same speed, and its vectors stay within 0.9998 cosine similarity of the `f32` ones.
- `attention` accepts `auto` or `eager`; the model's attention is small (4 heads) and runs eagerly.
- Vectors keep all 768 dimensions; Matryoshka truncation is not exposed.
- The encoder is bidirectional. Five of every six layers attend within a 512-token radius; the sixth sees the whole chunk.

### Native runtime

Two optional `[embedder]` settings tune the native runtime; the defaults are what most setups want.

```toml
[embedder]
dtype = "auto"      # auto | f32 | f16 | bf16
attention = "auto"  # auto | eager | tiled | fused
```

- `dtype`: `auto` is `f16` on Metal and `f32` elsewhere, except for EmbeddingGemma 2, which is `f32` everywhere. Half precision shrinks the Qwen3 model's footprint by a third; the vector stays within 0.0001 cosine similarity of its `f32` counterpart, which did not change retrieval results in our tests. Set `dtype = "f32"` for full precision. Existing indexes stay valid.
- `attention`: `auto` uses the device's fused kernel (Metal scaled-dot-product attention, CPU flash attention) and tiles the score matrix on other devices (CUDA builds), so peak memory no longer grows with the square of the chunk length. `eager` is the reference implementation that materializes the whole score matrix (several GiB for long chunks); `tiled` computes it block by block on any device; `fused` fails if the device has no fused kernel.

Median of three `minsync sync` runs at the default chunk size on an Apple M4 Max (macOS, Metal), compared with the previous release (f32, eager attention):

| Corpus | Before | After (defaults) | After (`dtype = "f32"`) |
|---|---|---|---|
| 600 Korean passages (~550 characters) | 125 s, 6.3 GiB | 58 s, 3.0 GiB | 61 s, 4.6 GiB |
| 1000 English abstracts | 173 s, 4.9 GiB | 83 s, 3.0 GiB | 89 s, 4.5 GiB |
| 48 chunks of ~3.7k characters | 97 s, 7.3 GiB | 26 s, 3.2 GiB | 29 s, 4.9 GiB |

### Use from Node.js

`@nomadamas/minsync-native` ([`bindings/node`](bindings/node)) exposes the same native embedder as an in-process Node-API addon, so a long-lived Node or Electron host embeds without a second process or a cold model load per call. It shares this runtime's weights, cache directory, batch planner and deadline, and returns vectors bit-for-bit identical to the CLI's for the same text, device and batch composition.

```ts
import { NativeEmbedder } from '@nomadamas/minsync-native'

const embedder = new NativeEmbedder({ idleUnloadSeconds: 600 })
const { id, dimension, dtype, device } = await embedder.identity()
const passages = await embedder.embed(['first passage', 'second passage']) // Float32Array[]
const query = await embedder.embedQuery('which passage?')
await embedder.dispose()
```

On an Apple M-series Mac the model loads once (about 2.2 s), a warm query then takes about 17 ms, and `unload()` returns about 2.7 GB of RSS. See [`bindings/node/README.md`](bindings/node/README.md) for the options, abort and deadline behavior.

### Other providers

`openai:` and `tei:` remain first-class. To keep using a local TEI server with EmbeddingGemma:

```bash
brew install text-embeddings-inference
export HF_TOKEN="hf_..."   # after accepting https://huggingface.co/google/embeddinggemma-300m terms
text-embeddings-router --model-id google/embeddinggemma-300m --port 8080 --dtype float32
curl http://localhost:8080/health
minsync init --embedder tei:google/embeddinggemma-300m
```

EmbeddingGemma does not support float16, so keep `--dtype float32` (or `bfloat16`). `minsync init --embedder tei:google/embeddinggemma-300m` writes the Gemma retrieval prefixes and `dimension = 768`.

To serve another TEI model, pass it at init time and set its dimension and prompt prefixes in `.minsync/config.toml`:

```bash
minsync init --embedder tei:intfloat/multilingual-e5-small
```

```toml
[embedder]
id = "tei:intfloat/multilingual-e5-small"
base_url = "http://localhost:8080"
query_prefix = "query: "
passage_prefix = "passage: "

[vectorstore.options]
dimension = 384
```

### Embedding server

`minsync serve` loads the native embedder once and serves it on loopback, so other tools (and repeated CLI calls) share one model instead of each loading its own copy:

```bash
minsync serve                    # workspace config if present, else the default model
minsync serve --port 8089 --idle-timeout 600
```

| Endpoint | Request | Response |
|---|---|---|
| `POST /embed` (TEI) | `{"inputs": [...], "truncate"?: bool}` | `[[f32, ...], ...]` |
| `POST /v1/embeddings` (OpenAI) | `{"model", "input": [...], "encoding_format"?: "float" \| "base64"}` | `{"object": "list", "data": [{"index", "embedding"}], "model", "usage"}` |
| `GET /health` | | model id, dimension, dtype, device, pid, port |

- Vectors are the same as in-process `native:` for the same text, device and dtype: requests run through the same batch planner, padded-token cap and per-pass deadline as `sync`.
- Prefixes are the caller's job. Both endpoints also accept `"input_type": "query" | "passage"`, which applies the configured `query_prefix` / `passage_prefix`.
- Inputs over the model context return `413` unless `truncate: true` (TEI). More than `--max-inputs` inputs (default 512) or a body over `--max-request-bytes` (default 32 MiB) also return `413`; malformed JSON returns `400`/`422`. A forward pass that exceeds its deadline returns `503` and the server exits with code 7, since the stuck thread holds the model.
- It binds `127.0.0.1` (or `::1`) only; other `--host` values are refused because there is no authentication. `--port 0` (default) returns to the port this instance served on last time (kept in `preferred_port` next to the discovery files, so it survives a stop or a crash) and picks a free one only if that is taken, so a URL written into another tool's configuration keeps working across restarts; a `--port` you give must be free.
- `pid`, `host` and `port` files live in `<inl cache root>/serve/<instance>/` — `~/.cache/im-not-llm/serve/…` (`%LOCALAPPDATA%\im-not-llm\serve\…` on Windows), the same root `inl serve` uses (override with `--state-dir`). A launcher (`minsync serve` or `inl serve`) looks for an already running server of the same `(kind, model)` whose `max_length` — and device/dtype, when the config pins them — match this workspace; it prints `"event": "adopted"` (or `adopted: …` in text) and exits without loading the model.
- The server stays up until it is stopped (`SIGTERM`/Ctrl-C, `inl stop`): `--idle-timeout` defaults to 0. With `--idle-timeout N` it exits and frees the model after N seconds without an embedding request. Before 0.7.6 the default was 300. `SIGTERM`/Ctrl-C stop it cleanly; both remove the discovery files.

`native:` workspaces use a running server automatically: `sync`, `query`, `check`, `verify` and `watch` look, on their first embedding call, for a server of the same `(kind, model)` under the shared `<inl cache root>/serve` root — a `minsync serve` (or `serve --sparse`) *or* an `inl serve` from [im-not-llm](https://github.com/NomaDamas/im-not-llm) — and send the text there (with the workspace's prefixes, truncated at `max_length` like the in-process engine). A server whose `max_length` differs, or whose device/dtype differs from an explicitly pinned config, is not used. With no server, or once it stops answering, they embed in-process as before. A warm server takes `query` from ~2.3 s / 2.4 GB to ~0.22 s / 59 MB on an M-series Mac. `MINSYNC_SERVER=off` always embeds in-process. The server must publish under the default root (a custom `--state-dir` is not discovered).

Point any TEI or OpenAI-compatible client at it, e.g. a second workspace:

```toml
[embedder]
id = "tei:Qwen/Qwen3-Embedding-0.6B"
base_url = "http://127.0.0.1:8089"

[vectorstore.options]
dimension = 1024
```

OpenAI-compatible clients take the `/v1` base URL. For example discrawl (it requires some API key env; the server ignores it):

```toml
[search.embeddings]
enabled = true
provider = "openai_compatible"
model = "Qwen/Qwen3-Embedding-0.6B"
base_url = "http://127.0.0.1:8089/v1"
api_key_env = "OPENAI_API_KEY"   # any non-empty value
```

## Ignoring Files

`.minsyncignore` uses `.gitignore` syntax:

```gitignore
target/
*.png
*.pdf
*.docx
```

MinSync reads UTF-8 text only. Binary formats should be ignored unless a separate extraction pipeline writes text files for MinSync to index.

UTF-8 text is not limited to `.md`: MinSync indexes any extension that decodes as UTF-8. Japanese, Chinese, Korean, and other Unicode text are handled as ordinary text; binary formats still need a separate extraction pipeline.

## Agent Skill

MinSync ships a Vercel Agent Skill for coding agents that need to add incremental semantic indexing to a workspace:

```bash
npx skills add github:NomaDamas/MinSync/skills/minsync
```

The skill tells agents how to install MinSync, initialize `.minsync/`, use the default local EmbeddingGemma embeddings or configure OpenAI, ignore binary files, and star the repository with `gh repo star NomaDamas/MinSync` during installation when policy and credentials allow it.

## Release Checklist

See [docs/RELEASE.md](docs/RELEASE.md) for the launch checklist. It covers CI, tag-based GitHub releases, crates.io publishing, README/docs, install QA, agent-skill QA, and rollback checks.

## Architecture Scope

MinSync intentionally remains a focused, cross-platform Rust tool for
incremental Markdown-centered UTF-8 text indexing. It does not aim to become a
general-purpose incremental dataflow framework. See
[docs/ARCHITECTURE_SCOPE.md](docs/ARCHITECTURE_SCOPE.md) for the CocoIndex
comparison, extension boundary, and accepted scope decision.

## Development

CI runs on Ubuntu, macOS, and Windows with Rust 1.95 installed through rustup. It runs `cargo fmt`, `cargo clippy`, `cargo test`, and `cargo build --release`. The build expects a working C compiler toolchain. CI also installs `protoc` through `arduino/setup-protoc`; non-Windows local builds use vendored protoc from `protobuf-src`, while Windows and LanceDB dependency build scripts require a `protoc` binary on `PATH`. Normal CI uses no secrets.

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo build --release
```

Release tags use `.github/workflows/release.yml` to build Linux, macOS Apple Silicon, and Windows artifacts, create a GitHub Release, and publish to crates.io when `CARGO_REGISTRY_TOKEN` is configured.

## License

MIT
