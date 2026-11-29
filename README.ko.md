# MinSync

[English](README.md) | [한국어](README.ko.md)

![MinSync turns changed files into searchable vector chunks](assets/minsync-flow.svg)

MinSync는 텍스트 파일을 위한 manifest 기반 증분 벡터 데이터베이스 인덱싱 CLI입니다. git 없이 동작합니다. `.minsync/`에 저장된 `mtime`, 파일 크기, SHA-256 content hash를 추적해 변경된 chunk만 다시 embedding하고, stale chunk를 정리하며, semantic search가 가능한 로컬 LanceDB index를 유지합니다.

## MinSync를 쓰는 이유

- **Git-free 변경 감지**: 생성된 workspace나 agent sandbox처럼 git이 없는 디렉터리에서도 동작합니다.
- **증분 embedding**: 변경되지 않은 텍스트는 다시 chunking하거나 embedding하지 않습니다.
- **Crash-safe state**: 모든 처리가 끝난 뒤에만 cursor를 전진시킵니다.
- **결정적 chunk ID**: ID는 source, path, schema, content hash, duplicate index에서 파생됩니다.
- **Rust native**: chonkie-core chunking이 내장된 단일 CLI입니다.
- **Text-only 설계**: PDF, DOCX, XLSX 등 binary format은 MinSync가 추출하지 않으므로 empty로 취급됩니다. `.minsyncignore`에 추가하세요. 예외는 multimodal embedder(`native-multimodal:google/embeddinggemma-2`)로, 이미지는 그대로, 오디오와 비디오는 시간 구간(window)으로 잘라 직접 임베딩합니다(README "Images, audio and video" 참고).

## 설치

권장 설치 방법:

```bash
curl -fsSL https://raw.githubusercontent.com/NomaDamas/MinSync/main/scripts/install.sh | sh
```

설치 스크립트는 `gh repo star NomaDamas/MinSync`로 repository star 여부를 묻습니다. `gh`가 없거나 인증되지 않았으면 실패하지 않고 계속 진행합니다.

Cargo로 직접 설치:

```bash
cargo install minsync
```

소스에서 빌드:

```bash
git clone https://github.com/NomaDamas/MinSync.git
cd MinSync
cargo build --release
```

프로세스 안 모델(dense embedder와 SPLADE)은 macOS에서 Metal로 돌고, CPU matmul은 Accelerate를 씁니다. 다른 플랫폼은 기본적으로 CPU에서 돌며, 빌드할 때 더 빠른 backend를 고를 수 있습니다:

```bash
cargo build --release --features cuda   # NVIDIA GPU, CUDA toolkit 필요. device "auto"가 GPU 0을 고름
cargo build --release --features mkl    # x86_64 CPU용 Intel MKL BLAS
```

MinSync는 기본적으로 [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)를 프로세스 안에서 embedding합니다. API key, TEI 서버, Hugging Face 게이트가 필요 없습니다. 첫 `minsync sync`에서 모델을 로컬 캐시로 받습니다.

dense 모델 없이 쓰려면 embedder, API 키, embedding 서버가 모두 필요 없는 sparse-only workspace를 만드세요(sparse encoder는 자체적으로 작은 모델을 씁니다. [Sparse 검색(SPLADE)](#sparse-검색splade) 참고).

```bash
minsync init --embedder none
minsync sync                          # chunk와 sparse 벡터만 생성하며 dense 벡터는 계산하지 않음
minsync query "정확한 단어"           # 이 workspace에서는 --mode 기본값이 sparse
```

`--embedder none`은 chunk마다 1차원 placeholder dense 벡터를 저장하고(LanceDB 스키마에 벡터 컬럼이 필요) ANN 인덱스는 만들지 않으므로 dense `--mode vector`와 `--mode hybrid`는 사용할 수 없습니다. `minsync check`는 dense embedder probe는 건너뛰지만 sparse encoder는 계속 확인합니다. 나중에 dense 벡터 검색을 추가하려면 `minsync init --force --embedder <id>` 후 다시 sync하세요.

`minsync init`은 기본적으로 RAM·CPU 코어·GPU/Apple Silicon 사양을 자동 감지해 PC에 무리가 가지 않는 리트리버 조합을 선택합니다 (`RAM < 16 GiB` → BM25 단독, `16–23 GiB` 또는 CUDA GPU 없음 → SPLADE + BM25, `Apple Silicon ≥ 24 GiB` 또는 `NVIDIA CUDA ≥ 8 GB VRAM + RAM ≥ 16 GiB` → Dense + SPLADE + BM25). 물론 각 리트리버를 개별 옵션으로 직접 지정할 수도 있습니다:

```bash
minsync init --embedder none --sparse none --language multilingual
minsync sync                          # 순수 Rust, 오프라인, ML 모델 추론 없음
minsync query "환불 정책"              # 기본값이 bm25로 동작 (한국어 내용어 POS 필터링 기본 적용)
```

OpenAI embedding을 사용할 경우:

```bash
export OPENAI_API_KEY="sk-..."
minsync init --embedder openai:text-embedding-3-small
```

## 빠른 시작

```bash
minsync init                          # .minsync/ 초기화 (하드웨어 사양 기반 자동 선택)
minsync sync                          # 변경된 파일을 증분 index
minsync sync --full                   # 처음부터 다시 빌드
minsync query "검색어" --vector --k 5                  # dense 단독 (--dense 별칭 지원)
minsync query "정확한 단어" --sparse --k 5             # SPLADE 단독
minsync query "정확한 단어" --bm25 --k 5               # 다국어 Okapi BM25 단독
minsync query "검색어" --vector --bm25 --k 5           # dense + bm25 (RRF)
minsync query "검색어" --sparse --bm25 --k 5           # sparse + bm25 (RRF)
minsync query "검색어" --vector --sparse --bm25 --k 5  # 3개 동시 (RRF + LTR용 개별 점수/순위)
minsync query "검색어" --sparse=false --k 5            # 워크스페이스 활성 리트리버 중 sparse만 끄기
minsync watch                         # 초기 sync 후 파일 변경 감시 및 re-index
minsync watch --watch-on-sync-error   # 초기 sync 오류 후에도 유지하며 재시도
minsync status                        # sync 상태
minsync check                         # health check
minsync verify --fix                  # consistency check 및 repair
minsync optimize                      # store compact + re-index + prune
```

`minsync watch`는 filesystem event를 기다리기 전에 초기 sync를 수행합니다.
기본값에서는 초기 embedding 또는 vector store 오류가 `minsync sync`와 같이
즉시 종료됩니다. `--watch-on-sync-error`를 사용하면 watcher를 유지하면서
이후 파일 event에서 다시 시도합니다. 오류는 로그에 남고, sync가 성공한 뒤에만
cursor가 전진합니다.

Sync 출력은 파일 단위 변경과 chunk 단위 저장 결과를 분리합니다.
`files added/modified/deleted`는 원본 파일 변경을, `chunks
inserted/reused/removed`는 content-addressed index row의 삽입·재사용·삭제를
뜻합니다.
JSON sync 출력에는 `files_checked`, `elapsed_seconds`,
`freshness_check_only`, `query_ready`도 포함됩니다. 변경되지 않은 증분
sync는 보수적인 metadata fingerprint로 변경 없는 파일의 재해시를 건너뛴 뒤,
read, chunk, embedding, write, flush, index row rebuild는 수행하지 않고
반환합니다.
따라서 이때 elapsed time은 freshness-check 비용을 뜻합니다. 변경 sync와
full sync의 elapsed time에는 indexing과 LanceDB maintenance가 포함됩니다.
Credential 없이 로컬에서 비교하려면 `cargo run --quiet -- sync --format json`을
두 번 실행하고, 추적 중인 text 파일 하나를 수정해 다시 실행한 다음
`cargo run --quiet -- sync --full --format json`을 실행하세요. Query process
startup 비용은 이 sync 측정에 포함되지 않습니다.

Credential 없이 실행할 수 있는 저장된 scale benchmark는 다음과 같습니다.

```bash
cargo test --test issue_41_benchmark -- --nocapture
```

이 benchmark는 동일한 local corpus를 1x, 2x, 4x, 8x로 생성하고 full,
변경 없음, 파일 변경 sync의 millisecond와 sparse, vector, hybrid 검색의
p50/p95를 출력합니다. Query scaling과 LanceDB index maintenance를
분리하기 위해 query 측정은 의도적으로 in-memory store를 사용하며, LanceDB의
ANN threshold와 unindexed delta 동작은 live index test가 검증합니다.
측정값은 관찰 결과이며 machine-specific latency SLO가 아닙니다.

Sparse encoding은 `.minsync/config.toml`의 `[sparse]`에서 설정합니다. provider,
config key, BM25 시절 index에서의 업그레이드 경로는
[Sparse 검색(SPLADE)](#sparse-검색splade)를 참고하세요.

## 동작 방식

MinSync는 디렉터리를 scan하고 manifest와 비교해 각 텍스트 파일의 변경 여부를 판단합니다. 변경된 파일은 한 번만 chunk로 나누며, 같은 stable chunk ID를 LanceDB의 dense 검색과 sparse 검색이 공유합니다. stale row는 mark-and-sweep으로 제거됩니다. vector 모드는 query를 dense embedding하고, sparse 모드는 sparse encoder로 query를 인코딩해 chunk의 sparse term weight와의 inner product로 순위를 매기며, hybrid 모드는 두 순위를 결정적인 RRF(`k=60`)로 결합합니다.

sparse term weight는 같은 LanceDB table에 nullable list column(`sparse_indices`,
`sparse_values`)과 `sparse_model` tag column으로 저장됩니다. sparse 검색은 exact
top-k inner product이며, table이 충분히 크면 [sparse inverted index](#sparse-inverted-index)에서
같은 순위를 훨씬 빠르게 구하고, 그렇지 않으면 이 column들을 훑는 scan으로 구합니다.

상태는 `.minsync/`에 저장됩니다.

| 파일 | 목적 |
|---|---|
| `config.toml` | collection, chunker, embedder, sparse encoder, vector store, normalization 설정 |
| `manifest.json` | 마지막으로 확인한 파일 metadata와 content hash |
| `cursor.json` | 마지막으로 완료된 processing point |
| `txn.json` | 진행 중 transaction marker |
| `progress.jsonl` | 중단된 sync가 이미 commit한 파일 목록(resume log), [Incremental core](docs/INCREMENTAL_CORE.md) 참고 |
| `lock` | process lock |

처음부터 다시 시작하려면 `.minsync/`를 삭제하세요.

### 읽을 수 없는 항목

scan이 읽지 못한 디렉터리·파일(`EACCES`,
`EPERM`, `EIO`, `EBUSY`, `ETIMEDOUT`, `ESTALE`, symlink loop 등)은 scan을 중단시키지 않고 건너뛰며 sync
summary의 `scan_errors`(`path`, `kind` = `transient` 또는 `permanent`, `error`)에
기록하고 항목당 경고를 한 번 출력합니다. scan 도중 사라진 경로(`ENOENT`, `ENOTDIR`)는
삭제로 처리합니다. `status`와 `verify`도 같은 규칙을 적용하므로 `verify --fix`가 읽을 수 없는
경로의 chunk를 삭제하지 않습니다.

`[sync] on_file_error = "skip"`(기본값)이면 읽을 수 없는 항목은 `files_failed`(stage `read`)에도 기록되어 sync가 `partial`(종료 코드 6)이 되고, `"fail"`이면 첫 항목에서 경로를 밝히며 중단합니다.

**보장:** 오류가 난 항목은 *삭제*가 아니라 *unknown*입니다. 이전에 index된 chunk는
`--full` sweep 중에도 유지되며, 이후 scan이 해당 경로를 다시 읽거나 사라졌음을
확인할 때까지 남습니다. root 디렉터리 자체를 읽을 수 없으면 어떤 파일도 판단할 수
없으므로 sync는 여전히 실패합니다.

## Chunker

| id | 전략 | 편집 시 boundary 안정성 |
|---|---|---|
| `recursive` | paragraph, sentence, line split을 size budget에 맞게 병합 | 파일 상단 편집이 downstream boundary를 밀 수 있습니다. |
| `chonkie` | delimiter/size 기반 chonkie-core chunking | `recursive`와 같은 drift caveat가 있습니다. |
| `cdc` | FastCDC 스타일 rolling hash 기반 content-defined chunking | 작은 편집은 보통 변경 지점 근처 chunk에만 영향을 줍니다. |
| `line-cdc` (기본값) | 줄 끝에서만 자르는 content-defined chunking, 크기는 embedder와 sparse encoder가 자르지 않고 받는 token 수 | 편집은 편집된 줄이 든 chunk에만 영향을 줍니다. |

`recursive` chunker는 paragraph break, sentence delimiter(`. `, `? `,
`! `), line break를 기준으로 나눈 뒤 `chunker.options.max_chunk_size`
이하로 병합합니다. 설정한 크기는 일반 delimiter 기반 텍스트, delimiter가
없는 긴 줄, table chunk 모두에 적용되는 hard cap입니다. 초과하는 내용은
문자 경계에서 나뉘며 원래 길이를 포함한 warning을 기록합니다.

연속된 Markdown table line(앞쪽 공백은 허용하며 `|`로 시작하고 다른
`|`도 포함해야 함)은 하나의 table block으로 처리합니다. 유효한 table
header와 separator는 data row와 함께 유지하고, row가 cap 안에 들어오면
table chunk는 row 사이에서만 나눕니다. table이 여러 chunk가 되면 첫 chunk
이후의 모든 chunk가 header와 separator를 반복합니다. row 하나와 반복
header(또는 header만)가 cap을 넘으면 그 chunk는 문자 경계에서 나뉘므로
어떤 chunk도 `max_chunk_size`를 넘지 않으며, 나뉜 조각은 더 이상 유효한
table 조각이 아닙니다. table 내부에서 boundary를 선택할 때도 warning을
기록합니다.

`line-cdc` chunker는 줄 끝에서만 자릅니다. 어느 줄 뒤에서 자를지는 그 줄
내용의 hash로 정하므로, 줄을 넣거나 고치면 그 줄이 든 chunk만 바뀝니다. 그
뒤의 경계는 그대로 남고, 그 chunk들은 다시 임베딩되지 않습니다. 줄에 token이
많을수록 자를 확률이 커지고, 빈 줄·문장 끝 뒤와 heading·table 앞에서는 4배,
heading 뒤와 문장 중간에서 꺾인 줄 뒤에서는 1/4입니다. Chunk 크기는 budget의
절반 근처에 모입니다.

Budget은 token 단위입니다. Dense embedder와 sparse encoder의 `max_length`에서
각각 90%를 잡고 passage prefix를 뺀 값 중 작은 쪽(기본값 1840)이고, 이
chunker에서는 token을 세는 `max_chunk_size`를 넘지 않습니다. Token은 글자별 싼
상한으로 셉니다(한글 음절 1.5, ASCII 글자 0.5, 숫자·문장부호 1, id·URL·base64는
글자당 1, 그 밖의 글자는 UTF-8 byte당 1). Remote(`openai:`, `tei:`) embedder에서는
그 context guard와 같이 한글 음절을 2로 세므로 guard가 chunk를 자르지 않습니다.
줄 하나가 혼자 budget을 넘을 때만 그 줄 안에서, 들어가는 범위의 마지막 문장
끝이나 공백에서 자릅니다. Markdown table에서는 row가 든 모든
chunk가 header와 separator 줄로 시작하고, separator와 첫 row 사이에서는 자르지
않습니다.

`minsync init`은 따로 지정하지 않으면 `line-cdc`를 씁니다. 초기화 시 다른 chunker를 고르려면:

```bash
minsync init --chunker cdc
```

또는 `.minsync/config.toml` 수정:

```toml
[chunker]
id = "cdc"
```

Chunker를 바꾸면 chunk schema가 달라지므로 이후 `minsync sync --full`을 실행하세요.

이전 버전에서 만든 workspace는 `config.toml`에 적힌 chunker를 그대로 쓰므로,
업그레이드해도 기존 index의 chunking은 바뀌지 않습니다.

### Heading context

`heading_context`를 켜면 모든 chunk가 한 줄로 시작합니다. 그 줄에는 chunk가
나온 파일 경로와, Markdown 파일(`.md`, `.markdown`, `.mdx`)이면 chunk가 속한
heading이 들어갑니다.

```toml
[chunker.options]
heading_context = true
```

```text
docs/guide.md > Install > macOS
Homebrew로 CLI를 설치합니다 ...
```

이 줄은 chunk text의 일부입니다. 저장되는 row, dense embedder, sparse
encoder가 모두 똑같은 text를 읽고, `minsync query`도 이 줄이 붙은 text를
돌려줍니다. 같은 문자열이 chunk의 `heading_path`이므로, 본문만 필요하면
`heading_path + "\n"`을 떼어 내면 됩니다. Trail은 chunk가 시작하는 위치에서
유효한 heading입니다. Heading으로 시작하는 chunk에는 그 heading의 상위
heading만 붙습니다. Fenced code 안의 `#` 줄과 다른 형식 파일의 `#` 줄은
heading이 아니므로, `.py`나 `.txt` chunk에는 경로만 붙습니다.

이 줄을 위해 `max_chunk_size`의 1/8을 떼어 두므로, 줄이 붙어도 chunk는 cap을
넘지 않습니다. 자리가 모자라면 바깥쪽 heading부터 빼고, 그래도 넘으면 경로의
끝을 자릅니다. 파일 이름을 바꾸면 그 파일의 모든 chunk text가 바뀌어 다시
임베딩되고, 경로가 다른 동일한 파일끼리는 vector를 공유하지 않습니다. 이 옵션은
chunk schema(`recursive+heading` 등)에 포함되므로, 켜거나 끈 뒤에는
`minsync sync --full`을 실행하세요.

`minsync init`은 새 workspace에서 heading context를 켭니다. `heading_context`
키가 없는 `config.toml`은 꺼진 상태를 뜻하므로, 이전 버전에서 만든 workspace는
전과 같이 chunking됩니다. 다시 끄려면 `heading_context = false`로 설정하세요.

## Vector Store

MinSync는 기본적으로 embedded LanceDB에 vector를 저장합니다.

```toml
[vectorstore]
id = "lancedb"

[vectorstore.options]
dimension = 1024
index_build_threshold = 256
index_optimize_delta_threshold = 10000
```

`minsync init`은 알려진 embedder에 대해 `dimension`을 자동으로 설정합니다. 다른 모델을 사용할 경우 embedder에 맞게 `dimension`을 설정하세요.

| Embedder | Dimension |
|---|---:|
| `native:Qwen/Qwen3-Embedding-0.6B` (기본값) | 1024 |
| `native:google/embeddinggemma-2` | 768 |
| `tei:google/embeddinggemma-300m` | 768 |
| `openai:text-embedding-3-small` | 1536 |
| `tei:intfloat/multilingual-e5-small` | 384 |
| `tei:BAAI/bge-m3` | 1024 |

MinSync는 row 수가 `index_build_threshold`를 넘으면 IVF-HNSW-SQ ANN index를 만들고, unindexed delta가 `index_optimize_delta_threshold`에 도달하면 증분 optimize를 수행합니다. 이 값들은 tuning knob이며 capacity limit이 아닙니다.

새 vector store를 추가하는 agent는 `VectorStore` trait을 구현하고 `create_vectorstore`에 새 id를 연결해야 합니다. 자세한 내용은 `docs/EXTENDING.md`와 `skills/minsync/SKILL.md`를 참고하세요.

### 쓰기 경로, checkpoint, `optimize`

sync는 `[sync] batch_files`(기본 25)개 파일씩 묶어서 씁니다. batch마다 id만 읽는 존재 확인 1회, embedding 호출 1회, 재사용 chunk의 metadata update 1회, 새 chunk append 1회, stale chunk sweep 1회만 수행하므로 commit 수가 batch 안의 파일 수와 무관합니다. `id`와 `path`에 BTree index를 유지해 이 filter들이 index lookup으로 처리되게 하고, `[sync] checkpoint_every_files`(기본 50)개 파일마다 fragment가 `compact_fragment_threshold`(기본 64) 이상이면 compact하고 오래된 version을 prune합니다. 실행 중인 sync는 checkpoint마다 `sync progress`를 로그로 남깁니다. 중단되어도 최대 한 batch만 다시 처리합니다.

```toml
[sync]
batch_files = 25              # store commit당 파일 수; 1이면 파일별 commit
checkpoint_every_files = 50   # 0이면 중간 checkpoint 비활성화

[vectorstore.options]
compact_fragment_threshold = 64
```

`minsync optimize`는 compact + re-index + prune만 수행합니다(embedding, 파일 읽기 없음). 중단된 sync 때문에 조각난 store를 복구할 때 사용하세요.

### Sparse inverted index

sparse query는 query와 term을 공유하는 chunk만 점수가 생깁니다. inverted index는
term마다 그 term을 가진 chunk와 weight를 보관하므로, query는 모든 chunk 대신 자기
term의 posting list(150 term짜리 SPLADE query에서 전체 posting의 약 2%)만 읽습니다.
**순위는 근사가 아니라 full scan과 같습니다.** 같은 inner product를 같은 순서로
더하고 동점도 같게 처리합니다. index는 weight를 8비트 구간으로만 보관하므로 스스로
순위를 매기지 못합니다. 대신 정확한 top-`k`를 반드시 포함하는 작은 후보 chunk 집합
(`k = 10`이면 약 12개, `k = 1000`이면 약 1,200개)을 알려 주고, 그 후보의 정확한
vector를 table에서 읽어 scan과 같은 루프로 점수를 계산합니다. 질의 결과의
`index_state.sparse_indexed`는 현재 table에 맞는 sidecar가 있다는 뜻이며, 그 질의가
실제로 사용했다는 뜻은 아닙니다. 넓은 질의나 지원하지 않는 filter는 scan합니다.

index는 table 옆(`.minsync/store/`)의 파일 하나 `sparse-index.inv`입니다. table의
sparse column을 복사한 파생 데이터이며 source of truth가 아닙니다.

- `minsync sync`와 `minsync optimize`가 모든 row가 현재 모델의 vector를 가진 뒤
  마지막에 씁니다. 할 일이 없는 sync는 기존 파일을 그대로 둡니다.
- 만든 시점의 table version을 기록하며, table이 정확히 그 version(과 모델)일 때만
  씁니다. 어떤 write든 index를 비켜 서게 하고, 다음 sync나 `optimize`가 다시 만들
  때까지 query는 scan합니다. 파일이 없거나 잘리거나 손상돼도, 이전 릴리스가 쓴
  index(형식이 다릅니다)여도 scan으로 돌아갑니다. 업그레이드 뒤 `minsync optimize`를
  한 번 실행하세요.
  구조 손상은 검사하지만 checksum은 없으므로 임의의 bit flip을 모두 감지하지는
  못합니다. sidecar가 의심되면 지우고 `optimize`로 table에서 다시 만드세요.
- workspace 자신의 `source_id`로 거른 query(`minsync query`가 보내는 것)에 답하며,
  다른 filter는 scan합니다. 후보가 table의 4분의 1을 넘을 만큼 큰 `k`도 scan합니다.
- 갱신이 아니라 통째로 다시 만듭니다. 파일 하나만 바뀐 sync도 파일을 새로 쓰고,
  compact나 prune을 하는 `optimize`도 새 table version을 commit하므로 그렇습니다.
  바뀐 것이 없는 sync나 `optimize`는 쓰지 않습니다(두 번째 `optimize`는 106k chunk에서
  0.24초, 393k에서 1.6초). 재생성만 21k chunk에서 0.6초, 106k에서 2.6초, 393k에서
  38초입니다. 하루 종일 편집되는(`minsync watch`) 큰 workspace에서 이 비용이 부담이면
  `sparse_inverted_index = false`로 두고 scan을 쓰세요.
- 만드는 동안 `sparse_index_memory_postings`개(각 8바이트)까지만 메모리에 두고,
  그 예산만큼의 term마다 sparse column을 한 번씩 다시 읽습니다.

```toml
[vectorstore.options]
sparse_inverted_index = true          # false: 만들지 않고 항상 scan, 다음 flush에서 파일 삭제
sparse_index_min_rows = 2000          # 이보다 작은 table은 scan
sparse_index_memory_postings = 32000000   # build pass당 posting 256 MB
```

비용은 MIRACL(실제 KURE-Sparse-nano vector, release build, Apple Silicon, MB = 10^6
바이트)에서 측정했습니다. chunk당 posting은 한국어 733개, 영어 1,163개입니다.
build 시간과 peak RSS는 완성된 workspace의 `minsync optimize` 값이고(21k 행은 로드
도구의 `flush` 값이라 RSS가 없습니다), query 시간은 열린 store의 `query_sparse`
평균이며 후보를 읽어 다시 점수 매기는 시간을 포함합니다.

| chunk 수 | index 파일 | posting당 8B일 때 | build | build peak RSS | query: scan | query: index |
|---:|---:|---:|---:|---:|---:|---:|
| 21,201 | 31 MB | 124 MB | 0.6 s | - | 71 ms | 1.9 ms |
| 106,005 | 155 MB | 620 MB | 2.6 s | 1.25 GB | 389 ms | 5.8 ms |
| 393,500 | 851 MB | 3,661 MB | 37.5 s | 1.56 GB | 1,883 ms | 23.4 ms |

파일은 posting당 약 2바이트입니다. posting list는 128개 단위 block으로 row 번호의
차이(gap)를 bit-packing하고 weight는 posting당 1바이트이며, posting당 8바이트일 때보다
4배 작습니다. 압축을 풀고 다시 점수를 매기는 비용이 있어서, 압축 없이 저장하던 때의
106k / 393k의 3.4 / 13.8 ms보다 조금 느립니다. `minsync query` 프로세스처럼 store를
열고 query 하나에 답하는 데는(모델 로드 제외) index가 있을 때 3.7 / 9.3 / 28 ms가
걸립니다. 재현은 `examples/sparse_store_bench.rs`, `examples/sparse_inverted_bench.rs`와,
답이 scan과 같음을 확인하는 `examples/sparse_index_verify.rs`를 보세요.

## Sparse 검색(SPLADE)

MinSync는 [KURE-Sparse-nano](https://huggingface.co/nlpai-lab/KURE-Sparse-nano)
(Apache-2.0, 0.1B 파라미터)로 learned-sparse 검색을 지원합니다. term-frequency
index가 아니라 실제 encoder입니다. 문서와 query를 모델에 통과시켜 weighted term
vector를 만들고, chunk의 sparse term weight와의 inner product로 순위를 매깁니다.

`--mode`로 선택합니다.

| 모드 | 동작 |
|---|---|
| `vector` (기본값) | dense query embedding, ANN/HNSW 검색 |
| `sparse` | sparse query encoding, exact top-k inner product([sparse inverted index](#sparse-inverted-index)가 table을 설명하면 그 index로, 아니면 scan으로) |
| `hybrid` | dense와 sparse 순위를 결정적 RRF(`k=60`)로 융합 |

JSON 결과에서 sparse 순위를 나타내는 필드는 `sparse_rank`입니다.

Sparse encoding은 `.minsync/config.toml`의 `[sparse]`에서 설정합니다. 기본값:

```toml
[sparse]
id = "native:nlpai-lab/KURE-Sparse-nano"
batch_size = 64
max_retries = 3
timeout_seconds = 60
query_prefix = "[Q] "
passage_prefix = "[D] "
device = "auto"                      # auto | cpu | metal | cuda | ane (native 전용); auto는 Apple silicon에서 Neural Engine
dtype = "auto"                       # 모든 장치에서 f32로 결정됨 (native 전용)
max_length = 2048

# 선택 사항이며 기본값은 설정되지 않음:
# per_batch_timeout_seconds = 120      # native 전용; 기본은 timeout_seconds(CPU에서는 최소 900)
# max_batch_tokens = 1024             # native 전용; forward pass당 padded token 수(입력 수 x 가장 긴 입력)
# model_cache_dir = "~/.cache/im-not-llm/models"
# base_url = "http://localhost:8081"  # tei: 전용
```

Provider:

- `native:`는 [im-not-llm](https://github.com/NomaDamas/im-not-llm)의 `inl-sparse` 엔진(candle 기반)으로 프로세스 안에서 모델을 실행합니다(ModernBERT masked-LM + ShiftedTopK SPLADE pooling). Python도 ONNX runtime도 쓰지 않으므로 macOS, Windows, Linux에서 단일 binary로 동작합니다. 첫 사용 시 Hugging Face에서 가중치(299 MB)를 model cache로 받으며, 모델은 f32로 메모리에 올라가 약 600 MB를 차지합니다.
- Apple silicon에서는 sparse encoder가 기본으로 **Apple Neural Engine**(`inl-ane`, Core ML 패키지, fp16)에서 실행됩니다. `inl serve` 기준 `footprint` 실측으로 Metal 약 1.3 GB 대신 약 350 MB만 상주하며, 대신 가중치가 fp16이라 fp32 레퍼런스 대비 cosine 0.998 이상이고, 첫 로드에 Core ML 컴파일이 한 번 필요하며, 속도가 느립니다. 129개 파일·1,964 청크 인덱싱이 Neural Engine에서 약 80초, Metal에서 약 36초였고(피크 263 MB vs 1.4 GB), `query`는 새 프로세스가 짧은 쿼리에 필요한 Core ML 함수 하나만 로드해 전체 약 0.4초(피크 88 MB, Metal은 약 0.24초에 1.2 GB)이며, 실행 중인 `minsync serve --sparse`는 약 10 ms에 답합니다. 지연이 메모리보다 중요하면 `device = "metal"`을 쓰세요. `device = "metal"`, `"cpu"` 또는 `dtype = "f32"`를 지정하면 candle 경로를 씁니다. dense embedder는 `[embedder]`에 `device = "ane"`를 지정할 때만 Neural Engine을 씁니다(Qwen3-Embedding-0.6B 184 MB vs 2.9 GB, EmbeddingGemma 2 233 MB vs 2.0 GB, 첫 로드 컴파일 약 2~4분). 지킬 수 없는 `device = "ane"`(모델 패키지 없음, f16 외 dtype, Apple 기기가 아님)는 조용히 대체하지 않고 오류입니다.
- `tei:`는 Text Embeddings Inference 서버의 `POST /embed_sparse`를 호출하며 `base_url`이 그 서버를 가리킵니다.
- `native:`는 실행 중인 sparse 서버 — 다른 `minsync serve --sparse` 또는 [im-not-llm](https://github.com/NomaDamas/im-not-llm)의 `inl serve --sparse` — 를 자동으로 채택합니다(discovery 규칙은 dense embedder와 같으며 `MINSYNC_SERVER=off`로 끕니다). `minsync serve --sparse`는 TEI 호환 `POST /embed_sparse`와 `GET /health`(kind `sparse`)를 제공합니다.

모델 다운로드: 따로 설치할 것이 없습니다. 첫 sync(또는 query, `minsync serve
--sparse`)가 모델을 `~/.cache/im-not-llm/models`(Windows는
`%LOCALAPPDATA%\im-not-llm\models`; `$INL_CACHE_DIR`는 cache root를, `$HF_HOME`은
그 안의 경로를 덮어씀)에 받고, stderr가
터미널이 아니어도 log에 그렇게 알립니다. 가중치는 Hub가 파일 이름으로 쓰는
sha256과 대조하며, 손상된 다운로드(중단됐다가 잘못된 바이트로 이어받은 경우
등)는 버리고 한 번 다시 받습니다. 한 번 받은 뒤에는 이후 실행이 네트워크를 쓰지
않습니다. `HF_ENDPOINT`로 mirror를 지정할 수 있습니다. Hub에 접속할 수 없는
머신에는, 접속 가능한 머신에서 아무 명령이나 한 번 실행한 뒤 그 cache의
`models--nlpai-lab--KURE-Sparse-nano` 폴더를 다른 머신의 같은 위치로 복사하세요.
index에 기록되는 모델 id는 `nlpai-lab/KURE-Sparse-nano` 그대로입니다.

Query-time encoding은 같은 모델을 query에 `query_prefix`와 함께 실행합니다.
inference-free query 모드는 없습니다. `minsync init`에는 `--language` flag가
없고 `[lexical]` config table도 없습니다. `[lexical]`이 남아 있는 예전
`config.toml`은 조용히 무시됩니다.

`minsync sync`는 실행 끝의 catch-up 단계에서 sparse 벡터를 인코딩합니다. content
hash로 중복을 제거하며 재개할 수 있고 dense 단계와 독립적입니다. 모델 id는
`.minsync/cursor.json`에 `sparse_id`로 기록되며, 저장된 모든 chunk가 그 모델의
벡터를 가진 경우에만 기록됩니다. 마지막 sync가 `sparse_id`를 비워 두었거나 다른
모델로 남겼다면(`[sparse].id` 변경, 일부 chunk가 인코딩되지 않은 sparse 실패,
encoder 없이 실행되어 chunk를 추가한 sync) sparse 또는 hybrid query는
`minsync sync`를 실행하라는 메시지와 함께 실패합니다. vector query는 영향을
받지 않습니다. encoder가 chunk를 거부한 파일은 stage `sparse`로 보고되고 다음
sync에서 재시도됩니다.

`minsync check`는 sparse encoder도 probe해 `sparse_ok`를 보고합니다. library는
`MinSync::with_sparse_encoder(Arc<dyn SparseEncoder>)`를 제공하며, 이것이 없으면
sync는 dense-only로 sparse 단계를 수행하지 않습니다.

### 메모리

Apple Silicon에서 측정한 값입니다(peak footprint; 모델은 f32로 올라가며 299 MB
bf16 파일을 memory-map합니다).

| 프로세스 | Peak |
|---|---|
| 실행 중인 `minsync serve --sparse`를 쓰는 `minsync query` / `sync` | 25-250 MB |
| `minsync query --mode sparse`, in-process | 약 1.3 GB (Metal), 0.85 GB (CPU) |
| `minsync sync`, in-process, Metal | 1.4-1.6 GB, 5,203 chunk 전체 실행 동안 일정 |
| `minsync sync`, in-process, CPU | 0.9-1.0 GB |
| `minsync serve --sparse`, 로드 직후 idle | 약 1.1 GB |

모델 가중치가 그 중 약 0.6 GB이고, 나머지는 forward pass 한 번에 처리하는 양에
비례하는 scratch 메모리입니다. 두 가지 한도로 상한이 정해집니다.
`max_batch_tokens`(forward pass당 padded token 수, 기본 1024)와 vocabulary
projection 및 pooling에 쓰는 고정 128-token 블록입니다(여기서 token 하나가 약
200 KB). 처리량을 조금 양보하고 메모리를 줄이려면 `max_batch_tokens`를 낮추세요.
chunk를 길이순으로 정렬한 뒤 batch로 묶기 때문에 작은 값에서도 처리량이 유지됩니다.
`MINSYNC_SERVER=off`로 in-process 인코딩을 강제할 수 있습니다.

### Sparse retrieval의 한계

위 corpus에서 측정한 값입니다(Apple Silicon, KURE-Sparse-nano).

- **정확한 문자열.** 모델이 word piece 단위로 동작하므로 `ERR-48213` 같은
  식별자, 해시, 버전 문자열은 BM25가 token을 맞추는 방식으로 매칭되지 않습니다.
  테스트의 모든 문서는 임의 식별자를 하나씩 담고, 질의는 식별자 하나입니다.
  문서 300개에서 정답이 상위 1 / 5 / 10위에 들어간 비율은 26% / 53% / 66%였습니다
  (BM25 100% / 100% / 100%, dense Qwen3-Embedding-0.6B 2% / 9% / 14%,
  dense+sparse hybrid 7% / 23% / 33%). 문서가 3,000개가 되면 SPLADE는
  6% / 22% / 29%로 떨어지고 BM25는 97% / 100% / 100%를 유지합니다. 정확한
  조회는 `grep`을 쓰세요.
- **corpus 크기.** inverted index가 없으면 `--mode sparse`는 저장된 모든 chunk의
  점수를 계산합니다. query가 21k chunk에서 206 ms, 106k에서 508 ms로 선형으로
  늘어납니다. index(chunk 2,000개 이상인 table에서 기본)를 쓰면 posting의 약 2%만
  읽어 106k에서 5.8 ms, 393k chunk에서 23.4 ms이며 순위는 같습니다.
  [Sparse inverted index](#sparse-inverted-index)를 보세요.
- **색인 속도.** 모든 chunk가 모델을 거칩니다. Metal에서 초당 약 25-30 chunk,
  CPU에서 3-5 chunk입니다. 한국어·영어 markdown 1,118 chunk의 sparse 전용 sync가
  M4 Max에서 35초 걸렸습니다.
- **디스크.** 인코딩된 chunk 하나가 약 5 KB입니다. 동시에 실행 중인 query가 파일을
  잃지 않도록 Lance가 교체된 파일을 10분간 보관하므로, 긴 sync 직후에는 다음
  sync가 정리하기 전까지 store가 데이터의 몇 배가 될 수 있습니다(21k chunk
  index에 파일 85k개를 추가한 sync 뒤 데이터 0.5 GB에 디스크 12 GB).

### BM25 시절 index에서 업그레이드

업그레이드 후 첫 `minsync sync`가 이전 full-text(FTS) index와 `lexical_text`
column을 자동으로 제거하고 sparse column을 추가하며, 기존 모든 chunk의 sparse
벡터를 인코딩합니다. dense 벡터는 건드리지 않고 다시 계산하지 않으며 `--full`도
필요 없습니다. 마이그레이션되지 않은 index에서 read-only `minsync query`를
실행하면 `minsync sync`를 한 번 실행해 마이그레이션하라는 메시지와 함께
실패합니다.

## 건너뛴 파일

기본 설정에서는 파일 하나가 실패해도 sync 전체가 중단되지 않습니다. read, chunk, token 수 계산, embed 단계에서 실패한 파일(EACCES, EBUSY, EIO, parser 오류, embedder의 입력 거부 등)은 건너뛰고 기록합니다. batch commit이 실패하면 그 batch를 파일 단위로 다시 시도해 원인 파일만 건너뜁니다. 건너뛴 파일은 완료로 기록되지 않습니다. 새 파일은 저장되는 manifest에서 빠지고, 이전에 색인된 파일은 이전 manifest 항목을 유지하므로 다음 `minsync sync`가 자동으로 다시 시도하며, 성공할 때까지 기존 chunk가 (full sync 중에도) 검색됩니다.

```json
"files_failed": [
  { "path": "notes/broken.pdf", "stage": "read", "error": "io error: notes/broken.pdf: Permission denied (os error 13)" }
],
"partial": true
```

`stage`는 `read`, `chunk`, `truncate`, `embed`, `store`, `sparse`(sparse encoder가 파일의 chunk를 거부함; dense row는 그대로 색인됨) 중 하나입니다. `partial`이 true이면 CLI는 종료 코드 **6**(완료, 일부 파일 건너뜀)으로 끝나고, text 출력은 건너뛴 경로를 stderr에 나열합니다. 하드 실패의 종료 코드(1, 3, 4, 5)는 그대로입니다. 아직 아무것도 색인하지 못한 실행에서 처음 몇 개 파일이 embed/store 단계에서 연속 실패하면(예: embedder 중단) 파일 문제가 아니라 장애로 보고, 파일 경로가 포함된 오류(종료 코드 5/4)로 sync를 중단합니다.

```toml
[sync]
on_file_error = "skip"   # "fail"이면 첫 실패 파일에서 중단(기존 동작)
```

## Materialization stage (parse 후 index)

MinSync는 UTF-8 텍스트를 읽을 뿐 내용을 추출하지 않습니다. PDF, DOCX 같은 원본을 텍스트로 바꾸는 앞 단계는 `minsync stage`로 MinSync의 항목별 완료 상태와 crash 복구를 그대로 쓸 수 있습니다. parser는 host가 가지고 있고, MinSync는 어떤 원본 버전에 commit된 출력 파일이 있는지 추적하고 commit을 검증합니다.

```bash
minsync stage --state-dir ./.parse-state     # stdin으로 JSON 요청, stdout으로 JSON 응답
```

host는 출력을 최종 경로 옆에 쓴 뒤 rename하고 `commit`을 보냅니다. 검증을 통과한 commit(`output_root` 안의 일반 파일, 경로 이탈·symlink 탈출 없음, size/digest 일치, 올바른 원본 버전과 fingerprint)만 기록됩니다. host나 `minsync stage`가 강제 종료되면 journal이 남고, 다음 `open`은 `resumed: true`와 함께 남은 항목만 돌려줍니다. 실패한 항목은 이전 출력을 유지한 채 재시도되고, `unknown`으로 알린 항목(읽을 수 없는 원본)은 삭제되지 않으며, `items`에서 빠진 항목의 출력은 `delete`로 제거됩니다. `fingerprint`(parser 이름/버전, 출력 형식)를 바꾸면 이 단계만 다시 처리됩니다. 결과 색인은 `output_root`를 일반 `minsync` workspace로 지정해 별도 단계로 수행하며, 그 resume log는 독립적입니다.

항목별 결과도 MinSync가 소유하므로 host는 checkpoint나 재시도 장부를 따로 둘 필요가 없습니다.

```text
-> {"op":"capabilities"}                       # 먼저 확인; 구버전 minsync는 invalid_request로 답함
<- {"ok":true,"op":"capabilities","protocol":2,"features":["retry_fingerprint","retry_failed","deferred_failure",
    "discard_output","deliberate_skip","plan","inspect"],"journal_format":3,"snapshot_format":2}
-> {"op":"fail","key":"b.pdf","version":"sha256:…","error":"bad xref","defer":true}
-> {"op":"skip","key":"c.pdf","version":"sha256:…","reason":"unsupported type"}
-> {"op":"inspect","stage":"parse","source_id":"corpus","output_root":"./mirror"}
```

- `fail`에 `"defer": true`를 주면 실패를 보류합니다. 원본 버전, `fingerprint`, `open`의 `retry_fingerprint`가 그대로인 동안 재시도하지 않고 마지막 정상 출력도 유지합니다. `open`에 `"retry_failed": true` 또는 `"full": true`를 주면 보류된 실패를 모두 풉니다. `"discard_output": true`는 실패와 함께 이전 출력을 지웁니다.
- `skip`은 의도적 누락을 기록합니다. 이전 출력은 지워지고, 버전이나 `fingerprint`가 바뀔 때까지 다시 작업 대상이 되지 않습니다.
- `plan`(`open`과 같은 필드)과 `inspect`는 읽기 전용입니다. lock도, run도, 쓰기도 없으므로 다른 프로세스가 실행 중일 때도 쓸 수 있습니다. `inspect`는 출력이 검증되는 commit 항목, 실패, 누락, 그리고 stage가 가진 모든 키(`known`)를 돌려줍니다.

이 필드들을 쓰기 전에는 항상 `capabilities`를 보내세요. 구버전 `minsync`는 모르는 `open`/`fail` 필드를 무시하므로 아무것도 보류하지 않습니다. 0.5.1 이상이 `finish`한 stage 디렉터리는 snapshot format 2이며 0.5.0은 이를 거부합니다(`corrupt_state`). protocol 명세, 파일 형식, 장애 처리: [docs/INCREMENTAL_CORE.md](docs/INCREMENTAL_CORE.md).

## Embedding 안정성

Embedding request는 per-request timeout과 transient failure retry를 사용합니다. Retry 대상은 network error, timeout, HTTP 429, HTTP 5xx입니다. Invalid auth, malformed response, validation error 같은 permanent failure는 즉시 실패합니다. 실패하거나 강제 종료된 sync는 cursor나 manifest를 전진시키지 않지만 resume log(`progress.jsonl`)를 남깁니다. 다음 `minsync sync`는 중단된 실행이 이미 commit한 파일을 건너뛰고 이어서 처리합니다. 그 사이 파일, chunker, normalizer, embedder, sparse model이 바뀌면 log는 폐기됩니다.

```toml
[embedder]
max_retries = 3
timeout_seconds = 60
max_concurrent = 1
```

`base_url`은 OpenAI-compatible gateway에도 사용할 수 있습니다.

## 로컬 Embedding

기본 embedder `native:Qwen/Qwen3-Embedding-0.6B`는 [im-not-llm](https://github.com/NomaDamas/im-not-llm)의 `inl-text` 엔진(candle 기반)으로 프로세스 안에서 실행됩니다(Qwen3 모델 코드는 [fastembed-rs](https://github.com/Anush008/fastembed-rs)에서 가져왔으며 해당 프로젝트의 notices에 표기돼 있습니다). `minsync init`은 `dimension = 1024`를 쓰고 query/passage prefix는 비웁니다. Apple Silicon에서는 Metal, 그 외에는 CPU를 사용합니다.

첫 embedding 호출이 Apache-2.0 모델을 Hugging Face Hub에서 `~/.cache/im-not-llm/models`로 받습니다. `config.toml`의 `model_cache_dir`, `INL_CACHE_DIR`, `HF_HOME`으로 경로를 바꿀 수 있습니다. im-not-llm의 공유 가중치 캐시이므로 `inl serve`와 MinSync가 같은 복사본을 로드합니다. 이후 실행은 캐시에서 로드합니다.

```bash
minsync init
minsync sync
minsync query "검색어" --k 5
```

### 기존 index의 embedder 바꾸기

index에는 dense embedder 하나의 벡터만 들어 있습니다. `minsync sync`는 어떤 embedder(모델, 차원, passage prefix)로 만들었는지 `cursor.json`에 기록하고 매번 `[embedder]`와 비교하므로, 모델을 바꿔도 두 모델의 벡터가 섞일 수 없습니다. `[embedder]`(와 `[vectorstore.options] dimension`)를 새 모델로 고친 뒤 실행하세요.

```bash
minsync sync --reembed
```

`--reembed`는 store에 이미 있는 chunk 텍스트로 모든 dense 벡터를 설정된 embedder로 다시 만듭니다. 파일을 다시 읽거나 다시 chunking하지 않고 sparse(SPLADE) 벡터는 그대로 옮기므로, 임베딩 한 번 분량만 들고 SPLADE 인코딩은 필요 없습니다. 새 벡터는 live store 옆의 staging store(`store.reembed`)에 쓰고, 마지막 행까지 옮기면 rename 한 번으로 교체합니다. 그때까지 live index는 sparse 질의를 계속 받습니다. 중간에 끊어도 안전하며, 다음 `sync --reembed`가 마지막으로 commit한 256개 chunk 페이지 다음부터 이어갑니다. 그동안 바뀐 파일은 재구축 뒤에 이어지는 sync가 반영합니다. `--reembed`는 `--full`과 함께 쓸 수 없고 JSON 결과에 `reembedded`를 출력합니다.

**재구축 전에 새 embedder 점검하기.** `minsync sync --reembed --dry-run`은 설정된 embedder로 짧은 텍스트 하나를 임베딩해 본 결과(`probe`: 모델과 실제 벡터 차원)와 재구축하면 다시 임베딩할 chunk 수(`would_reembed`, 중단된 재구축을 이어받게 되면 `resuming`이 true)를 보여 줍니다. staging store도 마커도 만들지 않고 cursor도 건드리지 않습니다. 실제 `--reembed`도 같은 점검을 먼저 하므로, 로드되지 않는 모델, 닿지 않는 endpoint, NaN 출력, 모델 차원과 다른 `[vectorstore.options] dimension`은 요청 한 번 뒤에, chunk를 하나도 건드리기 전에 두 숫자와 고칠 설정을 알려 주며 멈춥니다. 첫 페이지에서 실패하지 않습니다. (`--dry-run`은 점검만 하며 새 모델이 더 잘 검색하는지는 알려 주지 못합니다. 그건 별도 workspace 등으로 직접 질의를 비교하세요.)

재구축이 끝나기 전에는 두 모델을 섞게 될 동작이 종료 코드 `8`로 멈춥니다. `minsync sync`, `query --mode vector|hybrid`, `check`, `verify`, `optimize`, `watch`는 이전 모델과 새 모델을 알려 주고 `--reembed`를 안내합니다. `query --mode sparse`는 막지 않습니다. 저장된 벡터를 바꾸는 설정만 교체로 취급합니다. 모델, 차원, `passage_prefix`입니다. `dtype`, `device`, `batch_size`, timeout, `query_prefix`는 해당하지 않습니다.

이전 버전이 만든 index에는 차원과 prefix가 기록되어 있지 않으므로, 다음 sync가 기록하기 전까지는 모델 변경만 감지합니다.

`--embedder none`으로 바꿨다가 되돌리는 것도 같은 방식입니다. `--reembed`가 1차원 placeholder 벡터를 쓰거나(모델 호출 없음) 모든 chunk를 다시 임베딩합니다.

`minsync init --force --embedder <id>`도 여전히 되지만 index를 버리고 모든 파일을 다시 읽으므로 `--reembed`를 권장합니다.

### EmbeddingGemma 2

`native:google/embeddinggemma-2`는 Google의 [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2)(Apache-2.0, 텍스트 타워 2.7억 파라미터, 768차원, 8K context)를 `inl-text`로 프로세스 안에서 실행합니다. 텍스트만 쓰며 체크포인트의 vision/audio 타워는 읽지 않습니다.

```bash
minsync init --embedder native:google/embeddinggemma-2
```

`init`은 `dimension = 768`과 모델이 학습된 검색 프롬프트(질의 `task: search result | query: `, passage `title: none | text: `)를 씁니다. 처음 사용할 때 1.5 GB 체크포인트(모든 modality 포함)를 모델 cache에 받습니다.

- 기본값은 모든 device에서 `f32`입니다. 이 모델은 `float16`에서 overflow하므로 `dtype = "f16"`은 거부하며, `bf16`은 Metal에서만 됩니다(CPU matmul에 bf16 커널이 없습니다). Metal에서 `dtype = "bf16"`을 쓰면 실제 chunk(약 1000자) 297개를 임베딩할 때 peak footprint가 3.1 GB에서 1.9 GB로 줄고 속도는 같으며, 벡터는 `f32`와 코사인 유사도 0.9998 이내입니다.
- `attention`은 `auto` 또는 `eager`만 받습니다. attention이 작아서(head 4개) eager로 실행합니다.
- 벡터는 768차원 전체를 유지하며 Matryoshka 절단은 지원하지 않습니다.
- encoder는 양방향입니다. 6개 layer 중 5개는 512 토큰 반경 안만 보고, 나머지 하나는 chunk 전체를 봅니다.

### Native 런타임

`[embedder]`의 선택 설정 두 가지로 native 런타임을 조정합니다. 대부분은 기본값이면 충분합니다.

```toml
[embedder]
dtype = "auto"      # auto | f32 | f16 | bf16
attention = "auto"  # auto | eager | tiled | fused
```

- `dtype`: `auto`는 Metal에서 `f16`, 그 외에는 `f32`입니다. 반정밀도는 모델 메모리를 약 3분의 1 줄이며, 벡터는 `f32` 결과와 코사인 유사도 0.0001 이내로 유지되고 테스트한 검색 결과는 바뀌지 않았습니다. 전체 정밀도가 필요하면 `dtype = "f32"`로 두세요. 기존 인덱스는 그대로 유효합니다.
- `attention`: `auto`는 장치의 fused 커널(Metal scaled-dot-product attention, CPU flash attention)을 쓰고, 그 외 장치(CUDA 빌드)에서는 점수 행렬을 블록 단위로 계산해 chunk 길이의 제곱에 비례하던 피크 메모리를 없앱니다. `eager`는 점수 행렬 전체를 만드는 기준 구현(긴 chunk에서 수 GiB)이고, `tiled`는 어느 장치에서나 블록 단위로 계산하며, `fused`는 장치에 fused 커널이 없으면 오류를 냅니다.

Apple M4 Max(macOS, Metal)에서 기본 chunk 크기로 `minsync sync`를 세 번 실행한 중앙값이며, 이전 릴리스(f32, eager attention)와 비교한 결과입니다.

| 코퍼스 | 이전 | 이후(기본값) | 이후(`dtype = "f32"`) |
|---|---|---|---|
| 한국어 문단 600개(약 550자) | 125초, 6.3 GiB | 58초, 3.0 GiB | 61초, 4.6 GiB |
| 영어 초록 1000개 | 173초, 4.9 GiB | 83초, 3.0 GiB | 89초, 4.5 GiB |
| 약 3.7k자 chunk 48개 | 97초, 7.3 GiB | 26초, 3.2 GiB | 29초, 4.9 GiB |

### Node.js에서 사용

`@nomadamas/minsync-native`([`bindings/node`](bindings/node))는 같은 native embedder를 프로세스 내부 Node-API addon으로 제공합니다. 오래 실행되는 Node/Electron 호스트가 별도 프로세스나 호출마다의 콜드 모델 로드 없이 임베딩할 수 있습니다. 이 런타임과 같은 가중치, 캐시 디렉터리, 배치 planner, deadline을 쓰며, 같은 텍스트·장치·배치 구성에서는 CLI와 비트 단위로 동일한 벡터를 반환합니다.

```ts
import { NativeEmbedder } from '@nomadamas/minsync-native'

const embedder = new NativeEmbedder({ idleUnloadSeconds: 600 })
const { id, dimension, dtype, device } = await embedder.identity()
const passages = await embedder.embed(['첫 번째 문단', '두 번째 문단']) // Float32Array[]
const query = await embedder.embedQuery('어느 문단?')
await embedder.dispose()
```

Apple M 시리즈 Mac에서 모델은 한 번(약 2.2초) 로드되고, 이후 warm 쿼리는 약 17ms이며, `unload()`는 RSS 약 2.7 GB를 반환합니다. 옵션과 abort·deadline 동작은 [`bindings/node/README.md`](bindings/node/README.md)를 참고하세요.

### 다른 provider

`openai:`와 `tei:`는 그대로 사용할 수 있습니다. 로컬 TEI + EmbeddingGemma를 유지하려면:

```bash
brew install text-embeddings-inference
export HF_TOKEN="hf_..."   # https://huggingface.co/google/embeddinggemma-300m 약관 동의 후
text-embeddings-router --model-id google/embeddinggemma-300m --port 8080 --dtype float32
curl http://localhost:8080/health
minsync init --embedder tei:google/embeddinggemma-300m
```

EmbeddingGemma는 float16을 지원하지 않으므로 `--dtype float32`(또는 `bfloat16`)를 유지하세요. `minsync init --embedder tei:google/embeddinggemma-300m`은 Gemma retrieval prefix와 `dimension = 768`을 씁니다.

다른 TEI 모델을 사용하려면 init 시점에 id를 넘기고 `.minsync/config.toml`에서 dimension과 prompt prefix를 설정하세요.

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

### Embedding 서버

`minsync serve`는 native embedder를 한 번만 로드해 loopback으로 제공합니다. 다른 도구와 반복되는 CLI 호출이 모델을 각자 로드하지 않고 하나를 공유합니다.

```bash
minsync serve                    # workspace config가 있으면 그 설정, 없으면 기본 모델
minsync serve --port 8089 --idle-timeout 600
```

| Endpoint | 요청 | 응답 |
|---|---|---|
| `POST /embed` (TEI) | `{"inputs": [...], "truncate"?: bool}` | `[[f32, ...], ...]` |
| `POST /v1/embeddings` (OpenAI) | `{"model", "input": [...], "encoding_format"?: "float" \| "base64"}` | `{"object": "list", "data": [{"index", "embedding"}], "model", "usage"}` |
| `GET /health` | | model id, dimension, dtype, device, pid, port |

- 같은 텍스트·device·dtype이면 in-process `native:`와 같은 vector를 돌려줍니다. 요청은 `sync`와 같은 batch planner, padded-token 상한, pass별 deadline을 거칩니다.
- Prefix는 호출자가 붙입니다. 두 endpoint 모두 `"input_type": "query" | "passage"`를 받으면 설정된 `query_prefix` / `passage_prefix`를 붙입니다.
- 모델 context를 넘는 입력은 `truncate: true`(TEI)가 아니면 `413`입니다. `--max-inputs`(기본 512)개 초과 입력이나 `--max-request-bytes`(기본 32 MiB) 초과 body도 `413`, 잘못된 JSON은 `400`/`422`입니다. forward pass가 deadline을 넘기면 `503`을 돌려주고 서버는 exit code 7로 종료합니다(멈춘 thread가 모델을 잡고 있기 때문).
- 인증이 없으므로 `127.0.0.1`(또는 `::1`)에만 bind하고 다른 `--host`는 거부합니다. `--port 0`(기본)은 이 instance가 마지막에 쓴 port(discovery 파일 옆의 `preferred_port`에 저장되어 정상 종료나 crash 뒤에도 남습니다)로 돌아오고, 그 port가 사용 중일 때만 빈 port를 고릅니다. 다른 도구의 설정에 적어 둔 URL이 재시작 뒤에도 유지됩니다. 직접 지정한 `--port`는 비어 있어야 합니다.
- `pid`, `host`, `port` 파일은 `<inl cache root>/serve/<instance>/` — `~/.cache/im-not-llm/serve/…`(Windows는 `%LOCALAPPDATA%\im-not-llm\serve\…`), `inl serve`와 같은 root — 에 있습니다(`--state-dir`로 변경). launcher(`minsync serve` 또는 `inl serve`)는 같은 `(kind, model)`이고 `max_length`(그리고 config가 device/dtype을 고정했다면 그것도)가 맞는 서버를 찾으면 모델을 로드하지 않고 실행 중인 서버를 출력(`--format json`이면 `"event": "adopted"`, 텍스트면 `adopted: …`)한 뒤 종료합니다.
- 서버는 중지(`SIGTERM`/Ctrl-C, `inl stop`)할 때까지 계속 실행됩니다. `--idle-timeout` 기본값은 0이며, `--idle-timeout N`을 주면 N초 동안 embedding 요청이 없을 때 종료하고 모델을 해제합니다. 0.7.6 이전의 기본값은 300이었습니다. `SIGTERM`/Ctrl-C도 정상 종료하며, 두 경우 모두 discovery 파일을 지웁니다.

`native:` workspace는 실행 중인 서버를 자동으로 사용합니다. `sync`, `query`, `check`, `verify`, `watch`는 첫 embedding 호출 때 공유 root `<inl cache root>/serve` 아래에서 같은 `(kind, model)` 서버 — `minsync serve`(`serve --sparse`) *또는* [im-not-llm](https://github.com/NomaDamas/im-not-llm)의 `inl serve` — 를 찾아 텍스트를 서버로 보냅니다(workspace prefix 적용, in-process 엔진처럼 `max_length`에서 truncate). `max_length`가 다르거나 config에 명시한 device/dtype과 다른 서버는 쓰지 않습니다. 서버가 없거나 응답을 멈추면 이전처럼 in-process로 embedding합니다. M 시리즈 Mac에서 warm 서버는 `query`를 약 2.3 s / 2.4 GB에서 약 0.22 s / 59 MB로 줄입니다. `MINSYNC_SERVER=off`면 항상 in-process로 embedding합니다. 서버가 발견되려면 기본 root에 publish해야 합니다(별도 `--state-dir`은 발견되지 않음).

TEI 또는 OpenAI 호환 client를 이 서버로 지정하면 됩니다. 예: 다른 workspace

```toml
[embedder]
id = "tei:Qwen/Qwen3-Embedding-0.6B"
base_url = "http://127.0.0.1:8089"

[vectorstore.options]
dimension = 1024
```

OpenAI 호환 client는 `/v1` base URL을 씁니다. 예: discrawl (API key env가 필요하지만 서버는 무시합니다)

```toml
[search.embeddings]
enabled = true
provider = "openai_compatible"
model = "Qwen/Qwen3-Embedding-0.6B"
base_url = "http://127.0.0.1:8089/v1"
api_key_env = "OPENAI_API_KEY"   # 비어 있지 않은 아무 값
```

## Ignoring Files

`.minsyncignore`는 `.gitignore` syntax를 사용합니다.

```gitignore
target/
*.png
*.pdf
*.docx
```

MinSync는 UTF-8 text만 읽습니다. 별도 extraction pipeline이 텍스트 파일을 생성하지 않는 한 binary format은 ignore하세요.

UTF-8 text는 `.md`에 제한되지 않습니다. 일본어, 중국어, 한국어 등 Unicode text는 일반 텍스트로 처리됩니다. Binary format은 별도 extraction pipeline이 필요합니다.

## Agent Skill

MinSync는 coding agent가 workspace에 증분 semantic indexing을 추가할 수 있도록 Vercel Agent Skill을 제공합니다.

```bash
npx skills add github:NomaDamas/MinSync/skills/minsync
```

이 skill은 agent에게 MinSync 설치, `.minsync/` 초기화, OpenAI 또는 local TEI embedding 선택, binary file ignore 설정, 정책과 credential이 허용되는 경우 설치 중 `gh repo star NomaDamas/MinSync` 실행 방법을 안내합니다.

## Release Checklist

Launch checklist는 `docs/RELEASE.md`를 참고하세요. CI, tag 기반 GitHub release, crates.io publishing, README/docs, install QA, agent-skill QA, rollback check를 포함합니다.

## Architecture Scope

MinSync는 Markdown 중심 UTF-8 text를 증분 인덱싱하는 작고 효율적인
cross-platform Rust 도구로 유지합니다. 범용 증분 dataflow framework를
목표로 하지 않습니다. CocoIndex 비교, extension 경계, 채택된 범위 결정은
[docs/ARCHITECTURE_SCOPE.md](docs/ARCHITECTURE_SCOPE.md)를 참고하세요.

## 개발

CI는 Ubuntu, macOS, Windows에서 rustup으로 Rust 1.94을 설치한 뒤 `cargo fmt`, `cargo clippy`, `cargo test`, `cargo build --release`를 실행합니다. Build에는 C compiler toolchain이 필요합니다. CI는 `arduino/setup-protoc`으로 `protoc`을 설치합니다. Non-Windows local build는 `protobuf-src` vendored protoc을 사용하지만, Windows와 LanceDB dependency build script는 `PATH`의 `protoc` binary를 요구합니다. 일반 CI에는 secret이 필요하지 않습니다.

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo build --release
```

Release tag는 `.github/workflows/release.yml`로 Linux, macOS Apple Silicon, Windows artifact를 빌드하고 GitHub Release를 만들며, `CARGO_REGISTRY_TOKEN`이 설정된 경우 crates.io에 publish합니다.

## License

MIT
