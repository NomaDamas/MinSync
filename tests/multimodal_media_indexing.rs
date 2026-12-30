//! Audio and video files are indexed as overlapping time windows, incrementally.
//!
//! Needs `ffmpeg` and `ffprobe` (the tests skip without them): the media is generated with them.

use async_trait::async_trait;
use minsync::chunker::create_chunker;
use minsync::config::EMBEDDINGGEMMA2_MULTIMODAL_ID;
use minsync::embedder::{Embedder, MediaInput, MediaKind};
use minsync::error::Result;
use minsync::sync::MinSync;
use minsync::vectorstore::memory::InMemoryStore;
use minsync::vectorstore::VectorStore;
use std::path::Path;
use std::process::Command;
use std::sync::Mutex;

/// A multimodal embedder that records the windows it is asked for. Audio lands on one axis and
/// video on another so a text query can tell them apart.
struct FakeMediaEmbedder {
    kinds: Vec<MediaKind>,
    windows: Mutex<Vec<(MediaKind, usize)>>,
}

impl FakeMediaEmbedder {
    fn new(kinds: &[MediaKind]) -> Self {
        Self {
            kinds: kinds.to_vec(),
            windows: Mutex::new(Vec::new()),
        }
    }

    fn windows_embedded(&self) -> usize {
        self.windows.lock().unwrap().len()
    }
}

#[async_trait]
impl Embedder for FakeMediaEmbedder {
    fn id(&self) -> &str {
        "google/embeddinggemma-2"
    }

    fn supports_images(&self) -> bool {
        true
    }

    fn supports_media(&self, kind: MediaKind) -> bool {
        self.kinds.contains(&kind)
    }

    fn is_deterministic(&self) -> bool {
        true
    }

    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        Ok(texts
            .iter()
            .map(|text| {
                if text.contains("music") {
                    vec![1.0, 0.0, 0.0, 0.0]
                } else if text.contains("film") {
                    vec![0.0, 1.0, 0.0, 0.0]
                } else {
                    vec![0.0, 0.0, 1.0, 0.0]
                }
            })
            .collect())
    }

    async fn embed_media(&self, media: &[MediaInput]) -> Result<Vec<Vec<f32>>> {
        let mut seen = self.windows.lock().unwrap();
        Ok(media
            .iter()
            .map(|window| {
                seen.push((window.kind, window.bytes.len()));
                match window.kind {
                    MediaKind::Audio => vec![1.0, 0.0, 0.0, 0.0],
                    MediaKind::Video => vec![0.0, 1.0, 0.0, 0.0],
                }
            })
            .collect())
    }
}

/// Text-only embedder: media files stay as ignored as before.
struct TextOnlyEmbedder;

#[async_trait]
impl Embedder for TextOnlyEmbedder {
    fn id(&self) -> &str {
        "text-only"
    }

    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|_| vec![0.0, 0.0, 1.0, 0.0]).collect())
    }
}

fn ffmpeg_ready() -> bool {
    let ready = minsync::media::tools_available();
    if !ready {
        eprintln!("skipping: ffmpeg/ffprobe not found");
    }
    ready
}

fn make(path: &Path, args: &[&str]) {
    let status = Command::new(minsync::media::ffmpeg_binary())
        .args(["-v", "error", "-y"])
        .args(args)
        .arg(path)
        .status()
        .unwrap();
    assert!(status.success(), "ffmpeg {args:?}");
}

fn tone(path: &Path, hz: u32, seconds: u32) {
    make(
        path,
        &[
            "-f",
            "lavfi",
            "-i",
            &format!("sine=frequency={hz}:duration={seconds}"),
        ],
    );
}

fn clip(path: &Path, seconds: u32) {
    make(
        path,
        &[
            "-f",
            "lavfi",
            "-i",
            &format!("testsrc=size=160x120:rate=5:duration={seconds}"),
        ],
    );
}

fn workspace(root: &Path) -> (MinSync, minsync::config::Config) {
    let ms = MinSync::new(root.to_path_buf());
    let mut config = ms
        .init(false, EMBEDDINGGEMMA2_MULTIMODAL_ID, "line-cdc")
        .unwrap();
    config.vectorstore.options["dimension"] = toml::Value::Integer(4);
    config.save(&ms.minsync_dir().join("config.toml")).unwrap();
    (ms, config)
}

fn headings(store: &InMemoryStore) -> Vec<(String, String, String)> {
    let mut rows: Vec<_> = store
        .documents()
        .unwrap()
        .into_iter()
        .map(|doc| (doc.path, doc.chunk_type, doc.heading_path))
        .collect();
    rows.sort();
    rows
}

#[tokio::test]
async fn a_long_recording_is_overlapping_window_rows_and_an_unchanged_one_costs_nothing() {
    if !ffmpeg_ready() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::write(root.join("note.md"), "plain music notes").unwrap();
    tone(&root.join("song.mp3"), 220, 70);

    let (ms, config) = workspace(root);
    let chunker = create_chunker(&config).unwrap();
    let embedder = FakeMediaEmbedder::new(&[MediaKind::Audio, MediaKind::Video]);
    let mut store = InMemoryStore::new();

    let first = ms
        .sync(chunker.as_ref(), &embedder, &mut store, false, false, false)
        .await
        .unwrap();
    assert_eq!(first.chunks_added, 4, "{first:?}");
    // 70 s in 30 s windows every 25 s: 0-30, 25-55, 50-70.
    let rows = headings(&store);
    assert_eq!(
        rows.iter()
            .filter(|row| row.0 == "song.mp3")
            .map(|row| (row.1.as_str(), row.2.as_str()))
            .collect::<Vec<_>>(),
        vec![
            ("audio", "song.mp3#t=0,30"),
            ("audio", "song.mp3#t=25,55"),
            ("audio", "song.mp3#t=50,70"),
        ]
    );
    assert_eq!(embedder.windows_embedded(), 3);
    // A window is cut as a WAV: 30 s of 16 kHz mono 16-bit is about 960 000 bytes.
    let longest = embedder
        .windows
        .lock()
        .unwrap()
        .iter()
        .map(|w| w.1)
        .max()
        .unwrap();
    assert!((900_000..=1_000_000).contains(&longest), "{longest}");
    // The rows carry no text, so file names do not skew the lexical side.
    assert!(store
        .documents()
        .unwrap()
        .iter()
        .filter(|doc| doc.chunk_type == "audio")
        .all(|doc| doc.text.is_empty()));

    // Nothing changed: nothing is cut or embedded.
    let noop = ms
        .sync(chunker.as_ref(), &embedder, &mut store, false, false, false)
        .await
        .unwrap();
    assert!(noop.already_up_to_date);
    assert_eq!(embedder.windows_embedded(), 3);

    // The file changes: it is embedded again from the start, and the old windows go.
    tone(&root.join("song.mp3"), 440, 40);
    let changed = ms
        .sync(chunker.as_ref(), &embedder, &mut store, false, false, false)
        .await
        .unwrap();
    assert_eq!(changed.files_modified, 1, "{changed:?}");
    assert_eq!(embedder.windows_embedded(), 5);
    assert_eq!(
        headings(&store)
            .into_iter()
            .filter(|row| row.0 == "song.mp3")
            .map(|row| row.2)
            .collect::<Vec<_>>(),
        vec!["song.mp3#t=0,30", "song.mp3#t=25,40"]
    );
    assert_eq!(store.doc_count(), 3);

    // The index is whole.
    let report = minsync::verify::verify(
        ms.minsync_dir(),
        root,
        chunker.as_ref(),
        &mut store,
        false,
        None,
    )
    .await
    .unwrap();
    assert!(
        report.basic_checks.get("sample_chunks_match") == Some(&true),
        "verify report: {report:?}"
    );

    std::fs::remove_file(root.join("song.mp3")).unwrap();
    ms.sync(chunker.as_ref(), &embedder, &mut store, false, false, false)
        .await
        .unwrap();
    assert_eq!(store.doc_count(), 1);
}

#[tokio::test]
async fn a_video_is_window_rows_too_and_a_short_one_is_a_single_window() {
    if !ffmpeg_ready() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    clip(&root.join("talk.mp4"), 40);
    clip(&root.join("short.mov"), 8);

    let (ms, config) = workspace(root);
    let chunker = create_chunker(&config).unwrap();
    let embedder = FakeMediaEmbedder::new(&[MediaKind::Audio, MediaKind::Video]);
    let mut store = InMemoryStore::new();
    ms.sync(chunker.as_ref(), &embedder, &mut store, false, false, false)
        .await
        .unwrap();
    assert_eq!(
        headings(&store),
        vec![
            (
                "short.mov".to_string(),
                "video".to_string(),
                "short.mov#t=0,8".to_string()
            ),
            (
                "talk.mp4".to_string(),
                "video".to_string(),
                "talk.mp4#t=0,30".to_string()
            ),
            (
                "talk.mp4".to_string(),
                "video".to_string(),
                "talk.mp4#t=25,40".to_string()
            ),
        ]
    );
}

#[tokio::test]
async fn identical_recordings_share_their_window_vectors() {
    if !ffmpeg_ready() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    tone(&root.join("a.mp3"), 330, 40);
    std::fs::copy(root.join("a.mp3"), root.join("copy.mp3")).unwrap();

    let (ms, config) = workspace(root);
    let chunker = create_chunker(&config).unwrap();
    let embedder = FakeMediaEmbedder::new(&[MediaKind::Audio, MediaKind::Video]);
    let mut store = InMemoryStore::new();
    ms.sync(chunker.as_ref(), &embedder, &mut store, false, false, false)
        .await
        .unwrap();
    assert_eq!(store.doc_count(), 4);
    // Two windows per file, but the second file's are the first's.
    assert_eq!(embedder.windows_embedded(), 2);
}

#[tokio::test]
async fn media_a_embedder_cannot_embed_stays_ignored() {
    if !ffmpeg_ready() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::write(root.join("note.md"), "hello").unwrap();
    tone(&root.join("song.mp3"), 220, 10);
    clip(&root.join("film.mp4"), 10);

    // Text only: neither is indexed.
    let (ms, config) = workspace(root);
    let chunker = create_chunker(&config).unwrap();
    let mut store = InMemoryStore::new();
    ms.sync(
        chunker.as_ref(),
        &TextOnlyEmbedder,
        &mut store,
        false,
        false,
        false,
    )
    .await
    .unwrap();
    assert_eq!(store.doc_count(), 1);

    // Audio only (the video tower was left out): the video stays ignored.
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    tone(&root.join("song.mp3"), 220, 10);
    clip(&root.join("film.mp4"), 10);
    let (ms, config) = workspace(root);
    let chunker = create_chunker(&config).unwrap();
    let embedder = FakeMediaEmbedder::new(&[MediaKind::Audio]);
    let mut store = InMemoryStore::new();
    ms.sync(chunker.as_ref(), &embedder, &mut store, false, false, false)
        .await
        .unwrap();
    assert_eq!(
        headings(&store)
            .into_iter()
            .map(|row| row.0)
            .collect::<Vec<_>>(),
        vec!["song.mp3"]
    );
}

#[tokio::test]
async fn the_media_settings_set_the_window_and_the_overlap() {
    if !ffmpeg_ready() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    tone(&root.join("song.mp3"), 220, 25);

    let (ms, mut config) = workspace(root);
    config.media.window_seconds = 10;
    config.media.overlap_seconds = 0;
    config.save(&ms.minsync_dir().join("config.toml")).unwrap();
    let chunker = create_chunker(&config).unwrap();
    let embedder = FakeMediaEmbedder::new(&[MediaKind::Audio, MediaKind::Video]);
    let mut store = InMemoryStore::new();
    ms.sync(chunker.as_ref(), &embedder, &mut store, false, false, false)
        .await
        .unwrap();
    assert_eq!(
        headings(&store)
            .into_iter()
            .map(|row| row.2)
            .collect::<Vec<_>>(),
        vec!["song.mp3#t=0,10", "song.mp3#t=10,20", "song.mp3#t=20,25"]
    );
}

#[tokio::test]
async fn a_recording_that_cannot_be_read_is_a_file_failure_not_a_crash() {
    if !ffmpeg_ready() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::write(root.join("note.md"), "hello").unwrap();
    std::fs::write(root.join("broken.mp3"), b"this is not audio").unwrap();
    tone(&root.join("good.mp3"), 220, 5);

    let (ms, config) = workspace(root);
    let chunker = create_chunker(&config).unwrap();
    let embedder = FakeMediaEmbedder::new(&[MediaKind::Audio, MediaKind::Video]);
    let mut store = InMemoryStore::new();
    let result = ms
        .sync(chunker.as_ref(), &embedder, &mut store, false, false, false)
        .await
        .unwrap();
    assert_eq!(result.files_failed.len(), 1, "{result:?}");
    assert_eq!(result.files_failed[0].path, "broken.mp3");
    let paths: Vec<String> = headings(&store).into_iter().map(|row| row.0).collect();
    assert_eq!(paths, vec!["good.mp3", "note.md"]);
}

#[tokio::test]
async fn verify_sees_a_window_that_went_missing() {
    if !ffmpeg_ready() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    tone(&root.join("song.mp3"), 220, 70);
    let (ms, config) = workspace(root);
    let chunker = create_chunker(&config).unwrap();
    let embedder = FakeMediaEmbedder::new(&[MediaKind::Audio, MediaKind::Video]);
    let mut store = InMemoryStore::new();
    ms.sync(chunker.as_ref(), &embedder, &mut store, false, false, false)
        .await
        .unwrap();
    let whole = minsync::verify::verify(
        ms.minsync_dir(),
        root,
        chunker.as_ref(),
        &mut store,
        false,
        None,
    )
    .await
    .unwrap();
    assert_eq!(
        whole.basic_checks.get("sample_chunks_match"),
        Some(&true),
        "{whole:?}"
    );

    store
        .delete_by_filter(&minsync::vectorstore::Filter::Eq(
            "heading_path".to_string(),
            "song.mp3#t=25,55".to_string(),
        ))
        .unwrap();
    assert_eq!(store.doc_count(), 2);
    let broken = minsync::verify::verify(
        ms.minsync_dir(),
        root,
        chunker.as_ref(),
        &mut store,
        false,
        None,
    )
    .await
    .unwrap();
    assert_eq!(
        broken.basic_checks.get("sample_chunks_match"),
        Some(&false),
        "{broken:?}"
    );
}
