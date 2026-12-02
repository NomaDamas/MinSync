//! Audio and video files as time windows.
//!
//! EmbeddingGemma 2 reads at most 30 s of audio and 32 frames of video per input, so a long
//! recording is not one vector: it is a run of overlapping windows, each embedded on its own and
//! stored as a row of its own whose `heading_path` is `path#t=START,END` (seconds, the W3C media
//! fragment form), so a hit says which part of the file matched.
//!
//! This module is the part that needs no model: which files are media, how a duration is cut
//! into windows, the name and hash of a window, and cutting a window out of a file with `ffmpeg`.

use crate::embedder::{MediaInput, MediaKind};
use crate::error::{MinSyncError, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::OnceLock;

/// Chunk types of audio and video window rows.
pub const AUDIO_CHUNK_TYPE: &str = "audio";
pub const VIDEO_CHUNK_TYPE: &str = "video";

/// How media files are cut into windows (`[media]` in `config.toml`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct MediaConfig {
    /// Length of one window in seconds. The model reads at most 30 s of audio and 32 frames
    /// (1 per second) of video.
    #[serde(default = "default_window_seconds")]
    pub window_seconds: u64,
    /// Seconds two neighbouring windows share, so something said or shown on a boundary is whole
    /// in one of them.
    #[serde(default = "default_overlap_seconds")]
    pub overlap_seconds: u64,
    /// Most windows one file may have; the rest of a longer file is not indexed (with a warning).
    #[serde(default = "default_max_windows")]
    pub max_windows: usize,
}

pub const DEFAULT_WINDOW_SECONDS: u64 = 30;
pub const DEFAULT_OVERLAP_SECONDS: u64 = 5;
pub const DEFAULT_MAX_WINDOWS: usize = 480;
/// The model's own limits: 30 s of audio, 32 video frames at 1 per second.
pub const MAX_WINDOW_SECONDS: u64 = 30;

fn default_window_seconds() -> u64 {
    DEFAULT_WINDOW_SECONDS
}
fn default_overlap_seconds() -> u64 {
    DEFAULT_OVERLAP_SECONDS
}
fn default_max_windows() -> usize {
    DEFAULT_MAX_WINDOWS
}

impl Default for MediaConfig {
    fn default() -> Self {
        Self {
            window_seconds: DEFAULT_WINDOW_SECONDS,
            overlap_seconds: DEFAULT_OVERLAP_SECONDS,
            max_windows: DEFAULT_MAX_WINDOWS,
        }
    }
}

impl MediaConfig {
    pub fn validate(&self) -> Result<()> {
        if self.window_seconds == 0 || self.window_seconds > MAX_WINDOW_SECONDS {
            return Err(MinSyncError::Config(format!(
                "[media] window_seconds must be 1..={MAX_WINDOW_SECONDS} (the model reads at most 30 s of audio and 32 video frames), got {}",
                self.window_seconds
            )));
        }
        if self.overlap_seconds >= self.window_seconds {
            return Err(MinSyncError::Config(format!(
                "[media] overlap_seconds ({}) must be smaller than window_seconds ({})",
                self.overlap_seconds, self.window_seconds
            )));
        }
        if self.max_windows == 0 {
            return Err(MinSyncError::Config(
                "[media] max_windows must be positive".to_string(),
            ));
        }
        Ok(())
    }
}

/// A span of a file, in milliseconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    pub start_ms: u64,
    pub end_ms: u64,
}

/// A window of a media file that is still to be cut and embedded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MediaWindow {
    pub kind: MediaKind,
    pub window: Window,
}

/// The kind of media a path is, by extension.
pub fn media_kind_for_path(path: &str) -> Option<MediaKind> {
    let ext = Path::new(path)
        .extension()
        .and_then(|ext| ext.to_str())?
        .to_ascii_lowercase();
    match ext.as_str() {
        "mp3" | "m4a" | "wav" | "flac" | "ogg" | "oga" | "opus" | "aac" => Some(MediaKind::Audio),
        "mp4" | "m4v" | "mov" | "mkv" | "webm" => Some(MediaKind::Video),
        _ => None,
    }
}

/// The chunk type of rows made from `kind`.
pub fn chunk_type_for(kind: MediaKind) -> &'static str {
    match kind {
        MediaKind::Audio => AUDIO_CHUNK_TYPE,
        MediaKind::Video => VIDEO_CHUNK_TYPE,
    }
}

/// The media kind a row's chunk type names.
pub fn kind_for_chunk_type(chunk_type: &str) -> Option<MediaKind> {
    match chunk_type {
        AUDIO_CHUNK_TYPE => Some(MediaKind::Audio),
        VIDEO_CHUNK_TYPE => Some(MediaKind::Video),
        _ => None,
    }
}

/// Cut `duration_ms` into windows of `config.window_seconds` that start every
/// `window - overlap` seconds, the last one ending at the end of the file. A file shorter than a
/// window is one window; one shorter than [`MIN_DURATION_MS`] has none. Past `config.max_windows`
/// the rest is dropped: the second value says how many windows that was.
pub fn plan_windows(duration_ms: u64, config: &MediaConfig) -> (Vec<Window>, usize) {
    if duration_ms < MIN_DURATION_MS {
        return (Vec::new(), 0);
    }
    let length = config.window_seconds * 1000;
    let stride = (config.window_seconds - config.overlap_seconds) * 1000;
    let mut windows = Vec::new();
    let mut dropped = 0;
    let mut start = 0;
    loop {
        let end = (start + length).min(duration_ms);
        if windows.len() < config.max_windows {
            windows.push(Window {
                start_ms: start,
                end_ms: end,
            });
        } else {
            dropped += 1;
        }
        if end >= duration_ms {
            break;
        }
        start += stride;
    }
    (windows, dropped)
}

/// Hex SHA-256 of the file at `path`, read in pieces.
pub fn hash_file(path: &Path) -> Result<String> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Whether `ffmpeg` and `ffprobe` run. Checked once; without them media files are left alone
/// (they are not text, so they stay as ignored as before) and a warning says why.
pub fn tools_available() -> bool {
    static READY: OnceLock<bool> = OnceLock::new();
    *READY.get_or_init(|| {
        let runs = |binary: String| {
            Command::new(binary)
                .arg("-version")
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .is_ok_and(|status| status.success())
        };
        let ready = runs(ffmpeg_binary()) && runs(ffprobe_binary());
        if !ready {
            tracing::warn!(
                "audio and video files are not indexed: `ffmpeg` and `ffprobe` were not found on PATH (set INL_FFMPEG to override)"
            );
        }
        ready
    })
}

/// The `ffmpeg` binary: `INL_FFMPEG` (the same variable `inl` reads), else `ffmpeg` on `PATH`.
pub fn ffmpeg_binary() -> String {
    std::env::var("INL_FFMPEG").unwrap_or_else(|_| "ffmpeg".to_string())
}

fn ffprobe_binary() -> String {
    std::env::var("INL_FFMPEG")
        .ok()
        .and_then(|path| {
            Path::new(&path)
                .with_file_name("ffprobe")
                .to_str()
                .map(str::to_string)
        })
        .unwrap_or_else(|| "ffprobe".to_string())
}

fn media_error(path: &Path, what: &str) -> MinSyncError {
    MinSyncError::Embedding(format!("{}: {what}", path.display()))
}

/// Length of the media in `path`, in milliseconds.
pub fn probe_duration_ms(path: &Path) -> Result<u64> {
    let output = Command::new(ffprobe_binary())
        .args([
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "csv=p=0",
        ])
        .arg(path)
        .stdin(Stdio::null())
        .output()
        .map_err(|error| media_error(path, &format!("ffprobe did not run: {error}")))?;
    if !output.status.success() {
        let reason = String::from_utf8_lossy(&output.stderr);
        return Err(media_error(
            path,
            &format!("ffprobe cannot read it: {}", reason.trim()),
        ));
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let seconds: f64 = text.trim().parse().map_err(|_| {
        media_error(
            path,
            &format!("ffprobe reported no duration ({:?})", text.trim()),
        )
    })?;
    if !seconds.is_finite() || seconds < 0.0 {
        return Err(media_error(path, "ffprobe reported an invalid duration"));
    }
    Ok((seconds * 1000.0) as u64)
}

/// Widest a cut video frame is; the model resizes a frame to about this anyway.
const VIDEO_MAX_WIDTH: u32 = 768;

/// Cut `window` out of the media at `path`: audio as 16 kHz mono WAV, video as a small MP4 of 1
/// frame per second without sound (what the model reads from a video anyway).
pub fn cut_window(path: &Path, window: &MediaWindow) -> Result<MediaInput> {
    let (extension, mime) = match window.kind {
        MediaKind::Audio => (".wav", "audio/wav"),
        MediaKind::Video => (".mp4", "video/mp4"),
    };
    let out = tempfile::Builder::new()
        .prefix("minsync-window-")
        .suffix(extension)
        .tempfile()?;
    let start = format!("{:.3}", window.window.start_ms as f64 / 1000.0);
    let length = format!(
        "{:.3}",
        (window.window.end_ms - window.window.start_ms) as f64 / 1000.0
    );
    let codecs: &[&str] = match window.kind {
        MediaKind::Audio => &["pcm_s16le"],
        // A build without libx264 still has the MPEG-4 encoder.
        MediaKind::Video => &["libx264", "mpeg4"],
    };
    let mut last = String::new();
    for codec in codecs {
        let mut command = Command::new(ffmpeg_binary());
        command
            .args([
                "-nostdin", "-v", "error", "-y", "-ss", &start, "-t", &length, "-i",
            ])
            .arg(path);
        match window.kind {
            MediaKind::Audio => {
                command.args([
                    "-vn", "-ac", "1", "-ar", "16000", "-c:a", codec, "-f", "wav",
                ]);
            }
            MediaKind::Video => {
                let filter = format!("fps=1,scale='min(iw,{VIDEO_MAX_WIDTH})':-2");
                command.args(["-an", "-vf", &filter, "-c:v", codec, "-pix_fmt", "yuv420p"]);
                if *codec == "libx264" {
                    command.args(["-preset", "ultrafast", "-crf", "30"]);
                }
                command.args(["-f", "mp4"]);
            }
        }
        let output = command
            .arg(out.path())
            .stdin(Stdio::null())
            .output()
            .map_err(|error| media_error(path, &format!("ffmpeg did not run: {error}")))?;
        let bytes = std::fs::read(out.path())?;
        // A window past the end of the file is a successful, empty cut: a WAV header (78 bytes) or
        // an MP4 with no frames (262 bytes). Half a second of 16 kHz audio is 16 000 bytes; a
        // single encoded frame is over 1 000.
        let smallest = match window.kind {
            MediaKind::Audio => 16_000,
            MediaKind::Video => 1_000,
        };
        if output.status.success() && bytes.len() > smallest {
            return Ok(MediaInput {
                kind: window.kind,
                bytes,
                mime: Some(mime.to_string()),
            });
        }
        last = if output.status.success() {
            "ffmpeg wrote nothing for this window".to_string()
        } else {
            String::from_utf8_lossy(&output.stderr).trim().to_string()
        };
    }
    Err(media_error(
        path,
        &format!(
            "cannot cut {}-{} ms: {last}",
            window.window.start_ms, window.window.end_ms
        ),
    ))
}

/// A file shorter than this has no window (the audio front end needs a full frame).
pub const MIN_DURATION_MS: u64 = 500;

/// `path#t=START,END`, seconds with up to three decimals and no trailing zeros.
pub fn window_heading(path: &str, window: Window) -> String {
    format!(
        "{path}#t={},{}",
        seconds_text(window.start_ms),
        seconds_text(window.end_ms)
    )
}

fn seconds_text(ms: u64) -> String {
    let (seconds, fraction) = (ms / 1000, ms % 1000);
    if fraction == 0 {
        return seconds.to_string();
    }
    let fraction = format!("{fraction:03}");
    format!("{seconds}.{}", fraction.trim_end_matches('0'))
}

fn parse_seconds(text: &str) -> Option<u64> {
    let (whole, fraction) = match text.split_once('.') {
        Some((whole, fraction)) => (whole, fraction),
        None => (text, ""),
    };
    if whole.is_empty()
        || fraction.len() > 3
        || !whole.bytes().all(|b| b.is_ascii_digit())
        || !fraction.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let millis: u64 = format!("{fraction:0<3}").parse().ok()?;
    whole
        .parse::<u64>()
        .ok()?
        .checked_mul(1000)?
        .checked_add(millis)
}

/// The window a heading names, and the path before it.
pub fn parse_window_heading(heading: &str) -> Option<(&str, Window)> {
    let (path, times) = heading.rsplit_once("#t=")?;
    let (start, end) = times.split_once(',')?;
    let (start_ms, end_ms) = (parse_seconds(start)?, parse_seconds(end)?);
    (end_ms > start_ms).then_some((path, Window { start_ms, end_ms }))
}

/// Identity of a window's content: the file's hash and everything about how it was cut, so a
/// changed file, or a changed `[media]` setting, makes new windows and an unchanged window is
/// found again.
pub fn window_content_hash(
    file_hash: &str,
    kind: MediaKind,
    config: &MediaConfig,
    window: Window,
) -> String {
    let mut hasher = Sha256::new();
    for part in [
        "minsync-media-window-v1",
        chunk_type_for(kind),
        file_hash,
        &config.window_seconds.to_string(),
        &config.overlap_seconds.to_string(),
        &window.start_ms.to_string(),
        &window.end_ms.to_string(),
    ] {
        hasher.update(part.as_bytes());
        hasher.update([0]);
    }
    hex::encode(hasher.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(window: u64, overlap: u64, max: usize) -> MediaConfig {
        MediaConfig {
            window_seconds: window,
            overlap_seconds: overlap,
            max_windows: max,
        }
    }

    #[test]
    fn extensions_name_the_kind_of_media() {
        for path in [
            "a.mp3",
            "dir/b.M4A",
            "c.wav",
            "d.flac",
            "e.ogg",
            "f.opus",
            "g.aac",
        ] {
            assert_eq!(media_kind_for_path(path), Some(MediaKind::Audio), "{path}");
        }
        for path in ["a.mp4", "dir/b.MOV", "c.mkv", "d.webm", "e.m4v"] {
            assert_eq!(media_kind_for_path(path), Some(MediaKind::Video), "{path}");
        }
        for path in ["a.txt", "b.png", "mp3", "c.mp3.md", "noext"] {
            assert_eq!(media_kind_for_path(path), None, "{path}");
        }
    }

    #[test]
    fn a_short_file_is_one_window_and_a_tiny_one_is_none() {
        let c = MediaConfig::default();
        assert_eq!(
            plan_windows(12_345, &c).0,
            vec![Window {
                start_ms: 0,
                end_ms: 12_345
            }]
        );
        assert_eq!(
            plan_windows(30_000, &c).0,
            vec![Window {
                start_ms: 0,
                end_ms: 30_000
            }]
        );
        assert!(plan_windows(MIN_DURATION_MS - 1, &c).0.is_empty());
        assert!(plan_windows(0, &c).0.is_empty());
    }

    #[test]
    fn a_long_file_is_overlapping_windows_that_end_at_its_end() {
        // 30 s windows every 25 s over 80 s: 0-30, 25-55, 50-80.
        let (windows, dropped) = plan_windows(80_000, &MediaConfig::default());
        assert_eq!(dropped, 0);
        assert_eq!(
            windows,
            vec![
                Window {
                    start_ms: 0,
                    end_ms: 30_000
                },
                Window {
                    start_ms: 25_000,
                    end_ms: 55_000
                },
                Window {
                    start_ms: 50_000,
                    end_ms: 80_000
                },
            ]
        );
        // 31 s: the second window is the last 6 s (25 s..31 s), it still holds new material.
        let (windows, _) = plan_windows(31_000, &MediaConfig::default());
        assert_eq!(windows.len(), 2);
        assert_eq!(
            windows[1],
            Window {
                start_ms: 25_000,
                end_ms: 31_000
            }
        );
    }

    #[test]
    fn windows_cover_the_file_with_the_overlap_and_never_pass_the_window_length() {
        let c = cfg(20, 4, 10_000);
        for duration_ms in [1_000, 19_999, 20_000, 20_001, 36_000, 100_000, 3_600_000] {
            let (windows, dropped) = plan_windows(duration_ms, &c);
            assert_eq!(dropped, 0);
            assert_eq!(windows[0].start_ms, 0);
            assert_eq!(windows.last().unwrap().end_ms, duration_ms);
            for window in &windows {
                assert!(window.end_ms - window.start_ms <= 20_000, "{window:?}");
                assert!(window.end_ms > window.start_ms);
            }
            for pair in windows.windows(2) {
                // The next window starts inside the previous one, by exactly the overlap.
                assert_eq!(pair[0].end_ms - pair[1].start_ms, 4_000, "{pair:?}");
            }
        }
    }

    #[test]
    fn past_max_windows_the_rest_is_counted_not_indexed() {
        let (windows, dropped) = plan_windows(3_600_000, &cfg(30, 5, 10));
        assert_eq!(windows.len(), 10);
        // 1 h at a 25 s stride is 144 windows.
        assert_eq!(dropped, 134);
    }

    #[test]
    fn a_heading_names_the_file_and_the_seconds_and_parses_back() {
        let w = Window {
            start_ms: 25_000,
            end_ms: 55_500,
        };
        assert_eq!(
            window_heading("talks/a b.mp3", w),
            "talks/a b.mp3#t=25,55.5"
        );
        assert_eq!(
            parse_window_heading("talks/a b.mp3#t=25,55.5"),
            Some(("talks/a b.mp3", w))
        );
        let odd = Window {
            start_ms: 1,
            end_ms: 1_234,
        };
        assert_eq!(window_heading("x.mp4", odd), "x.mp4#t=0.001,1.234");
        assert_eq!(
            parse_window_heading("x.mp4#t=0.001,1.234"),
            Some(("x.mp4", odd))
        );
        // A `#` in the name is not the fragment.
        let hash = "notes #1/a.mp3";
        assert_eq!(
            parse_window_heading(&window_heading(hash, w)),
            Some((hash, w))
        );
        for bad in [
            "a.mp3",
            "a.mp3#t=1",
            "a.mp3#t=x,2",
            "a.mp3#t=3,2",
            "a.mp3#t=,",
        ] {
            assert_eq!(parse_window_heading(bad), None, "{bad}");
        }
    }

    #[test]
    fn a_window_hash_changes_with_the_file_the_cut_and_the_window_only() {
        let c = MediaConfig::default();
        let w = Window {
            start_ms: 0,
            end_ms: 30_000,
        };
        let base = window_content_hash("abc", MediaKind::Audio, &c, w);
        assert_eq!(base.len(), 64);
        assert_eq!(base, window_content_hash("abc", MediaKind::Audio, &c, w));
        assert_ne!(base, window_content_hash("abd", MediaKind::Audio, &c, w));
        assert_ne!(base, window_content_hash("abc", MediaKind::Video, &c, w));
        assert_ne!(
            base,
            window_content_hash("abc", MediaKind::Audio, &cfg(20, 5, 480), w)
        );
        assert_ne!(
            base,
            window_content_hash("abc", MediaKind::Audio, &cfg(30, 0, 480), w)
        );
        assert_ne!(
            base,
            window_content_hash(
                "abc",
                MediaKind::Audio,
                &c,
                Window {
                    start_ms: 25_000,
                    end_ms: 55_000
                }
            )
        );
        // The cap on how many windows a file may have does not change a window.
        assert_eq!(
            base,
            window_content_hash("abc", MediaKind::Audio, &cfg(30, 5, 7), w)
        );
    }

    fn ffmpeg_ready() -> bool {
        let ready = tools_available();
        if !ready {
            eprintln!("skipping: ffmpeg/ffprobe not found");
        }
        ready
    }

    fn make(dir: &Path, name: &str, args: &[&str]) -> std::path::PathBuf {
        let path = dir.join(name);
        let status = Command::new(ffmpeg_binary())
            .args(["-v", "error", "-y"])
            .args(args)
            .arg(&path)
            .status()
            .unwrap();
        assert!(status.success(), "ffmpeg {args:?}");
        path
    }

    #[test]
    fn the_duration_of_audio_and_video_is_probed_in_milliseconds() {
        if !ffmpeg_ready() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let tone = make(
            dir.path(),
            "t.mp3",
            &["-f", "lavfi", "-i", "sine=frequency=440:duration=3.2"],
        );
        let clip = make(
            dir.path(),
            "v.mp4",
            &[
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=160x120:rate=10:duration=4",
            ],
        );
        let tone_ms = probe_duration_ms(&tone).unwrap();
        assert!((3_100..=3_400).contains(&tone_ms), "{tone_ms}");
        let clip_ms = probe_duration_ms(&clip).unwrap();
        assert!((3_900..=4_200).contains(&clip_ms), "{clip_ms}");
        let error = probe_duration_ms(&dir.path().join("missing.mp3")).unwrap_err();
        assert!(error.to_string().contains("missing.mp3"), "{error}");
    }

    #[test]
    fn an_audio_window_is_cut_as_a_16k_mono_wav_of_that_length() {
        if !ffmpeg_ready() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let tone = make(
            dir.path(),
            "t.mp3",
            &["-f", "lavfi", "-i", "sine=frequency=440:duration=10"],
        );
        let window = MediaWindow {
            kind: MediaKind::Audio,
            window: Window {
                start_ms: 2_000,
                end_ms: 7_500,
            },
        };
        let cut = cut_window(&tone, &window).unwrap();
        assert_eq!(cut.kind, MediaKind::Audio);
        assert_eq!(&cut.bytes[..4], b"RIFF");
        assert_eq!(cut.mime.as_deref(), Some("audio/wav"));
        // 5.5 s of 16-bit mono at 16 kHz is 176 000 bytes plus the header.
        let samples = cut.bytes.len().saturating_sub(44);
        assert!((170_000..=182_000).contains(&samples), "{samples}");
    }

    #[test]
    fn a_video_window_is_cut_as_a_small_mp4_of_that_length() {
        if !ffmpeg_ready() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let clip = make(
            dir.path(),
            "v.mp4",
            &[
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=640x480:rate=24:duration=12",
            ],
        );
        let window = MediaWindow {
            kind: MediaKind::Video,
            window: Window {
                start_ms: 3_000,
                end_ms: 9_000,
            },
        };
        let cut = cut_window(&clip, &window).unwrap();
        assert_eq!(cut.kind, MediaKind::Video);
        assert_eq!(cut.mime.as_deref(), Some("video/mp4"));
        let written = dir.path().join("cut.mp4");
        std::fs::write(&written, &cut.bytes).unwrap();
        let cut_ms = probe_duration_ms(&written).unwrap();
        assert!((5_500..=6_500).contains(&cut_ms), "{cut_ms}");
        assert!(cut.bytes.len() < std::fs::metadata(&clip).unwrap().len() as usize);
    }

    #[test]
    fn cutting_a_window_that_is_not_in_the_file_or_a_file_that_is_not_media_fails_by_name() {
        if !ffmpeg_ready() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let tone = make(
            dir.path(),
            "t.mp3",
            &["-f", "lavfi", "-i", "sine=frequency=440:duration=2"],
        );
        let past = MediaWindow {
            kind: MediaKind::Audio,
            window: Window {
                start_ms: 60_000,
                end_ms: 90_000,
            },
        };
        assert!(cut_window(&tone, &past).is_err());
        let text = dir.path().join("fake.mp3");
        std::fs::write(&text, b"not audio at all").unwrap();
        let error = cut_window(
            &text,
            &MediaWindow {
                kind: MediaKind::Audio,
                window: Window {
                    start_ms: 0,
                    end_ms: 1_000,
                },
            },
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("fake.mp3"), "{error}");
    }

    #[test]
    fn the_media_settings_are_checked() {
        assert!(MediaConfig::default().validate().is_ok());
        assert!(cfg(0, 0, 1).validate().is_err());
        assert!(cfg(31, 5, 1).validate().is_err());
        assert!(cfg(30, 30, 1).validate().is_err());
        assert!(cfg(30, 5, 0).validate().is_err());
        let error = cfg(45, 5, 1).validate().unwrap_err().to_string();
        assert!(error.contains("window_seconds"), "{error}");
    }
}
