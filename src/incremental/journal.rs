use super::fsio::atomic_write;
use crate::error::{MinSyncError, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::Path;

pub const JOURNAL_FILE: &str = "progress.jsonl";

pub const FORMAT_VERSION: u32 = 3;

fn legacy_format() -> u32 {
    1
}

fn legacy_stage() -> String {
    "vector".to_string()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunHeader {
    #[serde(default = "legacy_format")]
    pub format: u32,
    pub source_id: String,
    #[serde(default = "legacy_stage")]
    pub stage: String,
    #[serde(alias = "sync_token")]
    pub run_token: String,
    pub full: bool,
    #[serde(alias = "manifest_hash_from")]
    pub baseline: String,
    #[serde(alias = "config_fingerprint")]
    pub fingerprint: String,
    #[serde(default)]
    pub created_at: String,
}

impl RunHeader {
    pub fn new(
        stage: &str,
        source_id: &str,
        full: bool,
        baseline: &str,
        fingerprint: &str,
    ) -> Self {
        Self {
            format: FORMAT_VERSION,
            source_id: source_id.to_string(),
            stage: stage.to_string(),
            run_token: new_run_token(),
            full,
            baseline: baseline.to_string(),
            fingerprint: fingerprint.to_string(),
            created_at: chrono::Utc::now().to_rfc3339(),
        }
    }

    pub fn resumes(&self, current: &RunHeader) -> bool {
        self.resumes_baseline(&current.source_id, &current.stage, &current.baseline)
            && self.full == current.full
            && self.fingerprint == current.fingerprint
    }

    pub fn resumes_baseline(&self, source_id: &str, stage: &str, baseline: &str) -> bool {
        self.source_id == source_id && self.stage == stage && self.baseline == baseline
    }
}

pub fn new_run_token() -> String {
    uuid::Uuid::new_v4().simple().to_string()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Committed,
    Deleted,
    Skipped,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputRef {
    pub path: String,
    pub size: u64,
    pub digest: String,
    #[serde(default)]
    pub mtime_ns: u128,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Record {
    pub item: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    pub outcome: Outcome,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<OutputRef>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(skip_serializing_if = "is_false")]
    pub deferred: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retry_fingerprint: Option<String>,
    #[serde(skip_serializing_if = "is_false")]
    pub discard_output: bool,
}

fn is_false(value: &bool) -> bool {
    !*value
}

impl Record {
    pub fn committed(
        item: impl Into<String>,
        version: impl Into<String>,
        output: Option<OutputRef>,
    ) -> Self {
        Self {
            item: item.into(),
            version: Some(version.into()),
            outcome: Outcome::Committed,
            output,
            error: None,
            reason: None,
            deferred: false,
            retry_fingerprint: None,
            discard_output: false,
        }
    }

    pub fn deleted(item: impl Into<String>) -> Self {
        Self {
            item: item.into(),
            version: None,
            outcome: Outcome::Deleted,
            output: None,
            error: None,
            reason: None,
            deferred: false,
            retry_fingerprint: None,
            discard_output: false,
        }
    }

    pub fn skipped(item: impl Into<String>, version: impl Into<String>, reason: &str) -> Self {
        Self {
            item: item.into(),
            version: Some(version.into()),
            outcome: Outcome::Skipped,
            output: None,
            error: None,
            reason: Some(reason.to_string()),
            deferred: false,
            retry_fingerprint: None,
            discard_output: false,
        }
    }

    pub fn failed(
        item: impl Into<String>,
        version: Option<&str>,
        error: impl Into<String>,
    ) -> Self {
        Self::failed_with(item, version, error, false, None, false)
    }

    pub fn failed_with(
        item: impl Into<String>,
        version: Option<&str>,
        error: impl Into<String>,
        deferred: bool,
        retry_fingerprint: Option<String>,
        discard_output: bool,
    ) -> Self {
        Self {
            item: item.into(),
            version: version.map(str::to_string),
            outcome: Outcome::Failed,
            output: None,
            error: Some(error.into()),
            reason: None,
            deferred,
            retry_fingerprint,
            discard_output,
        }
    }
}

#[derive(Deserialize)]
struct RawRecord {
    #[serde(alias = "path")]
    item: String,
    #[serde(default, alias = "content_hash")]
    version: Option<String>,
    #[serde(default)]
    outcome: Option<Outcome>,
    #[serde(default)]
    output: Option<OutputRef>,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    reason: Option<String>,
    #[serde(default)]
    deferred: bool,
    #[serde(default)]
    retry_fingerprint: Option<String>,
    #[serde(default)]
    discard_output: bool,
}

impl Record {
    fn parse(line: &str) -> std::result::Result<Self, String> {
        let raw: RawRecord = serde_json::from_str(line).map_err(|error| error.to_string())?;
        let outcome = raw.outcome.unwrap_or(if raw.version.is_some() {
            Outcome::Committed
        } else {
            Outcome::Deleted
        });
        if raw.version.is_none() && matches!(outcome, Outcome::Committed | Outcome::Skipped) {
            let kind = if outcome == Outcome::Skipped {
                "skipped"
            } else {
                "committed"
            };
            return Err(format!("{kind} record for {:?} has no version", raw.item));
        }
        Ok(Self {
            item: raw.item,
            version: raw.version,
            outcome,
            output: raw.output,
            error: raw.error,
            reason: raw.reason,
            deferred: raw.deferred,
            retry_fingerprint: raw.retry_fingerprint,
            discard_output: raw.discard_output,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Committed,
    Superseded,
    Unseen,
}

#[derive(Debug, Clone)]
pub struct Ledger {
    pub header: RunHeader,
    pub torn_tail: bool,
    done: BTreeMap<String, Record>,
    skipped: BTreeMap<String, Record>,
    failed: BTreeMap<String, Record>,
}

impl Ledger {
    pub fn new(header: RunHeader) -> Self {
        Self {
            header,
            torn_tail: false,
            done: BTreeMap::new(),
            skipped: BTreeMap::new(),
            failed: BTreeMap::new(),
        }
    }

    pub fn apply(&mut self, record: Record) {
        match record.outcome {
            Outcome::Committed | Outcome::Deleted => {
                self.failed.remove(&record.item);
                self.skipped.remove(&record.item);
                self.done.insert(record.item.clone(), record);
            }
            Outcome::Skipped => {
                self.failed.remove(&record.item);
                self.done.remove(&record.item);
                self.skipped.insert(record.item.clone(), record);
            }
            Outcome::Failed => {
                if record.discard_output {
                    self.done.remove(&record.item);
                    self.skipped.remove(&record.item);
                }
                self.failed.insert(record.item.clone(), record);
            }
        }
    }

    pub fn done(&self, item: &str) -> Option<&Record> {
        self.done.get(item)
    }

    pub fn skipped(&self, item: &str) -> Option<&Record> {
        self.skipped.get(item)
    }

    pub fn failed(&self, item: &str) -> Option<&Record> {
        self.failed.get(item)
    }

    pub fn status(&self, item: &str, version: Option<&str>) -> Status {
        match self.done.get(item) {
            None => Status::Unseen,
            Some(record) => {
                let same = match version {
                    Some(version) => {
                        record.outcome == Outcome::Committed
                            && record.version.as_deref() == Some(version)
                    }
                    None => record.outcome == Outcome::Deleted,
                };
                if same {
                    Status::Committed
                } else {
                    Status::Superseded
                }
            }
        }
    }

    pub fn records(&self) -> impl Iterator<Item = &Record> {
        self.done
            .values()
            .chain(self.skipped.values())
            .chain(self.failed.values())
    }

    pub fn is_empty(&self) -> bool {
        self.done.is_empty() && self.skipped.is_empty() && self.failed.is_empty()
    }
}

#[derive(Debug)]
pub enum Load {
    Absent,
    Invalid(String),
    Loaded(Box<Ledger>),
}

impl Load {
    pub fn into_ledger(self, path: &Path) -> Option<Ledger> {
        match self {
            Load::Loaded(ledger) => Some(*ledger),
            Load::Absent => None,
            Load::Invalid(reason) => {
                tracing::warn!(
                    path = %path.display(),
                    %reason,
                    "discarding an unusable progress log; its work will be redone"
                );
                None
            }
        }
    }
}

pub const DEFAULT_SYNC_EVERY: usize = 64;

pub struct Journal {
    file: File,
    unsynced: usize,
    sync_every: usize,
}

impl Drop for Journal {
    fn drop(&mut self) {
        if self.unsynced > 0 {
            let _ = self.file.sync_data();
            self.unsynced = 0;
        }
    }
}

impl Journal {
    pub fn create(path: &Path, header: &RunHeader, carried: Option<&Ledger>) -> Result<Self> {
        let mut content = serde_json::to_string(header)?;
        content.push('\n');
        for record in carried.into_iter().flat_map(Ledger::records) {
            content.push_str(&serde_json::to_string(record)?);
            content.push('\n');
        }
        atomic_write(path, content.as_bytes())?;
        let file = OpenOptions::new().append(true).open(path)?;
        Ok(Self {
            file,
            unsynced: 0,
            sync_every: DEFAULT_SYNC_EVERY,
        })
    }

    pub fn sync(&mut self) -> Result<()> {
        if self.unsynced > 0 {
            self.file.sync_data()?;
            self.unsynced = 0;
        }
        Ok(())
    }

    pub fn append(&mut self, records: &[Record]) -> Result<()> {
        if records.is_empty() {
            return Ok(());
        }
        #[cfg(test)]
        if append_fault_fires() {
            return Err(MinSyncError::Other(
                "injected crash before journal append".to_string(),
            ));
        }
        let mut buffer = String::new();
        for record in records {
            buffer.push_str(&serde_json::to_string(record)?);
            buffer.push('\n');
        }
        self.file.write_all(buffer.as_bytes())?;
        self.unsynced += records.len();
        if self.unsynced >= self.sync_every {
            self.sync()?;
        }
        Ok(())
    }

    pub fn load(path: &Path) -> Load {
        let bytes = match std::fs::read(path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Load::Absent,
            Err(error) => return Load::Invalid(format!("unreadable: {error}")),
        };
        let Ok(content) = String::from_utf8(bytes) else {
            return Load::Invalid("not valid UTF-8".to_string());
        };
        let mut lines = content.split_inclusive('\n');
        let Some(first) = lines.next() else {
            return Load::Invalid("empty".to_string());
        };
        if !first.ends_with('\n') {
            return Load::Invalid("torn header".to_string());
        }
        let header: RunHeader = match serde_json::from_str(first.trim_end()) {
            Ok(header) => header,
            Err(error) => return Load::Invalid(format!("bad header: {error}")),
        };
        if header.format < legacy_format() || header.format > FORMAT_VERSION {
            return Load::Invalid(format!(
                "format {} is outside the supported range {}..={FORMAT_VERSION}",
                header.format,
                legacy_format()
            ));
        }
        let mut ledger = Ledger::new(header);
        for (index, line) in lines.enumerate() {
            if !line.ends_with('\n') {
                ledger.torn_tail = true;
                break;
            }
            match Record::parse(line.trim_end()) {
                Ok(record) => ledger.apply(record),
                Err(error) => {
                    return Load::Invalid(format!("corrupt record on line {}: {error}", index + 2))
                }
            }
        }
        Load::Loaded(Box::new(ledger))
    }

    pub fn remove(path: &Path) -> Result<()> {
        match std::fs::remove_file(path) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(MinSyncError::Io(error)),
        }
    }
}

#[cfg(test)]
thread_local! {
    static APPEND_FAULT: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn fail_append_after(successful: usize) {
    APPEND_FAULT.with(|fault| fault.set(Some(successful)));
}

#[cfg(test)]
fn append_fault_fires() -> bool {
    APPEND_FAULT.with(|fault| match fault.get() {
        Some(0) => {
            fault.set(None);
            true
        }
        Some(remaining) => {
            fault.set(Some(remaining - 1));
            false
        }
        None => false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn header() -> RunHeader {
        RunHeader {
            format: FORMAT_VERSION,
            source_id: "s".into(),
            stage: "vector".into(),
            run_token: "tok".into(),
            full: false,
            baseline: "sha256:from".into(),
            fingerprint: "fp".into(),
            created_at: "2026-10-24T00:00:00Z".into(),
        }
    }

    fn output(path: &str) -> OutputRef {
        OutputRef {
            path: path.into(),
            size: 3,
            digest: "sha256:abc".into(),
            mtime_ns: 7,
        }
    }

    fn load_ledger(path: &std::path::Path) -> Ledger {
        match Journal::load(path) {
            Load::Loaded(ledger) => *ledger,
            other => panic!("expected a loaded ledger, got {other:?}"),
        }
    }

    fn log_path(dir: &tempfile::TempDir) -> std::path::PathBuf {
        dir.path().join(JOURNAL_FILE)
    }

    #[test]
    fn roundtrip_and_status_requires_matching_version() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = log_path(&dir);
        let mut journal = Journal::create(&path, &header(), None).expect("create");
        journal
            .append(&[
                Record::committed("a.txt", "h1", Some(output("out/a.md"))),
                Record::deleted("gone.txt"),
            ])
            .expect("append");

        let ledger = load_ledger(&path);
        assert_eq!(ledger.header, header());
        assert!(!ledger.torn_tail);
        assert_eq!(ledger.status("a.txt", Some("h1")), Status::Committed);
        assert_eq!(
            ledger.status("a.txt", Some("h2")),
            Status::Superseded,
            "changed since"
        );
        assert_eq!(ledger.status("gone.txt", None), Status::Committed);
        assert_eq!(ledger.status("gone.txt", Some("h1")), Status::Superseded);
        assert_eq!(ledger.status("other.txt", Some("h1")), Status::Unseen);
        assert_eq!(
            ledger.done("a.txt").and_then(|r| r.output.clone()),
            Some(output("out/a.md"))
        );
    }

    #[test]
    fn logs_written_before_the_core_existed_still_resume() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = log_path(&dir);
        std::fs::write(
            &path,
            concat!(
                r#"{"source_id":"s","sync_token":"tok","full":false,"manifest_hash_from":"sha256:from","config_fingerprint":"fp"}"#,
                "\n",
                r#"{"path":"a.txt","content_hash":"h1"}"#,
                "\n",
                r#"{"path":"gone.txt","content_hash":null}"#,
                "\n",
            ),
        )
        .expect("write legacy log");

        let ledger = load_ledger(&path);
        assert_eq!(ledger.header.run_token, "tok");
        assert_eq!(ledger.header.baseline, "sha256:from");
        assert_eq!(ledger.header.fingerprint, "fp");
        assert_eq!(ledger.header.stage, "vector");
        assert_eq!(ledger.status("a.txt", Some("h1")), Status::Committed);
        assert_eq!(ledger.status("gone.txt", None), Status::Committed);
        let expected = RunHeader {
            format: ledger.header.format,
            created_at: ledger.header.created_at.clone(),
            ..header()
        };
        assert!(ledger.header.resumes(&expected));
    }

    #[test]
    fn torn_final_record_is_ignored_but_earlier_records_survive() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = log_path(&dir);
        let mut journal = Journal::create(&path, &header(), None).expect("create");
        journal
            .append(&[Record::committed("a.txt", "h1", None)])
            .expect("append");
        let mut raw = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .expect("open");
        raw.write_all(br#"{"item":"b.txt","version":"h2","outcome":"comm"#)
            .expect("torn");

        let ledger = load_ledger(&path);
        assert!(ledger.torn_tail);
        assert_eq!(ledger.status("a.txt", Some("h1")), Status::Committed);
        assert_eq!(ledger.status("b.txt", Some("h2")), Status::Unseen);
    }

    #[test]
    fn a_complete_looking_torn_record_without_newline_is_not_trusted() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = log_path(&dir);
        let header_line = serde_json::to_string(&header()).expect("header");
        std::fs::write(
            &path,
            format!(
                "{header_line}\n{{\"item\":\"a.txt\",\"version\":\"h1\",\"outcome\":\"committed\"}}"
            ),
        )
        .expect("write");

        let ledger = load_ledger(&path);
        assert!(ledger.torn_tail);
        assert_eq!(ledger.status("a.txt", Some("h1")), Status::Unseen);
    }

    #[test]
    fn corrupt_middle_record_discards_the_ledger() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = log_path(&dir);
        let header_line = serde_json::to_string(&header()).expect("header");
        std::fs::write(
            &path,
            format!(
                "{header_line}\n{{\"item\":\"a.txt\",\"version\":\"h1\",\"outcome\":\"committed\"}}\nnot json\n{{\"item\":\"b.txt\",\"version\":\"h2\",\"outcome\":\"committed\"}}\n"
            ),
        )
        .expect("write");
        assert!(matches!(Journal::load(&path), Load::Invalid(_)));
    }

    #[test]
    fn absent_empty_and_header_less_logs_mean_redo() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = log_path(&dir);
        assert!(matches!(Journal::load(&path), Load::Absent));

        std::fs::write(&path, "").expect("write empty");
        assert!(matches!(Journal::load(&path), Load::Invalid(_)));

        std::fs::write(&path, "{\"item\":\"a\"}\n").expect("write header-less");
        assert!(matches!(Journal::load(&path), Load::Invalid(_)));

        std::fs::write(&path, r#"{"source_id":"s","sta"#).expect("write torn header");
        assert!(matches!(Journal::load(&path), Load::Invalid(_)));
    }

    #[test]
    fn an_unsupported_older_ledger_format_is_not_trusted() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = log_path(&dir);
        let mut zero = header();
        zero.format = 0;
        std::fs::write(
            &path,
            format!("{}\n", serde_json::to_string(&zero).expect("header")),
        )
        .expect("write");
        assert!(matches!(Journal::load(&path), Load::Invalid(_)));
    }

    #[test]
    fn a_newer_ledger_format_is_not_trusted() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = log_path(&dir);
        let mut newer = header();
        newer.format = FORMAT_VERSION + 1;
        std::fs::write(
            &path,
            format!("{}\n", serde_json::to_string(&newer).expect("header")),
        )
        .expect("write");
        assert!(matches!(Journal::load(&path), Load::Invalid(_)));
    }

    #[test]
    fn a_commit_without_a_source_version_is_corrupt() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = log_path(&dir);
        let header_line = serde_json::to_string(&header()).expect("header");
        std::fs::write(
            &path,
            format!("{header_line}\n{{\"item\":\"a.txt\",\"outcome\":\"committed\"}}\n"),
        )
        .expect("write");
        assert!(matches!(Journal::load(&path), Load::Invalid(_)));
    }

    #[test]
    fn a_failure_never_marks_an_item_done_and_keeps_the_earlier_commit() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = log_path(&dir);
        let mut journal = Journal::create(&path, &header(), None).expect("create");
        journal
            .append(&[
                Record::committed("a.txt", "h1", Some(output("out/a.md"))),
                Record::failed("a.txt", Some("h2"), "parser crashed"),
                Record::failed("b.txt", Some("h9"), "unreadable"),
            ])
            .expect("append");

        let ledger = load_ledger(&path);
        assert_eq!(
            ledger.status("a.txt", Some("h1")),
            Status::Committed,
            "the previous valid output stays recorded"
        );
        assert_eq!(ledger.status("a.txt", Some("h2")), Status::Superseded);
        assert_eq!(ledger.status("b.txt", Some("h9")), Status::Unseen);
        assert_eq!(
            ledger.failed("a.txt").and_then(|r| r.error.as_deref()),
            Some("parser crashed")
        );
        assert!(ledger.failed("b.txt").is_some());
    }

    #[test]
    fn a_later_commit_or_delete_clears_the_recorded_failure() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = log_path(&dir);
        let mut journal = Journal::create(&path, &header(), None).expect("create");
        journal
            .append(&[
                Record::failed("a.txt", Some("h1"), "boom"),
                Record::failed("b.txt", Some("h1"), "boom"),
                Record::committed("a.txt", "h1", None),
                Record::deleted("b.txt"),
            ])
            .expect("append");

        let ledger = load_ledger(&path);
        assert!(ledger.failed("a.txt").is_none());
        assert!(ledger.failed("b.txt").is_none());
        assert_eq!(ledger.status("a.txt", Some("h1")), Status::Committed);
    }

    #[test]
    fn create_rewrites_carried_records_atomically_in_item_order() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = log_path(&dir);
        let mut journal = Journal::create(&path, &header(), None).expect("create");
        journal
            .append(&[
                Record::committed("z.txt", "h1", None),
                Record::committed("a.txt", "h2", None),
                Record::failed("m.txt", Some("h3"), "boom"),
            ])
            .expect("append");
        drop(journal);
        let carried = load_ledger(&path);

        let mut journal = Journal::create(&path, &header(), Some(&carried)).expect("recreate");
        journal
            .append(&[Record::committed("b.txt", "h4", None)])
            .expect("append");

        let text = std::fs::read_to_string(&path).expect("read");
        let items: Vec<String> = text
            .lines()
            .skip(1)
            .map(|line| {
                serde_json::from_str::<serde_json::Value>(line).expect("json")["item"]
                    .as_str()
                    .expect("item")
                    .to_string()
            })
            .collect();
        assert_eq!(items, ["a.txt", "z.txt", "m.txt", "b.txt"]);
        let ledger = load_ledger(&path);
        assert_eq!(ledger.status("a.txt", Some("h2")), Status::Committed);
        assert_eq!(ledger.status("b.txt", Some("h4")), Status::Committed);
        assert!(ledger.failed("m.txt").is_some());
    }

    #[test]
    fn create_drops_a_torn_tail_instead_of_appending_to_it() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = log_path(&dir);
        let mut journal = Journal::create(&path, &header(), None).expect("create");
        journal
            .append(&[Record::committed("a.txt", "h1", None)])
            .expect("append");
        drop(journal);
        let mut raw = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .expect("open");
        raw.write_all(b"{\"item\":\"b.txt\",\"vers").expect("torn");
        drop(raw); // Windows cannot replace a file another handle holds open
        let carried = load_ledger(&path);

        let mut journal = Journal::create(&path, &header(), Some(&carried)).expect("recreate");
        journal
            .append(&[Record::committed("c.txt", "h3", None)])
            .expect("append");

        let ledger = load_ledger(&path);
        assert!(
            !ledger.torn_tail,
            "{}",
            std::fs::read_to_string(&path).unwrap()
        );
        assert_eq!(ledger.status("a.txt", Some("h1")), Status::Committed);
        assert_eq!(ledger.status("c.txt", Some("h3")), Status::Committed);
    }

    #[test]
    fn appending_costs_only_the_new_records() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = log_path(&dir);
        let mut journal = Journal::create(&path, &header(), None).expect("create");
        for index in 0..500 {
            journal
                .append(&[Record::committed(format!("f{index}"), "h", None)])
                .expect("append");
        }
        let before = std::fs::metadata(&path).expect("stat").len();
        let record = Record::committed("one-more", "h", None);
        let expected = serde_json::to_string(&record).expect("json").len() as u64 + 1;
        journal.append(&[record]).expect("append");
        let after = std::fs::metadata(&path).expect("stat").len();
        assert_eq!(after - before, expected, "append must not rewrite history");
    }

    #[test]
    fn resumes_only_for_the_same_run_identity() {
        let base = header();
        let mut other_token = base.clone();
        other_token.run_token = "different".into();
        other_token.created_at = "later".into();
        assert!(
            base.resumes(&other_token),
            "token and time are not identity"
        );

        for mutate in [
            |h: &mut RunHeader| h.source_id = "other".into(),
            |h: &mut RunHeader| h.stage = "parse".into(),
            |h: &mut RunHeader| h.full = true,
            |h: &mut RunHeader| h.baseline = "sha256:other".into(),
            |h: &mut RunHeader| h.fingerprint = "other".into(),
        ] {
            let mut changed = base.clone();
            mutate(&mut changed);
            assert!(!base.resumes(&changed), "{changed:?}");
        }
    }

    #[test]
    fn remove_is_idempotent() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = log_path(&dir);
        Journal::create(&path, &header(), None).expect("create");
        Journal::remove(&path).expect("remove");
        Journal::remove(&path).expect("remove again");
        assert!(!path.exists());
    }

    #[test]
    fn omissions_and_deferred_failures_round_trip() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = log_path(&dir);
        let mut journal = Journal::create(&path, &header(), None).expect("create");
        journal
            .append(&[
                Record::skipped("a.txt", "h1", "unsupported"),
                Record::failed_with(
                    "b.txt",
                    Some("h2"),
                    "bad xref",
                    true,
                    Some("retry-1".into()),
                    false,
                ),
                Record::failed_with("c.txt", Some("h3"), "corrupt", false, None, true),
                Record::committed("d.txt", "h1", Some(output("out/d.md"))),
            ])
            .expect("append");

        let ledger = load_ledger(&path);
        let omission = ledger.skipped("a.txt").expect("omission");
        assert_eq!(omission.version.as_deref(), Some("h1"));
        assert_eq!(omission.reason.as_deref(), Some("unsupported"));
        assert_eq!(omission.outcome, Outcome::Skipped);
        assert!(
            ledger.done("a.txt").is_none(),
            "an omission is not a completion"
        );
        assert!(ledger.failed("a.txt").is_none());
        let deferred = ledger.failed("b.txt").expect("deferred failure");
        assert!(deferred.deferred);
        assert_eq!(deferred.retry_fingerprint.as_deref(), Some("retry-1"));
        let discarding = ledger.failed("c.txt").expect("discarding failure");
        assert!(discarding.discard_output, "the flag survives");
        assert!(!deferred.discard_output, "not an ordinary one");
        assert!(ledger.done("d.txt").is_some());
        assert_eq!(ledger.records().count(), 4);
    }

    #[test]
    fn an_omission_without_a_version_is_corrupt() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = log_path(&dir);
        let header_line = serde_json::to_string(&header()).expect("header");
        std::fs::write(
            &path,
            format!(
                "{header_line}\n{{\"item\":\"a.txt\",\"outcome\":\"skipped\",\"reason\":\"x\"}}\n"
            ),
        )
        .expect("write");
        assert!(matches!(Journal::load(&path), Load::Invalid(_)));
    }

    #[test]
    fn a_commit_replaces_an_omission_and_a_discarding_failure_drops_the_completion() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = log_path(&dir);
        let mut journal = Journal::create(&path, &header(), None).expect("create");
        journal
            .append(&[
                Record::skipped("a.txt", "h1", "unsupported"),
                Record::committed("a.txt", "h1", Some(output("a.md"))),
                Record::skipped("b.txt", "h1", "unsupported"),
                Record::failed_with("b.txt", Some("h2"), "corrupt", false, None, true),
                Record::skipped("c.txt", "h1", "unsupported"),
                Record::failed("c.txt", Some("h2"), "boom"),
            ])
            .expect("append");

        let ledger = load_ledger(&path);
        assert!(ledger.skipped("a.txt").is_none(), "a commit wins");
        assert_eq!(ledger.status("a.txt", Some("h1")), Status::Committed);
        assert!(
            ledger.skipped("b.txt").is_none(),
            "a failure that discarded the output clears the omission too"
        );
        assert!(ledger.failed("b.txt").is_some());
        assert!(
            ledger.skipped("c.txt").is_some(),
            "an ordinary failure leaves the omission recorded"
        );
    }
}
