use super::journal::{Journal, Ledger, OutputRef, RunHeader, JOURNAL_FILE};
use super::plan::{plan, Decision, PlanInput, SourceItem};
use super::snapshot::{Snapshot, SNAPSHOT_FILE};
use super::stage::{
    mtime_ns, output_matches, tally, validate_items, validate_spec, Counts, StageSpec, VerifyMode,
};
use crate::error::{MinSyncError, Result};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

pub struct Preview {
    pub counts: Counts,
    pub decisions: Vec<Decision>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Inspection {
    pub items: Vec<InspectedItem>,
    pub failed: Vec<InspectedFailure>,
    pub skipped: Vec<InspectedSkip>,
    pub known: Vec<InspectedKnown>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InspectedItem {
    pub key: String,
    pub version: String,
    pub fingerprint: String,
    pub output: OutputRef,
    pub updated_at: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InspectedFailure {
    pub key: String,
    pub version: Option<String>,
    pub error: String,
    pub deferred: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InspectedSkip {
    pub key: String,
    pub version: String,
    pub fingerprint: String,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InspectedKnown {
    pub key: String,
    pub version: Option<String>,
}

pub fn preview(
    state_dir: &Path,
    spec: &StageSpec,
    items: &[SourceItem],
    unknown: &[String],
) -> Result<Preview> {
    validate_spec(spec)?;
    let (_items, unknown_set) = validate_items(items, unknown.to_vec())?;
    let (snapshot, journal) = capture(state_dir, &spec.stage, &spec.source_id)?;
    let expected = RunHeader::new(
        &spec.stage,
        &spec.source_id,
        spec.full,
        &snapshot.hash(),
        &spec.fingerprint,
    );
    let ledger = journal
        .filter(|ledger| ledger.header.resumes(&expected))
        .unwrap_or_else(|| Ledger::new(expected));
    let root = canonical_root(&spec.output_root);
    let verify = spec.verify;
    let decisions = plan(&PlanInput {
        items,
        unknown: &unknown_set,
        fingerprint: &spec.fingerprint,
        retry_fingerprint: spec.retry_fingerprint.as_deref(),
        full: spec.full,
        retry_failed: spec.retry_failed,
        snapshot: &snapshot,
        ledger: &ledger,
        output_ok: &|output| output_matches(&root, output, verify),
    });
    let mut counts = Counts::default();
    for decision in &decisions {
        tally(&mut counts, decision);
    }
    Ok(Preview { counts, decisions })
}

pub fn inspect(
    state_dir: &Path,
    stage: &str,
    source_id: &str,
    output_root: &Path,
    verify: VerifyMode,
) -> Result<Inspection> {
    let (mut durable, ledger) = capture(state_dir, stage, source_id)?;
    if let Some(ledger) = ledger {
        let fingerprint = ledger.header.fingerprint.clone();
        for record in ledger.records() {
            durable.apply_record(record, &fingerprint);
        }
    }
    let root = canonical_root(output_root);
    let items = durable
        .items
        .iter()
        .filter_map(|(key, item)| {
            let nanos = verified_mtime(&root, &item.output, verify)?;
            Some(InspectedItem {
                key: key.clone(),
                version: item.version.clone(),
                fingerprint: item.fingerprint.clone(),
                output: item.output.clone(),
                updated_at: rfc3339(nanos),
            })
        })
        .collect();
    let failed = durable
        .failed
        .iter()
        .map(|(key, failure)| InspectedFailure {
            key: key.clone(),
            version: failure.version.clone(),
            error: failure.error.clone(),
            deferred: failure.deferred,
        })
        .collect();
    let skipped = durable
        .skipped
        .iter()
        .map(|(key, skipped)| InspectedSkip {
            key: key.clone(),
            version: skipped.version.clone(),
            fingerprint: skipped.fingerprint.clone(),
            reason: skipped.reason.clone(),
        })
        .collect();
    let version_of = |key: &String| {
        durable
            .failed
            .get(key)
            .and_then(|failure| failure.version.clone())
            .or_else(|| {
                durable
                    .skipped
                    .get(key)
                    .map(|skipped| skipped.version.clone())
            })
            .or_else(|| durable.items.get(key).map(|item| item.version.clone()))
    };
    let mut durable_keys: BTreeSet<&String> = BTreeSet::new();
    durable_keys.extend(durable.items.keys());
    durable_keys.extend(durable.skipped.keys());
    durable_keys.extend(durable.failed.keys());
    let known = durable_keys
        .into_iter()
        .map(|key| InspectedKnown {
            key: key.clone(),
            version: version_of(key),
        })
        .collect();
    Ok(Inspection {
        items,
        failed,
        skipped,
        known,
    })
}

const CAPTURE_ATTEMPTS: usize = 3;

fn capture(state_dir: &Path, stage: &str, source_id: &str) -> Result<(Snapshot, Option<Ledger>)> {
    let path = state_dir.join(SNAPSHOT_FILE);
    let mut revision = std::fs::read(&path).ok();
    let mut snapshot = load_snapshot(state_dir, stage, source_id)?;
    for _ in 0..CAPTURE_ATTEMPTS {
        #[cfg(test)]
        capture_hook();
        let ledger = active_ledger(state_dir, &snapshot, stage, source_id);
        let after = std::fs::read(&path).ok();
        if after == revision {
            return Ok((snapshot, ledger));
        }
        revision = after;
        snapshot = load_snapshot(state_dir, stage, source_id)?;
    }
    tracing::debug!(
        state_dir = %state_dir.display(),
        "the snapshot kept moving while it was captured; answering from it alone"
    );
    Ok((snapshot, None))
}

#[cfg(test)]
thread_local! {
    static CAPTURE_HOOK: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
        std::cell::RefCell::new(None);
}

#[cfg(test)]
fn interrupt_capture(action: impl FnOnce() + 'static) {
    CAPTURE_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(action)));
}

#[cfg(test)]
fn capture_hook() {
    CAPTURE_HOOK.with(|slot| {
        if let Some(action) = slot.borrow_mut().take() {
            action();
        }
    });
}

fn load_snapshot(state_dir: &Path, stage: &str, source_id: &str) -> Result<Snapshot> {
    let Some(snapshot) = Snapshot::load(&state_dir.join(SNAPSHOT_FILE))? else {
        return Ok(Snapshot::new(stage, source_id));
    };
    if snapshot.source_id != source_id || snapshot.stage != stage {
        return Err(MinSyncError::stage(
            "source_mismatch",
            format!(
                "{} holds stage {:?} of source {:?}, not stage {:?} of source {:?}",
                state_dir.display(),
                snapshot.stage,
                snapshot.source_id,
                stage,
                source_id
            ),
        ));
    }
    Ok(snapshot)
}

fn active_ledger(
    state_dir: &Path,
    snapshot: &Snapshot,
    stage: &str,
    source_id: &str,
) -> Option<Ledger> {
    let path = state_dir.join(JOURNAL_FILE);
    Journal::load(&path).into_ledger(&path).filter(|ledger| {
        ledger
            .header
            .resumes_baseline(source_id, stage, &snapshot.hash())
    })
}

fn canonical_root(root: &Path) -> PathBuf {
    if let Ok(real) = root.canonicalize() {
        return real;
    }
    root.to_path_buf()
}

fn verified_mtime(root: &Path, output: &OutputRef, mode: VerifyMode) -> Option<u128> {
    if !output_matches(root, output, mode) {
        return None;
    }
    Some(if output.mtime_ns != 0 {
        output.mtime_ns
    } else {
        std::fs::symlink_metadata(root.join(&output.path)).map_or(0, |metadata| mtime_ns(&metadata))
    })
}

fn rfc3339(nanos: u128) -> String {
    let seconds = (nanos / 1_000_000_000).min(i64::MAX as u128) as i64;
    let subsec = (nanos % 1_000_000_000) as u32;
    chrono::DateTime::from_timestamp(seconds, subsec)
        .map_or_else(String::new, |time| time.to_rfc3339())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::incremental::journal::{Load, Record};
    use crate::incremental::stage::{OutputClaim, StageRun};

    struct Env {
        _dir: tempfile::TempDir,
        state: PathBuf,
        out: PathBuf,
    }

    fn env() -> Env {
        let dir = tempfile::tempdir().expect("tempdir");
        let out = dir.path().join("out");
        std::fs::create_dir_all(&out).expect("output root");
        Env {
            state: dir.path().join("state"),
            _dir: dir,
            out,
        }
    }

    fn spec(env: &Env) -> StageSpec {
        StageSpec {
            stage: "parse".into(),
            source_id: "corpus".into(),
            fingerprint: "parser-1".into(),
            retry_fingerprint: None,
            retry_failed: false,
            output_root: env.out.clone(),
            full: false,
            verify: VerifyMode::Fast,
            wait: false,
        }
    }

    fn items(list: &[(&str, &str)]) -> Vec<SourceItem> {
        list.iter()
            .map(|(key, version)| SourceItem {
                key: key.to_string(),
                version: version.to_string(),
            })
            .collect()
    }

    fn produce(env: &Env, run: &mut StageRun, key: &str, version: &str, content: &str) {
        let rel = format!("{key}.md");
        std::fs::write(env.out.join(&rel), content).expect("write output");
        let claim = OutputClaim {
            path: rel,
            size: None,
            digest: None,
        };
        run.commit(key, version, None, &claim)
            .unwrap_or_else(|error| panic!("commit {key}: {error}"));
    }

    fn mid_run(env: &Env) -> (PathBuf, Record, String) {
        let (mut run, _) =
            StageRun::open(&env.state, spec(env), items(&[("a", "v1")]), vec![]).expect("open");
        produce(env, &mut run, "a", "v1", "alpha");
        run.finish().expect("finish");

        let (mut run, _) = StageRun::open(
            &env.state,
            spec(env),
            items(&[("a", "v1"), ("b", "v1")]),
            vec![],
        )
        .expect("open");
        produce(env, &mut run, "b", "v1", "beta");
        drop(run);

        let journal = env.state.join(JOURNAL_FILE);
        let ledger = match Journal::load(&journal) {
            Load::Loaded(ledger) => ledger,
            other => panic!("expected a ledger, got {other:?}"),
        };
        let record = ledger.done("b").expect("b was committed").clone();
        (journal, record, ledger.header.fingerprint.clone())
    }

    fn finish_inside_capture(env: &Env, record: Record, fingerprint: String, journal: PathBuf) {
        let snapshot = env.state.join(SNAPSHOT_FILE);
        interrupt_capture(move || {
            let mut finished = Snapshot::load(&snapshot).expect("load").expect("snapshot");
            finished.apply_record(&record, &fingerprint);
            finished.save(&snapshot).expect("save");
            Journal::remove(&journal).expect("remove the journal");
        });
    }

    fn keys(items: &[InspectedItem]) -> Vec<String> {
        items.iter().map(|item| item.key.clone()).collect()
    }

    #[test]
    fn a_capture_reads_the_journal_of_a_run_that_has_not_finished() {
        let env = env();
        mid_run(&env);
        let state =
            inspect(&env.state, "parse", "corpus", &env.out, VerifyMode::Fast).expect("inspect");
        assert_eq!(keys(&state.items), vec!["a".to_string(), "b".to_string()]);
    }

    #[test]
    fn a_finish_inside_a_capture_is_not_missed_by_inspect() {
        let env = env();
        let (journal, record, fingerprint) = mid_run(&env);
        finish_inside_capture(&env, record, fingerprint, journal.clone());

        let state =
            inspect(&env.state, "parse", "corpus", &env.out, VerifyMode::Fast).expect("inspect");
        assert_eq!(
            keys(&state.items),
            vec!["a".to_string(), "b".to_string()],
            "the capture retries instead of answering from the replaced snapshot"
        );
        assert!(!journal.exists(), "the emulated finish removed the journal");
    }

    #[test]
    fn a_finish_inside_a_capture_is_not_missed_by_plan() {
        let env = env();
        let (journal, record, fingerprint) = mid_run(&env);
        finish_inside_capture(&env, record, fingerprint, journal);

        let source = items(&[("a", "v1"), ("b", "v1")]);
        let planned = preview(&env.state, &spec(&env), &source, &[]).expect("preview");
        assert_eq!(
            planned.counts.process, 0,
            "both completions are already committed"
        );
        assert_eq!(planned.counts.skip, 2);
        assert_eq!(planned.decisions.len(), 2);
    }

    #[test]
    fn inspect_known_lists_every_held_key_without_another_claim_or_a_write() {
        use crate::incremental::snapshot::{FailedItem, SkippedItem, SnapshotItem};

        let env = env();
        std::fs::create_dir_all(&env.state).expect("state dir");
        let snapshot_path = env.state.join(SNAPSHOT_FILE);

        let gone = |path: &str| OutputRef {
            path: path.into(),
            size: 5,
            digest: "sha256:missing".into(),
            mtime_ns: 0,
        };
        let failure = |version: Option<&str>, deferred: bool| FailedItem {
            version: version.map(str::to_string),
            error: "boom".into(),
            fingerprint: Some("parser-1".into()),
            deferred,
            retry_fingerprint: None,
        };
        let mut snapshot = Snapshot::new("parse", "corpus");
        snapshot.items.insert(
            "a".into(),
            SnapshotItem {
                version: "a1".into(),
                fingerprint: "parser-1".into(),
                output: gone("a.md"),
            },
        );
        snapshot
            .failed
            .insert("c".into(), failure(Some("c1"), false));
        snapshot.skipped.insert(
            "d".into(),
            SkippedItem {
                version: "d1".into(),
                fingerprint: "parser-1".into(),
                reason: "unsupported type".into(),
            },
        );
        snapshot.failed.insert(
            "e".into(),
            FailedItem {
                version: None,
                error: "legacy".into(),
                fingerprint: None,
                deferred: false,
                retry_fingerprint: None,
            },
        );
        snapshot
            .failed
            .insert("f".into(), failure(Some("f1"), true));
        snapshot.items.insert(
            "g".into(),
            SnapshotItem {
                version: "g1".into(),
                fingerprint: "parser-1".into(),
                output: gone("g.md"),
            },
        );
        snapshot
            .failed
            .insert("g".into(), failure(Some("g2"), false));
        snapshot.save(&snapshot_path).expect("save");
        let before = std::fs::read(&snapshot_path).expect("snapshot");

        let state =
            inspect(&env.state, "parse", "corpus", &env.out, VerifyMode::Fast).expect("inspect");

        assert!(state.items.is_empty(), "{:?}", state.items);
        assert_eq!(state.skipped.len(), 1);
        assert_eq!(
            state
                .failed
                .iter()
                .map(|failure| failure.key.as_str())
                .collect::<Vec<_>>(),
            vec!["c", "e", "f", "g"]
        );
        assert_eq!(
            state.known,
            vec![
                InspectedKnown {
                    key: "a".into(),
                    version: Some("a1".into()),
                },
                InspectedKnown {
                    key: "c".into(),
                    version: Some("c1".into()),
                },
                InspectedKnown {
                    key: "d".into(),
                    version: Some("d1".into()),
                },
                InspectedKnown {
                    key: "e".into(),
                    version: None,
                },
                InspectedKnown {
                    key: "f".into(),
                    version: Some("f1".into()),
                },
                InspectedKnown {
                    key: "g".into(),
                    version: Some("g2".into()),
                },
            ]
        );

        assert!(!env.state.join("lock").exists(), "no lock is taken");
        assert!(
            !env.state.join(JOURNAL_FILE).exists(),
            "no journal is written"
        );
        assert!(!env.state.join("txn.json").exists(), "no marker is written");
        assert_eq!(
            std::fs::read(&snapshot_path).expect("snapshot"),
            before,
            "the snapshot is left byte for byte"
        );
    }
}
