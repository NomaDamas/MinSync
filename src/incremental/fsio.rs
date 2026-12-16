use crate::error::Result;
use sha2::{Digest, Sha256};
use std::io::Write;
use std::path::Path;
use std::time::Duration;

const WINDOWS_ERROR_ACCESS_DENIED: i32 = 5;
const WINDOWS_ERROR_SHARING_VIOLATION: i32 = 32;
const WINDOWS_ERROR_LOCK_VIOLATION: i32 = 33;

const TRANSIENT_IO_MAX_ATTEMPTS: usize = 9;
const TRANSIENT_IO_INITIAL_BACKOFF: Duration = Duration::from_millis(10);
const TRANSIENT_IO_MAX_BACKOFF: Duration = Duration::from_millis(200);

fn is_windows_sharing_os_error(raw_os_error: Option<i32>) -> bool {
    matches!(
        raw_os_error,
        Some(
            WINDOWS_ERROR_ACCESS_DENIED
                | WINDOWS_ERROR_SHARING_VIOLATION
                | WINDOWS_ERROR_LOCK_VIOLATION
        )
    )
}

fn is_transient_io_error_with_os_codes(error: &std::io::Error, check_windows_codes: bool) -> bool {
    if error.kind() == std::io::ErrorKind::PermissionDenied {
        return true;
    }
    check_windows_codes && is_windows_sharing_os_error(error.raw_os_error())
}

fn is_transient_io_error(error: &std::io::Error) -> bool {
    is_transient_io_error_with_os_codes(error, cfg!(windows))
}

fn retry_io_with_backoff<T, F, IsRetryable, Sleep>(
    max_attempts: usize,
    initial_backoff: Duration,
    max_backoff: Duration,
    mut op: F,
    mut is_retryable: IsRetryable,
    mut sleep: Sleep,
) -> std::io::Result<T>
where
    F: FnMut() -> std::io::Result<T>,
    IsRetryable: FnMut(&std::io::Error) -> bool,
    Sleep: FnMut(Duration),
{
    let attempts = max_attempts.max(1);
    let mut backoff = initial_backoff;
    for attempt in 0..attempts {
        match op() {
            Ok(value) => return Ok(value),
            Err(error) => {
                if attempt + 1 >= attempts || !is_retryable(&error) {
                    return Err(error);
                }
                sleep(backoff);
                backoff = backoff.saturating_mul(2).min(max_backoff);
            }
        }
    }
    unreachable!()
}

fn persist_step_with_backoff<T, R, F, IsRetryable, Sleep>(
    mut value: T,
    max_attempts: usize,
    initial_backoff: Duration,
    max_backoff: Duration,
    mut persist: F,
    mut is_retryable: IsRetryable,
    mut sleep: Sleep,
) -> std::io::Result<R>
where
    F: FnMut(T) -> std::result::Result<R, (T, std::io::Error)>,
    IsRetryable: FnMut(&std::io::Error) -> bool,
    Sleep: FnMut(Duration),
{
    let attempts = max_attempts.max(1);
    let mut backoff = initial_backoff;
    for attempt in 0..attempts {
        match persist(value) {
            Ok(result) => return Ok(result),
            Err((returned, error)) => {
                if attempt + 1 >= attempts || !is_retryable(&error) {
                    return Err(error);
                }
                value = returned;
                sleep(backoff);
                backoff = backoff.saturating_mul(2).min(max_backoff);
            }
        }
    }
    unreachable!()
}

pub(crate) fn persist_with_retry(
    tmp: tempfile::NamedTempFile,
    path: &Path,
) -> std::io::Result<std::fs::File> {
    persist_step_with_backoff(
        tmp,
        TRANSIENT_IO_MAX_ATTEMPTS,
        TRANSIENT_IO_INITIAL_BACKOFF,
        TRANSIENT_IO_MAX_BACKOFF,
        |file| file.persist(path).map_err(|err| (err.file, err.error)),
        is_transient_io_error,
        std::thread::sleep,
    )
}

pub(crate) fn read_with_retry(path: &Path) -> std::io::Result<Vec<u8>> {
    retry_io_with_backoff(
        TRANSIENT_IO_MAX_ATTEMPTS,
        TRANSIENT_IO_INITIAL_BACKOFF,
        TRANSIENT_IO_MAX_BACKOFF,
        || std::fs::read(path),
        is_transient_io_error,
        std::thread::sleep,
    )
}

pub(crate) fn open_with_retry(path: &Path) -> std::io::Result<std::fs::File> {
    retry_io_with_backoff(
        TRANSIENT_IO_MAX_ATTEMPTS,
        TRANSIENT_IO_INITIAL_BACKOFF,
        TRANSIENT_IO_MAX_BACKOFF,
        || std::fs::File::open(path),
        is_transient_io_error,
        std::thread::sleep,
    )
}

pub(crate) fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
    tmp.write_all(bytes)?;
    tmp.as_file().sync_all()?;
    persist_with_retry(tmp, path)?;
    sync_dir(parent);
    Ok(())
}

pub(crate) fn sync_dir(dir: &Path) {
    if let Ok(handle) = std::fs::File::open(dir) {
        let _ = handle.sync_all();
    }
}

pub(crate) fn sha256_reader(reader: &mut impl std::io::Read) -> std::io::Result<String> {
    let mut hasher = Sha256::new();
    std::io::copy(reader, &mut hasher)?;
    Ok(format!("sha256:{}", hex::encode(hasher.finalize())))
}

pub(crate) fn sha256_file(path: &Path) -> std::io::Result<String> {
    sha256_reader(&mut std::fs::File::open(path)?)
}

pub(crate) fn open_no_follow(path: &Path) -> std::io::Result<std::fs::File> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW)
            .open(path)
    }
    #[cfg(not(unix))]
    {
        std::fs::File::open(path)
    }
}

pub(crate) fn sync_for_commit(file: &std::fs::File, path: &Path) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        let _ = file;
        match std::fs::OpenOptions::new().write(true).open(path) {
            Ok(writable) => writable.sync_all(),
            Err(error) if error.kind() == std::io::ErrorKind::PermissionDenied => Ok(()),
            Err(error) => Err(error),
        }
    }
    #[cfg(not(windows))]
    {
        let _ = path;
        file.sync_all()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Error, ErrorKind, Read};

    #[test]
    fn transient_permission_denied_retries_and_succeeds() {
        let mut attempts = 0usize;
        let mut sleeps = Vec::new();
        let value = retry_io_with_backoff(
            TRANSIENT_IO_MAX_ATTEMPTS,
            TRANSIENT_IO_INITIAL_BACKOFF,
            TRANSIENT_IO_MAX_BACKOFF,
            || {
                attempts += 1;
                if attempts < 4 {
                    Err(Error::new(ErrorKind::PermissionDenied, "busy"))
                } else {
                    Ok(42usize)
                }
            },
            is_transient_io_error,
            |delay| sleeps.push(delay),
        )
        .expect("transient permission denied should succeed after retry");

        assert_eq!(value, 42);
        assert_eq!(attempts, 4);
        assert_eq!(
            sleeps,
            vec![
                Duration::from_millis(10),
                Duration::from_millis(20),
                Duration::from_millis(40),
            ]
        );
    }

    #[test]
    fn windows_sharing_and_lock_os_errors_retry_and_succeed() {
        let codes = [
            WINDOWS_ERROR_ACCESS_DENIED,
            WINDOWS_ERROR_SHARING_VIOLATION,
            WINDOWS_ERROR_LOCK_VIOLATION,
        ];
        let mut idx = 0usize;
        let mut sleeps = Vec::new();
        let result = persist_step_with_backoff(
            "payload",
            TRANSIENT_IO_MAX_ATTEMPTS,
            TRANSIENT_IO_INITIAL_BACKOFF,
            TRANSIENT_IO_MAX_BACKOFF,
            |state| {
                if idx < codes.len() {
                    let code = codes[idx];
                    idx += 1;
                    Err((state, Error::from_raw_os_error(code)))
                } else {
                    Ok(state)
                }
            },
            |err| is_transient_io_error_with_os_codes(err, true),
            |delay| sleeps.push(delay),
        )
        .expect("windows sharing errors should succeed after retries");

        assert_eq!(result, "payload");
        assert_eq!(idx, 3);
        assert_eq!(
            sleeps,
            vec![
                Duration::from_millis(10),
                Duration::from_millis(20),
                Duration::from_millis(40),
            ]
        );
        assert!(!is_transient_io_error_with_os_codes(
            &Error::from_raw_os_error(2),
            true
        ));
    }

    #[test]
    fn non_transient_errors_fail_immediately_without_retrying() {
        for kind in [ErrorKind::NotFound, ErrorKind::InvalidInput] {
            let mut attempts = 0usize;
            let mut sleeps = Vec::new();
            let err = retry_io_with_backoff::<(), _, _, _>(
                TRANSIENT_IO_MAX_ATTEMPTS,
                TRANSIENT_IO_INITIAL_BACKOFF,
                TRANSIENT_IO_MAX_BACKOFF,
                || {
                    attempts += 1;
                    Err(Error::new(kind, "permanent"))
                },
                is_transient_io_error,
                |delay| sleeps.push(delay),
            )
            .expect_err("non-transient error must fail");
            assert_eq!(err.kind(), kind);
            assert_eq!(attempts, 1);
            assert!(sleeps.is_empty());

            let mut persist_attempts = 0usize;
            let mut persist_sleeps = Vec::new();
            let persist_err = persist_step_with_backoff::<_, (), _, _, _>(
                "handle",
                TRANSIENT_IO_MAX_ATTEMPTS,
                TRANSIENT_IO_INITIAL_BACKOFF,
                TRANSIENT_IO_MAX_BACKOFF,
                |state| {
                    persist_attempts += 1;
                    Err((state, Error::new(kind, "permanent persist")))
                },
                is_transient_io_error,
                |delay| persist_sleeps.push(delay),
            )
            .expect_err("non-transient persist error must fail");
            assert_eq!(persist_err.kind(), kind);
            assert_eq!(persist_attempts, 1);
            assert!(persist_sleeps.is_empty());
        }
    }

    #[test]
    fn exhausted_retries_surface_underlying_error_with_capped_backoff() {
        let mut attempts = 0usize;
        let mut sleeps = Vec::new();
        let err = retry_io_with_backoff::<(), _, _, _>(
            TRANSIENT_IO_MAX_ATTEMPTS,
            TRANSIENT_IO_INITIAL_BACKOFF,
            TRANSIENT_IO_MAX_BACKOFF,
            || {
                attempts += 1;
                Err(Error::new(
                    ErrorKind::PermissionDenied,
                    format!("locked-{attempts}"),
                ))
            },
            is_transient_io_error,
            |delay| sleeps.push(delay),
        )
        .expect_err("exhausted retries must return error");

        assert_eq!(attempts, TRANSIENT_IO_MAX_ATTEMPTS);
        assert_eq!(err.kind(), ErrorKind::PermissionDenied);
        assert_eq!(
            err.to_string(),
            format!("locked-{TRANSIENT_IO_MAX_ATTEMPTS}")
        );
        assert_eq!(
            sleeps,
            vec![
                Duration::from_millis(10),
                Duration::from_millis(20),
                Duration::from_millis(40),
                Duration::from_millis(80),
                Duration::from_millis(160),
                Duration::from_millis(200),
                Duration::from_millis(200),
                Duration::from_millis(200),
            ]
        );

        let mut persist_attempts = 0usize;
        let mut persist_sleeps = Vec::new();
        let persist_err = persist_step_with_backoff::<_, (), _, _, _>(
            "handle",
            TRANSIENT_IO_MAX_ATTEMPTS,
            TRANSIENT_IO_INITIAL_BACKOFF,
            TRANSIENT_IO_MAX_BACKOFF,
            |state| {
                persist_attempts += 1;
                Err((
                    state,
                    Error::from_raw_os_error(WINDOWS_ERROR_SHARING_VIOLATION),
                ))
            },
            |error| is_transient_io_error_with_os_codes(error, true),
            |delay| persist_sleeps.push(delay),
        )
        .expect_err("exhausted persist retries must return error");

        assert_eq!(persist_attempts, TRANSIENT_IO_MAX_ATTEMPTS);
        assert_eq!(
            persist_err.raw_os_error(),
            Some(WINDOWS_ERROR_SHARING_VIOLATION)
        );
        assert_eq!(persist_sleeps, sleeps);
    }

    #[test]
    fn atomic_write_persist_read_and_open_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("state.json");

        atomic_write(&target, b"first").unwrap();
        assert_eq!(read_with_retry(&target).unwrap(), b"first");

        let mut tmp = tempfile::NamedTempFile::new_in(dir.path()).unwrap();
        tmp.write_all(b"second").unwrap();
        tmp.as_file().sync_all().unwrap();
        persist_with_retry(tmp, &target).unwrap();

        let mut opened = open_with_retry(&target).unwrap();
        let mut buf = Vec::new();
        opened.read_to_end(&mut buf).unwrap();
        assert_eq!(buf, b"second");
    }
}
