use assert_cmd::Command;
use minsync::config::Config;
use std::path::Path;

fn minsync(root: &Path, cache: &Path) -> Command {
    let mut command = Command::cargo_bin("minsync").expect("find minsync binary");
    command
        .current_dir(root)
        .env_remove("OPENAI_API_KEY")
        .env("MINSYNC_SERVER", "off")
        .env("HF_HOME", cache)
        .env("HF_HUB_OFFLINE", "1")
        .env("INL_CACHE_DIR", cache);
    command
}

fn run_json(root: &Path, cache: &Path, args: &[&str]) -> serde_json::Value {
    let output = minsync(root, cache)
        .args(["--format", "json"])
        .args(args)
        .output()
        .expect("run minsync");
    assert!(
        output.status.success(),
        "`minsync {}` failed (code {:?}):\nstdout: {}\nstderr: {}",
        args.join(" "),
        output.status.code(),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap_or_else(|error| {
        panic!(
            "`minsync {}` printed invalid JSON ({error}): {}",
            args.join(" "),
            String::from_utf8_lossy(&output.stdout)
        )
    })
}

#[test]
fn five_thousand_row_korean_excel_table_bm25_retrieves_deep_row_with_single_header_and_heading() {
    let root = tempfile::tempdir().expect("workspace");
    let cache = tempfile::tempdir().expect("empty cache");

    let header = "| Row | 구분 | 비목 | 세부사업명 | 집행부서 | 편성액 | 집행액 | 비고 |";
    let separator = "|---|---|---|---|---|---|---|---|";
    let mut doc =
        format!("## 세부예산\n\n### 2026년 세부 예산 편성 내역\n\n{header}\n{separator}\n");
    for row in 1..=5_000 {
        doc.push_str(&format!(
            "| {row} | 인건비 | 연구개발비 | 외부전문가활용비_{row} | 기획조정실 | {} | {} | 내부검토 |\n",
            row * 10_000,
            row * 8_000
        ));
    }
    std::fs::write(root.path().join("예산내역.xlsx.md"), doc).expect("write excel mirror");

    let init = run_json(
        root.path(),
        cache.path(),
        &["init", "--embedder", "none", "--sparse", "none"],
    );
    assert_eq!(init["chunker"]["id"], "line-cdc");

    let cfg_path = root.path().join(".minsync/config.toml");
    let mut cfg = Config::load(&cfg_path).expect("load config");
    cfg.chunker.options.heading_context = true;
    cfg.save(&cfg_path).expect("save config");

    let sync = run_json(root.path(), cache.path(), &["sync"]);
    assert_eq!(sync["files_processed"], 1);
    assert!(
        sync["chunks_added"].as_u64().unwrap() > 20,
        "expected many chunks for 5000 rows: {sync}"
    );

    let deep_hits = run_json(
        root.path(),
        cache.path(),
        &["query", "편성액 외부전문가활용비_4321", "--mode", "bm25"],
    );
    let top = &deep_hits[0];
    assert_eq!(top["path"], "예산내역.xlsx.md");
    assert_eq!(top["index_state"]["bm25_indexed"], true);
    let top_text = top["text"].as_str().expect("text");
    assert!(
        top_text.contains("외부전문가활용비_4321"),
        "top hit did not contain target row 4321: {top_text}"
    );
    let top_lines: Vec<&str> = top_text.lines().collect();
    assert_eq!(
        top_lines.iter().filter(|&&l| l == header).count(),
        1,
        "expected exactly 1 table header in top hit"
    );
    assert_eq!(
        top_lines.iter().filter(|&&l| l == separator).count(),
        1,
        "expected exactly 1 separator in top hit"
    );
    let top_heading = top["heading_path"].as_str().expect("heading_path");
    assert!(
        top_heading.contains("세부예산") && top_heading.contains("2026년 세부 예산 편성 내역"),
        "unexpected heading_path: {top_heading:?}"
    );

    let first_hits = run_json(
        root.path(),
        cache.path(),
        &["query", "편성액 외부전문가활용비_1", "--mode", "bm25"],
    );
    let first = &first_hits[0];
    assert_eq!(first["path"], "예산내역.xlsx.md");
    let first_text = first["text"].as_str().expect("text");
    assert!(
        first_text.contains("외부전문가활용비_1 |"),
        "top hit did not contain row 1: {first_text}"
    );
    let first_lines: Vec<&str> = first_text.lines().collect();
    assert_eq!(first_lines.iter().filter(|&&l| l == header).count(), 1);
    assert_eq!(first_lines.iter().filter(|&&l| l == separator).count(), 1);
    let first_heading = first["heading_path"].as_str().expect("heading_path");
    assert!(
        first_heading.contains("세부예산") && first_heading.contains("2026년 세부 예산 편성 내역"),
        "chunk 1 missing full heading_path: {first_heading:?}"
    );
}
