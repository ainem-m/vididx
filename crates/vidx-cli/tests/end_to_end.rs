//! Runs the built `vidx` binary on a synthetic clip, without models, servers or downloads.

use std::path::Path;
use std::process::{Command, Output};

const OFFLINE_CONFIG: &str = r#"
[asr]
auto_download = false
diarize = false

[vision]
ocr_adapter = "none"
vlm_adapter = "none"

[llm]
adapter = "heuristic"
"#;

fn vidx(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_vidx"))
        .current_dir(dir)
        .args(args)
        .output()
        .expect("run vidx")
}

fn succeed(dir: &Path, args: &[&str]) -> (String, String) {
    let output = vidx(dir, args);
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();
    assert!(output.status.success(), "{args:?}\n{stdout}\n{stderr}");
    (stdout, stderr)
}

/// 16 s clip whose screen changes at 8 s, with Japanese subtitles.
fn prepare(dir: &Path) -> bool {
    let encoded = Command::new("ffmpeg")
        .args(["-v", "error", "-y"])
        .args(["-f", "lavfi", "-i", "testsrc=s=320x240:r=10:d=8"])
        .args(["-f", "lavfi", "-i", "smptebars=s=320x240:r=10:d=8"])
        .args(["-f", "lavfi", "-i", "sine=frequency=440:duration=16"])
        .args(["-filter_complex", "[0][1]concat=n=2:v=1[v]"])
        .args(["-map", "[v]", "-map", "2:a", "-pix_fmt", "yuv420p"])
        .arg(dir.join("操作デモ.mp4"))
        .status()
        .is_ok_and(|status| status.success());
    if !encoded {
        eprintln!("skipped: ffmpeg not available");
        return false;
    }
    std::fs::write(
        dir.join("操作デモ.srt"),
        "1\n00:00:01,000 --> 00:00:05,000\nまず、設定画面を見てください。\n\n\
         2\n00:00:07,000 --> 00:00:10,000\nここで保存ボタンをクリックします。\n",
    )
    .unwrap();
    std::fs::write(dir.join("vidx.toml"), OFFLINE_CONFIG).unwrap();
    true
}

#[test]
fn test_process_then_validate_cache_and_stage_selection() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    if !prepare(dir) {
        return;
    }
    let process = ["process", "操作デモ.mp4", "-o", "out"];
    let jsonl = "out/操作デモ.chunks.jsonl";

    let (_, first) = succeed(dir, &process);
    assert!(!first.contains("(cached)"), "{first}");
    let (validated, _) = succeed(dir, &["validate", jsonl]);
    assert!(validated.contains("Valid chunks: 1"), "{validated}");

    let (_, second) = succeed(dir, &process);
    assert_eq!(second.matches("(cached)").count(), 12, "{second}");

    let (_, tail) = succeed(
        dir,
        &[&process[..], &["--from", "semantic", "--to", "annotate"]].concat(),
    );
    assert_eq!(tail.matches("(cached)").count(), 7, "{tail}");
    assert!(tail.contains("stopped after stage9_annotate"), "{tail}");

    let (_, forced) = succeed(dir, &[&process[..], &["--force"]].concat());
    assert!(!forced.contains("(cached)"), "{forced}");

    let only_entry = |dir: &Path| {
        let mut entries = std::fs::read_dir(dir).unwrap();
        let path = entries.next().unwrap().unwrap().path();
        (path, entries.count())
    };
    let (generation, others) = only_entry(&dir.join("out/images/操作デモ"));
    assert_eq!(others, 0, "images of earlier runs are deleted");
    let (image, _) = only_entry(&generation);
    std::fs::remove_file(image).unwrap();
    let broken = vidx(dir, &["validate", jsonl]);
    assert!(!broken.status.success());
    assert!(String::from_utf8_lossy(&broken.stderr).contains("image not found"));
}

#[test]
fn test_watch_prints_outputs_and_report_shows_steps() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    if !prepare(dir) {
        return;
    }
    let (stdout, _) = succeed(dir, &["watch", "操作デモ.mp4", "保存方法は？", "-o", "out"]);
    assert!(stdout.contains("Report: out/report.md"), "{stdout}");
    let report = std::fs::read_to_string(dir.join("out/report.md")).unwrap();
    assert!(report.contains("- Viewing intent: 保存方法は？"));
    assert!(report.contains("ここで保存ボタンをクリックします。"));
    assert!(report.contains("!["), "steps show their screenshot");
}

#[test]
fn test_example_config_matches_the_schema() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vidx.toml.example");
    let text = std::fs::read_to_string(path).unwrap();
    // The commented profiles must stay valid too: a typo there is only found by its user.
    let sections = text.split("# --- profile: ").collect::<Vec<_>>();
    assert!(sections.len() >= 4, "base config and three profiles");
    for (index, section) in sections.iter().enumerate() {
        let body = if index == 0 {
            section.to_string()
        } else {
            section
                .lines()
                .skip(1)
                .filter_map(|line| line.strip_prefix("#| "))
                .collect::<Vec<_>>()
                .join("\n")
        };
        let parsed: toml::Table = toml::from_str(&body).unwrap();
        assert!(!parsed.is_empty(), "section {index}");
        let defaults = toml::Table::try_from(vidx_core::Config::default()).unwrap();
        assert_known_keys(&parsed, &defaults, "");
        toml::from_str::<vidx_core::Config>(&body).unwrap();
    }
}

fn assert_known_keys(table: &toml::Table, known: &toml::Table, prefix: &str) {
    for (key, value) in table {
        let path = format!("{prefix}{key}");
        let expected = known
            .get(key)
            .unwrap_or_else(|| panic!("unknown setting {path}"));
        if let (Some(table), Some(known)) = (value.as_table(), expected.as_table()) {
            assert_known_keys(table, known, &format!("{path}."));
        }
    }
}
