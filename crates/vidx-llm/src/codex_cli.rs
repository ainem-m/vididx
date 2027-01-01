//! One-shot completions through the locally installed Codex CLI (`codex exec`).
//!
//! Uses the CLI's own login, so no API key has to be configured for vidx.

use base64::Engine;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use tokio::io::AsyncWriteExt;
use tokio::process::Command;

use crate::client::{ContentPart, LlmClientConfig, truncate};

/// Find the `codex` executable on `PATH`.
pub fn find_codex_binary() -> Option<PathBuf> {
    find_in_path(&std::env::var_os("PATH")?)
}

fn find_in_path(path: &std::ffi::OsStr) -> Option<PathBuf> {
    let names: &[&str] = if cfg!(windows) {
        &["codex.exe", "codex.cmd"]
    } else {
        &["codex"]
    };
    std::env::split_paths(path)
        .flat_map(|dir| names.iter().map(move |name| dir.join(name)))
        .find(|candidate| is_executable(candidate))
}

#[cfg(unix)]
fn is_executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    std::fs::metadata(path)
        .is_ok_and(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0)
}

#[cfg(not(unix))]
fn is_executable(path: &Path) -> bool {
    path.is_file()
}

/// Run one prompt and return the agent's last message.
///
/// The process runs read-only in a private temporary directory, which keeps it away from
/// the caller's project files and `AGENTS.md`. The directory also holds the images and the
/// reply, and is removed on every exit path, including timeout and cancellation.
pub(crate) async fn run(
    config: &LlmClientConfig,
    system_prompt: &str,
    parts: &[ContentPart],
    json_mode: bool,
) -> Result<String, String> {
    let work_dir = tempfile::Builder::new()
        .prefix("vidx_codex_")
        .tempdir()
        .map_err(|e| format!("failed to create codex working directory: {e}"))?;
    let images = write_images(work_dir.path(), parts).await?;
    let reply_path = work_dir.path().join("reply.txt");

    let mut child = Command::new(&config.codex_binary)
        .args(exec_args(&config.model, &images, &reply_path))
        .current_dir(work_dir.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| format!("failed to run {}: {e}", config.codex_binary.display()))?;

    let prompt = build_prompt(system_prompt, parts, json_mode);
    let stdin = child.stdin.take();
    let feed = async move {
        if let Some(mut stdin) = stdin {
            // A process that exits early closes the pipe; its exit status is what matters.
            let _ = stdin.write_all(prompt.as_bytes()).await;
            let _ = stdin.shutdown().await;
        }
    };
    let finished = tokio::time::timeout(config.timeout, async {
        tokio::join!(feed, child.wait_with_output()).1
    })
    .await
    .map_err(|_| {
        format!(
            "codex exec timed out after {}s",
            config.timeout.as_secs_f64()
        )
    })?;
    let output = finished.map_err(|e| format!("codex exec failed: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "codex exec failed ({}): {}",
            output.status,
            tail(&String::from_utf8_lossy(&output.stderr), 500)
        ));
    }

    let reply = tokio::fs::read_to_string(&reply_path)
        .await
        .map_err(|e| format!("codex exec wrote no reply: {e}"))?;
    let reply = reply.trim();
    if reply.is_empty() {
        return Err("codex exec returned an empty reply".to_string());
    }
    Ok(reply.to_string())
}

fn exec_args(model: &str, images: &[PathBuf], reply_path: &Path) -> Vec<OsString> {
    let mut args: Vec<OsString> = [
        "exec",
        "--ephemeral",
        "--skip-git-repo-check",
        "--no-subagents",
        "-s",
        "read-only",
    ]
    .map(OsString::from)
    .to_vec();
    if !model.trim().is_empty() {
        args.extend(["-m".into(), model.trim().into()]);
    }
    for image in images {
        args.extend(["-i".into(), image.into()]);
    }
    // `-o` after the images also ends the variadic `-i`, so `-` is read as the prompt.
    args.extend(["-o".into(), reply_path.into(), "-".into()]);
    args
}

fn build_prompt(system_prompt: &str, parts: &[ContentPart], json_mode: bool) -> String {
    let texts = parts.iter().filter_map(|part| match part {
        ContentPart::Text(text) => Some(text.as_str()),
        ContentPart::Image { .. } => None,
    });
    let format = if json_mode {
        "Answer directly without running commands. Reply with only a JSON object."
    } else {
        "Answer directly without running commands."
    };
    std::iter::once(system_prompt)
        .chain(std::iter::once(format))
        .chain(texts)
        .collect::<Vec<_>>()
        .join("\n\n")
}

async fn write_images(dir: &Path, parts: &[ContentPart]) -> Result<Vec<PathBuf>, String> {
    let mut paths = Vec::new();
    for part in parts {
        let ContentPart::Image {
            media_type,
            data_base64,
        } = part
        else {
            continue;
        };
        let extension = match media_type.as_str() {
            "image/png" => "png",
            "image/webp" => "webp",
            "image/gif" => "gif",
            _ => "jpg",
        };
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(data_base64)
            .map_err(|e| format!("invalid base64 image: {e}"))?;
        let path = dir.join(format!("image_{}.{extension}", paths.len()));
        tokio::fs::write(&path, bytes)
            .await
            .map_err(|e| format!("failed to write codex image: {e}"))?;
        paths.push(path);
    }
    Ok(paths)
}

/// Last `limit` characters: CLI errors are reported after the progress output.
fn tail(text: &str, limit: usize) -> String {
    let text = text.trim();
    let skip = text.chars().count().saturating_sub(limit);
    truncate(&text.chars().skip(skip).collect::<String>(), limit)
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::client::{LlmClient, LlmProvider};
    use std::os::unix::fs::PermissionsExt;
    use std::time::Duration;

    /// Install a fake `codex` that logs its arguments, prompt, and images next to itself,
    /// then runs `body` with `$out` set to the `-o` path.
    fn fake_codex(dir: &Path, body: &str) -> PathBuf {
        let script = format!(
            r#"#!/bin/sh
log="{log}"
printf '%s\n' "$@" > "$log/args"
pwd > "$log/cwd"
while [ $# -gt 0 ]; do
  case "$1" in
    -o) out="$2"; shift ;;
    -i) cat "$2" >> "$log/images"; shift ;;
  esac
  shift
done
{body}
"#,
            log = dir.display()
        );
        let path = dir.join("codex");
        std::fs::write(&path, script).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path
    }

    fn client(binary: PathBuf, model: &str, timeout: Duration) -> LlmClient {
        LlmClient::new(LlmClientConfig {
            provider: LlmProvider::CodexCli,
            base_url: String::new(),
            model: model.to_string(),
            api_key: None,
            timeout,
            retry_max: 2,
            retry_backoff: Duration::from_millis(1),
            max_concurrency: 1,
            max_tokens: 256,
            reasoning_effort: None,
            codex_binary: binary,
        })
        .unwrap()
    }

    fn logged(dir: &Path, name: &str) -> String {
        std::fs::read_to_string(dir.join(name)).unwrap()
    }

    #[tokio::test]
    async fn test_codex_cli_passes_prompt_images_and_model_then_cleans_up() {
        let dir = tempfile::tempdir().unwrap();
        let binary = fake_codex(
            dir.path(),
            "cat > \"$log/stdin\"\necho noise\nprintf ' a dialog \\n' > \"$out\"",
        );
        let client = client(binary, "gpt-test", Duration::from_secs(20));
        let image = |data: &str| ContentPart::Image {
            media_type: "image/png".to_string(),
            data_base64: data.to_string(),
        };
        let parts = [
            ContentPart::Text("describe".to_string()),
            image("QUJD"),
            image("REVG"),
        ];

        let text = client
            .complete("system rules", &parts, false)
            .await
            .unwrap();

        assert_eq!(text, "a dialog");
        assert_eq!(logged(dir.path(), "images"), "ABCDEF");
        let stdin = logged(dir.path(), "stdin");
        assert!(stdin.starts_with("system rules"));
        assert!(stdin.ends_with("describe"));

        let args = logged(dir.path(), "args");
        let args = args.lines().collect::<Vec<_>>();
        assert_eq!(
            args[..8],
            [
                "exec",
                "--ephemeral",
                "--skip-git-repo-check",
                "--no-subagents",
                "-s",
                "read-only",
                "-m",
                "gpt-test"
            ]
        );
        assert_eq!((args[8], args[10], args[12]), ("-i", "-i", "-o"));
        assert_eq!(args[14..], ["-"]);

        let work_dir = Path::new(args[13]).parent().unwrap();
        assert!(
            logged(dir.path(), "cwd")
                .trim()
                .ends_with(work_dir.file_name().unwrap().to_str().unwrap())
        );
        assert!(!work_dir.exists(), "temporary files must be removed");
    }

    #[tokio::test]
    async fn test_codex_cli_json_mode_without_model_uses_cli_default() {
        let dir = tempfile::tempdir().unwrap();
        let binary = fake_codex(
            dir.path(),
            "cat > \"$log/stdin\"\nprintf '```json\\n{\"title\": \"Setup\"}\\n```' > \"$out\"",
        );
        let client = client(binary, "", Duration::from_secs(20));

        let value = client.call_with_json_mode("sys", "user").await.unwrap();

        assert_eq!(value["title"], "Setup");
        assert!(logged(dir.path(), "stdin").contains("JSON object"));
        assert!(!logged(dir.path(), "args").lines().any(|arg| arg == "-m"));
    }

    #[tokio::test]
    async fn test_codex_cli_reports_failure_without_retrying() {
        let dir = tempfile::tempdir().unwrap();
        // Exits without reading stdin, so the prompt write hits a closed pipe.
        let binary = fake_codex(
            dir.path(),
            "echo run >> \"$log/runs\"\necho 'not logged in' >&2\nexit 3",
        );
        let client = client(binary, "", Duration::from_secs(20));
        let prompt = [ContentPart::Text("x".repeat(1_000_000))];

        let err = client.complete("sys", &prompt, false).await.unwrap_err();

        assert!(err.to_string().contains("not logged in"), "{err}");
        assert_eq!(logged(dir.path(), "runs").lines().count(), 1);
    }

    #[tokio::test]
    async fn test_codex_cli_missing_reply_and_missing_binary_are_errors() {
        let dir = tempfile::tempdir().unwrap();
        let parts = [ContentPart::Text("hi".to_string())];
        let silent = client(
            fake_codex(dir.path(), "cat > /dev/null"),
            "",
            Duration::from_secs(20),
        );
        let err = silent.complete("s", &parts, false).await.unwrap_err();
        assert!(err.to_string().contains("no reply"), "{err}");

        let absent = client(dir.path().join("absent"), "", Duration::from_secs(20));
        assert!(absent.complete("s", &parts, false).await.is_err());
    }

    #[tokio::test]
    async fn test_codex_cli_timeout_stops_process_and_cleans_up() {
        let dir = tempfile::tempdir().unwrap();
        let binary = fake_codex(dir.path(), "exec sleep 30");
        // Long enough for the script to log its arguments on a busy machine.
        let client = client(binary, "", Duration::from_secs(2));
        let parts = [ContentPart::Text("hi".to_string())];

        let started = std::time::Instant::now();
        let err = client.complete("s", &parts, false).await.unwrap_err();

        assert!(err.to_string().contains("timed out"), "{err}");
        assert!(started.elapsed() < Duration::from_secs(20));
        let args = logged(dir.path(), "args");
        let reply = args.lines().rev().nth(1).unwrap();
        assert!(!Path::new(reply).parent().unwrap().exists());
    }

    #[test]
    fn test_find_in_path_requires_an_executable_file() {
        let empty = tempfile::tempdir().unwrap();
        let plain = tempfile::tempdir().unwrap();
        let good = tempfile::tempdir().unwrap();
        std::fs::write(plain.path().join("codex"), b"not executable").unwrap();
        let binary = fake_codex(good.path(), "exit 0");

        let joined = |dirs: &[&Path]| std::env::join_paths(dirs).unwrap();
        assert_eq!(
            find_in_path(&joined(&[empty.path(), plain.path(), good.path()])),
            Some(binary)
        );
        assert_eq!(find_in_path(&joined(&[empty.path(), plain.path()])), None);
    }
}
