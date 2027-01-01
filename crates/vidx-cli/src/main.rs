use anyhow::bail;
use clap::{Parser, Subcommand};
use std::fs;
use std::path::{Path, PathBuf};
use vidx_core::{Config, FrameDetail};
use vidx_media::probe;
use vidx_output::{REPORT_FILE, markdown_file_name};
use vidx_pipeline::{Manifest, STAGES};

mod doctor;
mod models;
mod process;
mod serve;
#[cfg(test)]
mod testing;
mod validate;

use process::{RunArgs, apply_detail_override, check_video_exists, is_url_like};

#[derive(Parser)]
#[command(
    name = "vidx",
    about = "Video indexing and RAG preprocessing",
    long_about = "A tool for processing videos into retrieval-ready JSON chunks for RAG systems"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

// Parsed once per process, so the size difference between variants does not matter.
#[allow(clippy::large_enum_variant)]
#[derive(Subcommand)]
enum Commands {
    /// Process a video through the pipeline
    Process {
        /// Path to the video file
        video: PathBuf,

        #[command(flatten)]
        run: RunArgs,

        /// Intent lens for downstream report/annotation metadata
        #[arg(long)]
        why: Option<String>,
    },

    /// Inspect output of a processing job
    Inspect {
        /// Output directory to inspect
        out_dir: PathBuf,
    },

    /// Validate a chunks JSONL file: schema v2, time ranges, and referenced images
    Validate {
        /// Path to chunks.jsonl file
        jsonl: PathBuf,
    },

    /// Estimate processing time and disk space for a video
    Estimate {
        /// Path to the video file
        video: PathBuf,

        /// Frame detail profile for visual coverage estimate
        #[arg(long, value_parser = ["transcript", "efficient", "balanced", "complete"])]
        detail: Option<String>,
    },

    /// Agent-oriented local video watch flow that points to report.md
    Watch {
        /// Local video path. URLs are intentionally unsupported here.
        source: String,

        /// Optional question or viewing intent for the report
        question: Option<String>,

        #[command(flatten)]
        run: RunArgs,
    },

    /// Open the interactive viewer of a processed video on localhost
    Serve {
        /// Output directory of `vidx process`
        out_dir: PathBuf,

        /// Port on 127.0.0.1 (0 picks a free one)
        #[arg(long, default_value_t = 3456)]
        port: u16,

        /// Open the viewer in the default browser
        #[arg(long)]
        open: bool,
    },

    /// List or download speech-to-text and diarization models
    Models {
        #[command(subcommand)]
        command: ModelCommands,
    },

    /// Check local tool and environment readiness
    Doctor {
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum ModelCommands {
    /// Show all presets with their size and cache status
    List,
    /// Download a preset into ~/.cache/vidx/models
    Pull {
        /// Preset name from `vidx models list`
        name: String,
    },
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    match Cli::parse().command {
        Commands::Process { video, run, why } => {
            process::run(&video, run, why).await?;
            Ok(())
        }
        Commands::Inspect { out_dir } => inspect_command(&out_dir),
        Commands::Validate { jsonl } => validate_command(&jsonl),
        Commands::Estimate { video, detail } => estimate_command(video, detail).await,
        Commands::Watch {
            source,
            question,
            run,
        } => watch_command(&source, question, run).await,
        Commands::Serve {
            out_dir,
            port,
            open,
        } => serve::serve(&out_dir, port, open).await,
        Commands::Models { command } => match command {
            ModelCommands::List => models::list(),
            ModelCommands::Pull { name } => models::pull(&name).await,
        },
        Commands::Doctor { json } => doctor_command(json).await,
    }
}

async fn watch_command(source: &str, question: Option<String>, run: RunArgs) -> anyhow::Result<()> {
    if is_url_like(source) {
        bail!(
            "URL input is not supported by vidx watch yet: {source}. Download the video locally and pass the mp4 path."
        );
    }
    let output = process::run(Path::new(source), run, question).await?;
    if !output.finished {
        return Ok(());
    }

    let (out_dir, id) = (&output.out_dir, &output.video_id);
    println!("Report: {}", out_dir.join(REPORT_FILE).display());
    println!(
        "Markdown: {}",
        out_dir.join(markdown_file_name(id)).display()
    );
    println!(
        "Chunks: {}",
        out_dir.join(format!("{id}.chunks.jsonl")).display()
    );
    println!("Frames: {}", out_dir.join("images").join(id).display());
    println!("Viewer: vidx serve {}", out_dir.display());
    Ok(())
}

fn inspect_command(out_dir: &Path) -> anyhow::Result<()> {
    let manifest_path = out_dir.join("manifest.json");
    check_file_exists(&manifest_path)?;
    let manifest = Manifest::load(&manifest_path)?;

    println!("Video ID: {}", manifest.video_id);
    println!("Source: {}", manifest.source_path);
    println!("Source Hash: {}", manifest.source_hash);
    println!("Config Hash: {}", manifest.config_hash);
    println!("\nStages:");
    for name in STAGES {
        if let Some(record) = manifest.stages.get(*name) {
            println!(
                "  {name} - {:?}{} ({})",
                record.status,
                if record.degraded { ", degraded" } else { "" },
                record.input_hash
            );
        }
    }
    Ok(())
}

fn validate_command(jsonl: &Path) -> anyhow::Result<()> {
    check_file_exists(jsonl)?;
    let report = validate::validate_jsonl(jsonl)?;
    for error in &report.errors {
        eprintln!("{error}");
    }
    println!("✓ Valid chunks: {}", report.valid_chunks);
    if !report.errors.is_empty() {
        println!("✗ Invalid chunks: {}", report.invalid_chunks);
        bail!("validation failed");
    }
    Ok(())
}

async fn estimate_command(video: PathBuf, detail: Option<String>) -> anyhow::Result<()> {
    check_video_exists(&video)?;
    let mut config = Config::load(None)?;
    apply_detail_override(&mut config, detail.as_deref())?;

    let metadata = fs::metadata(&video)?;
    let size_bytes = metadata.len();
    let size_mb = size_bytes as f64 / (1024.0 * 1024.0);
    let media_probe = probe(&config.media.ffprobe_path, &video).await.ok();
    let duration_sec = media_probe.as_ref().map(|probe| probe.duration_sec);
    let frame_budget =
        duration_sec.map(|duration| config.frames.frame_budget_for_duration(duration));

    // Rough estimates
    let est_chunks = (size_mb / 10.0).max(5.0) as usize;
    let est_output_mb = (size_mb * 0.5).ceil() as usize;
    let est_time_min = (size_mb / 50.0).ceil() as usize;

    println!("Video: {}", video.display());
    println!("File size: {:.1} MB", size_mb);
    if let Some(duration) = duration_sec {
        println!("Duration: {:.1}s", duration);
    } else {
        println!("Duration: unknown (ffprobe unavailable or failed)");
    }
    println!("\nEstimates:");
    println!("  Chunks: ~{}", est_chunks);
    println!("  Output size: ~{} MB", est_output_mb);
    println!("  Processing time: ~{} min", est_time_min);
    println!("  Frame detail: {}", config.frames.detail);
    match frame_budget {
        Some(Some(frames)) => println!("  Visual frames: up to {}", frames),
        Some(None) => println!("  Visual frames: uncapped"),
        None => println!("  Visual frames: unknown"),
    }
    if matches!(config.frames.detail, FrameDetail::Balanced)
        && let Some(duration) = duration_sec.filter(|duration| *duration > 600.0)
    {
        println!(
            "  Warning: balanced detail is sparse for long videos ({:.1}s); use a focused range or complete detail for denser coverage",
            duration
        );
    }

    Ok(())
}

async fn doctor_command(json: bool) -> anyhow::Result<()> {
    let report = doctor::build_report(&Config::load(None)?).await?;
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", report.to_text());
    }
    Ok(())
}

fn check_file_exists(path: &Path) -> anyhow::Result<()> {
    if !path.exists() {
        bail!("File not found: {}", path.display());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cli_parse_process() {
        let args = vec!["vidx", "process", "video.mp4"];
        let cli = Cli::try_parse_from(args).unwrap();

        match cli.command {
            Commands::Process { video, .. } => {
                assert_eq!(video, PathBuf::from("video.mp4"));
            }
            _ => panic!("Expected Process command"),
        }
    }

    #[test]
    fn test_cli_parse_process_with_options() {
        let args = vec![
            "vidx",
            "process",
            "video.mp4",
            "--video-id",
            "test_vid",
            "--force",
        ];
        let cli = Cli::try_parse_from(args).unwrap();

        match cli.command {
            Commands::Process { video, run, .. } => {
                assert_eq!(video, PathBuf::from("video.mp4"));
                assert_eq!(run.video_id, Some("test_vid".to_string()));
                assert!(run.force);
            }
            _ => panic!("Expected Process command"),
        }
    }

    #[test]
    fn test_cli_parse_process_with_detail() {
        let args = vec![
            "vidx",
            "process",
            "video.mp4",
            "--detail",
            "transcript",
            "--start",
            "1:00",
            "--end",
            "1:30",
            "--timestamps",
            "1:05,1:10",
            "--why",
            "find the UI break",
        ];
        let cli = Cli::try_parse_from(args).unwrap();

        match cli.command {
            Commands::Process { run, why, .. } => {
                assert_eq!(run.detail, Some("transcript".to_string()));
                assert_eq!(run.start, Some("1:00".to_string()));
                assert_eq!(run.end, Some("1:30".to_string()));
                assert_eq!(run.timestamps, Some("1:05,1:10".to_string()));
                assert_eq!(why, Some("find the UI break".to_string()));
            }
            _ => panic!("Expected Process command"),
        }
    }

    #[test]
    fn test_cli_parse_inspect() {
        let args = vec!["vidx", "inspect", "output"];
        let cli = Cli::try_parse_from(args).unwrap();

        match cli.command {
            Commands::Inspect { out_dir } => {
                assert_eq!(out_dir, PathBuf::from("output"));
            }
            _ => panic!("Expected Inspect command"),
        }
    }

    #[test]
    fn test_cli_parse_validate() {
        let args = vec!["vidx", "validate", "chunks.jsonl"];
        let cli = Cli::try_parse_from(args).unwrap();

        match cli.command {
            Commands::Validate { jsonl } => {
                assert_eq!(jsonl, PathBuf::from("chunks.jsonl"));
            }
            _ => panic!("Expected Validate command"),
        }
    }

    #[test]
    fn test_cli_parse_estimate() {
        let args = vec!["vidx", "estimate", "video.mp4"];
        let cli = Cli::try_parse_from(args).unwrap();

        match cli.command {
            Commands::Estimate { video, detail } => {
                assert_eq!(video, PathBuf::from("video.mp4"));
                assert_eq!(detail, None);
            }
            _ => panic!("Expected Estimate command"),
        }
    }

    #[test]
    fn test_cli_parse_estimate_with_detail() {
        let args = vec!["vidx", "estimate", "video.mp4", "--detail", "complete"];
        let cli = Cli::try_parse_from(args).unwrap();

        match cli.command {
            Commands::Estimate { detail, .. } => {
                assert_eq!(detail, Some("complete".to_string()));
            }
            _ => panic!("Expected Estimate command"),
        }
    }

    #[test]
    fn test_cli_parse_doctor() {
        let args = vec!["vidx", "doctor"];
        let cli = Cli::try_parse_from(args).unwrap();

        match cli.command {
            Commands::Doctor { json } => {
                assert!(!json);
            }
            _ => panic!("Expected Doctor command"),
        }
    }

    #[test]
    fn test_cli_parse_doctor_json() {
        let args = vec!["vidx", "doctor", "--json"];
        let cli = Cli::try_parse_from(args).unwrap();

        match cli.command {
            Commands::Doctor { json } => {
                assert!(json);
            }
            _ => panic!("Expected Doctor command"),
        }
    }

    #[test]
    fn test_cli_parse_watch() {
        let args = vec![
            "vidx",
            "watch",
            "video.mp4",
            "what happens at 0:30?",
            "--detail",
            "balanced",
            "--start",
            "0:10",
            "--end",
            "0:40",
            "--timestamps",
            "0:30",
            "--video-id",
            "demo",
        ];
        let cli = Cli::try_parse_from(args).unwrap();

        match cli.command {
            Commands::Watch {
                source,
                question,
                run,
            } => {
                assert_eq!(source, "video.mp4");
                assert_eq!(question, Some("what happens at 0:30?".to_string()));
                assert_eq!(run.detail, Some("balanced".to_string()));
                assert_eq!(run.start, Some("0:10".to_string()));
                assert_eq!(run.end, Some("0:40".to_string()));
                assert_eq!(run.timestamps, Some("0:30".to_string()));
                assert_eq!(run.video_id, Some("demo".to_string()));
            }
            _ => panic!("Expected Watch command"),
        }
    }

    #[test]
    fn test_cli_parse_serve_and_models() {
        let cli = Cli::try_parse_from(["vidx", "serve", "out", "--open"]).unwrap();
        assert!(matches!(
            cli.command,
            Commands::Serve {
                port: 3456,
                open: true,
                ..
            }
        ));
        let cli = Cli::try_parse_from(["vidx", "models", "pull", "small"]).unwrap();
        assert!(matches!(
            cli.command,
            Commands::Models { command: ModelCommands::Pull { name } } if name == "small"
        ));
    }
}
