use clap::{Parser, Subcommand};
use serde::Serialize;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use tokio::sync::Mutex;
use vidx_core::{Config, FrameDetail, TimeRange, VidxError};
use vidx_media::probe;
use vidx_pipeline::{JobContext, Manifest, run_pipeline};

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

#[derive(Subcommand)]
enum Commands {
    /// Process a video through the pipeline
    Process {
        /// Path to the video file
        video: PathBuf,

        /// Video ID (default: filename without extension)
        #[arg(long)]
        video_id: Option<String>,

        /// Start from this stage (0-9, default: 0)
        #[arg(long)]
        from: Option<usize>,

        /// End at this stage (0-9, default: 9)
        #[arg(long)]
        to: Option<usize>,

        /// Force re-processing even if cached
        #[arg(long)]
        force: bool,

        /// Output directory
        #[arg(long, short = 'o')]
        output: Option<PathBuf>,

        /// Frame detail profile: transcript, efficient, balanced, or complete
        #[arg(long, value_parser = ["transcript", "efficient", "balanced", "complete"])]
        detail: Option<String>,

        /// Focus range start (SS, MM:SS, or HH:MM:SS)
        #[arg(long)]
        start: Option<String>,

        /// Focus range end (SS, MM:SS, or HH:MM:SS)
        #[arg(long)]
        end: Option<String>,

        /// Comma-separated absolute timestamps to pin as visual cue frames
        #[arg(long)]
        timestamps: Option<String>,

        /// Intent lens for downstream report/annotation metadata
        #[arg(long)]
        why: Option<String>,
    },

    /// Inspect output of a processing job
    Inspect {
        /// Output directory to inspect
        out_dir: PathBuf,
    },

    /// Validate a chunks JSONL file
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

        /// Video ID (default: filename without extension)
        #[arg(long)]
        video_id: Option<String>,

        /// Force re-processing even if cached
        #[arg(long)]
        force: bool,

        /// Output directory
        #[arg(long, short = 'o')]
        output: Option<PathBuf>,

        /// Frame detail profile: transcript, efficient, balanced, or complete
        #[arg(long, value_parser = ["transcript", "efficient", "balanced", "complete"])]
        detail: Option<String>,

        /// Focus range start (SS, MM:SS, or HH:MM:SS)
        #[arg(long)]
        start: Option<String>,

        /// Focus range end (SS, MM:SS, or HH:MM:SS)
        #[arg(long)]
        end: Option<String>,

        /// Comma-separated absolute timestamps to pin as visual cue frames
        #[arg(long)]
        timestamps: Option<String>,
    },

    /// Check local tool and environment readiness
    Doctor {
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
struct DoctorReport {
    ok: bool,
    tools: Vec<DoctorCheck>,
    env: Vec<DoctorCheck>,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
struct DoctorCheck {
    name: String,
    target: String,
    ok: bool,
    detail: String,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Process {
            video,
            video_id,
            from,
            to,
            force,
            output,
            detail,
            start,
            end,
            timestamps,
            why,
        } => {
            process_command(
                video, video_id, from, to, force, output, detail, start, end, timestamps, why,
            )
            .await?;
        }
        Commands::Inspect { out_dir } => {
            inspect_command(out_dir).await?;
        }
        Commands::Validate { jsonl } => {
            validate_command(jsonl).await?;
        }
        Commands::Estimate { video, detail } => {
            estimate_command(video, detail).await?;
        }
        Commands::Watch {
            source,
            question,
            video_id,
            force,
            output,
            detail,
            start,
            end,
            timestamps,
        } => {
            watch_command(
                source, question, video_id, force, output, detail, start, end, timestamps,
            )
            .await?;
        }
        Commands::Doctor { json } => {
            doctor_command(json).await?;
        }
    }

    Ok(())
}

async fn process_command(
    video: PathBuf,
    video_id: Option<String>,
    _from: Option<usize>,
    _to: Option<usize>,
    force: bool,
    output: Option<PathBuf>,
    detail: Option<String>,
    start: Option<String>,
    end: Option<String>,
    timestamps: Option<String>,
    why: Option<String>,
) -> Result<(), Box<dyn std::error::Error>> {
    // Pre-flight checks
    check_video_exists(&video)?;

    // Determine video ID
    let vid_id = infer_video_id(&video, video_id);

    // Determine output directory
    let out_dir = output.unwrap_or_else(|| PathBuf::from(format!("output/{}", vid_id)));
    fs::create_dir_all(&out_dir)?;

    // Load or create manifest
    let manifest_path = out_dir.join("manifest.json");
    let source_hash = vidx_core::hash::sha256_file(&video)?;
    let mut config = Config::load(None)?;
    apply_detail_override(&mut config, detail)?;
    let time_range = build_time_range(start.as_deref(), end.as_deref())?;
    let cue_timestamps = parse_timestamps(timestamps.as_deref())?;
    let config_hash = format!(
        "sha256:{}",
        serde_json::to_string(&config).unwrap_or_default()
    );

    let manifest = if manifest_path.exists() && !force {
        Manifest::load(&manifest_path)
            .map_err(|e| VidxError::Config(format!("Failed to load manifest: {:?}", e)))?
    } else {
        Manifest::new(
            &vid_id,
            video.to_string_lossy().as_ref(),
            &source_hash,
            &config_hash,
        )
    };

    // Create job context
    let ctx = JobContext {
        video_id: vid_id.clone(),
        source_path: video.clone(),
        out_dir,
        config,
        time_range,
        cue_timestamps,
        viewing_intent: why.and_then(|value| {
            let trimmed = value.trim().to_string();
            (!trimmed.is_empty()).then_some(trimmed)
        }),
        manifest: Arc::new(Mutex::new(manifest)),
    };

    // Run pipeline
    eprintln!("Processing video: {}", video.display());
    run_pipeline(ctx).await?;

    eprintln!("✓ Processing complete");
    Ok(())
}

async fn watch_command(
    source: String,
    question: Option<String>,
    video_id: Option<String>,
    force: bool,
    output: Option<PathBuf>,
    detail: Option<String>,
    start: Option<String>,
    end: Option<String>,
    timestamps: Option<String>,
) -> Result<(), Box<dyn std::error::Error>> {
    if is_url_like(&source) {
        return Err(format!(
            "URL input is not supported by vidx watch yet: {source}. Download the video locally and pass the mp4 path."
        )
        .into());
    }

    let video = PathBuf::from(&source);
    check_video_exists(&video)?;
    let vid_id = infer_video_id(&video, video_id);
    let out_dir = output.unwrap_or_else(|| PathBuf::from(format!("output/{}", vid_id)));
    let why = question.and_then(|value| {
        let trimmed = value.trim().to_string();
        (!trimmed.is_empty()).then_some(trimmed)
    });

    process_command(
        video,
        Some(vid_id.clone()),
        None,
        None,
        force,
        Some(out_dir.clone()),
        detail,
        start,
        end,
        timestamps,
        why,
    )
    .await?;

    println!("Report: {}", out_dir.join("report.md").display());
    println!(
        "Markdown: {}",
        out_dir.join(format!("{vid_id}.md")).display()
    );
    println!(
        "Chunks: {}",
        out_dir.join(format!("{vid_id}.chunks.jsonl")).display()
    );
    println!("Frames: {}", out_dir.join("images").join(&vid_id).display());
    Ok(())
}

async fn inspect_command(out_dir: PathBuf) -> Result<(), Box<dyn std::error::Error>> {
    let manifest_path = out_dir.join("manifest.json");
    check_file_exists(&manifest_path)?;

    let manifest = Manifest::load(&manifest_path)
        .map_err(|e| VidxError::Config(format!("Failed to load manifest: {:?}", e)))?;

    println!("Video ID: {}", manifest.video_id);
    println!("Source: {}", manifest.source_path);
    println!("Source Hash: {}", manifest.source_hash);
    println!("Config Hash: {}", manifest.config_hash);
    println!("\nStages:");

    for (stage_name, record) in &manifest.stages {
        println!(
            "  {} - {:?} ({})",
            stage_name, record.status, record.input_hash
        );
    }

    Ok(())
}

fn infer_video_id(video: &Path, video_id: Option<String>) -> String {
    video_id.unwrap_or_else(|| {
        video
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("video")
            .to_string()
    })
}

fn is_url_like(source: &str) -> bool {
    let source = source.trim().to_ascii_lowercase();
    source.starts_with("http://") || source.starts_with("https://") || source.contains("://")
}

async fn validate_command(jsonl: PathBuf) -> Result<(), Box<dyn std::error::Error>> {
    check_file_exists(&jsonl)?;

    let content = fs::read_to_string(&jsonl)?;
    let mut valid_count = 0;
    let mut error_count = 0;

    for (line_no, line) in content.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }

        match serde_json::from_str::<serde_json::Value>(line) {
            Ok(_) => {
                valid_count += 1;
            }
            Err(e) => {
                eprintln!("Line {}: {}", line_no + 1, e);
                error_count += 1;
            }
        }
    }

    println!("✓ Valid lines: {}", valid_count);
    if error_count > 0 {
        println!("✗ Invalid lines: {}", error_count);
        return Err("Validation failed".into());
    }

    Ok(())
}

async fn estimate_command(
    video: PathBuf,
    detail: Option<String>,
) -> Result<(), Box<dyn std::error::Error>> {
    check_video_exists(&video)?;
    let mut config = Config::load(None)?;
    apply_detail_override(&mut config, detail)?;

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
    if matches!(config.frames.detail, FrameDetail::Balanced) {
        if let Some(duration) = duration_sec.filter(|duration| *duration > 600.0) {
            println!(
                "  Warning: balanced detail is sparse for long videos ({:.1}s); use a focused range or complete detail for denser coverage",
                duration
            );
        }
    }

    Ok(())
}

async fn doctor_command(json: bool) -> Result<(), Box<dyn std::error::Error>> {
    let config = Config::load(None)?;
    let report = build_doctor_report(&config);

    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", format_doctor_human(&report));
    }

    Ok(())
}

fn build_doctor_report(config: &Config) -> DoctorReport {
    let tools = vec![
        check_tool("ffmpeg", &config.media.ffmpeg_path, "-version"),
        check_tool("ffprobe", &config.media.ffprobe_path, "-version"),
        check_tool("whisper-cli", &config.asr.whisper_cpp.binary_path, "--help"),
        check_tool("tesseract", &config.vision.ocr.adapter, "--version"),
    ];
    let env = vec![check_env("ANTHROPIC_API_KEY")];
    let ok = tools.iter().chain(env.iter()).all(|check| check.ok);

    DoctorReport { ok, tools, env }
}

fn check_tool(name: &str, path: &str, probe_arg: &str) -> DoctorCheck {
    match Command::new(path).arg(probe_arg).output() {
        Ok(output) if output.status.success() => DoctorCheck {
            name: name.to_string(),
            target: path.to_string(),
            ok: true,
            detail: "available".to_string(),
        },
        Ok(output) => DoctorCheck {
            name: name.to_string(),
            target: path.to_string(),
            ok: false,
            detail: format!("exited with {}", output.status),
        },
        Err(err) => DoctorCheck {
            name: name.to_string(),
            target: path.to_string(),
            ok: false,
            detail: err.to_string(),
        },
    }
}

fn check_env(name: &str) -> DoctorCheck {
    let ok = std::env::var(name)
        .ok()
        .is_some_and(|value| !value.trim().is_empty());

    DoctorCheck {
        name: name.to_string(),
        target: name.to_string(),
        ok,
        detail: if ok {
            "set".to_string()
        } else {
            "not set".to_string()
        },
    }
}

fn format_doctor_human(report: &DoctorReport) -> String {
    let mut lines = vec![
        "vidx doctor".to_string(),
        String::new(),
        "Tools:".to_string(),
    ];
    for check in &report.tools {
        lines.push(format_doctor_check(check));
    }
    lines.extend([String::new(), "Environment:".to_string()]);
    for check in &report.env {
        lines.push(format_doctor_check(check));
    }
    lines.extend([
        String::new(),
        format!(
            "Overall: {}",
            if report.ok {
                "ready"
            } else {
                "needs attention"
            }
        ),
        String::new(),
    ]);
    lines.join("\n")
}

fn format_doctor_check(check: &DoctorCheck) -> String {
    format!(
        "  {} {} ({}) - {}",
        if check.ok { "ok" } else { "missing" },
        check.name,
        check.target,
        check.detail
    )
}

fn apply_detail_override(
    config: &mut Config,
    detail: Option<String>,
) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(detail) = detail {
        config.frames.detail = detail.parse::<FrameDetail>()?;
    }
    Ok(())
}

fn build_time_range(
    start: Option<&str>,
    end: Option<&str>,
) -> Result<Option<TimeRange>, Box<dyn std::error::Error>> {
    let start_sec = parse_optional_time(start)?;
    let end_sec = parse_optional_time(end)?;

    if start_sec.is_none() && end_sec.is_none() {
        return Ok(None);
    }

    let start_sec = start_sec.unwrap_or(0.0);
    if start_sec < 0.0 {
        return Err("--start must be non-negative".into());
    }
    if let Some(end_sec) = end_sec {
        if end_sec <= start_sec {
            return Err("--end must be greater than --start".into());
        }
    }

    Ok(Some(TimeRange { start_sec, end_sec }))
}

fn parse_optional_time(value: Option<&str>) -> Result<Option<f64>, Box<dyn std::error::Error>> {
    value.map(parse_time).transpose()
}

fn parse_timestamps(value: Option<&str>) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };

    let mut timestamps = value
        .split(',')
        .map(str::trim)
        .filter(|token| !token.is_empty())
        .map(parse_time)
        .collect::<Result<Vec<_>, _>>()?;
    if timestamps.iter().any(|timestamp| *timestamp < 0.0) {
        return Err("--timestamps must be non-negative".into());
    }
    timestamps.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    timestamps.dedup_by(|a, b| (*a - *b).abs() < 0.001);
    Ok(timestamps)
}

fn parse_time(value: &str) -> Result<f64, Box<dyn std::error::Error>> {
    let parts = value.trim().split(':').collect::<Vec<_>>();
    let seconds = match parts.as_slice() {
        [seconds] => seconds.parse::<f64>()?,
        [minutes, seconds] => minutes.parse::<u64>()? as f64 * 60.0 + seconds.parse::<f64>()?,
        [hours, minutes, seconds] => {
            hours.parse::<u64>()? as f64 * 3600.0
                + minutes.parse::<u64>()? as f64 * 60.0
                + seconds.parse::<f64>()?
        }
        _ => return Err(format!("Cannot parse time value: {value}").into()),
    };
    Ok(seconds)
}

fn check_video_exists(path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    if !path.exists() {
        return Err(format!("Video file not found: {}", path.display()).into());
    }
    Ok(())
}

fn check_file_exists(path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    if !path.exists() {
        return Err(format!("File not found: {}", path.display()).into());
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
            Commands::Process {
                video,
                video_id,
                force,
                ..
            } => {
                assert_eq!(video, PathBuf::from("video.mp4"));
                assert_eq!(video_id, Some("test_vid".to_string()));
                assert!(force);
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
            Commands::Process {
                detail,
                start,
                end,
                timestamps,
                why,
                ..
            } => {
                assert_eq!(detail, Some("transcript".to_string()));
                assert_eq!(start, Some("1:00".to_string()));
                assert_eq!(end, Some("1:30".to_string()));
                assert_eq!(timestamps, Some("1:05,1:10".to_string()));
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
                detail,
                start,
                end,
                timestamps,
                video_id,
                ..
            } => {
                assert_eq!(source, "video.mp4");
                assert_eq!(question, Some("what happens at 0:30?".to_string()));
                assert_eq!(detail, Some("balanced".to_string()));
                assert_eq!(start, Some("0:10".to_string()));
                assert_eq!(end, Some("0:40".to_string()));
                assert_eq!(timestamps, Some("0:30".to_string()));
                assert_eq!(video_id, Some("demo".to_string()));
            }
            _ => panic!("Expected Watch command"),
        }
    }

    #[test]
    fn test_watch_url_guard_and_video_id_inference() {
        assert!(is_url_like("https://example.com/video.mp4"));
        assert!(is_url_like("s3://bucket/video.mp4"));
        assert!(!is_url_like("local/video.mp4"));
        assert_eq!(
            infer_video_id(Path::new("/tmp/my-video.mp4"), None),
            "my-video"
        );
        assert_eq!(
            infer_video_id(Path::new("/tmp/my-video.mp4"), Some("custom".to_string())),
            "custom"
        );
    }

    #[test]
    fn test_format_doctor_human() {
        let report = sample_doctor_report();
        let output = format_doctor_human(&report);

        assert!(output.contains("vidx doctor"));
        assert!(output.contains("ok ffmpeg (ffmpeg) - available"));
        assert!(output.contains("missing whisper-cli (whisper-cli) - not found"));
        assert!(output.contains("Environment:"));
        assert!(output.contains("Overall: needs attention"));
    }

    #[test]
    fn test_doctor_report_json_is_machine_readable() {
        let report = sample_doctor_report();
        let json = serde_json::to_value(&report).unwrap();

        assert_eq!(json["ok"], false);
        assert_eq!(json["tools"][0]["name"], "ffmpeg");
        assert_eq!(json["tools"][1]["ok"], false);
        assert_eq!(json["env"][0]["target"], "ANTHROPIC_API_KEY");
    }

    #[test]
    fn test_apply_detail_override() {
        let mut config = Config::default();
        apply_detail_override(&mut config, Some("efficient".to_string())).unwrap();
        assert_eq!(config.frames.detail, FrameDetail::Efficient);
    }

    #[test]
    fn test_parse_time_formats() {
        assert_eq!(parse_time("30").unwrap(), 30.0);
        assert_eq!(parse_time("1:05").unwrap(), 65.0);
        assert_eq!(parse_time("1:02:03").unwrap(), 3723.0);
    }

    #[test]
    fn test_parse_timestamps_sorts_and_dedupes() {
        let timestamps = parse_timestamps(Some("90,30,30,1:05")).unwrap();
        assert_eq!(timestamps, vec![30.0, 65.0, 90.0]);
    }

    #[test]
    fn test_build_time_range_validates_order() {
        let range = build_time_range(Some("1:00"), Some("1:30"))
            .unwrap()
            .expect("range");
        assert_eq!(range.start_sec, 60.0);
        assert_eq!(range.end_sec, Some(90.0));
        assert!(build_time_range(Some("2:00"), Some("1:00")).is_err());
    }

    fn sample_doctor_report() -> DoctorReport {
        DoctorReport {
            ok: false,
            tools: vec![
                DoctorCheck {
                    name: "ffmpeg".to_string(),
                    target: "ffmpeg".to_string(),
                    ok: true,
                    detail: "available".to_string(),
                },
                DoctorCheck {
                    name: "whisper-cli".to_string(),
                    target: "whisper-cli".to_string(),
                    ok: false,
                    detail: "not found".to_string(),
                },
            ],
            env: vec![DoctorCheck {
                name: "ANTHROPIC_API_KEY".to_string(),
                target: "ANTHROPIC_API_KEY".to_string(),
                ok: false,
                detail: "not set".to_string(),
            }],
        }
    }
}
