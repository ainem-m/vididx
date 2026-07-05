# vidx

`vidx` は、ローカルの mp4 動画を RAG 向けの JSONL チャンク群と人間可読な Markdown に変換する Rust 製 CLI です。

ASR・シーン変化検出・粗分割・意味分割・正規化・出力生成を cargo workspace として分離し、将来的な外部 API / ローカルツール差し替えを前提に設計しています。

## 何ができるか

- mp4 を入力にして retrieval-ready な JSONL を生成
- チャンクごとの Markdown サマリを生成
- `ffprobe` によるメディア解析
- `ffmpeg` による音声抽出、無音検出、シーン変化検出、フレーム抽出
- sidecar / embedded subtitle 優先、`whisper.cpp` アダプタ fallback の文字起こし
- 粗分割、意味分割、長さ正規化
- manifest ベースのステージ記録

## 現状のステータス

このリポジトリは公開可能な形に整理中ですが、現時点ではまだフル機能版ではありません。

- 実装済み: `vidx-core`, `vidx-media`, `vidx-asr`, `vidx-output`, `vidx-segment` の主要機能
- 実装済み: `vidx-cli` の基本サブコマンド (`process`, `watch`, `inspect`, `validate`, `estimate`, `doctor`)
- 部分実装: pipeline runner、semantic chunking の LLM 統合、注釈生成
- 未完了: OCR / VLM の本統合、CLI の pre-flight check、`--from/--to` の段階実行

現状の `run_pipeline` は一連の出力を生成できますが、一部ステージはヒューリスティックまたは fallback 実装です。

## インストール

Rust stable が必要です。edition は `2024` です。

```bash
cargo build --workspace
```

CLI バイナリは以下で実行できます。

```bash
cargo run -p vidx-cli -- --help
```

## 依存ツール

最低限、以下の外部ツールが必要です。

- `ffmpeg`
- `ffprobe`
- `whisper-cli` (`whisper.cpp`)

将来的な OCR / VLM 統合では以下も利用します。

- `tesseract`
- `ANTHROPIC_API_KEY`
- `OPENAI_API_KEY`
- `GROQ_API_KEY`

## クイックスタート

```bash
cargo run -p vidx-cli -- process ./sample.mp4
```

出力先を指定する場合:

```bash
cargo run -p vidx-cli -- process ./sample.mp4 --video-id demo --output ./output/demo
```

生成結果の確認:

```bash
cargo run -p vidx-cli -- inspect ./output/demo
cargo run -p vidx-cli -- validate ./output/demo/demo.chunks.jsonl
```

見積もり:

```bash
cargo run -p vidx-cli -- estimate ./sample.mp4
```

## サブコマンド

```text
vidx process <VIDEO> [--video-id ID] [--from STAGE] [--to STAGE] [--force] [--output DIR] [--detail transcript|efficient|balanced|complete] [--start T] [--end T] [--timestamps T1,T2,...] [--why TEXT]
vidx watch <VIDEO> [QUESTION] [--video-id ID] [--force] [--output DIR] [--detail transcript|efficient|balanced|complete] [--start T] [--end T] [--timestamps T1,T2,...]
vidx inspect <OUT_DIR>
vidx validate <JSONL>
vidx estimate <VIDEO> [--detail transcript|efficient|balanced|complete]
vidx doctor [--json]
```

注意:

- `--from` / `--to` は CLI 引数としては存在しますが、現状の実装では pipeline に未接続です
- `watch` は local file 専用の agent 向け wrapper で、URL 入力は明示的に unsupported として扱います
- `--start` / `--end` / `--timestamps` の時刻は `SS`, `MM:SS`, `HH:MM:SS` を受け付け、元動画の絶対時刻として扱います
- `--why` は動画を見る目的を `report.md` と各チャンクの `processing_meta.viewing_intent` に残します
- `doctor --json` は tool/env readiness を機械可読 JSON で出力します
- 設定ファイルの明示指定オプションはまだありません。`Config::load(None)` により `./vidx.toml` または `~/.config/vidx/config.toml` を自動読込します

## 出力物

`process` 実行後、通常は出力ディレクトリ配下に以下が生成されます。

- `manifest.json`
- `stage0_probe.json` から `stage9_annotate.json`
- `images/<video_id>/...`
- `<video_id>.chunks.jsonl`
- `<video_id>.index.json`
- `<video_id>.md`
- `report.md`

JSONL の各行はチャンク単位のレコードで、少なくとも以下のような情報を持ちます。

- `chunk_id`
- `start_sec`, `end_sec`
- `title`, `summary`, `keywords`
- `transcript`
- `embedding_text`
- `image_refs`
- `processing_meta`

`processing_meta` には `viewing_intent` に加えて、`transcript_source` と `transcript_unavailable_reason` が含まれます。文字起こしは sidecar `.srt` / `.vtt`、embedded subtitle、ASR の順に試行され、失敗や no-audio は `report.md` と stage artifact に明示されます。

## 設計メモ

動画を agent / LLM に読ませる既存ツールから参考にする点は [Reference Notes: Video Agent Tools](docs/reference-video-agent-tools.md) に整理しています。

Agent 用の操作手順は [skills/vidx-watch/SKILL.md](skills/vidx-watch/SKILL.md) にあります。

## 設定

設定は TOML で上書きできます。現在は以下の探索順です。

1. `./vidx.toml`
2. `~/.config/vidx/config.toml`
3. どちらも無ければデフォルト設定

例:

```toml
[media]
ffmpeg_path = "ffmpeg"
ffprobe_path = "ffprobe"

[asr]
adapter = "whisper_cpp"
language = "ja"

[asr.whisper_cpp]
binary_path = "whisper-cli"
model_path = "/path/to/ggml-large-v3.bin"
threads = 8

[segment.coarse]
max_duration_sec = 300.0
snap_window_sec = 30.0

[frames]
detail = "balanced"
periodic_interval_sec = 5.0
scene_change_threshold = 0.4
max_frames = 100
```

API キーは設定ファイルではなく環境変数から読みます。

```bash
export ANTHROPIC_API_KEY=...
export OPENAI_API_KEY=...
export GROQ_API_KEY=...
```

## 開発

このプロジェクトは t-wada 式 TDD を前提に進めています。詳細は [AGENTS.md](/Users/ainem/vididx/AGENTS.md) と [SPEC.md](/Users/ainem/vididx/SPEC.md) を参照してください。

よく使うコマンド:

```bash
cargo test --workspace
cargo fmt
cargo clippy --all-targets -- -D warnings
```

2026-04-20 時点で `cargo test --workspace` は全件 pass しています。

## Workspace

```text
crates/
  vidx-core      ドメイン型、設定、エラー、ハッシュ
  vidx-media     ffmpeg / ffprobe ラッパ
  vidx-asr       ASR adapter
  vidx-vision    OCR / caption / frame enrich
  vidx-segment   粗分割、意味分割、正規化、fallback 注釈
  vidx-llm       LLM client
  vidx-output    JSONL / Markdown 出力
  vidx-pipeline  stage / manifest / runner
  vidx-cli       バイナリエントリポイント
```

## ライセンス

MIT
