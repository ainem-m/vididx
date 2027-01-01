# vidx

`vidx` は、ローカルの mp4 動画を RAG 向けの JSONL チャンク群と人間可読な Markdown に変換する Rust 製 CLI です。

発話を「その操作の結果が映った画面」に対応づける(グラウンディング)のが特徴で、結果はブラウザのビューアで動画と並べて確認できます。ASR・OCR・VLM・LLM はローカル実行が既定で、adapter を差し替えられます。

## 何ができるか

- mp4 から retrieval-ready な JSONL (schema v2)、Markdown、agent 向け `report.md`、HTML ビューアを生成
- 文字起こし: sidecar / embedded subtitle を優先し、無ければ Cohere Transcribe・Parakeet TDT・Whisper (プロセス内)、OpenAI 互換 API、`whisper-cli`
- 話者分離と話者ラベル付け
- UI の変化が落ち着いた瞬間のフレーム抽出、OCR (Apple Vision / Windows OCR / Tesseract)、VLM キャプション
- 無音・話者交代・画面遷移を使った分割。LLM が使えれば意味分割と注釈に利用し、無ければオフラインのヒューリスティックで続行
- ステージ単位のキャッシュと `--from` / `--to` による部分実行

## フォールバックの扱い

モデル・LLM・VLM・OCR が使えなくても処理は止まらず、理由を `report.md` の `Warning` と各ステージの JSON に残します。フォールバックで済ませた部分は、次に同じコマンドを実行したときに再試行されます。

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

必須:

- `ffmpeg` / `ffprobe`

任意 (`vidx doctor` で準備状況を確認できます):

- OCR: macOS は Apple Vision (Xcode command line tools が必要)、Windows は標準 OCR、その他は `tesseract` と `jpn` / `eng` の言語データ
- VLM / LLM: Ollama や `llama-server` などの OpenAI 互換サーバー、Anthropic API、Codex (API または CLI)
- `whisper-cli`: 外部プロセスで whisper.cpp を使う場合のみ

音声認識モデルは初回実行時に `~/.cache/vidx/models/` へ自動ダウンロードされます (既定の `cohere-transcribe-2.0-nano` は約 732 MB、話者分離モデルは約 402 MB)。止めるには `asr.auto_download = false` を設定します。

NVIDIA GPU を使う場合は `cargo build --release --features cuda` でビルドします。

## クイックスタート

```bash
cargo build --release
alias vidx=./target/release/vidx

vidx doctor                                   # 準備状況の確認
vidx process ./sample.mp4 --output ./out/demo --video-id demo
vidx serve ./out/demo --open                  # ビューアで確認
vidx validate ./out/demo/demo.chunks.jsonl
```

Codex を使う場合 (文字起こしと選ばれたスクリーンショットが OpenAI に送信されます):

```bash
vidx process ./sample.mp4 --codex
```

## サブコマンド

```text
vidx process <VIDEO> [--why TEXT] [共通オプション]
vidx watch <VIDEO> [QUESTION] [共通オプション]
vidx serve <OUT_DIR> [--port 3456] [--open]
vidx models list
vidx models pull <NAME>
vidx validate <JSONL>
vidx inspect <OUT_DIR>
vidx estimate <VIDEO> [--detail ...]
vidx doctor [--json]
```

`process` と `watch` の共通オプション:

| オプション | 内容 |
|---|---|
| `--video-id ID`, `--output DIR` | 既定はファイル名と `output/<ID>` |
| `--detail transcript\|efficient\|balanced\|complete` | フレームの密度 |
| `--start T`, `--end T`, `--timestamps T1,T2,...` | 範囲の限定と、必ず残すフレームの指定。`SS` / `MM:SS` / `HH:MM:SS`、元動画の絶対時刻 |
| `--codex` | LLM と VLM の両方を Codex にする |
| `--asr ADAPTER`, `--model MODEL` | 音声認識エンジンとモデル。`--model` だけ指定すればエンジンはプリセットから決まります |
| `--no-diarize` | 話者分離を行わない |
| `--from STAGE`, `--to STAGE` | 番号または名前 (`7`, `semantic`)。`--from` より前は保存済みの結果をそのまま使い、以降は再計算します。前の結果が古い場合はエラーになるので、`--from` を早めるか外してください |
| `--force` | キャッシュを使わない |

- `watch` は local file 専用の agent 向け wrapper で、URL 入力は明示的に unsupported として扱います
- `--why` と `watch` の質問は `report.md` と `processing_meta.viewing_intent` に残り、LLM による注釈の観点にもなります
- `serve` は `127.0.0.1` だけで待ち受けます
- `validate` は schema v2、時刻の整合、参照画像の存在を検査し、問題があれば終了コード 1 を返します

ステージ: `0 probe`, `1 audio`, `2 asr`, `3 silence`, `4 scene`, `5 frames`, `6 coarse`, `7 semantic`, `8 normalize`, `9 annotate`, `10 caption`, `11 ground`

## 出力物

- `<video_id>.chunks.jsonl`: 1 行 1 チャンク
- `<video_id>.md`: チャンクごとの Markdown
- `report.md`: 取得元、警告、発話と画面の対応、フレーム一覧
- `viewer.html`: 単体でも開けるビューア (`vidx serve` なら動画のシークも安定します)
- `<video_id>.index.json`, `manifest.json`, `stage0_probe.json` から `stage11_ground.json`
- `images/<video_id>/gen_<hash>/frame_NNN.jpg`: 画像の内容ごとに別ディレクトリ。古いものは、全ステージが完了して出力が更新されたあとに削除します

画像や `manifest.json` 内のパスは出力ディレクトリからの相対パスです。ディレクトリごと移動しても参照は壊れません。

`report.md` の `Processing path` は、全ステージが本来の経路で完了すれば `primary`、どこかで代替処理に切り替わっていれば `degraded` です。該当ステージは `Degraded stages` に並びます。

各チャンクの主なフィールド:

- `start_sec`, `end_sec`, `title`, `summary`, `keywords`, `transcript`, `embedding_text`
- `speaker_info`: 登場順の話者
- `image_refs`: フレームと、鮮明度・変化量・OCR・キャプション・グラウンディングのスコア
- `grounded_steps`: 発話単位の、対応する画面、一致スコア、根拠になった語
- `processing_meta`: 文字起こしの取得元、使った adapter、分割の根拠

## 設計メモ

動画を agent / LLM に読ませる既存ツールから参考にする点は [Reference Notes: Video Agent Tools](docs/reference-video-agent-tools.md) に整理しています。

Agent 用の操作手順は [skills/vidx-watch/SKILL.md](skills/vidx-watch/SKILL.md) にあります。

## 設定

設定は TOML で上書きできます。現在は以下の探索順です。

1. `./vidx.toml`
2. `~/.config/vidx/config.toml`
3. どちらも無ければデフォルト設定

全項目の説明と、RTX 3070 (8 GB)・Apple Silicon・Codex 向けのプロファイルは [vidx.toml.example](vidx.toml.example) にあります。

API キーは設定ファイルではなく環境変数から読みます。

```bash
export ANTHROPIC_API_KEY=...
export OPENAI_API_KEY=...
export GROQ_API_KEY=...
export CODEX_API_KEY=...   # 無ければ OPENAI_API_KEY を使用
```

これらのキーは各社の公式 API (`https://api.anthropic.com` など) にだけ送ります。別の URL を使う場合は、`llm.api_key_env`、`vision.vlm_api_key_env`、`asr.api_key_env` でキーの環境変数名を指定してください。

## 開発

このプロジェクトは t-wada 式 TDD を前提に進めています。詳細は [CLAUDE.md](CLAUDE.md) と [SPEC.md](SPEC.md) を参照してください。

よく使うコマンド:

```bash
cargo test --workspace
cargo fmt
cargo clippy --all-targets -- -D warnings
```

## Workspace

```text
crates/
  vidx-core      ドメイン型、設定、エラー、ハッシュ
  vidx-media     ffmpeg / ffprobe ラッパ
  vidx-asr       ASR adapter
  vidx-vision    OCR / caption / frame enrich
  vidx-segment   粗分割、意味分割、正規化、注釈、グラウンディング
  vidx-llm       LLM client
  vidx-output    JSONL / Markdown / HTML ビューア出力
  vidx-pipeline  stage / manifest / runner
  vidx-cli       バイナリエントリポイント、ビューア用サーバー
```

## ライセンス

MIT
