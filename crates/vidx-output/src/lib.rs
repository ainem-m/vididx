//! Output files of a processed video: JSONL chunks, Markdown, index, and the HTML viewer.

#[cfg(test)]
mod fixtures;
mod markdown;
mod output;
mod viewer;

pub use markdown::{markdown_image, render_step, speaker_badge, write_markdown};
pub use output::{
    OutputIndex, REPORT_FILE, markdown_file_name, read_chunks_jsonl, write_chunks_jsonl,
    write_index,
};
pub use viewer::{VIEWER_FILE, ViewerData, render_viewer, write_viewer};
