//! Pipeline orchestration: cached stages from media probe to grounded chunks.

mod artifacts;
mod assemble;
mod cache;
mod frames;
mod language;
pub mod manifest;
mod report;
pub mod runner;
pub mod stage;
#[cfg(test)]
mod testing;
mod transcript;
mod vision;

pub use cache::{STAGES, parse_stage};
pub use manifest::Manifest;
pub use runner::run_pipeline;
pub use stage::{JobContext, Stage, StageError};
