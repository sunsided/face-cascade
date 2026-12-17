//! Trainer and evaluation tools for `facecascade` models.
//!
//! ```mermaid
//! flowchart LR
//!   wider[WIDER FACE + landmarks] --> prepare
//!   prepare --> data[train.fcd / val.fcd]
//!   data --> train
//!   wider --> train-pose --> pose[pose.fcm]
//!   train --> model[model.fcm]
//!   model --> eval & detect
//! ```

mod boost;
mod cli;
mod compare;
mod dataset;
mod degrade;
mod eval;
mod eyes;
mod features;
mod mine;
mod patch;
mod pose;
mod prepare;
mod samples;
mod train;
mod wider;

use clap::Parser;

/// Parses the command line and runs the selected subcommand.
fn main() -> anyhow::Result<()> {
    cli::Cli::parse().run()
}
