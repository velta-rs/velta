#![forbid(unsafe_code)]

use clap::Parser;
use velta_infer::serve::cli::{run_cli, Cli};

fn main() {
    let cli = Cli::parse();
    if let Err(err) = run_cli(cli) {
        eprintln!("velta error: {err}");
        std::process::exit(1);
    }
}
