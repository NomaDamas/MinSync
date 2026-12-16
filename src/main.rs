use clap::Parser;
use minsync::cli::Cli;
use minsync::hardware::Hardware;
use std::process;

fn main() {
    let cli = Cli::parse();

    let level = if cli.verbose {
        "debug"
    } else if cli.quiet {
        "error"
    } else {
        "info"
    };
    tracing_subscriber::fmt()
        .with_env_filter(format!("minsync={level}"))
        .with_writer(std::io::stderr)
        .init();

    let root = std::env::current_dir().unwrap_or_else(|error| {
        eprintln!("Error: cannot determine current directory: {error}");
        process::exit(1);
    });
    let minsync_dir = root.join(".minsync");

    let hardware = Hardware::probe();
    let existing_lance_threads = std::env::var("LANCE_CPU_THREADS").ok();
    if let Some(floor) = hardware.lance_cpu_threads_override(existing_lance_threads.as_deref()) {
        std::env::set_var("LANCE_CPU_THREADS", floor.to_string());
    }

    let worker_threads = hardware.tokio_worker_threads();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(worker_threads)
        .enable_all()
        .build()
        .unwrap_or_else(|error| {
            eprintln!("Error: cannot initialize async runtime: {error}");
            process::exit(1);
        });

    match runtime.block_on(minsync::commands::run(cli, root, minsync_dir)) {
        Ok(code) => process::exit(code),
        Err(error) => {
            eprintln!("Error: {error}");
            process::exit(error.exit_code());
        }
    }
}
