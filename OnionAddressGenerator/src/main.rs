mod field;
mod keys;
mod onion;
mod prefix;
mod search;

use clap::Parser;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

#[derive(Parser)]
#[command(name = "OnionAddressGenerator", about = "Ultra-fast Tor v3 vanity onion address generator")]
struct Args {
    /// The base32 prefix to search for (e.g., "cactus")
    prefix: String,

    /// Number of threads (defaults to number of CPU cores)
    #[arg(short = 'j', long)]
    threads: Option<usize>,

    /// Output directory for generated keys
    #[arg(short, long, default_value = ".")]
    output: PathBuf,

    /// Keep searching after first match (find multiple addresses)
    #[arg(short, long)]
    continuous: bool,

    /// Stats reporting interval in seconds
    #[arg(long, default_value = "3")]
    stats_interval: u64,
}

fn main() {
    let args = Args::parse();

    let matcher = match prefix::PrefixMatcher::new(&args.prefix) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Error: {}", e);
            std::process::exit(1);
        }
    };

    let n_threads = args.threads.unwrap_or_else(num_cpus::get_physical);
    let difficulty = matcher.difficulty();

    eprintln!("OnionAddressGenerator - Tor v3 vanity address generator");
    eprintln!("Prefix:     \"{}\"", matcher.prefix);
    eprintln!("Bits:       {} ({:.0} expected attempts)", matcher.prefix_bits, difficulty);
    eprintln!("Threads:    {}", n_threads);
    eprintln!("Output:     {}", args.output.display());
    eprintln!();

    let stop = Arc::new(AtomicBool::new(false));
    let counter = Arc::new(AtomicU64::new(0));

    // Spawn worker threads
    let mut handles = Vec::new();
    for i in 0..n_threads {
        let stop = Arc::clone(&stop);
        let counter = Arc::clone(&counter);
        let output = args.output.clone();
        let prefix_str = args.prefix.clone();

        handles.push(std::thread::spawn(move || {
            let matcher = prefix::PrefixMatcher::new(&prefix_str).unwrap();
            search::search_thread(&matcher, &stop, &counter, &output, i);
        }));
    }

    // Stats reporting thread
    let stop_stats = Arc::clone(&stop);
    let counter_stats = Arc::clone(&counter);
    let stats_interval = args.stats_interval;
    let stats_handle = std::thread::spawn(move || {
        let start = Instant::now();
        let mut last_count = 0u64;
        let mut last_time = start;

        loop {
            std::thread::sleep(std::time::Duration::from_secs(stats_interval));

            if stop_stats.load(Ordering::Relaxed) {
                break;
            }

            let now = Instant::now();
            let total = counter_stats.load(Ordering::Relaxed);
            let elapsed = now.duration_since(start).as_secs_f64();
            let interval = now.duration_since(last_time).as_secs_f64();
            let interval_count = total - last_count;

            let rate = interval_count as f64 / interval;
            let avg_rate = total as f64 / elapsed;

            eprintln!(
                "[{:6.1}s] {:>12} keys | {:>8.2}M/s (avg {:>8.2}M/s) | {:.1}% of expected",
                elapsed,
                total,
                rate / 1_000_000.0,
                avg_rate / 1_000_000.0,
                (total as f64 / difficulty) * 100.0,
            );

            last_count = total;
            last_time = now;
        }
    });

    // Wait for workers
    for h in handles {
        let _ = h.join();
    }
    stop.store(true, Ordering::Relaxed);
    let _ = stats_handle.join();

    let total = counter.load(Ordering::Relaxed);
    eprintln!("\nTotal keys checked: {}", total);
}
