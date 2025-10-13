mod gpu;
mod keys;
mod onion;
mod prefix;

use clap::Parser;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "OnionAddressGenerator-GPU",
    about = "GPU-accelerated Tor v3 vanity onion address generator"
)]
struct Args {
    /// The base32 prefix to search for (e.g., "cactus")
    prefix: String,

    /// OpenCL device index (0 = first GPU)
    #[arg(short, long, default_value = "0")]
    device: usize,

    /// Number of GPU threads (default: 65536)
    #[arg(short = 'n', long, default_value = "65536")]
    threads: usize,

    /// Workgroup size (default: 256)
    #[arg(short = 'w', long, default_value = "256")]
    workgroup: usize,

    /// Batches per kernel dispatch (default: 64)
    #[arg(short = 'b', long, default_value = "64")]
    batches: u32,

    /// Output directory for generated keys
    #[arg(short, long, default_value = ".")]
    output: PathBuf,

    /// Keep searching after first match
    #[arg(short, long)]
    continuous: bool,

    /// Stats reporting interval in seconds
    #[arg(long, default_value = "3")]
    stats_interval: u64,
}

fn try_match(
    y_bytes_raw: &[u8; 32],
    expanded_key: &keys::ExpandedKey,
    offset: i64,
    output_dir: &PathBuf,
) -> bool {
    for sign in 0..2u8 {
        let mut pubkey = *y_bytes_raw;
        pubkey[31] = (pubkey[31] & 0x7F) | (sign << 7);
        let expanded = keys::reconstruct_key(expanded_key, offset, &pubkey);
        if keys::verify_key(&expanded, &pubkey) {
            let address = onion::full_onion_address(&pubkey);
            eprintln!("FOUND: {}", address);
            let key_dir = output_dir.join(address.replace(".onion", ""));
            if let Err(e) = onion::write_tor_keys(&key_dir, &expanded, &pubkey) {
                eprintln!("Error writing keys: {}", e);
            } else {
                eprintln!("Keys written to: {}", key_dir.display());
            }
            return true;
        }
    }
    false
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

    let difficulty = matcher.difficulty();

    // List GPU devices
    let devices = gpu::list_devices();
    if devices.is_empty() {
        eprintln!("Error: No OpenCL GPU devices found");
        std::process::exit(1);
    }

    eprintln!("OnionAddressGenerator-GPU - GPU-accelerated Tor v3 vanity address generator");
    eprintln!("Available devices:");
    for (i, (name, _)) in devices.iter().enumerate() {
        eprintln!("  [{}] {}", i, name);
    }

    if args.device >= devices.len() {
        eprintln!("Error: Device index {} out of range (0..{})", args.device, devices.len() - 1);
        std::process::exit(1);
    }

    let (ref dev_name, ref device) = devices[args.device];
    eprintln!();
    eprintln!("Prefix:     \"{}\"", matcher.prefix);
    eprintln!("Bits:       {} ({:.0} expected attempts)", matcher.prefix_bits, difficulty);
    eprintln!("Device:     [{}] {}", args.device, dev_name);
    eprintln!("Threads:    {}", args.threads);
    eprintln!("Workgroup:  {}", args.workgroup);
    eprintln!("Batches:    {} per dispatch", args.batches);
    eprintln!("Output:     {}", args.output.display());
    eprintln!();

    // Create GPU searcher
    eprintln!("Compiling OpenCL kernel...");
    let mut searcher = match gpu::GpuSearcher::new(&matcher, device, args.threads, args.workgroup) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("Error creating GPU searcher: {}", e);
            std::process::exit(1);
        }
    };

    // Initialize threads with random keypairs
    eprintln!("Generating {} keypairs and uploading to GPU...", args.threads);
    if let Err(e) = searcher.init_threads() {
        eprintln!("Error initializing threads: {}", e);
        std::process::exit(1);
    }

    eprintln!("Starting search...");
    eprintln!();

    let start = Instant::now();
    let mut last_time = start;
    let mut last_keys = 0u64;
    let mut total_keys = 0u64;
    let mut found = false;

    loop {
        // Dispatch kernel
        let matches = match searcher.dispatch(args.batches) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("Dispatch error: {}", e);
                std::process::exit(1);
            }
        };

        // Read keys checked
        let gpu_keys = match searcher.read_keys_checked() {
            Ok(k) => k,
            Err(e) => {
                eprintln!("Error reading keys_checked: {}", e);
                // Estimate from dispatch parameters
                total_keys += (args.threads as u64) * (args.batches as u64) * (BATCH_TOTAL as u64);
                total_keys // use estimate
            }
        };
        total_keys = gpu_keys;

        // Handle matches
        for m in &matches {
            let thread_id = m.thread_id as usize;
            if thread_id < searcher.keys.len() {
                if try_match(&m.y_bytes, &searcher.keys[thread_id], m.offset, &args.output) {
                    found = true;
                    if !args.continuous {
                        break;
                    }
                }
            }
        }

        if found && !args.continuous {
            break;
        }

        // Stats reporting
        let now = Instant::now();
        let interval = now.duration_since(last_time).as_secs_f64();
        if interval >= args.stats_interval as f64 {
            let elapsed = now.duration_since(start).as_secs_f64();
            let interval_keys = total_keys - last_keys;
            let rate = interval_keys as f64 / interval;
            let avg_rate = total_keys as f64 / elapsed;

            eprintln!(
                "[{:6.1}s] {:>12} keys | {:>8.2}M/s (avg {:>8.2}M/s) | {:.1}% of expected",
                elapsed,
                total_keys,
                rate / 1_000_000.0,
                avg_rate / 1_000_000.0,
                (total_keys as f64 / difficulty) * 100.0,
            );

            last_keys = total_keys;
            last_time = now;
        }
    }

    let elapsed = start.elapsed().as_secs_f64();
    eprintln!();
    eprintln!(
        "Done. Total keys: {}, elapsed: {:.1}s, avg: {:.2}M/s",
        total_keys,
        elapsed,
        total_keys as f64 / elapsed / 1_000_000.0,
    );
}

const BATCH_TOTAL: u64 = 33;
