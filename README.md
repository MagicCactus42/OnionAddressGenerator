# TorDomainFinder

Tor v3 vanity `.onion` address generator. Brute-forces ed25519 keypairs until the public key encodes to an address matching your desired prefix.

Two implementations:
- **OnionAddressGenerator** — multi-threaded CPU (~11M keys/sec per core, ~68M/s on i5-9600K)
- **OnionAddressGenerator-GPU** — OpenCL GPU-accelerated (~500M/s on RTX 2070)

## Build

```bash
# CPU version
cd OnionAddressGenerator
RUSTFLAGS="-C target-cpu=native" cargo build --release

# GPU version (requires OpenCL)
cd OnionAddressGenerator-GPU
cargo build --release
```

## Usage

```bash
# Find address starting with "cactus"
./OnionAddressGenerator/target/release/OnionAddressGenerator cactus

# GPU version
./OnionAddressGenerator-GPU/target/release/OnionAddressGenerator-GPU cactus

# Options
-j, --threads <N>     CPU worker threads (default: all cores)
-o, --output <DIR>    Output directory (default: .)
-c, --continuous      Keep searching after first match
```

## Output

Creates a directory per match containing Tor hidden service keys:
```
<address>/
  hs_ed25519_secret_key
  hs_ed25519_public_key
  hostname
```

Copy to your `HiddenServiceDir` in `torrc`.

## Speed

Each prefix character = 5 bits of difficulty (32x harder).

| Prefix | Expected | i5-9600K (6c, 68M/s) | RTX 2070 (500M/s) |
|:------:|:--------:|:--------------------:|:-----------------:|
| 4 char | 1M | <1s | <1s |
| 5 char | 33M | <1s | <1s |
| 6 char | 1B | ~15s | ~2s |
| 7 char | 34B | ~8min | ~1min |
| 8 char | 1.1T | ~4.5h | ~37min |

## License

MIT
