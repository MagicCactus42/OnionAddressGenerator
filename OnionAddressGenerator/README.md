# OnionAddressGenerator

Ultra-fast Tor v3 vanity `.onion` address generator.

## Build

```
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

## Usage

```
./target/release/OnionAddressGenerator <PREFIX> [OPTIONS]
```

**Prefix** — base32 characters only: `a-z`, `2-7`.

### Flags

| Flag | Default | Description |
|------|---------|-------------|
| `-j, --threads <N>` | all physical cores | Worker thread count |
| `-o, --output <DIR>` | `.` (current dir) | Output directory |
| `-c, --continuous` | off | Keep searching after first match |
| `--stats-interval <S>` | `3` | Stats reporting interval (seconds) |

### Examples

```bash
# Find address starting with "cactus"
./target/release/OnionAddressGenerator cactus

# 8 threads, save to ~/keys/
./target/release/OnionAddressGenerator cactus -j 8 -o ~/keys/

# Find multiple matches
./target/release/OnionAddressGenerator ab --continuous
```

## Output

For each match, a directory is created: `<OUTPUT>/<address>/`

```
<address>/
  hs_ed25519_secret_key   # 96B — Tor expanded secret key
  hs_ed25519_public_key   # 64B — Tor public key
  hostname                # <address>.onion
```

Copy the directory contents to your Tor hidden service dir (`HiddenServiceDir` in `torrc`).

## Speed

~12M keys/sec per core. Each prefix character adds 5 bits of difficulty (32x harder).

| Prefix length | Expected attempts | i5-9700K (6c) | M4 Pro (10c) | M4 Max (12c) |
|:---:|---:|---:|---:|---:|
| 4 | 1M | <1s | <1s | <1s |
| 5 | 33M | <1s | <1s | <1s |
| 6 | 1.07B | ~15s | ~4s | ~3s |
| 7 | 34B | ~8min | ~2.5min | ~2min |
| 8 | 1.1T | ~4.4h | ~1.3h | ~1h |
