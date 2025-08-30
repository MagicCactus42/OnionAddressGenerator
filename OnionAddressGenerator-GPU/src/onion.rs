/// Onion v3 address encoding and Tor hidden service key file generation.
///
/// onion_address = base32(PUBKEY || CHECKSUM || VERSION) + ".onion"
/// CHECKSUM = SHA3_256(".onion checksum" || PUBKEY || VERSION)[:2]
/// VERSION = 0x03

use sha3::{Digest, Sha3_256};
use std::fs;
use std::io::Write;
use std::path::Path;

const ONION_VERSION: u8 = 0x03;

/// Compute the 2-byte checksum for a Tor v3 onion address.
pub fn onion_checksum(pubkey: &[u8; 32]) -> [u8; 2] {
    let mut hasher = Sha3_256::new();
    hasher.update(b".onion checksum");
    hasher.update(pubkey);
    hasher.update([ONION_VERSION]);
    let hash = hasher.finalize();
    [hash[0], hash[1]]
}

/// Encode a public key into a .onion address string (without ".onion" suffix).
pub fn encode_onion_address(pubkey: &[u8; 32]) -> String {
    let checksum = onion_checksum(pubkey);
    let mut input = [0u8; 35]; // 32 + 2 + 1
    input[..32].copy_from_slice(pubkey);
    input[32..34].copy_from_slice(&checksum);
    input[34] = ONION_VERSION;

    data_encoding::BASE32_NOPAD
        .encode(&input)
        .to_lowercase()
}

/// Full onion address with .onion suffix.
pub fn full_onion_address(pubkey: &[u8; 32]) -> String {
    format!("{}.onion", encode_onion_address(pubkey))
}

/// Header for hs_ed25519_secret_key file.
const SECRET_KEY_HEADER: &[u8] = b"== ed25519v1-secret: type0 ==\x00\x00\x00";

/// Header for hs_ed25519_public_key file.
const PUBLIC_KEY_HEADER: &[u8] = b"== ed25519v1-public: type0 ==\x00\x00\x00";

/// Write Tor hidden service key files to a directory.
///
/// `expanded_secret_key`: 64 bytes (clamped scalar || nonce prefix)
/// `pubkey`: 32 bytes compressed ed25519 public key
pub fn write_tor_keys(
    dir: &Path,
    expanded_secret_key: &[u8; 64],
    pubkey: &[u8; 32],
) -> std::io::Result<()> {
    fs::create_dir_all(dir)?;

    // hs_ed25519_secret_key: 32-byte header + 64-byte expanded key
    let secret_path = dir.join("hs_ed25519_secret_key");
    let mut f = fs::File::create(&secret_path)?;
    f.write_all(SECRET_KEY_HEADER)?;
    f.write_all(expanded_secret_key)?;

    // hs_ed25519_public_key: 32-byte header + 32-byte pubkey
    let public_path = dir.join("hs_ed25519_public_key");
    let mut f = fs::File::create(&public_path)?;
    f.write_all(PUBLIC_KEY_HEADER)?;
    f.write_all(pubkey)?;

    // hostname
    let hostname_path = dir.join("hostname");
    let mut f = fs::File::create(&hostname_path)?;
    writeln!(f, "{}", full_onion_address(pubkey))?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_onion_address_length() {
        let pubkey = [0u8; 32];
        let addr = encode_onion_address(&pubkey);
        // 35 bytes * 8 / 5 = 56 chars
        assert_eq!(addr.len(), 56);
    }

    #[test]
    fn test_onion_address_lowercase() {
        let pubkey = [0xFFu8; 32];
        let addr = encode_onion_address(&pubkey);
        assert_eq!(addr, addr.to_lowercase());
    }
}
