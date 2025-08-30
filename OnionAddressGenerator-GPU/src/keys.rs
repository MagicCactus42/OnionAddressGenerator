/// Key generation and reconstruction for ed25519/Tor v3.
///
/// Generate: seed(32B) -> SHA-512 -> clamp(first 32B) + nonce_prefix(last 32B)
/// Clamp: bytes[0] &= 248; bytes[31] &= 127; bytes[31] |= 64;
/// Reconstruct on match: new_scalar = original_scalar + offset * 8 (mod group_order l)

use curve25519_dalek::constants::ED25519_BASEPOINT_TABLE;
use curve25519_dalek::edwards::EdwardsPoint;
use curve25519_dalek::scalar::Scalar;
use sha2::{Digest, Sha512};

/// Expanded key: clamped scalar (32 bytes) + nonce prefix (32 bytes).
pub struct ExpandedKey {
    /// Clamped scalar bytes (first 32 of SHA-512 output, clamped).
    pub scalar_bytes: [u8; 32],
    /// Nonce prefix (last 32 of SHA-512 output). Preserved across key reconstruction.
    pub nonce_prefix: [u8; 32],
    /// The scalar value for dalek operations.
    pub scalar: Scalar,
}

/// Generate a random seed and expand it into an ed25519 keypair.
pub fn generate_key() -> (ExpandedKey, EdwardsPoint) {
    let seed: [u8; 32] = rand::random();
    expand_key(&seed)
}

/// Expand a seed into an ed25519 expanded key and compute the public key point.
pub fn expand_key(seed: &[u8; 32]) -> (ExpandedKey, EdwardsPoint) {
    let hash = Sha512::digest(seed);
    let mut scalar_bytes = [0u8; 32];
    let mut nonce_prefix = [0u8; 32];
    scalar_bytes.copy_from_slice(&hash[..32]);
    nonce_prefix.copy_from_slice(&hash[32..]);

    clamp(&mut scalar_bytes);

    let scalar = Scalar::from_bytes_mod_order(scalar_bytes);
    let point = &scalar * ED25519_BASEPOINT_TABLE;

    (
        ExpandedKey {
            scalar_bytes,
            nonce_prefix,
            scalar,
        },
        point,
    )
}

/// Clamp a scalar per ed25519 spec.
#[inline]
pub fn clamp(bytes: &mut [u8; 32]) {
    bytes[0] &= 248;
    bytes[31] &= 127;
    bytes[31] |= 64;
}

/// Reconstruct the expanded secret key after finding a match.
///
/// The new scalar = original_scalar + offset * 8 (mod l).
/// We step by 8 because that's the cofactor, ensuring the resulting point
/// is still in the prime-order subgroup.
///
/// Returns the 64-byte expanded secret key (for Tor) and the 32-byte pubkey.
pub fn reconstruct_key(
    original: &ExpandedKey,
    offset: i64,
    _pubkey_bytes: &[u8; 32],
) -> [u8; 64] {
    // Compute new_scalar = original_scalar + offset * 8 mod l
    let offset_times_8 = if offset >= 0 {
        let val = (offset as u64) * 8;
        let mut bytes = [0u8; 32];
        bytes[..8].copy_from_slice(&val.to_le_bytes());
        Scalar::from_bytes_mod_order(bytes)
    } else {
        let val = ((-offset) as u64) * 8;
        let mut bytes = [0u8; 32];
        bytes[..8].copy_from_slice(&val.to_le_bytes());
        -Scalar::from_bytes_mod_order(bytes)
    };

    let new_scalar = original.scalar + offset_times_8;
    let new_scalar_bytes = new_scalar.to_bytes();

    // Build 64-byte expanded key: new_scalar_bytes || original nonce_prefix
    let mut expanded = [0u8; 64];
    expanded[..32].copy_from_slice(&new_scalar_bytes);
    expanded[32..].copy_from_slice(&original.nonce_prefix);

    expanded
}

/// Verify that a reconstructed key produces the expected public key.
pub fn verify_key(expanded: &[u8; 64], expected_pubkey: &[u8; 32]) -> bool {
    let mut scalar_bytes = [0u8; 32];
    scalar_bytes.copy_from_slice(&expanded[..32]);
    let scalar = Scalar::from_bytes_mod_order(scalar_bytes);
    let point = &scalar * ED25519_BASEPOINT_TABLE;
    let computed = point.compress().to_bytes();
    computed == *expected_pubkey
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_generate_and_verify() {
        let (key, point) = generate_key();
        let pubkey = point.compress().to_bytes();
        let mut expanded = [0u8; 64];
        expanded[..32].copy_from_slice(&key.scalar_bytes);
        expanded[32..].copy_from_slice(&key.nonce_prefix);
        assert!(verify_key(&expanded, &pubkey));
    }

    #[test]
    fn test_reconstruct_offset_zero() {
        let (key, point) = generate_key();
        let pubkey = point.compress().to_bytes();
        let expanded = reconstruct_key(&key, 0, &pubkey);
        assert!(verify_key(&expanded, &pubkey));
    }

    #[test]
    fn test_reconstruct_positive_offset() {
        let (key, _point) = generate_key();

        // Compute expected: scalar + 42*8
        let offset: i64 = 42;
        let delta = Scalar::from(336u64); // 42 * 8
        let new_scalar = key.scalar + delta;
        let new_point = &new_scalar * ED25519_BASEPOINT_TABLE;
        let expected_pubkey = new_point.compress().to_bytes();

        let expanded = reconstruct_key(&key, offset, &expected_pubkey);
        assert!(verify_key(&expanded, &expected_pubkey));
    }

    #[test]
    fn test_clamping() {
        let mut bytes = [0xFF; 32];
        clamp(&mut bytes);
        assert_eq!(bytes[0] & 7, 0);     // low 3 bits clear
        assert_eq!(bytes[31] & 128, 0);  // high bit clear
        assert_eq!(bytes[31] & 64, 64);  // bit 6 set
    }
}
