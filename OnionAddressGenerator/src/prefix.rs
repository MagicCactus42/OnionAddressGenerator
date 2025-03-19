/// Fast prefix matching for onion addresses.
///
/// Pre-decodes a base32 prefix into a raw byte pattern + mask so the hot path
/// only needs integer comparison (no base32 encoding per candidate).
///
/// Onion v3 address = base32(pubkey[32] || checksum[2] || version[1])
/// The first N chars of the base32 address correspond to the first 5*N bits of pubkey.

/// Pre-computed prefix pattern for fast matching against pubkey bytes.
pub struct PrefixMatcher {
    /// Full bytes to compare.
    pub full_bytes: Vec<u8>,
    /// Number of full bytes.
    pub n_full: usize,
    /// Partial byte value (remaining bits, shifted to MSB position within relevant bits).
    pub partial_val: u8,
    /// Mask for partial byte comparison.
    pub partial_mask: u8,
    /// Original prefix string for display.
    pub prefix: String,
    /// Number of bits in the prefix.
    pub prefix_bits: usize,
}

fn base32_decode_char(c: u8) -> Option<u8> {
    match c {
        b'a'..=b'z' => Some(c - b'a'),
        b'A'..=b'Z' => Some(c - b'A'),
        b'2'..=b'7' => Some(c - b'2' + 26),
        _ => None,
    }
}

impl PrefixMatcher {
    pub fn new(prefix: &str) -> Result<Self, String> {
        if prefix.is_empty() {
            return Err("Prefix cannot be empty".into());
        }

        // Validate all chars are valid base32
        let mut bits: Vec<bool> = Vec::with_capacity(prefix.len() * 5);
        for c in prefix.bytes() {
            let val = base32_decode_char(c)
                .ok_or_else(|| format!("Invalid base32 character: '{}'", c as char))?;
            for i in (0..5).rev() {
                bits.push((val >> i) & 1 == 1);
            }
        }

        let total_bits = bits.len();
        let n_full = total_bits / 8;
        let remaining = total_bits % 8;

        let mut full_bytes = Vec::with_capacity(n_full);
        for i in 0..n_full {
            let mut byte = 0u8;
            for j in 0..8 {
                byte |= (bits[i * 8 + j] as u8) << (7 - j);
            }
            full_bytes.push(byte);
        }

        let (partial_val, partial_mask) = if remaining > 0 {
            let mut val = 0u8;
            let mut mask = 0u8;
            for j in 0..remaining {
                val |= (bits[n_full * 8 + j] as u8) << (7 - j);
                mask |= 1 << (7 - j);
            }
            (val, mask)
        } else {
            (0, 0)
        };

        Ok(PrefixMatcher {
            full_bytes,
            n_full,
            partial_val,
            partial_mask,
            prefix: prefix.to_lowercase(),
            prefix_bits: total_bits,
        })
    }

    /// Check if a 32-byte pubkey matches the prefix.
    /// This is the hot path - must be as fast as possible.
    #[inline(always)]
    pub fn matches(&self, pubkey: &[u8; 32]) -> bool {
        // Compare full bytes
        for i in 0..self.n_full {
            if pubkey[i] != self.full_bytes[i] {
                return false;
            }
        }

        // Compare partial byte
        if self.partial_mask != 0 {
            if (pubkey[self.n_full] & self.partial_mask) != self.partial_val {
                return false;
            }
        }

        true
    }

    /// Quick pre-check: does the first byte match?
    /// Used as a fast filter before calling full fe_tobytes + matches.
    #[inline(always)]
    pub fn quick_reject(&self, first_byte: u8) -> bool {
        if self.n_full >= 1 {
            first_byte != self.full_bytes[0]
        } else {
            // Prefix is less than 8 bits, check partial
            (first_byte & self.partial_mask) != self.partial_val
        }
    }

    /// Estimated number of attempts needed (2^prefix_bits).
    pub fn difficulty(&self) -> f64 {
        (2.0f64).powi(self.prefix_bits as i32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_single_char() {
        // 'a' = 0b00000 in base32 -> first 5 bits of pubkey are 00000
        let m = PrefixMatcher::new("a").unwrap();
        assert_eq!(m.n_full, 0);
        assert_eq!(m.partial_mask, 0b11111000);
        assert_eq!(m.partial_val, 0b00000000);

        let mut key = [0u8; 32];
        assert!(m.matches(&key));

        key[0] = 0b00001000; // bit 4 set -> 'a' still? no, that changes 5th bit
        assert!(!m.matches(&key));
    }

    #[test]
    fn test_known_prefix() {
        // "cact" = c(2) a(0) c(2) t(19)
        // bits: 00010 00000 00010 10011
        // = 0001_0000 0000_0101 0011_xxxx
        // full_bytes: [0x10, 0x05]
        // partial: 0011 -> val=0x30, mask=0xF0
        let m = PrefixMatcher::new("cact").unwrap();
        assert_eq!(m.n_full, 2);
        assert_eq!(m.full_bytes, vec![0x10, 0x05]);
        assert_eq!(m.partial_mask, 0xF0);
        assert_eq!(m.partial_val, 0x30);
    }

    #[test]
    fn test_case_insensitive() {
        let m1 = PrefixMatcher::new("Cactus").unwrap();
        let m2 = PrefixMatcher::new("cactus").unwrap();
        assert_eq!(m1.full_bytes, m2.full_bytes);
        assert_eq!(m1.partial_val, m2.partial_val);
        assert_eq!(m1.partial_mask, m2.partial_mask);
    }

    #[test]
    fn test_invalid_char() {
        assert!(PrefixMatcher::new("hello!").is_err());
        assert!(PrefixMatcher::new("abc1").is_err()); // '1' not in base32
    }
}
