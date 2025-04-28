/// Field element in GF(p) where p = 2^255 - 19.
/// Represented as 5 x 51-bit unsigned limbs in radix 2^51.
/// Variable-time arithmetic (no constant-time needed for vanity mining).
#[derive(Clone, Copy, Debug)]
#[repr(align(32))]
pub struct Fe(pub [u64; 5]);

const BOT51: u64 = (1u64 << 51) - 1;

pub const FE_ZERO: Fe = Fe([0; 5]);
pub const FE_ONE: Fe = Fe([1, 0, 0, 0, 0]);

#[inline(always)]
pub fn fe_add(a: &Fe, b: &Fe) -> Fe {
    Fe([
        a.0[0] + b.0[0],
        a.0[1] + b.0[1],
        a.0[2] + b.0[2],
        a.0[3] + b.0[3],
        a.0[4] + b.0[4],
    ])
}

#[inline(always)]
pub fn fe_sub(a: &Fe, b: &Fe) -> Fe {
    // Add 2*p to avoid underflow
    Fe([
        a.0[0] + 0xFFFFFFFFFFFDA - b.0[0],
        a.0[1] + 0xFFFFFFFFFFFFE - b.0[1],
        a.0[2] + 0xFFFFFFFFFFFFE - b.0[2],
        a.0[3] + 0xFFFFFFFFFFFFE - b.0[3],
        a.0[4] + 0xFFFFFFFFFFFFE - b.0[4],
    ])
}

/// Carry/reduce a field element so each limb fits in 51 bits.
#[inline(always)]
pub fn fe_carry(a: &Fe) -> Fe {
    let mut h = a.0;

    let c = h[0] >> 51;
    h[0] &= BOT51;
    h[1] += c;

    let c = h[1] >> 51;
    h[1] &= BOT51;
    h[2] += c;

    let c = h[2] >> 51;
    h[2] &= BOT51;
    h[3] += c;

    let c = h[3] >> 51;
    h[3] &= BOT51;
    h[4] += c;

    let c = h[4] >> 51;
    h[4] &= BOT51;
    h[0] += c * 19;

    // One more carry in case c*19 overflows limb 0
    let c = h[0] >> 51;
    h[0] &= BOT51;
    h[1] += c;

    Fe(h)
}

/// Schoolbook multiplication with 5x51-bit limbs.
/// 25 partial products using u128, reduction via *19.
#[inline(always)]
pub fn fe_mul(a: &Fe, b: &Fe) -> Fe {
    let a0 = a.0[0] as u128;
    let a1 = a.0[1] as u128;
    let a2 = a.0[2] as u128;
    let a3 = a.0[3] as u128;
    let a4 = a.0[4] as u128;

    let b0 = b.0[0] as u128;
    let b1 = b.0[1] as u128;
    let b2 = b.0[2] as u128;
    let b3 = b.0[3] as u128;
    let b4 = b.0[4] as u128;

    // For terms that wrap around mod 2^255, multiply by 19
    let b1_19 = (b.0[1] * 19) as u128;
    let b2_19 = (b.0[2] * 19) as u128;
    let b3_19 = (b.0[3] * 19) as u128;
    let b4_19 = (b.0[4] * 19) as u128;

    let mut h0 = a0 * b0 + a1 * b4_19 + a2 * b3_19 + a3 * b2_19 + a4 * b1_19;
    let mut h1 = a0 * b1 + a1 * b0 + a2 * b4_19 + a3 * b3_19 + a4 * b2_19;
    let mut h2 = a0 * b2 + a1 * b1 + a2 * b0 + a3 * b4_19 + a4 * b3_19;
    let mut h3 = a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0 + a4 * b4_19;
    let mut h4 = a0 * b4 + a1 * b3 + a2 * b2 + a3 * b1 + a4 * b0;

    let c = (h0 >> 51) as u64;
    h0 &= BOT51 as u128;
    h1 += c as u128;

    let c = (h1 >> 51) as u64;
    h1 &= BOT51 as u128;
    h2 += c as u128;

    let c = (h2 >> 51) as u64;
    h2 &= BOT51 as u128;
    h3 += c as u128;

    let c = (h3 >> 51) as u64;
    h3 &= BOT51 as u128;
    h4 += c as u128;

    let c = (h4 >> 51) as u64;
    h4 &= BOT51 as u128;
    h0 += (c * 19) as u128;

    let c = (h0 >> 51) as u64;
    h0 &= BOT51 as u128;
    h1 += c as u128;

    Fe([h0 as u64, h1 as u64, h2 as u64, h3 as u64, h4 as u64])
}

/// Squaring - exploits symmetry for fewer multiplications.
#[inline(always)]
pub fn fe_sq(a: &Fe) -> Fe {
    let a0 = a.0[0] as u128;
    let a1 = a.0[1] as u128;
    let a2 = a.0[2] as u128;
    let a3 = a.0[3] as u128;
    let a4 = a.0[4] as u128;

    let a0_2 = 2 * a0;
    let a1_2 = 2 * a1;

    let a1_38 = (a.0[1] * 38) as u128;
    let a2_38 = (a.0[2] * 38) as u128;
    let a3_38 = (a.0[3] * 38) as u128;
    let a4_19 = (a.0[4] * 19) as u128;

    let mut h0 = a0 * a0 + a1_38 * a4 + a2_38 * a3;
    let mut h1 = a0_2 * a1 + a2_38 * a4 + a3 * (a.0[3] * 19) as u128;
    let mut h2 = a0_2 * a2 + a1 * a1 + a3_38 * a4;
    let mut h3 = a0_2 * a3 + a1_2 * a2 + a4_19 * a4;
    let mut h4 = a0_2 * a4 + a1_2 * a3 + a2 * a2;

    let c = (h0 >> 51) as u64;
    h0 &= BOT51 as u128;
    h1 += c as u128;

    let c = (h1 >> 51) as u64;
    h1 &= BOT51 as u128;
    h2 += c as u128;

    let c = (h2 >> 51) as u64;
    h2 &= BOT51 as u128;
    h3 += c as u128;

    let c = (h3 >> 51) as u64;
    h3 &= BOT51 as u128;
    h4 += c as u128;

    let c = (h4 >> 51) as u64;
    h4 &= BOT51 as u128;
    h0 += (c * 19) as u128;

    let c = (h0 >> 51) as u64;
    h0 &= BOT51 as u128;
    h1 += c as u128;

    Fe([h0 as u64, h1 as u64, h2 as u64, h3 as u64, h4 as u64])
}

/// Compute a^(2^n) by repeated squaring.
#[inline(always)]
fn fe_sq_n(a: &Fe, n: u32) -> Fe {
    let mut r = fe_sq(a);
    for _ in 1..n {
        r = fe_sq(&r);
    }
    r
}

/// Fermat inversion: a^(p-2) mod p. Addition chain for 2^255 - 21.
/// Cost: ~254 squarings + 11 multiplications.
pub fn fe_inv(a: &Fe) -> Fe {
    let a1 = *a;
    let a2 = fe_sq(&a1);
    let a4 = fe_sq(&a2); // a^4
    let a8 = fe_sq(&a4); // a^8
    let a9 = fe_mul(&a8, &a1); // a^9
    let a11 = fe_mul(&a9, &a2); // a^11
    let a_2_5_m1 = fe_mul(&fe_sq(&a11), &a9); // a^(2^5 - 1) = a^31

    // a^(2^10 - 1)
    let a_2_10_m1 = fe_mul(&fe_sq_n(&a_2_5_m1, 5), &a_2_5_m1);
    // a^(2^20 - 1)
    let a_2_20_m1 = fe_mul(&fe_sq_n(&a_2_10_m1, 10), &a_2_10_m1);
    // a^(2^40 - 1)
    let a_2_40_m1 = fe_mul(&fe_sq_n(&a_2_20_m1, 20), &a_2_20_m1);
    // a^(2^50 - 1)
    let a_2_50_m1 = fe_mul(&fe_sq_n(&a_2_40_m1, 10), &a_2_10_m1);
    // a^(2^100 - 1)
    let a_2_100_m1 = fe_mul(&fe_sq_n(&a_2_50_m1, 50), &a_2_50_m1);
    // a^(2^200 - 1)
    let a_2_200_m1 = fe_mul(&fe_sq_n(&a_2_100_m1, 100), &a_2_100_m1);
    // a^(2^250 - 1)
    let a_2_250_m1 = fe_mul(&fe_sq_n(&a_2_200_m1, 50), &a_2_50_m1);
    // a^(2^255 - 2^5)
    let t = fe_sq_n(&a_2_250_m1, 5);
    // a^(2^255 - 21) = a^(p-2)
    fe_mul(&t, &a11)
}

/// Encode field element to 32-byte little-endian canonical form.
pub fn fe_tobytes(a: &Fe) -> [u8; 32] {
    let h = fe_carry(a);
    let mut h = h.0;

    // Full reduction: ensure 0 <= h < p
    let mut q = (h[0] + 19) >> 51;
    q = (h[1] + q) >> 51;
    q = (h[2] + q) >> 51;
    q = (h[3] + q) >> 51;
    q = (h[4] + q) >> 51;

    h[0] += q * 19;
    let c = h[0] >> 51; h[0] &= BOT51;
    h[1] += c; let c = h[1] >> 51; h[1] &= BOT51;
    h[2] += c; let c = h[2] >> 51; h[2] &= BOT51;
    h[3] += c; let c = h[3] >> 51; h[3] &= BOT51;
    h[4] += c; h[4] &= BOT51;

    // Pack 5x51-bit limbs into 32 bytes little-endian
    let mut s = [0u8; 32];
    let mut val: u64;

    val = h[0];
    s[0] = val as u8; val >>= 8;
    s[1] = val as u8; val >>= 8;
    s[2] = val as u8; val >>= 8;
    s[3] = val as u8; val >>= 8;
    s[4] = val as u8; val >>= 8;
    s[5] = val as u8; val >>= 8;
    let carry = val;

    val = carry | (h[1] << 3);
    s[6] = val as u8; val >>= 8;
    s[7] = val as u8; val >>= 8;
    s[8] = val as u8; val >>= 8;
    s[9] = val as u8; val >>= 8;
    s[10] = val as u8; val >>= 8;
    s[11] = val as u8; val >>= 8;
    let carry = val;

    val = carry | (h[2] << 6);
    s[12] = val as u8; val >>= 8;
    s[13] = val as u8; val >>= 8;
    s[14] = val as u8; val >>= 8;
    s[15] = val as u8; val >>= 8;
    s[16] = val as u8; val >>= 8;
    s[17] = val as u8; val >>= 8;
    s[18] = val as u8; val >>= 8;
    let carry = val;

    val = carry | (h[3] << 1);
    s[19] = val as u8; val >>= 8;
    s[20] = val as u8; val >>= 8;
    s[21] = val as u8; val >>= 8;
    s[22] = val as u8; val >>= 8;
    s[23] = val as u8; val >>= 8;
    s[24] = val as u8; val >>= 8;
    let carry = val;

    val = carry | (h[4] << 4);
    s[25] = val as u8; val >>= 8;
    s[26] = val as u8; val >>= 8;
    s[27] = val as u8; val >>= 8;
    s[28] = val as u8; val >>= 8;
    s[29] = val as u8; val >>= 8;
    s[30] = val as u8; val >>= 8;
    s[31] = val as u8;

    s
}

/// Decode 32-byte little-endian to field element.
pub fn fe_frombytes(s: &[u8; 32]) -> Fe {
    let load8 = |s: &[u8], off: usize| -> u64 {
        let mut v = 0u64;
        for i in 0..8.min(32 - off) {
            v |= (s[off + i] as u64) << (8 * i);
        }
        v
    };

    let v0 = load8(s, 0);
    let v1 = load8(s, 8);
    let v2 = load8(s, 16);
    let v3 = load8(s, 24);

    Fe([
        v0 & BOT51,
        ((v0 >> 51) | (v1 << 13)) & BOT51,
        ((v1 >> 38) | (v2 << 26)) & BOT51,
        ((v2 >> 25) | (v3 << 39)) & BOT51,
        (v3 >> 12) & BOT51,
    ])
}

/// Extract the low byte of a field element for fast prefix pre-screening.
/// Reliable for values coming out of batch_division (well-reduced).
#[inline(always)]
pub fn fe_low_byte(a: &Fe) -> u8 {
    a.0[0] as u8
}

/// Negate: -a mod p
#[inline(always)]
pub fn fe_neg(a: &Fe) -> Fe {
    fe_sub(&FE_ZERO, a)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_roundtrip() {
        // Test that frombytes(tobytes(x)) == x for a known value
        let a = Fe([123456789, 987654321, 111111111, 222222222, 333333333]);
        let a = fe_carry(&a);
        let bytes = fe_tobytes(&a);
        let b = fe_frombytes(&bytes);
        let b_bytes = fe_tobytes(&b);
        assert_eq!(bytes, b_bytes);
    }

    #[test]
    fn test_mul_commutative() {
        let a = Fe([1234, 5678, 9012, 3456, 7890]);
        let b = Fe([9876, 5432, 1098, 7654, 3210]);
        let ab = fe_tobytes(&fe_mul(&a, &b));
        let ba = fe_tobytes(&fe_mul(&b, &a));
        assert_eq!(ab, ba);
    }

    #[test]
    fn test_mul_identity() {
        let a = Fe([1234567890, 9876543210 & BOT51, 1111111111, 2222222222, 3333]);
        let a = fe_carry(&a);
        let r = fe_mul(&a, &FE_ONE);
        assert_eq!(fe_tobytes(&a), fe_tobytes(&r));
    }

    #[test]
    fn test_inverse() {
        let a = Fe([42, 0, 0, 0, 0]);
        let a_inv = fe_inv(&a);
        let product = fe_mul(&a, &a_inv);
        assert_eq!(fe_tobytes(&product), fe_tobytes(&FE_ONE));
    }

    #[test]
    fn test_sq_equals_mul() {
        let a = Fe([1234, 5678, 9012, 3456, 7890]);
        assert_eq!(fe_tobytes(&fe_sq(&a)), fe_tobytes(&fe_mul(&a, &a)));
    }

    #[test]
    fn test_zero_bytes() {
        let z = fe_tobytes(&FE_ZERO);
        assert_eq!(z, [0u8; 32]);
    }

    #[test]
    fn test_one_bytes() {
        let o = fe_tobytes(&FE_ONE);
        let mut expected = [0u8; 32];
        expected[0] = 1;
        assert_eq!(o, expected);
    }
}
