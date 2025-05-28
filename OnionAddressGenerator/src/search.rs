use crate::field::*;
use crate::keys;
use crate::onion;
use crate::prefix::PrefixMatcher;
use curve25519_dalek::edwards::EdwardsPoint;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

const BATCH_SIZE: usize = 1024;
const HALF_BATCH: usize = BATCH_SIZE / 2;

const D_BYTES: [u8; 32] = [
    0xa3, 0x78, 0x59, 0x13, 0xca, 0x4d, 0xeb, 0x75,
    0xab, 0xd8, 0x41, 0x41, 0x4d, 0x0a, 0x70, 0x00,
    0x98, 0xe8, 0x79, 0x77, 0x79, 0x40, 0xc7, 0x8c,
    0x73, 0xfe, 0x6f, 0x2b, 0xee, 0x6c, 0x03, 0x52,
];

const SQRT_M1_BYTES: [u8; 32] = [
    0xb0, 0xa0, 0x0e, 0x4a, 0x27, 0x1b, 0xee, 0xc4,
    0x78, 0xe4, 0x2f, 0xad, 0x06, 0x18, 0x43, 0x2f,
    0xa7, 0xd7, 0xfb, 0x3d, 0x99, 0x00, 0x4d, 0x2b,
    0x0b, 0xdf, 0xc1, 0x4f, 0x80, 0x24, 0x83, 0x2b,
];

struct AffineXY {
    x: Fe,
    y: Fe,
    xy: Fe,
}

struct ExtendedPoint {
    x: Fe,
    y: Fe,
    z: Fe,
    t: Fe,
}

impl ExtendedPoint {
    fn identity() -> Self {
        ExtendedPoint { x: FE_ZERO, y: FE_ONE, z: FE_ONE, t: FE_ZERO }
    }

    fn from_edwards(p: &EdwardsPoint) -> Self {
        let compressed = p.compress();
        let y_bytes = compressed.as_bytes();
        let sign = (y_bytes[31] >> 7) & 1;
        let mut y_canonical = *y_bytes;
        y_canonical[31] &= 0x7F;
        let y = fe_frombytes(&y_canonical);
        let x = recover_x(&y, sign);
        let t = fe_mul(&x, &y);
        ExtendedPoint { x, y, z: FE_ONE, t }
    }

    fn to_affine_xy(&self) -> AffineXY {
        let z_inv = fe_inv(&self.z);
        self.to_affine_with_zinv(&z_inv)
    }

    fn to_affine_with_zinv(&self, z_inv: &Fe) -> AffineXY {
        let x = fe_mul(&self.x, z_inv);
        let y = fe_mul(&self.y, z_inv);
        let xy = fe_mul(&x, &y);
        AffineXY { x, y, xy }
    }
}

fn recover_x(y: &Fe, sign: u8) -> Fe {
    let y2 = fe_sq(y);
    let d = fe_frombytes(&D_BYTES);
    let num = fe_sub(&y2, &FE_ONE);
    let den = fe_add(&fe_mul(&d, &y2), &FE_ONE);
    let den_inv = fe_inv(&den);
    let x2 = fe_mul(&num, &den_inv);
    let x = fe_pow_p_plus_3_over_8(&x2);
    let check = fe_sq(&x);
    let x = if fe_tobytes(&check) == fe_tobytes(&x2) {
        x
    } else {
        let sqrt_m1 = fe_frombytes(&SQRT_M1_BYTES);
        fe_mul(&x, &sqrt_m1)
    };
    let x_bytes = fe_tobytes(&x);
    if (x_bytes[0] & 1) != sign { fe_neg(&x) } else { x }
}

fn fe_pow_p_plus_3_over_8(a: &Fe) -> Fe {
    let a1 = *a;
    let a2 = fe_sq(&a1);
    let a9 = fe_mul(&fe_sq(&fe_sq(&a2)), &a1);
    let a11 = fe_mul(&a9, &a2);
    let a_2_5_m1 = fe_mul(&fe_sq(&a11), &a9);
    let a_2_10_m1 = fe_mul(&sq_n(&a_2_5_m1, 5), &a_2_5_m1);
    let a_2_20_m1 = fe_mul(&sq_n(&a_2_10_m1, 10), &a_2_10_m1);
    let a_2_40_m1 = fe_mul(&sq_n(&a_2_20_m1, 20), &a_2_20_m1);
    let a_2_50_m1 = fe_mul(&sq_n(&a_2_40_m1, 10), &a_2_10_m1);
    let a_2_100_m1 = fe_mul(&sq_n(&a_2_50_m1, 50), &a_2_50_m1);
    let a_2_200_m1 = fe_mul(&sq_n(&a_2_100_m1, 100), &a_2_100_m1);
    let a_2_250_m1 = fe_mul(&sq_n(&a_2_200_m1, 50), &a_2_50_m1);
    fe_mul(&sq_n(&a_2_250_m1, 2), &a2)
}

fn sq_n(a: &Fe, n: u32) -> Fe {
    let mut r = fe_sq(a);
    for _ in 1..n { r = fe_sq(&r); }
    r
}

fn point_add(p: &ExtendedPoint, q: &ExtendedPoint) -> ExtendedPoint {
    let d2 = fe_add(&fe_frombytes(&D_BYTES), &fe_frombytes(&D_BYTES));
    let a = fe_mul(&fe_sub(&p.y, &p.x), &fe_sub(&q.y, &q.x));
    let b = fe_mul(&fe_add(&p.y, &p.x), &fe_add(&q.y, &q.x));
    let c = fe_mul(&fe_mul(&p.t, &q.t), &d2);
    let dd = fe_add(&fe_mul(&p.z, &q.z), &fe_mul(&p.z, &q.z));
    let e = fe_sub(&b, &a);
    let f = fe_sub(&dd, &c);
    let g = fe_add(&dd, &c);
    let h = fe_add(&b, &a);
    ExtendedPoint {
        x: fe_mul(&e, &f), y: fe_mul(&g, &h),
        z: fe_mul(&f, &g), t: fe_mul(&e, &h),
    }
}

fn point_add_mixed(p: &ExtendedPoint, q: &AffineXY) -> ExtendedPoint {
    let d2 = fe_add(&fe_frombytes(&D_BYTES), &fe_frombytes(&D_BYTES));
    let a = fe_mul(&fe_sub(&p.y, &p.x), &fe_sub(&q.y, &q.x));
    let b = fe_mul(&fe_add(&p.y, &p.x), &fe_add(&q.y, &q.x));
    let c = fe_mul(&p.t, &fe_mul(&q.xy, &d2));
    let dd = fe_add(&p.z, &p.z);
    let e = fe_sub(&b, &a);
    let f = fe_sub(&dd, &c);
    let g = fe_add(&dd, &c);
    let h = fe_add(&b, &a);
    ExtendedPoint {
        x: fe_mul(&e, &f), y: fe_mul(&g, &h),
        z: fe_mul(&f, &g), t: fe_mul(&e, &h),
    }
}

fn point_mul(p: &ExtendedPoint, n: u64) -> ExtendedPoint {
    if n == 0 { return ExtendedPoint::identity(); }
    let mut result = ExtendedPoint::identity();
    let mut base = ExtendedPoint { x: p.x, y: p.y, z: p.z, t: p.t };
    let mut n = n;
    while n > 0 {
        if n & 1 == 1 { result = point_add(&result, &base); }
        if n > 1 { base = point_add(&base, &base); }
        n >>= 1;
    }
    result
}

/// Montgomery batch division: compute num[i] / den[i] for all i.
/// 1 inversion + ~4n multiplications.
fn batch_division(nums: &[Fe], dens: &[Fe], results: &mut [Fe]) {
    let n = nums.len();
    debug_assert_eq!(n, dens.len());
    debug_assert_eq!(n, results.len());
    if n == 0 { return; }

    results[0] = dens[0];
    for i in 1..n {
        results[i] = fe_mul(&results[i - 1], &dens[i]);
    }
    let mut inv = fe_inv(&results[n - 1]);
    for i in (1..n).rev() {
        let inv_den_i = fe_mul(&inv, &results[i - 1]);
        results[i] = fe_mul(&nums[i], &inv_den_i);
        inv = fe_mul(&inv, &dens[i]);
    }
    results[0] = fe_mul(&nums[0], &inv);
}

pub fn search_thread(
    prefix: &PrefixMatcher,
    stop: &Arc<AtomicBool>,
    counter: &Arc<AtomicU64>,
    output_dir: &Path,
    thread_id: usize,
) {
    let (expanded_key, initial_point) = keys::generate_key();

    let eight_g = {
        use curve25519_dalek::constants::ED25519_BASEPOINT_POINT;
        use curve25519_dalek::scalar::Scalar;
        &Scalar::from(8u64) * &ED25519_BASEPOINT_POINT
    };
    let delta = ExtendedPoint::from_edwards(&eight_g);
    let delta_aff = delta.to_affine_xy();

    let mut offsets = Vec::with_capacity(HALF_BATCH);
    {
        let mut acc = ExtendedPoint { x: delta.x, y: delta.y, z: delta.z, t: delta.t };
        offsets.push(acc.to_affine_xy());
        for _ in 1..HALF_BATCH {
            acc = point_add_mixed(&acc, &delta_aff);
            offsets.push(acc.to_affine_xy());
        }
    }

    let half_batch_delta = point_mul(&delta, HALF_BATCH as u64);
    let mut center_ext = {
        let initial_ext = ExtendedPoint::from_edwards(&initial_point);
        point_add(&initial_ext, &half_batch_delta)
    };

    // batch_step = (BATCH_SIZE + 1) * delta — we check BATCH_SIZE + 1 candidates per batch
    // (the BATCH_SIZE from Y-only formulas + the center point itself)
    let batch_step = point_mul(&delta, (BATCH_SIZE + 1) as u64);
    let batch_step_aff = batch_step.to_affine_xy();

    let mut batch_num = 0i64;
    // +1 for piggybacked Z inversion
    let total = BATCH_SIZE + 1;
    let mut nums = vec![FE_ZERO; total];
    let mut dens = vec![FE_ZERO; total];
    let mut results = vec![FE_ZERO; total];

    // First iteration: need affine center via explicit inversion
    let mut center = center_ext.to_affine_xy();

    while !stop.load(Ordering::Relaxed) {
        // Y-only formulas using affine center (no Z involved)
        for j in 0..HALF_BATCH {
            let x1y2 = fe_mul(&center.x, &offsets[j].y);
            let y1x2 = fe_mul(&center.y, &offsets[j].x);
            nums[j] = fe_sub(&center.xy, &offsets[j].xy);
            dens[j] = fe_sub(&x1y2, &y1x2);
            nums[HALF_BATCH + j] = fe_add(&center.xy, &offsets[j].xy);
            dens[HALF_BATCH + j] = fe_add(&x1y2, &y1x2);
        }

        // Advance center to next batch position (produces new Z)
        center_ext = point_add_mixed(&center_ext, &batch_step_aff);

        // Piggyback: slot [BATCH_SIZE] = 1/Z_new, computed for free in the batch
        nums[BATCH_SIZE] = FE_ONE;
        dens[BATCH_SIZE] = center_ext.z;

        // Single batch division: all Y-coords + 1/Z_new in one inversion
        batch_division(&nums, &dens, &mut results);

        // Extract 1/Z_new and convert center to affine for next iteration (3M, no inversion)
        center = center_ext.to_affine_with_zinv(&results[BATCH_SIZE]);

        // Check each Y-only candidate
        for j in 0..BATCH_SIZE {
            if prefix.quick_reject(fe_low_byte(&results[j])) {
                continue;
            }
            let y_bytes_raw = fe_tobytes(&results[j]);
            let mut y_bytes = y_bytes_raw;
            y_bytes[31] &= 0x7F;

            if prefix.matches(&y_bytes) {
                let offset = if j < HALF_BATCH {
                    batch_num * (BATCH_SIZE + 1) as i64 + HALF_BATCH as i64 + (j as i64 + 1)
                } else {
                    batch_num * (BATCH_SIZE + 1) as i64 + HALF_BATCH as i64
                        - ((j - HALF_BATCH) as i64 + 1)
                };
                if try_match(&y_bytes_raw, &expanded_key, offset, output_dir, thread_id, stop) {
                    return;
                }
            }
        }

        // Also check the center point itself
        {
            let mut y_bytes = fe_tobytes(&center.y);
            y_bytes[31] &= 0x7F;
            if prefix.matches(&y_bytes) {
                let offset = batch_num * (BATCH_SIZE + 1) as i64 + HALF_BATCH as i64;
                let y_raw = fe_tobytes(&center.y);
                if try_match(&y_raw, &expanded_key, offset, output_dir, thread_id, stop) {
                    return;
                }
            }
        }

        batch_num += 1;
        counter.fetch_add((BATCH_SIZE + 1) as u64, Ordering::Relaxed);
    }
}

fn try_match(
    y_bytes_raw: &[u8; 32],
    expanded_key: &keys::ExpandedKey,
    offset: i64,
    output_dir: &Path,
    thread_id: usize,
    stop: &Arc<AtomicBool>,
) -> bool {
    for sign in 0..2u8 {
        let mut pubkey = *y_bytes_raw;
        pubkey[31] = (pubkey[31] & 0x7F) | (sign << 7);
        let expanded = keys::reconstruct_key(expanded_key, offset, &pubkey);
        if keys::verify_key(&expanded, &pubkey) {
            let address = onion::full_onion_address(&pubkey);
            eprintln!("[thread {}] FOUND: {}", thread_id, address);
            let key_dir = output_dir.join(&address.replace(".onion", ""));
            if let Err(e) = onion::write_tor_keys(&key_dir, &expanded, &pubkey) {
                eprintln!("Error writing keys: {}", e);
            } else {
                eprintln!("Keys written to: {}", key_dir.display());
            }
            stop.store(true, Ordering::Relaxed);
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_batch_division() {
        let nums = vec![Fe([7, 0, 0, 0, 0]), Fe([11, 0, 0, 0, 0])];
        let dens = vec![Fe([3, 0, 0, 0, 0]), Fe([5, 0, 0, 0, 0])];
        let mut results = vec![FE_ZERO; 2];
        batch_division(&nums, &dens, &mut results);
        assert_eq!(fe_tobytes(&fe_mul(&results[0], &dens[0])), fe_tobytes(&nums[0]));
        assert_eq!(fe_tobytes(&fe_mul(&results[1], &dens[1])), fe_tobytes(&nums[1]));
    }

    #[test]
    fn test_recover_x_basepoint() {
        let by = fe_frombytes(&[
            0x58, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
            0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
            0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
            0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
        ]);
        let x = recover_x(&by, 0);
        assert_eq!(fe_tobytes(&x), [
            0x1a, 0xd5, 0x25, 0x8f, 0x60, 0x2d, 0x56, 0xc9,
            0xb2, 0xa7, 0x25, 0x95, 0x60, 0xc7, 0x2c, 0x69,
            0x5c, 0xdc, 0xd6, 0xfd, 0x31, 0xe2, 0xa4, 0xc0,
            0xfe, 0x53, 0x6e, 0xcd, 0xd3, 0x36, 0x69, 0x21,
        ]);
    }

    #[test]
    fn test_from_edwards_roundtrip() {
        use curve25519_dalek::constants::ED25519_BASEPOINT_POINT;
        use curve25519_dalek::scalar::Scalar;
        let p = &Scalar::from(12345u64) * &ED25519_BASEPOINT_POINT;
        let compressed = p.compress();
        let aff = ExtendedPoint::from_edwards(&p).to_affine_xy();
        let mut expected = *compressed.as_bytes();
        expected[31] &= 0x7F;
        let mut got = fe_tobytes(&aff.y);
        got[31] &= 0x7F;
        assert_eq!(got, expected);
    }

    #[test]
    fn test_point_add_vs_dalek() {
        use curve25519_dalek::constants::ED25519_BASEPOINT_POINT;
        use curve25519_dalek::scalar::Scalar;
        let p1 = &Scalar::from(42u64) * &ED25519_BASEPOINT_POINT;
        let p2 = &Scalar::from(100u64) * &ED25519_BASEPOINT_POINT;
        let expected = (p1 + p2).compress();
        let sum = point_add(&ExtendedPoint::from_edwards(&p1), &ExtendedPoint::from_edwards(&p2));
        let mut ey = *expected.as_bytes(); ey[31] &= 0x7F;
        let mut gy = fe_tobytes(&sum.to_affine_xy().y); gy[31] &= 0x7F;
        assert_eq!(gy, ey);
    }

    #[test]
    fn test_y_only_formula() {
        use curve25519_dalek::constants::ED25519_BASEPOINT_POINT;
        use curve25519_dalek::scalar::Scalar;
        let p1 = &Scalar::from(42u64) * &ED25519_BASEPOINT_POINT;
        let p2 = &Scalar::from(100u64) * &ED25519_BASEPOINT_POINT;
        let mut expected = *(p1 + p2).compress().as_bytes();
        expected[31] &= 0x7F;

        let a1 = ExtendedPoint::from_edwards(&p1).to_affine_xy();
        let a2 = ExtendedPoint::from_edwards(&p2).to_affine_xy();
        let num = fe_sub(&a1.xy, &a2.xy);
        let den = fe_sub(&fe_mul(&a1.x, &a2.y), &fe_mul(&a1.y, &a2.x));
        let mut got = fe_tobytes(&fe_mul(&num, &fe_inv(&den)));
        got[31] &= 0x7F;
        assert_eq!(got, expected);
    }

    #[test]
    fn test_y_only_subtraction() {
        use curve25519_dalek::constants::ED25519_BASEPOINT_POINT;
        use curve25519_dalek::scalar::Scalar;
        let p1 = &Scalar::from(100u64) * &ED25519_BASEPOINT_POINT;
        let p2 = &Scalar::from(42u64) * &ED25519_BASEPOINT_POINT;
        let mut expected = *(p1 - p2).compress().as_bytes();
        expected[31] &= 0x7F;

        let a1 = ExtendedPoint::from_edwards(&p1).to_affine_xy();
        let a2 = ExtendedPoint::from_edwards(&p2).to_affine_xy();
        let num = fe_add(&a1.xy, &a2.xy);
        let den = fe_add(&fe_mul(&a1.x, &a2.y), &fe_mul(&a1.y, &a2.x));
        let mut got = fe_tobytes(&fe_mul(&num, &fe_inv(&den)));
        got[31] &= 0x7F;
        assert_eq!(got, expected);
    }

    #[test]
    fn test_piggybacked_z_inversion() {
        let a = Fe([42, 0, 0, 0, 0]);
        let z = Fe([7, 0, 0, 0, 0]);
        let nums = vec![a, FE_ONE];
        let dens = vec![Fe([3, 0, 0, 0, 0]), z];
        let mut results = vec![FE_ZERO; 2];
        batch_division(&nums, &dens, &mut results);
        // results[1] should be 1/7
        let check = fe_mul(&results[1], &z);
        assert_eq!(fe_tobytes(&check), fe_tobytes(&FE_ONE));
    }
}
