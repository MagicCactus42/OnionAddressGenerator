use crate::keys::ExpandedKey;
use crate::prefix::PrefixMatcher;

use curve25519_dalek::constants::ED25519_BASEPOINT_POINT;
use curve25519_dalek::edwards::EdwardsPoint;
use curve25519_dalek::scalar::Scalar;

use opencl3::command_queue::{CommandQueue, CL_QUEUE_PROFILING_ENABLE};
use opencl3::context::Context;
use opencl3::device::{get_all_devices, Device, CL_DEVICE_TYPE_GPU};
use opencl3::kernel::{ExecuteKernel, Kernel};
use opencl3::memory::{Buffer, CL_MEM_READ_ONLY, CL_MEM_READ_WRITE};
use opencl3::program::Program;
use opencl3::types::{cl_int, cl_long, cl_uchar, cl_uint, cl_ulong, CL_BLOCKING};

use std::ptr;

// Must match kernel.cl
const BATCH_SIZE: usize = 32;
const HALF_BATCH: usize = 16;
const FE_LIMBS: usize = 10;
const STATE_INTS: usize = 70;
const MAX_MATCHES: usize = 64;
const MATCH_ENTRY_UINTS: usize = 11;

/// A match found by the GPU kernel.
pub struct GpuMatch {
    pub thread_id: u32,
    pub offset: i64,
    pub y_bytes: [u8; 32],
}

/// GPU-accelerated vanity address searcher.
pub struct GpuSearcher {
    queue: CommandQueue,
    kernel: Kernel,
    n_threads: usize,
    workgroup_size: usize,

    // Per-thread base keys (stored on host for key reconstruction)
    pub keys: Vec<ExpandedKey>,

    // GPU buffers
    state_buf: Buffer<cl_int>,
    batch_nums_buf: Buffer<cl_long>,
    offsets_buf: Buffer<cl_int>,
    batch_step_buf: Buffer<cl_int>,
    match_count_buf: Buffer<cl_uint>,
    match_buf: Buffer<cl_uint>,
    prefix_buf: Buffer<cl_uchar>,
    keys_checked_buf: Buffer<cl_ulong>,

    // Prefix matcher params
    n_full: u32,
    partial_val: u32,
    partial_mask: u32,
}

/// Convert a 32-byte field element to 10×26/25-bit limbs.
fn fe_frombytes_10limb(s: &[u8; 32]) -> [i32; 10] {
    let load4 = |off: usize| -> u32 {
        u32::from_le_bytes([s[off], s[off + 1], s[off + 2], s[off + 3]])
    };

    let t0 = load4(0);
    let t1 = load4(4);
    let t2 = load4(8);
    let t3 = load4(12);
    let t4 = load4(16);
    let t5 = load4(20);
    let t6 = load4(24);
    let t7 = load4(28);

    [
        (t0 & 0x3FFFFFF) as i32,
        (((t0 >> 26) | (t1 << 6)) & 0x1FFFFFF) as i32,
        (((t1 >> 19) | (t2 << 13)) & 0x3FFFFFF) as i32,
        (((t2 >> 13) | (t3 << 19)) & 0x1FFFFFF) as i32,
        ((t3 >> 6) & 0x3FFFFFF) as i32,
        (t4 & 0x1FFFFFF) as i32,
        (((t4 >> 25) | (t5 << 7)) & 0x3FFFFFF) as i32,
        (((t5 >> 19) | (t6 << 13)) & 0x1FFFFFF) as i32,
        (((t6 >> 12) | (t7 << 20)) & 0x3FFFFFF) as i32,
        ((t7 >> 6) & 0x1FFFFFF) as i32,
    ]
}

/// Extract Y coordinate from a compressed Edwards point and convert to 10-limb.
fn point_to_y_10limb(p: &EdwardsPoint) -> [i32; 10] {
    let compressed = p.compress();
    let mut y_bytes = *compressed.as_bytes();
    y_bytes[31] &= 0x7F; // clear sign bit
    fe_frombytes_10limb(&y_bytes)
}

/// Extract X coordinate from a compressed Edwards point.
/// Uses the sign bit and Y to recover X.
fn point_to_x_10limb(p: &EdwardsPoint) -> [i32; 10] {
    // We need the actual X coordinate. We can get it by:
    // 1. Decompress the point to get both X and Y
    // 2. The compressed form stores Y with sign(X) in the high bit
    // We use the neg trick: compute X from Y using the curve equation
    let compressed = p.compress();
    let bytes = compressed.as_bytes();
    let sign = (bytes[31] >> 7) & 1;

    let mut y_bytes = *bytes;
    y_bytes[31] &= 0x7F;
    let y = fe_frombytes_10limb(&y_bytes);

    // x^2 = (y^2 - 1) / (d*y^2 + 1)
    // We need to compute this... but we can cheat by using dalek to decompress
    // and then work with the internal coordinates.
    // Actually, the simplest approach: use the fact that point addition gives us
    // the right coordinates. Let's use a different strategy.

    // For the GPU init, we actually need full affine (x, y, xy) for the offset points
    // and full extended (X, Y, Z, T) for the center points.
    //
    // The cleanest approach: serialize/deserialize through a known format.
    // We compute X on the CPU using the curve equation, then convert to 10-limb.

    recover_x_10limb(&y, sign)
}

/// Ed25519 curve constant d as 10-limb
fn d_10limb() -> [i32; 10] {
    let d_bytes: [u8; 32] = [
        0xa3, 0x78, 0x59, 0x13, 0xca, 0x4d, 0xeb, 0x75,
        0xab, 0xd8, 0x41, 0x41, 0x4d, 0x0a, 0x70, 0x00,
        0x98, 0xe8, 0x79, 0x77, 0x79, 0x40, 0xc7, 0x8c,
        0x73, 0xfe, 0x6f, 0x2b, 0xee, 0x6c, 0x03, 0x52,
    ];
    fe_frombytes_10limb(&d_bytes)
}

/// sqrt(-1) mod p as 10-limb
fn sqrt_m1_10limb() -> [i32; 10] {
    let bytes: [u8; 32] = [
        0xb0, 0xa0, 0x0e, 0x4a, 0x27, 0x1b, 0xee, 0xc4,
        0x78, 0xe4, 0x2f, 0xad, 0x06, 0x18, 0x43, 0x2f,
        0xa7, 0xd7, 0xfb, 0x3d, 0x99, 0x00, 0x4d, 0x2b,
        0x0b, 0xdf, 0xc1, 0x4f, 0x80, 0x24, 0x83, 0x2b,
    ];
    fe_frombytes_10limb(&bytes)
}

// ---- 10-limb field ops on host (for precomputation only) ----

fn fe10_add(a: &[i32; 10], b: &[i32; 10]) -> [i32; 10] {
    let mut r = [0i32; 10];
    for i in 0..10 {
        r[i] = a[i] + b[i];
    }
    r
}

fn fe10_sub(a: &[i32; 10], b: &[i32; 10]) -> [i32; 10] {
    let mut r = [0i32; 10];
    for i in 0..10 {
        r[i] = a[i] - b[i];
    }
    r
}

fn fe10_mul(a: &[i32; 10], b: &[i32; 10]) -> [i32; 10] {
    let f0 = a[0] as i64; let f1 = a[1] as i64; let f2 = a[2] as i64;
    let f3 = a[3] as i64; let f4 = a[4] as i64; let f5 = a[5] as i64;
    let f6 = a[6] as i64; let f7 = a[7] as i64; let f8 = a[8] as i64;
    let f9 = a[9] as i64;

    let g0 = b[0] as i64; let g1 = b[1] as i64; let g2 = b[2] as i64;
    let g3 = b[3] as i64; let g4 = b[4] as i64; let g5 = b[5] as i64;
    let g6 = b[6] as i64; let g7 = b[7] as i64; let g8 = b[8] as i64;
    let g9 = b[9] as i64;

    let g1_19 = 19 * g1; let g2_19 = 19 * g2; let g3_19 = 19 * g3;
    let g4_19 = 19 * g4; let g5_19 = 19 * g5; let g6_19 = 19 * g6;
    let g7_19 = 19 * g7; let g8_19 = 19 * g8; let g9_19 = 19 * g9;

    let f1_2 = 2 * f1; let f3_2 = 2 * f3; let f5_2 = 2 * f5;
    let f7_2 = 2 * f7; let f9_2 = 2 * f9;

    let mut h0 = f0*g0 + f1_2*g9_19 + f2*g8_19 + f3_2*g7_19 + f4*g6_19
               + f5_2*g5_19 + f6*g4_19 + f7_2*g3_19 + f8*g2_19 + f9_2*g1_19;
    let mut h1 = f0*g1 + f1*g0 + f2*g9_19 + f3*g8_19 + f4*g7_19
               + f5*g6_19 + f6*g5_19 + f7*g4_19 + f8*g3_19 + f9*g2_19;
    let mut h2 = f0*g2 + f1_2*g1 + f2*g0 + f3_2*g9_19 + f4*g8_19
               + f5_2*g7_19 + f6*g6_19 + f7_2*g5_19 + f8*g4_19 + f9_2*g3_19;
    let mut h3 = f0*g3 + f1*g2 + f2*g1 + f3*g0 + f4*g9_19
               + f5*g8_19 + f6*g7_19 + f7*g6_19 + f8*g5_19 + f9*g4_19;
    let mut h4 = f0*g4 + f1_2*g3 + f2*g2 + f3_2*g1 + f4*g0
               + f5_2*g9_19 + f6*g8_19 + f7_2*g7_19 + f8*g6_19 + f9_2*g5_19;
    let mut h5 = f0*g5 + f1*g4 + f2*g3 + f3*g2 + f4*g1
               + f5*g0 + f6*g9_19 + f7*g8_19 + f8*g7_19 + f9*g6_19;
    let mut h6 = f0*g6 + f1_2*g5 + f2*g4 + f3_2*g3 + f4*g2
               + f5_2*g1 + f6*g0 + f7_2*g9_19 + f8*g8_19 + f9_2*g7_19;
    let mut h7 = f0*g7 + f1*g6 + f2*g5 + f3*g4 + f4*g3
               + f5*g2 + f6*g1 + f7*g0 + f8*g9_19 + f9*g8_19;
    let mut h8 = f0*g8 + f1_2*g7 + f2*g6 + f3_2*g5 + f4*g4
               + f5_2*g3 + f6*g2 + f7_2*g1 + f8*g0 + f9_2*g9_19;
    let mut h9 = f0*g9 + f1*g8 + f2*g7 + f3*g6 + f4*g5
               + f5*g4 + f6*g3 + f7*g2 + f8*g1 + f9*g0;

    let mut carry;
    carry = (h0 + (1 << 25)) >> 26; h1 += carry; h0 -= carry << 26;
    carry = (h4 + (1 << 25)) >> 26; h5 += carry; h4 -= carry << 26;
    carry = (h1 + (1 << 24)) >> 25; h2 += carry; h1 -= carry << 25;
    carry = (h5 + (1 << 24)) >> 25; h6 += carry; h5 -= carry << 25;
    carry = (h2 + (1 << 25)) >> 26; h3 += carry; h2 -= carry << 26;
    carry = (h6 + (1 << 25)) >> 26; h7 += carry; h6 -= carry << 26;
    carry = (h3 + (1 << 24)) >> 25; h4 += carry; h3 -= carry << 25;
    carry = (h7 + (1 << 24)) >> 25; h8 += carry; h7 -= carry << 25;
    carry = (h4 + (1 << 25)) >> 26; h5 += carry; h4 -= carry << 26;
    carry = (h8 + (1 << 25)) >> 26; h9 += carry; h8 -= carry << 26;
    carry = (h9 + (1 << 24)) >> 25; h0 += carry * 19; h9 -= carry << 25;
    carry = (h0 + (1 << 25)) >> 26; h1 += carry; h0 -= carry << 26;

    [h0 as i32, h1 as i32, h2 as i32, h3 as i32, h4 as i32,
     h5 as i32, h6 as i32, h7 as i32, h8 as i32, h9 as i32]
}

fn fe10_sq(a: &[i32; 10]) -> [i32; 10] {
    fe10_mul(a, a)
}

fn fe10_sq_n(a: &[i32; 10], n: u32) -> [i32; 10] {
    let mut r = fe10_sq(a);
    for _ in 1..n {
        r = fe10_sq(&r);
    }
    r
}

fn fe10_inv(a: &[i32; 10]) -> [i32; 10] {
    let a1 = *a;
    let a2 = fe10_sq(&a1);
    let a4 = fe10_sq(&a2);
    let a8 = fe10_sq(&a4);
    let a9 = fe10_mul(&a8, &a1);
    let a11 = fe10_mul(&a9, &a2);
    let a_2_5_m1 = fe10_mul(&fe10_sq(&a11), &a9);
    let a_2_10_m1 = fe10_mul(&fe10_sq_n(&a_2_5_m1, 5), &a_2_5_m1);
    let a_2_20_m1 = fe10_mul(&fe10_sq_n(&a_2_10_m1, 10), &a_2_10_m1);
    let a_2_40_m1 = fe10_mul(&fe10_sq_n(&a_2_20_m1, 20), &a_2_20_m1);
    let a_2_50_m1 = fe10_mul(&fe10_sq_n(&a_2_40_m1, 10), &a_2_10_m1);
    let a_2_100_m1 = fe10_mul(&fe10_sq_n(&a_2_50_m1, 50), &a_2_50_m1);
    let a_2_200_m1 = fe10_mul(&fe10_sq_n(&a_2_100_m1, 100), &a_2_100_m1);
    let a_2_250_m1 = fe10_mul(&fe10_sq_n(&a_2_200_m1, 50), &a_2_50_m1);
    let t = fe10_sq_n(&a_2_250_m1, 5);
    fe10_mul(&t, &a11)
}

fn fe10_tobytes(h: &[i32; 10]) -> [u8; 32] {
    let mut h = *h;

    // Full reduction
    let mut q = (19 * h[9] + (1 << 24)) >> 25;
    q = (h[0] + q) >> 26;
    q = (h[1] + q) >> 25;
    q = (h[2] + q) >> 26;
    q = (h[3] + q) >> 25;
    q = (h[4] + q) >> 26;
    q = (h[5] + q) >> 25;
    q = (h[6] + q) >> 26;
    q = (h[7] + q) >> 25;
    q = (h[8] + q) >> 26;
    q = (h[9] + q) >> 25;

    h[0] += 19 * q;

    let mut carry;
    carry = h[0] >> 26; h[1] += carry; h[0] -= carry * (1 << 26);
    carry = h[1] >> 25; h[2] += carry; h[1] -= carry * (1 << 25);
    carry = h[2] >> 26; h[3] += carry; h[2] -= carry * (1 << 26);
    carry = h[3] >> 25; h[4] += carry; h[3] -= carry * (1 << 25);
    carry = h[4] >> 26; h[5] += carry; h[4] -= carry * (1 << 26);
    carry = h[5] >> 25; h[6] += carry; h[5] -= carry * (1 << 25);
    carry = h[6] >> 26; h[7] += carry; h[6] -= carry * (1 << 26);
    carry = h[7] >> 25; h[8] += carry; h[7] -= carry * (1 << 25);
    carry = h[8] >> 26; h[9] += carry; h[8] -= carry * (1 << 26);
    carry = h[9] >> 25; h[9] -= carry * (1 << 25);

    let mut s = [0u8; 32];
    s[0]  = h[0] as u8;
    s[1]  = (h[0] >> 8) as u8;
    s[2]  = (h[0] >> 16) as u8;
    s[3]  = ((h[0] >> 24) | (h[1] << 2)) as u8;
    s[4]  = (h[1] >> 6) as u8;
    s[5]  = (h[1] >> 14) as u8;
    s[6]  = ((h[1] >> 22) | (h[2] << 3)) as u8;
    s[7]  = (h[2] >> 5) as u8;
    s[8]  = (h[2] >> 13) as u8;
    s[9]  = ((h[2] >> 21) | (h[3] << 5)) as u8;
    s[10] = (h[3] >> 3) as u8;
    s[11] = (h[3] >> 11) as u8;
    s[12] = ((h[3] >> 19) | (h[4] << 6)) as u8;
    s[13] = (h[4] >> 2) as u8;
    s[14] = (h[4] >> 10) as u8;
    s[15] = (h[4] >> 18) as u8;
    s[16] = h[5] as u8;
    s[17] = (h[5] >> 8) as u8;
    s[18] = (h[5] >> 16) as u8;
    s[19] = ((h[5] >> 24) | (h[6] << 1)) as u8;
    s[20] = (h[6] >> 7) as u8;
    s[21] = (h[6] >> 15) as u8;
    s[22] = ((h[6] >> 23) | (h[7] << 3)) as u8;
    s[23] = (h[7] >> 5) as u8;
    s[24] = (h[7] >> 13) as u8;
    s[25] = ((h[7] >> 21) | (h[8] << 4)) as u8;
    s[26] = (h[8] >> 4) as u8;
    s[27] = (h[8] >> 12) as u8;
    s[28] = ((h[8] >> 20) | (h[9] << 6)) as u8;
    s[29] = (h[9] >> 2) as u8;
    s[30] = (h[9] >> 10) as u8;
    s[31] = (h[9] >> 18) as u8;
    s
}

fn fe10_pow_p_plus_3_over_8(a: &[i32; 10]) -> [i32; 10] {
    let a2 = fe10_sq(a);
    let a9 = fe10_mul(&fe10_sq(&fe10_sq(&a2)), a);
    let a11 = fe10_mul(&a9, &a2);
    let a_2_5_m1 = fe10_mul(&fe10_sq(&a11), &a9);
    let a_2_10_m1 = fe10_mul(&fe10_sq_n(&a_2_5_m1, 5), &a_2_5_m1);
    let a_2_20_m1 = fe10_mul(&fe10_sq_n(&a_2_10_m1, 10), &a_2_10_m1);
    let a_2_40_m1 = fe10_mul(&fe10_sq_n(&a_2_20_m1, 20), &a_2_20_m1);
    let a_2_50_m1 = fe10_mul(&fe10_sq_n(&a_2_40_m1, 10), &a_2_10_m1);
    let a_2_100_m1 = fe10_mul(&fe10_sq_n(&a_2_50_m1, 50), &a_2_50_m1);
    let a_2_200_m1 = fe10_mul(&fe10_sq_n(&a_2_100_m1, 100), &a_2_100_m1);
    let a_2_250_m1 = fe10_mul(&fe10_sq_n(&a_2_200_m1, 50), &a_2_50_m1);
    fe10_mul(&fe10_sq_n(&a_2_250_m1, 2), &a2)
}

fn fe10_neg(a: &[i32; 10]) -> [i32; 10] {
    let zero = [0i32; 10];
    fe10_sub(&zero, a)
}

/// Recover X from Y and sign bit, in 10-limb representation.
fn recover_x_10limb(y: &[i32; 10], sign: u8) -> [i32; 10] {
    let one = [1i32, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let d = d_10limb();
    let y2 = fe10_sq(y);
    let num = fe10_sub(&y2, &one);
    let den = fe10_add(&fe10_mul(&d, &y2), &one);
    let den_inv = fe10_inv(&den);
    let x2 = fe10_mul(&num, &den_inv);
    let x = fe10_pow_p_plus_3_over_8(&x2);
    let check = fe10_sq(&x);

    let x = if fe10_tobytes(&check) == fe10_tobytes(&x2) {
        x
    } else {
        let sqrt_m1 = sqrt_m1_10limb();
        fe10_mul(&x, &sqrt_m1)
    };

    let x_bytes = fe10_tobytes(&x);
    if (x_bytes[0] & 1) != sign {
        fe10_neg(&x)
    } else {
        x
    }
}

/// Convert a dalek EdwardsPoint to (x, y, xy) in 10-limb format.
fn point_to_affine_10limb(p: &EdwardsPoint) -> ([i32; 10], [i32; 10], [i32; 10]) {
    let y = point_to_y_10limb(p);
    let x = point_to_x_10limb(p);
    let xy = fe10_mul(&x, &y);
    (x, y, xy)
}

/// Convert a dalek EdwardsPoint to extended (X, Y, Z, T) in 10-limb format.
fn point_to_extended_10limb(p: &EdwardsPoint) -> ([i32; 10], [i32; 10], [i32; 10], [i32; 10]) {
    let y = point_to_y_10limb(p);
    let x = point_to_x_10limb(p);
    let t = fe10_mul(&x, &y);
    let z = [1i32, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    (x, y, z, t)
}

/// List available GPU devices.
pub fn list_devices() -> Vec<(String, Device)> {
    let device_ids = get_all_devices(CL_DEVICE_TYPE_GPU).unwrap_or_default();
    device_ids
        .into_iter()
        .map(|id| {
            let dev = Device::new(id);
            let name = dev.name().unwrap_or_else(|_| "Unknown".to_string());
            (name, dev)
        })
        .collect()
}

impl GpuSearcher {
    /// Create a new GPU searcher on the specified device.
    pub fn new(
        prefix: &PrefixMatcher,
        device: &Device,
        n_threads: usize,
        workgroup_size: usize,
    ) -> Result<Self, String> {
        let context = Context::from_device(device).map_err(|e| format!("Context: {}", e))?;

        let queue = CommandQueue::create_default_with_properties(
            &context,
            CL_QUEUE_PROFILING_ENABLE,
            0,
        )
        .map_err(|e| format!("Queue: {}", e))?;

        // Compile kernel
        let kernel_src = include_str!("kernel.cl");
        let program = Program::create_and_build_from_source(&context, kernel_src, "")
            .map_err(|e| format!("Kernel build: {}", e))?;

        let kernel =
            Kernel::create(&program, "search").map_err(|e| format!("Kernel create: {}", e))?;

        // Allocate buffers
        let state_buf = unsafe {
            Buffer::<cl_int>::create(&context, CL_MEM_READ_WRITE, n_threads * STATE_INTS, ptr::null_mut())
                .map_err(|e| format!("state_buf: {}", e))?
        };

        let batch_nums_buf = unsafe {
            Buffer::<cl_long>::create(&context, CL_MEM_READ_WRITE, n_threads, ptr::null_mut())
                .map_err(|e| format!("batch_nums_buf: {}", e))?
        };

        let offsets_size = HALF_BATCH * 3 * FE_LIMBS; // 16 * 3 * 10
        let offsets_buf = unsafe {
            Buffer::<cl_int>::create(&context, CL_MEM_READ_ONLY, offsets_size, ptr::null_mut())
                .map_err(|e| format!("offsets_buf: {}", e))?
        };

        let batch_step_size = 3 * FE_LIMBS; // 3 * 10
        let batch_step_buf = unsafe {
            Buffer::<cl_int>::create(&context, CL_MEM_READ_ONLY, batch_step_size, ptr::null_mut())
                .map_err(|e| format!("batch_step_buf: {}", e))?
        };

        let mut match_count_buf = unsafe {
            Buffer::<cl_uint>::create(&context, CL_MEM_READ_WRITE, 1, ptr::null_mut())
                .map_err(|e| format!("match_count_buf: {}", e))?
        };

        let match_buf = unsafe {
            Buffer::<cl_uint>::create(
                &context,
                CL_MEM_READ_WRITE,
                MAX_MATCHES * MATCH_ENTRY_UINTS,
                ptr::null_mut(),
            )
            .map_err(|e| format!("match_buf: {}", e))?
        };

        let mut prefix_buf = unsafe {
            Buffer::<cl_uchar>::create(&context, CL_MEM_READ_ONLY, 32, ptr::null_mut())
                .map_err(|e| format!("prefix_buf: {}", e))?
        };

        let mut keys_checked_buf = unsafe {
            Buffer::<cl_ulong>::create(&context, CL_MEM_READ_WRITE, 1, ptr::null_mut())
                .map_err(|e| format!("keys_checked_buf: {}", e))?
        };

        // Upload prefix bytes (padded to 32)
        let mut prefix_data = [0u8; 32];
        for (i, &b) in prefix.full_bytes.iter().enumerate() {
            if i < 32 {
                prefix_data[i] = b;
            }
        }
        unsafe {
            queue
                .enqueue_write_buffer(&mut prefix_buf, CL_BLOCKING, 0, &prefix_data, &[])
                .map_err(|e| format!("Write prefix: {}", e))?;
        }

        // Zero out match_count and keys_checked
        let zero_u32 = [0u32];
        let zero_u64 = [0u64];
        unsafe {
            queue
                .enqueue_write_buffer(&mut match_count_buf, CL_BLOCKING, 0, &zero_u32, &[])
                .map_err(|e| format!("Zero match_count: {}", e))?;
            queue
                .enqueue_write_buffer(&mut keys_checked_buf, CL_BLOCKING, 0, &zero_u64, &[])
                .map_err(|e| format!("Zero keys_checked: {}", e))?;
        }

        Ok(GpuSearcher {
            queue,
            kernel,
            n_threads,
            workgroup_size,
            keys: Vec::new(),
            state_buf,
            batch_nums_buf,
            offsets_buf,
            batch_step_buf,
            match_count_buf,
            match_buf,
            prefix_buf,
            keys_checked_buf,
            n_full: prefix.n_full as u32,
            partial_val: prefix.partial_val as u32,
            partial_mask: prefix.partial_mask as u32,
        })
    }

    /// Initialize threads with random keypairs and upload state to GPU.
    pub fn init_threads(&mut self) -> Result<(), String> {
        let delta_scalar = Scalar::from(8u64);
        let eight_g = &delta_scalar * ED25519_BASEPOINT_POINT;

        // Precompute offsets: offsets[j] = (j+1) * 8G for j=0..15
        let mut offset_points = Vec::with_capacity(HALF_BATCH);
        let mut acc = eight_g;
        offset_points.push(acc);
        for _ in 1..HALF_BATCH {
            acc += eight_g;
            offset_points.push(acc);
        }

        // Upload offsets as [HALF_BATCH][3][FE_LIMBS]
        let mut offsets_data = vec![0i32; HALF_BATCH * 3 * FE_LIMBS];
        for j in 0..HALF_BATCH {
            let (x, y, xy) = point_to_affine_10limb(&offset_points[j]);
            let base = j * 3 * FE_LIMBS;
            offsets_data[base..base + FE_LIMBS].copy_from_slice(&x);
            offsets_data[base + FE_LIMBS..base + 2 * FE_LIMBS].copy_from_slice(&y);
            offsets_data[base + 2 * FE_LIMBS..base + 3 * FE_LIMBS].copy_from_slice(&xy);
        }
        unsafe {
            self.queue
                .enqueue_write_buffer(&mut self.offsets_buf, CL_BLOCKING, 0, &offsets_data, &[])
                .map_err(|e| format!("Write offsets: {}", e))?;
        }

        // Compute batch_step = (BATCH_SIZE + 1) * 8G
        let batch_step_scalar = Scalar::from((BATCH_SIZE + 1) as u64);
        let batch_step_point = &(batch_step_scalar * delta_scalar) * ED25519_BASEPOINT_POINT;
        let (bsx, bsy, bsxy) = point_to_affine_10limb(&batch_step_point);
        let mut batch_step_data = vec![0i32; 3 * FE_LIMBS];
        batch_step_data[0..FE_LIMBS].copy_from_slice(&bsx);
        batch_step_data[FE_LIMBS..2 * FE_LIMBS].copy_from_slice(&bsy);
        batch_step_data[2 * FE_LIMBS..3 * FE_LIMBS].copy_from_slice(&bsxy);
        unsafe {
            self.queue
                .enqueue_write_buffer(&mut self.batch_step_buf, CL_BLOCKING, 0, &batch_step_data, &[])
                .map_err(|e| format!("Write batch_step: {}", e))?;
        }

        // Generate keypairs and compute initial centers
        let half_batch_delta = &Scalar::from(HALF_BATCH as u64 * 8) * ED25519_BASEPOINT_POINT;

        let mut state_data = vec![0i32; self.n_threads * STATE_INTS];
        let mut batch_nums_data = vec![0i64; self.n_threads];
        self.keys.clear();

        for i in 0..self.n_threads {
            let (expanded_key, initial_point) = crate::keys::generate_key();
            let center = initial_point + half_batch_delta;

            // Extended point (X, Y, Z, T)
            let (ex, ey, ez, et) = point_to_extended_10limb(&center);
            // Affine point (x, y, xy)
            let (ax, ay, axy) = point_to_affine_10limb(&center);

            let base = i * STATE_INTS;
            state_data[base..base + FE_LIMBS].copy_from_slice(&ex);
            state_data[base + 10..base + 20].copy_from_slice(&ey);
            state_data[base + 20..base + 30].copy_from_slice(&ez);
            state_data[base + 30..base + 40].copy_from_slice(&et);
            state_data[base + 40..base + 50].copy_from_slice(&ax);
            state_data[base + 50..base + 60].copy_from_slice(&ay);
            state_data[base + 60..base + 70].copy_from_slice(&axy);

            batch_nums_data[i] = 0;
            self.keys.push(expanded_key);
        }

        unsafe {
            self.queue
                .enqueue_write_buffer(&mut self.state_buf, CL_BLOCKING, 0, &state_data, &[])
                .map_err(|e| format!("Write state: {}", e))?;
            self.queue
                .enqueue_write_buffer(&mut self.batch_nums_buf, CL_BLOCKING, 0, &batch_nums_data, &[])
                .map_err(|e| format!("Write batch_nums: {}", e))?;
        }

        Ok(())
    }

    /// Run the search kernel for the given number of batches per thread.
    /// Returns any matches found.
    pub fn dispatch(&mut self, batches_per_dispatch: u32) -> Result<Vec<GpuMatch>, String> {
        // Reset match_count to 0
        let zero = [0u32];
        unsafe {
            self.queue
                .enqueue_write_buffer(&mut self.match_count_buf, CL_BLOCKING, 0, &zero, &[])
                .map_err(|e| format!("Reset match_count: {}", e))?;
        }

        // Execute kernel
        let kernel_event = unsafe {
            ExecuteKernel::new(&self.kernel)
                .set_arg(&self.state_buf)
                .set_arg(&self.batch_nums_buf)
                .set_arg(&self.offsets_buf)
                .set_arg(&self.batch_step_buf)
                .set_arg(&self.match_count_buf)
                .set_arg(&self.match_buf)
                .set_arg(&self.prefix_buf)
                .set_arg(&self.n_full)
                .set_arg(&self.partial_val)
                .set_arg(&self.partial_mask)
                .set_arg(&batches_per_dispatch)
                .set_arg(&self.keys_checked_buf)
                .set_global_work_size(self.n_threads)
                .set_local_work_size(self.workgroup_size)
                .enqueue_nd_range(&self.queue)
                .map_err(|e| format!("Kernel dispatch: {}", e))?
        };

        kernel_event
            .wait()
            .map_err(|e| format!("Kernel wait: {}", e))?;

        // Read match_count
        let mut match_count = [0u32];
        unsafe {
            self.queue
                .enqueue_read_buffer(&self.match_count_buf, CL_BLOCKING, 0, &mut match_count, &[])
                .map_err(|e| format!("Read match_count: {}", e))?;
        }

        let n_matches = (match_count[0] as usize).min(MAX_MATCHES);
        if n_matches == 0 {
            return Ok(Vec::new());
        }

        // Read match buffer
        let mut match_data = vec![0u32; n_matches * MATCH_ENTRY_UINTS];
        unsafe {
            self.queue
                .enqueue_read_buffer(&self.match_buf, CL_BLOCKING, 0, &mut match_data, &[])
                .map_err(|e| format!("Read match_buf: {}", e))?;
        }

        let mut matches = Vec::with_capacity(n_matches);
        for i in 0..n_matches {
            let base = i * MATCH_ENTRY_UINTS;
            let thread_id = match_data[base];
            let offset_lo = match_data[base + 1] as u64;
            let offset_hi = match_data[base + 2] as u64;
            let offset = (offset_hi << 32 | offset_lo) as i64;

            let mut y_bytes = [0u8; 32];
            for b in 0..8 {
                let word = match_data[base + 3 + b];
                y_bytes[b * 4] = word as u8;
                y_bytes[b * 4 + 1] = (word >> 8) as u8;
                y_bytes[b * 4 + 2] = (word >> 16) as u8;
                y_bytes[b * 4 + 3] = (word >> 24) as u8;
            }

            matches.push(GpuMatch {
                thread_id,
                offset,
                y_bytes,
            });
        }

        Ok(matches)
    }

    /// Read the total keys checked counter from the GPU.
    pub fn read_keys_checked(&self) -> Result<u64, String> {
        let mut val = [0u64];
        unsafe {
            self.queue
                .enqueue_read_buffer(&self.keys_checked_buf, CL_BLOCKING, 0, &mut val, &[])
                .map_err(|e| format!("Read keys_checked: {}", e))?;
        }
        Ok(val[0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fe_frombytes_tobytes_roundtrip() {
        let bytes: [u8; 32] = [
            0x58, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
            0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
            0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
            0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
        ];
        let limbs = fe_frombytes_10limb(&bytes);
        let result = fe10_tobytes(&limbs);
        assert_eq!(bytes, result);
    }

    #[test]
    fn test_fe10_mul_commutative() {
        let a = fe_frombytes_10limb(&[
            42, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ]);
        let b = fe_frombytes_10limb(&[
            7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ]);
        let ab = fe10_tobytes(&fe10_mul(&a, &b));
        let ba = fe10_tobytes(&fe10_mul(&b, &a));
        assert_eq!(ab, ba);
    }

    #[test]
    fn test_fe10_inverse() {
        let a = fe_frombytes_10limb(&[
            42, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ]);
        let a_inv = fe10_inv(&a);
        let product = fe10_tobytes(&fe10_mul(&a, &a_inv));
        let mut expected = [0u8; 32];
        expected[0] = 1;
        assert_eq!(product, expected);
    }

    #[test]
    fn test_point_to_affine_basepoint() {
        let bp = ED25519_BASEPOINT_POINT;
        let (x, y, _xy) = point_to_affine_10limb(&bp);
        let y_bytes = fe10_tobytes(&y);

        // Ed25519 basepoint Y coordinate
        let expected_y: [u8; 32] = [
            0x58, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
            0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
            0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
            0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
        ];
        assert_eq!(y_bytes, expected_y);

        // Ed25519 basepoint X coordinate
        let x_bytes = fe10_tobytes(&x);
        let expected_x: [u8; 32] = [
            0x1a, 0xd5, 0x25, 0x8f, 0x60, 0x2d, 0x56, 0xc9,
            0xb2, 0xa7, 0x25, 0x95, 0x60, 0xc7, 0x2c, 0x69,
            0x5c, 0xdc, 0xd6, 0xfd, 0x31, 0xe2, 0xa4, 0xc0,
            0xfe, 0x53, 0x6e, 0xcd, 0xd3, 0x36, 0x69, 0x21,
        ];
        assert_eq!(x_bytes, expected_x);
    }
}
