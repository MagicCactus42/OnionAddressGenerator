// torforcer-gpu OpenCL kernel — optimized
// Field arithmetic: 10x26/25-bit limbs (ed25519-donna ref10 style)
// Optimizations:
//   - Private arrays for batch division (eliminate global scratch buffer)
//   - Inline batch division with immediate prefix check during backward pass
//   - Optimized fe_inv (5 temporaries instead of 14)
//   - In-place fe_sq_n (fe_sq reads locals first, aliasing is safe)
//   - In-place fe_mul in batch division backward pass
//   - Direct point_add_mixed output aliasing
//   - Save sign byte instead of double fe_tobytes

#define BATCH_SIZE 32
#define HALF_BATCH 16
#define BATCH_TOTAL 33  // BATCH_SIZE + 1 (piggybacked Z)
#define FE_LIMBS 10
#define MAX_MATCHES 64
#define MATCH_ENTRY_UINTS 11  // thread_id(1) + offset(2) + y_bytes(8)

// ============================================================
// FIELD ARITHMETIC — GF(2^255-19), 10 limbs (26/25/26/25/...)
// ============================================================

typedef int fe[FE_LIMBS];

inline void fe_copy(fe h, const fe f) {
    for (int i = 0; i < FE_LIMBS; i++) h[i] = f[i];
}

inline void fe_0(fe h) {
    for (int i = 0; i < FE_LIMBS; i++) h[i] = 0;
}

inline void fe_1(fe h) {
    h[0] = 1;
    for (int i = 1; i < FE_LIMBS; i++) h[i] = 0;
}

inline void fe_add(fe h, const fe f, const fe g) {
    for (int i = 0; i < FE_LIMBS; i++) h[i] = f[i] + g[i];
}

inline void fe_sub(fe h, const fe f, const fe g) {
    for (int i = 0; i < FE_LIMBS; i++) h[i] = f[i] - g[i];
}

inline void fe_neg(fe h, const fe f) {
    for (int i = 0; i < FE_LIMBS; i++) h[i] = -f[i];
}

inline void fe_carry(fe h) {
    int carry;
    carry = h[0] >> 26; h[1] += carry; h[0] -= carry * (1 << 26);
    carry = h[1] >> 25; h[2] += carry; h[1] -= carry * (1 << 25);
    carry = h[2] >> 26; h[3] += carry; h[2] -= carry * (1 << 26);
    carry = h[3] >> 25; h[4] += carry; h[3] -= carry * (1 << 25);
    carry = h[4] >> 26; h[5] += carry; h[4] -= carry * (1 << 26);
    carry = h[5] >> 25; h[6] += carry; h[5] -= carry * (1 << 25);
    carry = h[6] >> 26; h[7] += carry; h[6] -= carry * (1 << 26);
    carry = h[7] >> 25; h[8] += carry; h[7] -= carry * (1 << 25);
    carry = h[8] >> 26; h[9] += carry; h[8] -= carry * (1 << 26);
    carry = h[9] >> 25; h[0] += carry * 19; h[9] -= carry * (1 << 25);
    carry = h[0] >> 26; h[1] += carry; h[0] -= carry * (1 << 26);
}

// fe_mul: h = f * g
// 100 partial products, donna ref10. Output may alias input (reads into locals first).
inline void fe_mul(fe h, const fe f, const fe g) {
    int f0 = f[0], f1 = f[1], f2 = f[2], f3 = f[3], f4 = f[4];
    int f5 = f[5], f6 = f[6], f7 = f[7], f8 = f[8], f9 = f[9];
    int g0 = g[0], g1 = g[1], g2 = g[2], g3 = g[3], g4 = g[4];
    int g5 = g[5], g6 = g[6], g7 = g[7], g8 = g[8], g9 = g[9];

    int g1_19 = 19 * g1, g2_19 = 19 * g2, g3_19 = 19 * g3;
    int g4_19 = 19 * g4, g5_19 = 19 * g5, g6_19 = 19 * g6;
    int g7_19 = 19 * g7, g8_19 = 19 * g8, g9_19 = 19 * g9;

    int f1_2 = 2 * f1, f3_2 = 2 * f3, f5_2 = 2 * f5;
    int f7_2 = 2 * f7, f9_2 = 2 * f9;

    long h0 = (long)f0*g0   + (long)f1_2*g9_19 + (long)f2*g8_19  + (long)f3_2*g7_19
            + (long)f4*g6_19 + (long)f5_2*g5_19 + (long)f6*g4_19  + (long)f7_2*g3_19
            + (long)f8*g2_19 + (long)f9_2*g1_19;
    long h1 = (long)f0*g1   + (long)f1*g0      + (long)f2*g9_19  + (long)f3*g8_19
            + (long)f4*g7_19 + (long)f5*g6_19   + (long)f6*g5_19  + (long)f7*g4_19
            + (long)f8*g3_19 + (long)f9*g2_19;
    long h2 = (long)f0*g2   + (long)f1_2*g1    + (long)f2*g0     + (long)f3_2*g9_19
            + (long)f4*g8_19 + (long)f5_2*g7_19 + (long)f6*g6_19  + (long)f7_2*g5_19
            + (long)f8*g4_19 + (long)f9_2*g3_19;
    long h3 = (long)f0*g3   + (long)f1*g2      + (long)f2*g1     + (long)f3*g0
            + (long)f4*g9_19 + (long)f5*g8_19   + (long)f6*g7_19  + (long)f7*g6_19
            + (long)f8*g5_19 + (long)f9*g4_19;
    long h4 = (long)f0*g4   + (long)f1_2*g3    + (long)f2*g2     + (long)f3_2*g1
            + (long)f4*g0    + (long)f5_2*g9_19 + (long)f6*g8_19  + (long)f7_2*g7_19
            + (long)f8*g6_19 + (long)f9_2*g5_19;
    long h5 = (long)f0*g5   + (long)f1*g4      + (long)f2*g3     + (long)f3*g2
            + (long)f4*g1    + (long)f5*g0      + (long)f6*g9_19  + (long)f7*g8_19
            + (long)f8*g7_19 + (long)f9*g6_19;
    long h6 = (long)f0*g6   + (long)f1_2*g5    + (long)f2*g4     + (long)f3_2*g3
            + (long)f4*g2    + (long)f5_2*g1    + (long)f6*g0     + (long)f7_2*g9_19
            + (long)f8*g8_19 + (long)f9_2*g7_19;
    long h7 = (long)f0*g7   + (long)f1*g6      + (long)f2*g5     + (long)f3*g4
            + (long)f4*g3    + (long)f5*g2      + (long)f6*g1     + (long)f7*g0
            + (long)f8*g9_19 + (long)f9*g8_19;
    long h8 = (long)f0*g8   + (long)f1_2*g7    + (long)f2*g6     + (long)f3_2*g5
            + (long)f4*g4    + (long)f5_2*g3    + (long)f6*g2     + (long)f7_2*g1
            + (long)f8*g0    + (long)f9_2*g9_19;
    long h9 = (long)f0*g9   + (long)f1*g8      + (long)f2*g7     + (long)f3*g6
            + (long)f4*g5    + (long)f5*g4      + (long)f6*g3     + (long)f7*g2
            + (long)f8*g1    + (long)f9*g0;

    long carry;
    carry = (h0 + (1L << 25)) >> 26; h1 += carry; h0 -= carry << 26;
    carry = (h4 + (1L << 25)) >> 26; h5 += carry; h4 -= carry << 26;
    carry = (h1 + (1L << 24)) >> 25; h2 += carry; h1 -= carry << 25;
    carry = (h5 + (1L << 24)) >> 25; h6 += carry; h5 -= carry << 25;
    carry = (h2 + (1L << 25)) >> 26; h3 += carry; h2 -= carry << 26;
    carry = (h6 + (1L << 25)) >> 26; h7 += carry; h6 -= carry << 26;
    carry = (h3 + (1L << 24)) >> 25; h4 += carry; h3 -= carry << 25;
    carry = (h7 + (1L << 24)) >> 25; h8 += carry; h7 -= carry << 25;
    carry = (h4 + (1L << 25)) >> 26; h5 += carry; h4 -= carry << 26;
    carry = (h8 + (1L << 25)) >> 26; h9 += carry; h8 -= carry << 26;
    carry = (h9 + (1L << 24)) >> 25; h0 += carry * 19; h9 -= carry << 25;
    carry = (h0 + (1L << 25)) >> 26; h1 += carry; h0 -= carry << 26;

    h[0] = (int)h0; h[1] = (int)h1; h[2] = (int)h2; h[3] = (int)h3; h[4] = (int)h4;
    h[5] = (int)h5; h[6] = (int)h6; h[7] = (int)h7; h[8] = (int)h8; h[9] = (int)h9;
}

// fe_sq: h = f^2 (exploits symmetry). Output may alias input.
inline void fe_sq(fe h, const fe f) {
    int f0 = f[0], f1 = f[1], f2 = f[2], f3 = f[3], f4 = f[4];
    int f5 = f[5], f6 = f[6], f7 = f[7], f8 = f[8], f9 = f[9];

    int f0_2 = 2 * f0, f1_2 = 2 * f1, f2_2 = 2 * f2;
    int f3_2 = 2 * f3, f4_2 = 2 * f4, f5_2 = 2 * f5;
    int f6_2 = 2 * f6, f7_2 = 2 * f7;

    int f5_38 = 38 * f5, f6_19 = 19 * f6, f7_38 = 38 * f7;
    int f8_19 = 19 * f8, f9_38 = 38 * f9;

    long h0 = (long)f0*f0     + (long)f1_2*f9_38  + (long)f2_2*f8_19 + (long)f3_2*f7_38 + (long)f4_2*f6_19 + (long)f5*f5_38;
    long h1 = (long)f0_2*f1   + (long)f2*f9_38    + (long)f3_2*f8_19 + (long)f4*f7_38   + (long)f5_2*f6_19;
    long h2 = (long)f0_2*f2   + (long)f1_2*f1     + (long)f3_2*f9_38 + (long)f4_2*f8_19 + (long)f5_2*f7_38 + (long)f6*f6_19;
    long h3 = (long)f0_2*f3   + (long)f1_2*f2     + (long)f4*f9_38   + (long)f5_2*f8_19 + (long)f6*f7_38;
    long h4 = (long)f0_2*f4   + (long)f1_2*f3_2   + (long)f2*f2      + (long)f5_2*f9_38 + (long)f6_2*f8_19 + (long)f7*f7_38;
    long h5 = (long)f0_2*f5   + (long)f1_2*f4     + (long)f2_2*f3    + (long)f6*f9_38   + (long)f7_2*f8_19;
    long h6 = (long)f0_2*f6   + (long)f1_2*f5_2   + (long)f2_2*f4    + (long)f3_2*f3    + (long)f7_2*f9_38 + (long)f8*f8_19;
    long h7 = (long)f0_2*f7   + (long)f1_2*f6     + (long)f2_2*f5    + (long)f3_2*f4    + (long)f8*f9_38;
    long h8 = (long)f0_2*f8   + (long)f1_2*f7_2   + (long)f2_2*f6    + (long)f3_2*f5_2  + (long)f4*f4     + (long)f9*f9_38;
    long h9 = (long)f0_2*f9   + (long)f1_2*f8     + (long)f2_2*f7    + (long)f3_2*f6    + (long)f4_2*f5;

    long carry;
    carry = (h0 + (1L << 25)) >> 26; h1 += carry; h0 -= carry << 26;
    carry = (h4 + (1L << 25)) >> 26; h5 += carry; h4 -= carry << 26;
    carry = (h1 + (1L << 24)) >> 25; h2 += carry; h1 -= carry << 25;
    carry = (h5 + (1L << 24)) >> 25; h6 += carry; h5 -= carry << 25;
    carry = (h2 + (1L << 25)) >> 26; h3 += carry; h2 -= carry << 26;
    carry = (h6 + (1L << 25)) >> 26; h7 += carry; h6 -= carry << 26;
    carry = (h3 + (1L << 24)) >> 25; h4 += carry; h3 -= carry << 25;
    carry = (h7 + (1L << 24)) >> 25; h8 += carry; h7 -= carry << 25;
    carry = (h4 + (1L << 25)) >> 26; h5 += carry; h4 -= carry << 26;
    carry = (h8 + (1L << 25)) >> 26; h9 += carry; h8 -= carry << 26;
    carry = (h9 + (1L << 24)) >> 25; h0 += carry * 19; h9 -= carry << 25;
    carry = (h0 + (1L << 25)) >> 26; h1 += carry; h0 -= carry << 26;

    h[0] = (int)h0; h[1] = (int)h1; h[2] = (int)h2; h[3] = (int)h3; h[4] = (int)h4;
    h[5] = (int)h5; h[6] = (int)h6; h[7] = (int)h7; h[8] = (int)h8; h[9] = (int)h9;
}

// fe_sq_n: h = f^(2^n). In-place safe (fe_sq reads all inputs to locals first).
inline void fe_sq_n(fe h, const fe f, int n) {
    fe_sq(h, f);
    for (int i = 1; i < n; i++) fe_sq(h, h);
}

// fe_inv: h = 1/f via Fermat's little theorem: f^(p-2)
// Optimized: 5 fe temporaries (t0-t4) instead of 14
inline void fe_inv(fe h, const fe f) {
    fe t0, t1, t2, t3, t4;

    fe_sq(t0, f);                       // t0 = a^2
    fe_sq(t1, t0);
    fe_sq(t1, t1);                      // t1 = a^8
    fe_mul(t1, t1, f);                  // t1 = a^9
    fe_mul(t0, t1, t0);                 // t0 = a^11  (= a11, kept until final multiply)
    // Note: t0 = a^11 is kept live until the very end

    fe_sq(t2, t0);
    fe_mul(t1, t2, t1);                 // t1 = a^(2^5 - 1) = a^31

    fe_sq_n(t2, t1, 5);
    fe_mul(t2, t2, t1);                 // t2 = a^(2^10 - 1)  (= a_2_10_m1, kept)

    fe_sq_n(t3, t2, 10);
    fe_mul(t3, t3, t2);                 // t3 = a^(2^20 - 1)

    fe_sq_n(t1, t3, 20);
    fe_mul(t1, t1, t3);                 // t1 = a^(2^40 - 1)

    fe_sq_n(t1, t1, 10);
    fe_mul(t3, t1, t2);                 // t3 = a^(2^50 - 1)  (= a_2_50_m1, kept)

    fe_sq_n(t1, t3, 50);
    fe_mul(t1, t1, t3);                 // t1 = a^(2^100 - 1)

    fe_sq_n(t4, t1, 100);
    fe_mul(t4, t4, t1);                 // t4 = a^(2^200 - 1)

    fe_sq_n(t4, t4, 50);
    fe_mul(t4, t4, t3);                 // t4 = a^(2^250 - 1)

    fe_sq_n(t4, t4, 5);                 // t4 = a^(2^255 - 2^5)
    fe_mul(h, t4, t0);                  // h  = a^(2^255 - 21) = a^(p-2)
}

// fe_tobytes: encode field element to 32 bytes (little-endian canonical form)
inline void fe_tobytes(uchar s[32], const fe h_in) {
    int h0 = h_in[0], h1 = h_in[1], h2 = h_in[2], h3 = h_in[3], h4 = h_in[4];
    int h5 = h_in[5], h6 = h_in[6], h7 = h_in[7], h8 = h_in[8], h9 = h_in[9];

    // Full reduction to [0, p)
    int q = (19 * h9 + (1 << 24)) >> 25;
    q = (h0 + q) >> 26;
    q = (h1 + q) >> 25;
    q = (h2 + q) >> 26;
    q = (h3 + q) >> 25;
    q = (h4 + q) >> 26;
    q = (h5 + q) >> 25;
    q = (h6 + q) >> 26;
    q = (h7 + q) >> 25;
    q = (h8 + q) >> 26;
    q = (h9 + q) >> 25;

    h0 += 19 * q;

    int carry;
    carry = h0 >> 26; h1 += carry; h0 -= carry * (1 << 26);
    carry = h1 >> 25; h2 += carry; h1 -= carry * (1 << 25);
    carry = h2 >> 26; h3 += carry; h2 -= carry * (1 << 26);
    carry = h3 >> 25; h4 += carry; h3 -= carry * (1 << 25);
    carry = h4 >> 26; h5 += carry; h4 -= carry * (1 << 26);
    carry = h5 >> 25; h6 += carry; h5 -= carry * (1 << 25);
    carry = h6 >> 26; h7 += carry; h6 -= carry * (1 << 26);
    carry = h7 >> 25; h8 += carry; h7 -= carry * (1 << 25);
    carry = h8 >> 26; h9 += carry; h8 -= carry * (1 << 26);
    carry = h9 >> 25; h9 -= carry * (1 << 25);

    s[0]  = (uchar)(h0);
    s[1]  = (uchar)(h0 >> 8);
    s[2]  = (uchar)(h0 >> 16);
    s[3]  = (uchar)((h0 >> 24) | (h1 << 2));
    s[4]  = (uchar)(h1 >> 6);
    s[5]  = (uchar)(h1 >> 14);
    s[6]  = (uchar)((h1 >> 22) | (h2 << 3));
    s[7]  = (uchar)(h2 >> 5);
    s[8]  = (uchar)(h2 >> 13);
    s[9]  = (uchar)((h2 >> 21) | (h3 << 5));
    s[10] = (uchar)(h3 >> 3);
    s[11] = (uchar)(h3 >> 11);
    s[12] = (uchar)((h3 >> 19) | (h4 << 6));
    s[13] = (uchar)(h4 >> 2);
    s[14] = (uchar)(h4 >> 10);
    s[15] = (uchar)(h4 >> 18);
    s[16] = (uchar)(h5);
    s[17] = (uchar)(h5 >> 8);
    s[18] = (uchar)(h5 >> 16);
    s[19] = (uchar)((h5 >> 24) | (h6 << 1));
    s[20] = (uchar)(h6 >> 7);
    s[21] = (uchar)(h6 >> 15);
    s[22] = (uchar)((h6 >> 23) | (h7 << 3));
    s[23] = (uchar)(h7 >> 5);
    s[24] = (uchar)(h7 >> 13);
    s[25] = (uchar)((h7 >> 21) | (h8 << 4));
    s[26] = (uchar)(h8 >> 4);
    s[27] = (uchar)(h8 >> 12);
    s[28] = (uchar)((h8 >> 20) | (h9 << 6));
    s[29] = (uchar)(h9 >> 2);
    s[30] = (uchar)(h9 >> 10);
    s[31] = (uchar)(h9 >> 18);
}

// fe_frombytes: decode 32 bytes to field element
inline void fe_frombytes(fe h, const uchar s[32]) {
    uint t0 = (uint)s[0] | ((uint)s[1] << 8) | ((uint)s[2] << 16) | ((uint)s[3] << 24);
    uint t1 = (uint)s[4] | ((uint)s[5] << 8) | ((uint)s[6] << 16) | ((uint)s[7] << 24);
    uint t2 = (uint)s[8] | ((uint)s[9] << 8) | ((uint)s[10] << 16) | ((uint)s[11] << 24);
    uint t3 = (uint)s[12] | ((uint)s[13] << 8) | ((uint)s[14] << 16) | ((uint)s[15] << 24);
    uint t4 = (uint)s[16] | ((uint)s[17] << 8) | ((uint)s[18] << 16) | ((uint)s[19] << 24);
    uint t5 = (uint)s[20] | ((uint)s[21] << 8) | ((uint)s[22] << 16) | ((uint)s[23] << 24);
    uint t6 = (uint)s[24] | ((uint)s[25] << 8) | ((uint)s[26] << 16) | ((uint)s[27] << 24);
    uint t7 = (uint)s[28] | ((uint)s[29] << 8) | ((uint)s[30] << 16) | ((uint)s[31] << 24);

    h[0] = (int)(t0 & 0x3FFFFFF);
    h[1] = (int)(((t0 >> 26) | (t1 << 6)) & 0x1FFFFFF);
    h[2] = (int)(((t1 >> 19) | (t2 << 13)) & 0x3FFFFFF);
    h[3] = (int)(((t2 >> 13) | (t3 << 19)) & 0x1FFFFFF);
    h[4] = (int)((t3 >> 6) & 0x3FFFFFF);
    h[5] = (int)(t4 & 0x1FFFFFF);
    h[6] = (int)(((t4 >> 25) | (t5 << 7)) & 0x3FFFFFF);
    h[7] = (int)(((t5 >> 19) | (t6 << 13)) & 0x1FFFFFF);
    h[8] = (int)(((t6 >> 12) | (t7 << 20)) & 0x3FFFFFF);
    h[9] = (int)((t7 >> 6) & 0x1FFFFFF);
}


// ============================================================
// POINT ARITHMETIC — Extended coordinates (X:Y:Z:T)
// ============================================================

// 2*d constant for ed25519
__constant int D2_LIMBS[10] = {
    -21827239, -5839606, -30745221, 13898782, 229458,
    15978800, -12551817, -6495438, 29715968, 9444199
};

// Load from constant memory
inline void fe_load_const(__constant const int *buf, int off, fe out) {
    int base = off * FE_LIMBS;
    for (int i = 0; i < FE_LIMBS; i++) out[i] = buf[base + i];
}

// point_add_mixed: extended (X1:Y1:Z1:T1) + affine (x2, y2, xy2) -> extended
// Output may alias input (all intermediates computed before writing output).
inline void point_add_mixed(
    fe rx, fe ry, fe rz, fe rt,
    const fe px, const fe py, const fe pz, const fe pt,
    const fe qx, const fe qy, const fe qxy
) {
    fe ysx, ypx, qysx, qypx;
    fe a, b, c, dd, e, ff, g, hh;

    fe_sub(ysx, py, px);
    fe_sub(qysx, qy, qx);
    fe_mul(a, ysx, qysx);

    fe_add(ypx, py, px);
    fe_add(qypx, qy, qx);
    fe_mul(b, ypx, qypx);

    // c = T1 * xy2 * 2d
    fe d2_local;
    for (int i = 0; i < FE_LIMBS; i++) d2_local[i] = D2_LIMBS[i];
    fe t_xy;
    fe_mul(t_xy, qxy, d2_local);
    fe_mul(c, pt, t_xy);

    fe_add(dd, pz, pz);

    fe_sub(e, b, a);
    fe_sub(ff, dd, c);
    fe_add(g, dd, c);
    fe_add(hh, b, a);

    // Write results — safe to alias rx=px etc because e,ff,g,hh are independent
    fe_mul(rx, e, ff);
    fe_mul(ry, g, hh);
    fe_mul(rz, ff, g);
    fe_mul(rt, e, hh);
}

// to_affine_with_zinv: convert extended point to affine given precomputed 1/Z
inline void to_affine_with_zinv(
    fe ax, fe ay, fe axy,
    const fe px, const fe py,
    const fe z_inv
) {
    fe_mul(ax, px, z_inv);
    fe_mul(ay, py, z_inv);
    fe_mul(axy, ax, ay);
}


// ============================================================
// PREFIX MATCHING
// ============================================================

inline int prefix_matches(
    const uchar y_bytes[32],
    __constant const uchar *prefix_bytes,
    uint n_full,
    uint partial_val,
    uint partial_mask
) {
    for (uint i = 0; i < n_full; i++) {
        if (y_bytes[i] != prefix_bytes[i]) return 0;
    }
    if (partial_mask != 0) {
        if ((y_bytes[n_full] & (uchar)partial_mask) != (uchar)partial_val) return 0;
    }
    return 1;
}

inline int quick_reject(
    uchar first_byte,
    __constant const uchar *prefix_bytes,
    uint n_full,
    uint partial_val,
    uint partial_mask
) {
    if (n_full >= 1) {
        return first_byte != prefix_bytes[0];
    } else {
        return (first_byte & (uchar)partial_mask) != (uchar)partial_val;
    }
}


// ============================================================
// REPORT MATCH
// ============================================================

inline void report_match(
    __global uint *match_count,
    __global uint *match_buf,
    uint thread_id,
    long offset,
    const uchar y_bytes[32]
) {
    uint idx = atomic_inc(match_count);
    if (idx < MAX_MATCHES) {
        uint base = idx * MATCH_ENTRY_UINTS;
        match_buf[base + 0] = thread_id;
        match_buf[base + 1] = (uint)(offset & 0xFFFFFFFF);
        match_buf[base + 2] = (uint)((ulong)offset >> 32);
        for (int b = 0; b < 8; b++) {
            match_buf[base + 3 + b] = ((uint)y_bytes[b*4])
                                    | ((uint)y_bytes[b*4+1] << 8)
                                    | ((uint)y_bytes[b*4+2] << 16)
                                    | ((uint)y_bytes[b*4+3] << 24);
        }
    }
}


// ============================================================
// MAIN SEARCH KERNEL
// ============================================================

// State layout per thread (in ints):
//   [0..39]  = center_ext: X(10), Y(10), Z(10), T(10)
//   [40..69] = center_aff: x(10), y(10), xy(10)
// Total: 70 ints per thread
#define STATE_INTS 70
#define EXT_X_OFF 0
#define EXT_Y_OFF 10
#define EXT_Z_OFF 20
#define EXT_T_OFF 30
#define AFF_X_OFF 40
#define AFF_Y_OFF 50
#define AFF_XY_OFF 60

// Offsets layout (constant): [HALF_BATCH][3][FE_LIMBS]
#define OFF_X(j) ((j) * 3)
#define OFF_Y(j) ((j) * 3 + 1)
#define OFF_XY(j) ((j) * 3 + 2)

// Batch step layout (constant): [3][FE_LIMBS]
#define BSTEP_X 0
#define BSTEP_Y 1
#define BSTEP_XY 2

// Load/store helpers for global state buffer
inline void fe_load(__global const int *buf, int off, fe out) {
    int base = off * FE_LIMBS;
    for (int i = 0; i < FE_LIMBS; i++) out[i] = buf[base + i];
}

inline void fe_store(__global int *buf, int off, const fe f) {
    int base = off * FE_LIMBS;
    for (int i = 0; i < FE_LIMBS; i++) buf[base + i] = f[i];
}


__kernel void search(
    __global int *state,              // [n_threads][STATE_INTS]
    __global long *batch_nums,        // [n_threads]
    __constant int *offsets_buf,      // [HALF_BATCH][3][FE_LIMBS]
    __constant int *batch_step_buf,   // [3][FE_LIMBS]
    __global uint *match_count,       // atomic counter
    __global uint *match_buf,         // [MAX_MATCHES * MATCH_ENTRY_UINTS]
    __constant uchar *prefix_bytes,   // [32]
    uint n_full,
    uint partial_val,
    uint partial_mask,
    uint batches_per_dispatch,
    __global ulong *keys_checked      // atomic counter for stats
) {
    uint tid = get_global_id(0);

    __global int *my_state = state + (ulong)tid * STATE_INTS;

    // Load persistent state from global memory (once per dispatch)
    fe cx, cy, cz, ct;
    fe cax, cay, caxy;
    fe_load(my_state, EXT_X_OFF / FE_LIMBS, cx);
    fe_load(my_state, EXT_Y_OFF / FE_LIMBS, cy);
    fe_load(my_state, EXT_Z_OFF / FE_LIMBS, cz);
    fe_load(my_state, EXT_T_OFF / FE_LIMBS, ct);
    fe_load(my_state, AFF_X_OFF / FE_LIMBS, cax);
    fe_load(my_state, AFF_Y_OFF / FE_LIMBS, cay);
    fe_load(my_state, AFF_XY_OFF / FE_LIMBS, caxy);

    long batch_num = batch_nums[tid];

    // Load batch_step affine point (once per dispatch)
    fe bsx, bsy, bsxy;
    fe_load_const(batch_step_buf, BSTEP_X, bsx);
    fe_load_const(batch_step_buf, BSTEP_Y, bsy);
    fe_load_const(batch_step_buf, BSTEP_XY, bsxy);

    ulong total_checked = 0;

    for (uint batch = 0; batch < batches_per_dispatch; batch++) {
        // ---- Y-only formulas: 16 offsets x 2 = 32 candidates ----
        // All stored in private arrays (compiler manages register/spill)
        fe nums[BATCH_TOTAL];
        fe dens[BATCH_TOTAL];

        for (int j = 0; j < HALF_BATCH; j++) {
            fe ox, oy, oxy;
            fe_load_const(offsets_buf, OFF_X(j), ox);
            fe_load_const(offsets_buf, OFF_Y(j), oy);
            fe_load_const(offsets_buf, OFF_XY(j), oxy);

            fe x1y2, y1x2;
            fe_mul(x1y2, cax, oy);
            fe_mul(y1x2, cay, ox);

            fe_sub(nums[j], caxy, oxy);                   // num for center + offset
            fe_sub(dens[j], x1y2, y1x2);                  // den for center + offset
            fe_add(nums[HALF_BATCH + j], caxy, oxy);       // num for center - offset
            fe_add(dens[HALF_BATCH + j], x1y2, y1x2);     // den for center - offset
        }

        // ---- Advance center_ext to next batch position ----
        // Direct output aliasing: safe because point_add_mixed reads all inputs
        // into intermediates before writing outputs
        point_add_mixed(cx, cy, cz, ct, cx, cy, cz, ct, bsx, bsy, bsxy);

        // ---- Piggyback Z inversion: slot[BATCH_SIZE] = 1/Z_new ----
        fe_1(nums[BATCH_SIZE]);
        fe_copy(dens[BATCH_SIZE], cz);

        // ---- Inline batch division with private arrays ----
        // Forward pass: products[i] = dens[0] * dens[1] * ... * dens[i]
        // Reuse nums as products scratch after we're done with forward pass
        // Actually, we need nums for the backward pass, so use a separate products array
        fe products[BATCH_TOTAL];
        fe_copy(products[0], dens[0]);
        for (int i = 1; i < BATCH_TOTAL; i++) {
            fe_mul(products[i], products[i - 1], dens[i]);
        }

        // Single inversion
        fe inv;
        fe_inv(inv, products[BATCH_TOTAL - 1]);

        // Backward pass: compute each result = nums[i] / dens[i]
        // and check for prefix match immediately
        for (int i = BATCH_TOTAL - 1; i >= 1; i--) {
            // inv_den_i = inv * products[i-1] = 1/dens[i]
            fe inv_den_i;
            fe_mul(inv_den_i, inv, products[i - 1]);

            if (i < BATCH_SIZE) {
                // This is a Y-only candidate — compute Y = nums[i] * inv_den_i
                fe y_fe;
                fe_mul(y_fe, nums[i], inv_den_i);

                // Quick reject on first byte (after carry to get valid low byte)
                fe_carry(y_fe);
                uchar first_byte = (uchar)(y_fe[0] & 0xFF);
                if (!quick_reject(first_byte, prefix_bytes, n_full, partial_val, partial_mask)) {
                    uchar y_bytes[32];
                    fe_tobytes(y_bytes, y_fe);
                    uchar sign_byte = y_bytes[31];
                    y_bytes[31] &= 0x7F;

                    if (prefix_matches(y_bytes, prefix_bytes, n_full, partial_val, partial_mask)) {
                        long offset;
                        if (i < HALF_BATCH) {
                            offset = batch_num * (BATCH_SIZE + 1) + HALF_BATCH + i + 1;
                        } else {
                            offset = batch_num * (BATCH_SIZE + 1) + HALF_BATCH - (i - HALF_BATCH + 1);
                        }
                        y_bytes[31] = sign_byte;  // restore sign for reporting
                        report_match(match_count, match_buf, tid, offset, y_bytes);
                    }
                }
            } else if (i == BATCH_SIZE) {
                // Piggybacked Z slot: result = 1/Z_new
                fe z_inv;
                fe_mul(z_inv, nums[i], inv_den_i);
                to_affine_with_zinv(cax, cay, caxy, cx, cy, z_inv);
            }

            // Update inv: inv *= dens[i] (in-place, safe since fe_mul reads locals first)
            fe_mul(inv, inv, dens[i]);
        }

        // Handle i=0: inv is now 1/dens[0]
        {
            fe y_fe;
            fe_mul(y_fe, nums[0], inv);

            fe_carry(y_fe);
            uchar first_byte = (uchar)(y_fe[0] & 0xFF);
            if (!quick_reject(first_byte, prefix_bytes, n_full, partial_val, partial_mask)) {
                uchar y_bytes[32];
                fe_tobytes(y_bytes, y_fe);
                uchar sign_byte = y_bytes[31];
                y_bytes[31] &= 0x7F;

                if (prefix_matches(y_bytes, prefix_bytes, n_full, partial_val, partial_mask)) {
                    long offset = batch_num * (BATCH_SIZE + 1) + HALF_BATCH + 0 + 1;
                    y_bytes[31] = sign_byte;
                    report_match(match_count, match_buf, tid, offset, y_bytes);
                }
            }
        }

        // ---- Check center point itself ----
        {
            uchar cy_bytes[32];
            fe_tobytes(cy_bytes, cay);
            uchar sign_byte = cy_bytes[31];
            cy_bytes[31] &= 0x7F;

            if (prefix_matches(cy_bytes, prefix_bytes, n_full, partial_val, partial_mask)) {
                long offset = batch_num * (BATCH_SIZE + 1) + HALF_BATCH;
                cy_bytes[31] = sign_byte;
                report_match(match_count, match_buf, tid, offset, cy_bytes);
            }
        }

        batch_num++;
        total_checked += BATCH_SIZE + 1;
    }

    // Write back persistent state (once per dispatch)
    fe_store(my_state, EXT_X_OFF / FE_LIMBS, cx);
    fe_store(my_state, EXT_Y_OFF / FE_LIMBS, cy);
    fe_store(my_state, EXT_Z_OFF / FE_LIMBS, cz);
    fe_store(my_state, EXT_T_OFF / FE_LIMBS, ct);
    fe_store(my_state, AFF_X_OFF / FE_LIMBS, cax);
    fe_store(my_state, AFF_Y_OFF / FE_LIMBS, cay);
    fe_store(my_state, AFF_XY_OFF / FE_LIMBS, caxy);
    batch_nums[tid] = batch_num;

    atom_add(keys_checked, (ulong)total_checked);
}
