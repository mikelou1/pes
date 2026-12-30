// Matrices for prompts on the matrix unit of the M4 and later (SME2 with 64-byte vectors). It multiplies the weights of 16 rows x 4 columns by the inputs of 16 tokens in one step. Every group of cores has one such unit, so it helps when many tokens share the unpacked weights, not while answers are written.
// The weights lie as in dense(): 64 bytes hold 16 rows x 4 columns. The inputs lie in groups of 16 tokens: for every 4 columns 64 bytes, 4 for each token (sgroup).
#pragma once
#if defined(__APPLE__) && defined(__aarch64__) && __has_include(<arm_sme.h>)
#include <arm_sme.h>
#include <sys/sysctl.h>
#define PES_SME 1
#define SM __attribute__((target("sme2")))
static bool sme_here() { int v = 0; size_t n = sizeof v; if (sysctlbyname("hw.optional.arm.FEAT_SME2", &v, &n, nullptr, 0) || !v) return false; n = sizeof v; int b = 0; return !sysctlbyname("hw.optional.arm.sme_max_svl_b", &b, &n, nullptr, 0) ? b == 64 : true; }
// inputs of up to 16 tokens, C bytes each -> groups of 4 columns; missing tokens are 0
static void sgroup(const int8_t *const *q, int n, int C, int8_t *o) {
    static const int8_t none[16] = {}; for (int v = 0; v < C; v += 16, o += 256) for (int m = 0; m < 16; m += 4) { int32x4_t a[4]; for (int i = 0; i < 4; i++) a[i] = vreinterpretq_s32_s8(vld1q_s8(m + i < n ? q[m + i] + v : none)); const int32x4_t p = vzip1q_s32(a[0], a[1]), r = vzip2q_s32(a[0], a[1]), s = vzip1q_s32(a[2], a[3]), t = vzip2q_s32(a[2], a[3]);
        const auto lo = [](int32x4_t x, int32x4_t y) { return vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s32(x), vreinterpretq_s64_s32(y))); }; const auto hi = [](int32x4_t x, int32x4_t y) { return vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s32(x), vreinterpretq_s64_s32(y))); };
        vst1q_s8(o + m * 4, lo(p, s)); vst1q_s8(o + 64 + m * 4, hi(p, s)); vst1q_s8(o + 128 + m * 4, lo(r, t)); vst1q_s8(o + 192 + m * 4, hi(r, t)); }
}
// core: nb blocks of 16 rows one behind the other (nv x 64 bytes each) with one scale per row (s), n tokens in groups of 16, gs bytes from one group of inputs to the next. add: what the sum of every token gets, ts: scale of every token. y[token] gets 16 rows per block, for all tokens of a group of 16
__arm_new("za") __arm_locally_streaming SM static void sme_core(const uint8_t *w, int nb, int nv, const int8_t *in, size_t gs, int n, const int32_t *add, const float *ts, const float *s, float *y0, size_t ys) {
    const svbool_t p = svptrue_b8(), q = svptrue_b32(); const svcount_t c = svptrue_c8(); const size_t bs = (size_t)nv * 64;
    for (int r = 0; r < nb; r += 2) for (int a = 0; a < n; a += 32) {
        const bool two = r + 1 < nb, more = n - a > 16; const uint8_t *w0 = w + r * bs, *w1 = two ? w0 + bs : w0; const int8_t *xa = in + a / 16 * gs, *xb = more ? xa + gs : xa; svzero_za();
        for (int v = 0; v < nv; v += 4) { const svuint8x4_t e = svld1_u8_x4(c, w0 + v * 64), f = svld1_u8_x4(c, w1 + v * 64); const svint8x4_t x = svld1_s8_x4(c, xa + v * 64), z = svld1_s8_x4(c, xb + v * 64);
#define PES_S(i) svsumopa_za32_s8_m(0, p, p, svget4_s8(x, i), svget4_u8(e, i)); svsumopa_za32_s8_m(1, p, p, svget4_s8(z, i), svget4_u8(e, i)); svsumopa_za32_s8_m(2, p, p, svget4_s8(x, i), svget4_u8(f, i)); svsumopa_za32_s8_m(3, p, p, svget4_s8(z, i), svget4_u8(f, i));
            PES_S(0) PES_S(1) PES_S(2) PES_S(3)
#undef PES_S
        }
        const svint32_t c0 = svld1_s32(q, add + a), c1 = svld1_s32(q, add + a + (more ? 16 : 0)); svaddva_za32_s32_m(0, q, q, c0); svaddva_za32_s32_m(1, q, q, c1); svaddva_za32_s32_m(2, q, q, c0); svaddva_za32_s32_m(3, q, q, c1);
        const svfloat32_t e0 = svld1_f32(q, s + r * 16), e1 = svld1_f32(q, s + (two ? r + 1 : r) * 16); float *y = y0 + a * ys + r * 16;
        for (int t = 0; t < 4; t++) if ((two || t < 2) && (more || !(t & 1))) for (int k = 0; k < 4; k++) {      // array vectors 4 k + t, + 16, + 32, + 48: rows k, k + 4, k + 8, k + 12 of tile t
            const svfloat32x4_t f = svcvt_f32_s32_x4(svread_za32_s32_vg1x4(4 * k + t)); const svfloat32_t g = t < 2 ? e0 : e1; const int m = (t & 1) * 16 + k; float *o = y + (t < 2 ? 0 : 16);
#define PES_S(i) svst1_f32(q, o + (m + 4 * i) * ys, svmul_f32_x(q, svmul_f32_x(q, svget4_f32(f, i), g), svdup_n_f32(ts[a + m + 4 * i])));
            PES_S(0) PES_S(1) PES_S(2) PES_S(3)
#undef PES_S
        }
    }
}
// expert: nb blocks of 16 rows one behind the other (each ng x 2,048 bytes), ng groups of 128 columns with their own scales S (16 for each group), n tokens in groups of 16. add: 16 for each group of tokens and columns, ts: scale of every token.
// The sums of a group of columns are taken over as floats after its 32 steps. y[token] gets 16 rows per block; rows are written for all tokens of a group of 16. Everything in one call, because every start of the unit costs about 0.9 us
__arm_new("za") __arm_locally_streaming SM static void sme_expert(const uint8_t *w0, int nb, int ng, const int8_t *in, int n, const int32_t *add, const float *ts, const float *S0, float *y0, size_t ys) {
    const svbool_t p = svptrue_b8(), q = svptrue_b32(); const svcount_t c = svptrue_c8(); const size_t gs = (size_t)ng * 2048;
    for (int r = 0; r < nb; r++, w0 += gs, S0 += ng * 16, y0 += 16) for (int a = 0; a < n; a += 32) {
        const uint8_t *w = w0; const int8_t *xa = in + a / 16 * gs, *xb = xa + gs; const int32_t *ia = add + a / 16 * (ng * 16), *ib = ia + ng * 16; float *y = y0 + a * ys; const float *tt = ts + a; svzero_za();
        if (n - a > 16) {
            for (int g = 0; g < ng; g++, w += 2048, xa += 2048, xb += 2048) {
                svaddva_za32_s32_m(0, q, q, svld1_s32(q, ia + g * 16)); svaddva_za32_s32_m(1, q, q, svld1_s32(q, ib + g * 16));
                for (int v = 0; v < 32; v += 4) { const svuint8x4_t u = svld1_u8_x4(c, w + v * 64); const svint8x4_t x = svld1_s8_x4(c, xa + v * 64), z = svld1_s8_x4(c, xb + v * 64);
#define PES_S(i) svsumopa_za32_s8_m(0, p, p, svget4_s8(x, i), svget4_u8(u, i)); svsumopa_za32_s8_m(1, p, p, svget4_s8(z, i), svget4_u8(u, i));
                    PES_S(0) PES_S(1) PES_S(2) PES_S(3)
#undef PES_S
                }
                const svfloat32_t s = svld1_f32(q, S0 + g * 16);
#define PES_S(k) svmla_single_za32_f32_vg1x4(4 * k + 2, svcvt_f32_s32_x4(svread_za32_s32_vg1x4(4 * k)), s); svmla_single_za32_f32_vg1x4(4 * k + 3, svcvt_f32_s32_x4(svread_za32_s32_vg1x4(4 * k + 1)), s);
                PES_S(0) PES_S(1) PES_S(2) PES_S(3)
#undef PES_S
                svzero_mask_za(0x33);                                                              // tiles 0 and 1
            }
        } else {                                                                                  // 16 tokens: two times 4 columns on two tiles, added up at the end of a group
            for (int g = 0; g < ng; g++, w += 2048, xa += 2048) {
                svaddva_za32_s32_m(0, q, q, svld1_s32(q, ia + g * 16));
                for (int v = 0; v < 32; v += 4) { const svuint8x4_t u = svld1_u8_x4(c, w + v * 64); const svint8x4_t x = svld1_s8_x4(c, xa + v * 64);
                    svsumopa_za32_s8_m(0, p, p, svget4_s8(x, 0), svget4_u8(u, 0)); svsumopa_za32_s8_m(1, p, p, svget4_s8(x, 1), svget4_u8(u, 1)); svsumopa_za32_s8_m(0, p, p, svget4_s8(x, 2), svget4_u8(u, 2)); svsumopa_za32_s8_m(1, p, p, svget4_s8(x, 3), svget4_u8(u, 3)); }
                const svfloat32_t s = svld1_f32(q, S0 + g * 16);
#define PES_S(k) svmla_single_za32_f32_vg1x4(4 * k + 2, svcvt_f32_s32_x4(svread_za32_s32_vg1x4(4 * k)), s); svmla_single_za32_f32_vg1x4(4 * k + 2, svcvt_f32_s32_x4(svread_za32_s32_vg1x4(4 * k + 1)), s);
                PES_S(0) PES_S(1) PES_S(2) PES_S(3)
#undef PES_S
                svzero_mask_za(0x33);
            }
        }
        for (int k = 0; k < 4; k++) for (int t = 0; t < (n - a > 16 ? 2 : 1); t++) { const svfloat32x4_t f = svread_za32_f32_vg1x4(4 * k + 2 + t); const int m = t * 16 + k;
#define PES_S(i) svst1_f32(q, y + (m + 4 * i) * ys, svmul_f32_x(q, svget4_f32(f, i), svdup_n_f32(tt[m + 4 * i])));
            PES_S(0) PES_S(1) PES_S(2) PES_S(3)
#undef PES_S
        }
    }
}
#undef SM
#endif
