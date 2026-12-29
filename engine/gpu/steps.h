// The steps of the prompt sweep that run on a graphics card. One source for NVIDIA (included by gpu_cuda.cu) and Apple (compiled by metal.mm when the program starts).
// G: number of the group, T: number of the thread inside it. Matrix products are not here: they go to cuBLAS or to Apple's MPS.
// "Rows": the state of a token lies in one piece of 49,152 bytes: four streams (8,192 floats), the sum of the experts (2,048 floats), word row and n-gram rows (bf16). A table says which piece belongs to a token.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
typedef uchar u8; typedef uint u32;
#define DEV device
#define PRIV thread
#define LOCAL threadgroup
#define FN static inline
#define BAR threadgroup_barrier(mem_flags::mem_threadgroup);
#define KERN(name, ...) kernel void name(__VA_ARGS__, constant Par &p, uint G_ [[threadgroup_position_in_grid]], uint T_ [[thread_index_in_threadgroup]])
#define HEAD const int G = G_, T = T_;
#define BITF(x) as_type<float>(x)
#define FBIT(x) as_type<uint>(x)
#else
typedef unsigned char u8; typedef unsigned int u32; typedef __half half;
#define DEV
#define PRIV
#define LOCAL __shared__
#define FN static __device__ inline
#define BAR __syncthreads();
#define KERN(name, ...) __global__ void name(__VA_ARGS__, const Par p)
#define HEAD const int G = blockIdx.x, T = threadIdx.x;
#define BITF(x) __uint_as_float(x)
#define FBIT(x) __float_as_uint(x)
#endif
struct Par { int a[8]; float f[2]; };
#define PIECE(type, base, i, off) ((DEV type *)((DEV u8 *)(base) + (size_t)(i) * 49152 + (off)))
FN float sig(float x) { return 1.f / (1.f + exp(-x)); }
FN float silu(float x) { return x * sig(x); }
FN float bf(u32 w, int hi) { return BITF(hi ? (w & 0xffff0000u) : (w << 16)); }
FN void fw(PRIV float *v, int s, int n) { for (int i = 0; i < n; i++) if (!(i & s)) { const float a = v[i], b = v[i + s]; v[i] = a + b; v[i + s] = a - b; } }
FN void rope(PRIV float *q, DEV const float *inv, int pos) { for (int i = 0; i < 32; i++) { const float a = pos * inv[i], c = cos(a), s = sin(a), x = q[i], y = q[32 + i]; q[i] = x * c - y * s; q[32 + i] = y * c + x * s; } }
// words of the tokens -> four equal streams
KERN(k_rows, DEV const u8 *pool, DEV const int *ts, DEV u8 *rows, DEV const int *td) { HEAD DEV const u32 *w = PIECE(const u32, pool, ts[G], 40960); DEV float *h = PIECE(float, rows, td[G], 0); for (int k = T; k < 2048; k += 128) { const float x = bf(w[k >> 1], k & 1); for (int s = 0; s < 4; s++) h[s * 2048 + k] = x; } }
KERN(k_back, DEV const u8 *rows, DEV const int *td, DEV u8 *pool, DEV const int *ts) { HEAD DEV const float *a = PIECE(const float, rows, td[G], 0); DEV float *b = PIECE(float, pool, ts[G], 0); for (int k = T; k < 8192; k += 128) b[k] = a[k]; }
KERN(k_ngin, DEV const u8 *pool, DEV const int *ts, DEV half *x) { HEAD DEV const u32 *w = PIECE(const u32, pool, ts[p.a[0] + G], 45056); for (int k = T; k < 2048; k += 128) x[(size_t)G * 2048 + k] = half(bf(w[k >> 1], k & 1)); }
KERN(k_copy, DEV const u32 *a, DEV u32 *b) { HEAD const int n = p.a[0]; for (int i = 0, k = G * 256 + T; i < 1 && k < n; i++) b[k] = a[k]; }
// streams += share x (sum of the experts, or the attention's output)
KERN(k_add, DEV u8 *rows, DEV const int *td, DEV const float *inj, DEV const float *y) { HEAD DEV float *h = PIECE(float, rows, td[p.a[0] + G], 0); DEV const float *o = p.a[1] ? y + (size_t)G * 2048 : h + 8192; for (int s = 0; s < 4; s++) { const float f = inj[(size_t)G * 4 + s]; for (int k = T; k < 2048; k += 128) h[s * 2048 + k] += f * o[k]; } }
// gate, first half: every stream at the same loudness, and how much of the result each stream will get
KERN(k_gin, DEV const u8 *rows, DEV const int *td, DEV const float *w1, DEV const half *iw, DEV float *nm, DEV float *ij) {
    HEAD LOCAL float A[4][128]; LOCAL float R[4]; DEV const float *h = PIECE(const float, rows, td[p.a[0] + G], 0); DEV float *o = nm + (size_t)G * 8192;
    for (int s = 0; s < 4; s++) { float a = 0; for (int k = T; k < 2048; k += 128) { const float x = h[s * 2048 + k]; a += x * x; } A[s][T] = a; } BAR
    if (T < 4) { float a = 0; for (int k = 0; k < 128; k++) a += A[T][k]; R[T] = 1.f / sqrt(a / 2048.f + 1e-6f); } BAR
    float d[4]; for (int q = 0; q < 4; q++) d[q] = 0; for (int s = 0; s < 4; s++) for (int k = T; k < 2048; k += 128) { const int i = s * 2048 + k; const float x = h[i] * R[s] * w1[i]; o[i] = x; if (p.a[1]) for (int q = 0; q < 4; q++) d[q] += x * float(iw[q * 8192 + i]); }
    if (p.a[1]) { for (int q = 0; q < 4; q++) A[q][T] = d[q]; BAR if (T < 4) { float a = 0; for (int k = 0; k < 128; k++) a += A[T][k]; ij[(size_t)G * 4 + T] = 2.f * sig(a / 4.f); } }
}
// signs and Hadamard transform of a row of N numbers (scaled by 1 / sqrt(N)). a: N, row length in, threads, before it: 1 silu(x / 4), 2 silu(first half) x second half
#ifdef __METAL_VERSION__
// 32 numbers per thread (fewer below 1,024): five steps inside the thread, five between the 32 threads of a SIMD group, and only the last ones through the memory of the group
#define ALL _Pragma("clang loop unroll(full)")
template <int J, int K> static inline void rot_(DEV const float *in, DEV const float *sg, DEV half *o, LOCAL float *b, constant Par &p, int L, int S) {
    const int N = J * K * 32, M = K * 32, md = p.a[3], t = S * 32 + L; const float sc = p.f[0]; float v[J];
    ALL for (int j = 0; j < J; j++) { const int k = j * M + t; float a = in[k]; if (md == 1) a = silu(a * .25f); else if (md == 2) a = silu(a) * in[N + k]; v[j] = a * sg[k] * sc; }
    ALL for (int h = 1; h < J; h <<= 1) ALL for (int j = 0; j < J; j++) if (!(j & h)) { const float x = v[j], y = v[j + h]; v[j] = x + y; v[j + h] = x - y; }
    ALL for (int h = 1; h < 32; h <<= 1) { const float f = L & h ? -1.f : 1.f; ALL for (int j = 0; j < J; j++) v[j] = f * v[j] + simd_shuffle_xor(v[j], ushort(h)); }
    if (K == 1) { ALL for (int j = 0; j < J; j++) o[j * M + t] = half(v[j]); return; }
    ALL for (int j = 0; j < J; j++) b[j * M + t] = v[j]; BAR
    ALL for (int i = 0; i < J / K; i++) { const int j = S * (J / K) + i; float u[K]; ALL for (int q = 0; q < K; q++) u[q] = b[j * M + q * 32 + L]; ALL for (int h = 1; h < K; h <<= 1) ALL for (int q = 0; q < K; q++) if (!(q & h)) { const float x = u[q], y = u[q + h]; u[q] = x + y; u[q + h] = x - y; } ALL for (int q = 0; q < K; q++) o[j * M + q * 32 + L] = half(u[q]); }
}
KERN(k_rot, DEV const float *x, DEV const float *sg, DEV half *y, uint L_ [[thread_index_in_simdgroup]], uint S_ [[simdgroup_index_in_threadgroup]]) {
    LOCAL float b[8192]; const int N = p.a[0]; DEV const float *in = x + (size_t)G_ * p.a[1]; DEV half *o = y + (size_t)G_ * N;
    if (N == 8192) rot_<32, 8>(in, sg, o, b, p, L_, S_); else if (N == 4096) rot_<32, 4>(in, sg, o, b, p, L_, S_); else if (N == 2048) rot_<32, 2>(in, sg, o, b, p, L_, S_); else if (N == 512) rot_<16, 1>(in, sg, o, b, p, L_, S_); else rot_<8, 1>(in, sg, o, b, p, L_, S_);
}
#else
KERN(k_rot, DEV const float *x, DEV const float *sg, DEV half *y) {
    HEAD LOCAL float b[8192]; const int N = p.a[0], M = p.a[2], md = p.a[3]; DEV const float *in = x + (size_t)G * p.a[1]; const float sc = p.f[0];
    for (int k = T; k < N; k += M) { float v = in[k]; if (md == 1) v = silu(v * .25f); else if (md == 2) v = silu(v) * in[N + k]; b[k] = v * sg[k] * sc; } BAR
    for (int h = 1; h < N;) { const int r = N / h >= 16 ? 16 : N / h;
        for (int j = T; j < N / r; j += M) { const int at = j / h * h * r + j % h; float v[16];
            if (r == 16) { for (int i = 0; i < 16; i++) v[i] = b[at + i * h]; fw(v, 1, 16); fw(v, 2, 16); fw(v, 4, 16); fw(v, 8, 16); for (int i = 0; i < 16; i++) b[at + i * h] = v[i]; }
            else if (r == 8) { for (int i = 0; i < 8; i++) v[i] = b[at + i * h]; fw(v, 1, 8); fw(v, 2, 8); fw(v, 4, 8); for (int i = 0; i < 8; i++) b[at + i * h] = v[i]; }
            else { const float a = b[at], c = b[at + h]; b[at] = a + c; b[at + h] = a - c; } } BAR h *= r; }
    for (int k = T; k < N; k += M) y[(size_t)G * N + k] = half(b[k]);
}
#endif
// gate, second half: the four streams mixed into one input
KERN(k_gout, DEV const float *u, DEV const float *nm, DEV float *x, DEV half *xh) { HEAD const size_t o = (size_t)G * 8192; for (int k = T; k < 2048; k += 128) { float t = 0; for (int s = 0; s < 4; s++) t += sig(u[o + s * 2048 + k]) * nm[o + s * 2048 + k]; t *= .25f; x[(size_t)G * 2048 + k] = t; xh[(size_t)G * 2048 + k] = half(t); } }
// packed weights -> half precision. Every thread: 16 rows x 4 columns
#ifdef __METAL_VERSION__                        // the order of the core in RAM on ARM processors, see kernels/matrix_arm.h
KERN(k_unq, DEV const u8 *c, DEV const u8 *lut, DEV const float *sc, DEV half *w) {
    HEAD const int R = p.a[0], C = p.a[1], S = p.a[2], b = p.a[3], nv = C / S / 4, id = G * 64 + T, i = id / nv, v = id % nv, s = i / (R / 16), r = i % (R / 16), u = v & 1; DEV const u8 *q = c + ((size_t)i * nv + v - u) * 8 * b;
    for (int l = 0; l < 16; l++) { const float f = sc[r * 16 + l] * p.f[0]; DEV half *o = w + (size_t)(r * 16 + l) * C + s * (C / S) + v * 4; for (int k = 0; k < 4; k++) { const int n = l * 4 + k, j = n & 15, t = n >> 4; u32 x;
        if (b <= 3) { x = (q[16 * u + j] >> (2 * t)) & 3; if (b == 3) x |= ((q[32 + j] >> (4 * u + t)) & 1) << 2; } else { x = (q[32 * u + 16 * (t >> 1) + j] >> (4 * (t & 1))) & 15; if (b == 5) x |= ((q[64 + j] >> (4 * u + t)) & 1) << 4; if (b == 6) x |= ((q[64 + 16 * u + j] >> (2 * t)) & 3) << 4; }
        o[k] = half((int(lut[x]) - 128) * f); } }
}
#else
KERN(k_unq, DEV const u8 *c, DEV const u8 *lut, DEV const float *sc, DEV half *w) {
    HEAD const int R = p.a[0], C = p.a[1], S = p.a[2], b = p.a[3], nv = C / S / 4, id = G * 64 + T, i = id / nv, v = id % nv, s = i / (R / 16), r = i % (R / 16); DEV const u32 *q = (DEV const u32 *)(c + ((size_t)i * nv + v) * 8 * b); const u32 ms = (1u << b) - 1;
    for (int l = 0; l < 16; l++) { const float f = sc[r * 16 + l] * p.f[0]; DEV half *o = w + (size_t)(r * 16 + l) * C + s * (C / S) + v * 4; for (int k = 0; k < 4; k++) { const int at = (l * 4 + k) * b, d = at >> 5, h = at & 31; u32 x = q[d] >> h; if (h + b > 32) x |= q[d + 1] << (32 - h); o[k] = half((int(lut[x & ms]) - 128) * f); } }
}
#endif
KERN(k_un8, DEV const u8 *c, DEV const float *sc, DEV const float *z, DEV half *w) {
    HEAD const int C = p.a[1], id = G * 64 + T, nv = C / 4, r = id / nv, v = id % nv, g = v / 32; DEV const u8 *q = c + (size_t)id * 64; for (int l = 0; l < 16; l++) { const size_t j = (size_t)r * (C / 8) + g * 16 + l; const float f = sc[j], o = z[j]; for (int k = 0; k < 4; k++) w[(size_t)(r * 16 + l) * C + v * 4 + k] = half((float(q[l * 4 + k]) - o) * f); } }
// an expert: scales and bit planes, spread over pieces of 49,152 bytes. tb: the 41 pieces of every expert, lv: its parts
KERN(k_une, DEV const u8 *pool, DEV const int *tb, DEV const int *lv, DEV const u8 *lut, DEV const float *un, DEV half *w) {
    HEAD const int e = G / 768, v0 = G % 768 * 64 + T, L = lv[e], dn = v0 >= 32768, v = dn ? v0 - 32768 : v0, nv = dn ? 128 : 512, C = nv * 4, r = v / nv, u = v % nv, g = u / 32; DEV const int *t = tb + e * 41; DEV const half *sc = PIECE(const half, pool, t[0], 0) + (dn ? 16384 : 0) + r * (C / 8) + g * 16; DEV half *o = w + (size_t)e * 3145728 + (dn ? 2097152 : 0) + (size_t)r * 16 * C + u * 4; DEV const u8 *lt = lut + e * 128 + dn * 64; const float f = un[e * 2 + dn];
    u32 a[5], b[5]; for (int i = 0; i < 5; i++) { a[i] = b[i] = 0; if (i <= L) { DEV const u32 *q = PIECE(const u32, pool, t[1 + i * 8 + v0 / 6144], (size_t)(v0 % 6144) * 8); a[i] = q[0]; b[i] = q[1]; } }
    for (int l = 0; l < 16; l++) { const float s = float(sc[l]) * f; for (int k = 0; k < 4; k++) { const int j = l * 4 + k; u32 q = 0; for (int i = 0; i < 5; i++) q |= (((j < 32 ? a[i] : b[i]) >> (j & 31)) & 1u) << i; o[(size_t)l * C + k] = half((int(lt[q]) - 128) * s); } }
}
// layer with the n-gram rows
KERN(k_ng1, DEV u8 *rows, DEV const int *td, DEV const float *a, DEV const float *b, DEV const float *nk, DEV const float *nq, DEV const float *nc, DEV float *r) {
    HEAD LOCAL float A[3][64]; LOCAL float R[3]; const int m = G / 4, s = G % 4, o = s * 2048; DEV float *h = PIECE(float, rows, td[p.a[0] + m], 0) + o; DEV const float *x = a + (size_t)m * 8192 + o, *y = b + (size_t)m * 2048; DEV float *z = r + (size_t)m * 8192 + o; float u = 0, v = 0, d = 0, e = 0;
    for (int k = T; k < 2048; k += 64) { u += x[k] * x[k]; v += h[k] * h[k]; d += x[k] * nk[o + k] * h[k] * nq[o + k]; e += y[k] * y[k]; } A[0][T] = u; A[1][T] = v; A[2][T] = d; BAR
    if (T < 3) { float t = 0; for (int k = 0; k < 64; k++) t += A[T][k]; R[T] = t; } BAR float g = R[2] / sqrt(R[0] / 2048.f + 1e-6f) / sqrt(R[1] / 2048.f + 1e-6f) / sqrt(2048.f); const float q = sqrt(max(fabs(g), 1e-6f)); g = sig(g < 0 ? -q : q); A[0][T] = e; BAR if (T == 0) { float t = 0; for (int k = 0; k < 64; k++) t += A[0][k]; R[0] = 1.f / sqrt(t * g * g / 2048.f + 1e-6f); } BAR
    for (int k = T; k < 2048; k += 64) { const float w = g * y[k]; h[k] += w; z[k] = w * R[0] * nc[o + k]; }
}
KERN(k_ng2, DEV u8 *rows, DEV const int *td, DEV const float *pw, DEV const float *r) { HEAD DEV float *h = PIECE(float, rows, td[p.a[0] + G], 0); for (int k = T; k < 8192; k += 128) { float s = 0; for (int j = 0; j < 4; j++) s += pw[j * 8192 + k] * r[(size_t)(G + j * 3) * 8192 + k]; h[k] += silu(s); } }
// gated delta attention: convolution over 4 tokens and unit length; how strongly each head forgets and writes; the recurrence; the output
#ifdef __METAL_VERSION__
KERN(k_conv, DEV const float4 *cw, DEV const float4 *r, DEV float4 *o, uint L_ [[thread_index_in_simdgroup]], uint S_ [[simdgroup_index_in_threadgroup]]) {      // a SIMD group reads 128 numbers that lie next to each other
    DEV const float4 *x = r + (size_t)G_ * 2048; DEV float4 *y = o + (size_t)G_ * 2048; for (int i = 0; i < 8; i++) { const int h = S_ * 8 + i, a = h * 32 + L_; float4 s = 0; for (int j = 0; j < 4; j++) s += cw[j * 2048 + a] * x[j * 2048 + a]; s = s / (1.f + exp(-s)); if (h < 32) { float t = 1.f / sqrt(simd_sum(dot(s, s)) + 1e-6f); if (h < 16) t /= sqrt(128.f); s *= t; } y[a] = s; } }
#else
KERN(k_conv, DEV const float *cw, DEV const float *r, DEV float *o) { HEAD const int a = T * 128; DEV float *y = o + (size_t)G * 8192 + a; float t = 0; for (int k = 0; k < 128; k++) { float s = 0; for (int j = 0; j < 4; j++) s += cw[j * 8192 + a + k] * r[(size_t)(G + j) * 8192 + a + k]; s = silu(s); y[k] = s; t += s * s; } if (T < 32) { t = 1.f / sqrt(t + 1e-6f); if (T < 16) t /= sqrt(128.f); for (int k = 0; k < 128; k++) y[k] *= t; } }
#endif
KERN(k_qk, DEV const float *c, DEV float *qk) { HEAD DEV const float *q = c + (size_t)G * 8192 + T * 128, *k = q + 2048; float t = 0; for (int i = 0; i < 128; i++) t += q[i] * k[i]; qk[(size_t)G * 16 + T] = t; }
KERN(k_decay, DEV const float *y, DEV const float *Al, DEV const float *dt, DEV float *de, DEV float *be) { HEAD const size_t o = (size_t)G * 32 + T; const float x = y[(size_t)G * 64 + T] + dt[T]; de[o] = exp(-Al[T] * (x > 20.f ? x : log(1.f + exp(x)))); be[o] = sig(y[(size_t)G * 64 + 32 + T]); }
#ifndef __METAL_VERSION__
KERN(k_delta, half *S, const float *c, const float *qk, const float *de, const float *be, float *o) {      // every thread keeps its column of the state in registers
    HEAD float s[128]; const int h = G / 2, b = G % 2 * 64 + T, n = p.a[0]; half *B = S + (size_t)h * 16384 + b; float g = 1, x = 0;
    #pragma unroll
    for (int r = 0; r < 128; r++) s[r] = float(B[r * 128]);
    LOCAL float Q[17][128], K[17][128], D[16], E[16], W[16]; if (T < 64) { K[16][T] = 0; K[16][T + 64] = 0; } int at = 16;      // 16 tokens ahead: waiting for the card's memory costs more than the arithmetic
    for (int m0 = 0; m0 < n; m0 += 16) { const int nn = min(16, n - m0); const float *q0 = c + (size_t)m0 * 8192 + h / 2 * 128; float v[16]; BAR
        if (m0) { K[16][T] = K[15][T]; K[16][T + 64] = K[15][T + 64]; } BAR
        for (int i = T; i < nn * 128; i += 64) { Q[i / 128][i % 128] = q0[(size_t)(i / 128) * 8192 + i % 128]; K[i / 128][i % 128] = q0[(size_t)(i / 128) * 8192 + 2048 + i % 128]; } for (int i = 0; i < nn; i++) v[i] = c[(size_t)(m0 + i) * 8192 + 4096 + h * 128 + b]; if (T < nn) { D[T] = de[(m0 + T) * 32 + h]; E[T] = be[(m0 + T) * 32 + h]; W[T] = qk[(m0 + T) * 16 + h / 2]; } BAR at = 16;
        for (int i = 0; i < nn; i++) { float a = 0, z = 0;
            #pragma unroll
            for (int r = 0; r < 128; r++) { s[r] = g * s[r] + K[at][r] * x; a += s[r] * K[i][r]; z += s[r] * Q[i][r]; }
            g = D[i]; x = (v[i] - g * a) * E[i]; o[(size_t)(m0 + i) * 4096 + h * 128 + b] = g * z + W[i] * x; at = i; } }
    #pragma unroll
    for (int r = 0; r < 128; r++) B[r * 128] = half(g * s[r] + K[at][r] * x);
}
#else
KERN(k_delta, DEV half *S, DEV const float *c, DEV const float *qk, DEV const float *de, DEV const float *be, DEV float *o) {      // blocks of 16 tokens: the stored state is read once per block, and what the tokens of the block change is added from a table of their products
    HEAD LOCAL half4 K4[128][8]; LOCAL half (&K)[128][32] = *(LOCAL half (*)[128][32])&K4; LOCAL float M[32][16]; const int h = G, n = p.a[0]; DEV half *B = S + (size_t)h * 16384 + T;
    for (int m0 = 0; m0 < n; m0 += 16) { const int nn = min(16, n - m0); DEV const float *q0 = c + (size_t)m0 * 8192 + h / 2 * 128 + T; BAR for (int i = 0; i < 16; i++) { K[T][i] = i < nn ? half(q0[(size_t)i * 8192 + 2048]) : half(0); K[T][16 + i] = i < nn ? half(q0[(size_t)i * 8192]) : half(0); } BAR
        { const int i = T / 4, j = T % 4; float4 s = 0; for (int r = 0; r < 128; r++) s += float(K[r][i]) * float4(K4[r][j]); for (int k = 0; k < 4; k++) M[i][j * 4 + k] = s[k]; } float a[32], d[16], g[16]; { float4 u[8]; ALL for (int i = 0; i < 8; i++) u[i] = 0; for (int r = 0; r < 128; r += 2) { const float s = B[r * 128], z = B[r * 128 + 128]; ALL for (int i = 0; i < 8; i++) u[i] += s * float4(K4[r][i]) + z * float4(K4[r + 1][i]); } ALL for (int i = 0; i < 32; i++) a[i] = u[i / 4][i % 4]; } BAR
        for (int i = 0; i < 16; i++) { d[i] = 0; g[i] = 1; } for (int i = 0; i < nn; i++) { float C = 1, u = 0, z = 0; for (int j = i - 1; j >= 0; j--) { const float w = C * d[j]; u += w * M[i][j]; z += w * M[16 + i][j]; C *= g[j]; } u += C * a[i]; z += C * a[16 + i]; const int m = m0 + i; const float f = de[m * 32 + h], x = (c[(size_t)m * 8192 + 4096 + h * 128 + T] - f * u) * be[m * 32 + h]; g[i] = f; d[i] = x; o[(size_t)m * 4096 + h * 128 + T] = f * z + qk[m * 16 + h / 2] * x; }
        float C = 1; for (int i = 15; i >= 0; i--) { d[i] *= C; C *= g[i]; } const float4 e[4] = {float4(d[0], d[1], d[2], d[3]), float4(d[4], d[5], d[6], d[7]), float4(d[8], d[9], d[10], d[11]), float4(d[12], d[13], d[14], d[15])}; for (int r = 0; r < 128; r++) { float s = C * float(B[r * 128]); ALL for (int i = 0; i < 4; i++) s += dot(float4(K4[r][i]), e[i]); B[r * 128] = half(s); } }
}
#endif
KERN(k_dout, DEV const float *ms, DEV const float *nw, DEV const float *z, DEV float *o) { HEAD const size_t at = (size_t)G * 4096 + T * 128; float t = 0; for (int k = 0; k < 128; k++) t += ms[at + k] * ms[at + k]; t = 1.f / sqrt(t / 128.f + 1e-6f); for (int k = 0; k < 128; k++) o[at + k] = ms[at + k] * t * nw[k] * sig(z[at + k]); }
// full attention: keys and values, queries, index of long texts, weights, output
KERN(k_keys, DEV const float *y, DEV const float *kn, DEV const float *inv, DEV half *K, DEV half *V) { HEAD DEV const float *a = y + (size_t)G * 1024 + T * 256; const size_t o = ((size_t)T * p.a[1] + G) * 256; float k[64], t = 0; for (int i = 0; i < 256; i++) t += a[i] * a[i]; t = 1.f / sqrt(t / 256.f + 1e-6f); for (int i = 0; i < 64; i++) k[i] = a[i] * t * kn[i]; rope(k, inv, p.a[0] + G); for (int i = 0; i < 256; i++) { K[o + i] = half(i < 64 ? k[i] : a[i] * t * kn[i]); V[o + i] = half(a[512 + i]); } }
KERN(k_query, DEV const float *y, DEV const float *qn, DEV const float *inv, DEV half *Q) { HEAD const int D = p.a[1]; DEV const float *a = y + (size_t)G * p.a[2] + T * p.a[3]; DEV half *o = Q + (p.a[4] ? (size_t)T * p.a[4] + G : (size_t)G * 4 + T) * D; float k[64], t = 0; for (int i = 0; i < D; i++) t += a[i] * a[i]; t = 1.f / sqrt(t / D + 1e-6f); for (int i = 0; i < 64; i++) k[i] = a[i] * t * qn[i]; rope(k, inv, p.a[0] + G); for (int i = 0; i < D; i++) o[i] = half(i < 64 ? k[i] : a[i] * t * qn[i]); }
KERN(k_group, DEV const float *y, DEV const float *w, DEV const float *inv, DEV half *I) { HEAD const int m = G * 32 + T, at = p.a[0] + m; if (m < p.a[1] && at % 4 == 3) { float k[128], t = 0; for (int i = 0; i < 128; i++) { k[i] = 0; for (int j = 0; j < 4; j++) k[i] += y[(size_t)(m + j) * 640 + 512 + i] / 4; t += k[i] * k[i]; } t = 1.f / sqrt(t / 128.f + 1e-6f); for (int i = 0; i < 128; i++) k[i] *= t * w[i]; rope(k, inv, at - 3); for (int i = 0; i < 128; i++) I[(size_t)(at / 4 - p.a[0] / 4) * 128 + i] = half(k[i]); } }
// The KV cache lies in pieces of the memory of the experts, see qwen4.h. KVP: positions per piece, full-attention layers with a cache, this layer, 1 for NVFP4 (otherwise half precision)
// NVFP4: 4 bits per number (0, .5, 1, 1.5, 2, 3, 4, 6 and a sign), 16 of them share one scale of 8 bits (5 for the power of two, 3 for the digits after the point)
#define KVP(i) const int SP = p.a[i], NF = p.a[i + 1], fi = p.a[i + 2], Q4 = p.a[i + 3], KB = Q4 ? 144 : 512, IB = Q4 ? 72 : 256;
#define KVB(s, g) (pool + (size_t)kt[(s) * 2 * NF + fi * 2 + (g)] * 49152)
FN float scale8(u32 b) { return BITF((b << 20) + (107u << 23)); }
FN void put(DEV const half *x, int n, DEV u8 *o, int Q4) {
    if (!Q4) { for (int i = 0; i < n; i++) ((DEV half *)o)[i] = x[i]; return; }
    for (int i = 0; i < n / 16; i++) { float m = 0; for (int k = 0; k < 16; k++) m = max(m, fabs(float(x[i * 16 + k]))); const int b = clamp((int)((FBIT(m / 6.f) + (1u << 19)) >> 20) - (107 << 3), 0, 255); const float r = 1.f / scale8(b);
        for (int k = 0; k < 8; k++) { int c[2]; for (int j = 0; j < 2; j++) { const float v = x[i * 16 + k * 2 + j], a = fabs(v) * r; c[j] = (a >= .25f) + (a >= .75f) + (a >= 1.25f) + (a >= 1.75f) + (a >= 2.5f) + (a >= 3.5f) + (a >= 5.f) + (v < 0 ? 8 : 0); } o[i * 8 + k] = c[0] | c[1] << 4; } o[n / 2 + i] = b; } }
FN void open(DEV const u8 *b, int n, DEV half *y, int Q4) {
    if (!Q4) { for (int i = 0; i < n; i++) y[i] = ((DEV const half *)b)[i]; return; }
    for (int i = 0; i < n; i++) { const u32 c = b[i / 2] >> (i % 2 * 4), v = (0xc8643210u >> ((c & 7u) * 4)) & 15u; const float x = v * .5f * scale8(b[n / 2 + i / 16]); y[i] = half(c & 8u ? -x : x); } }
// new keys, values and index keys -> pieces. Two threads per token, one for each half of the heads
KERN(k_pack, DEV const half *K, DEV const half *V, DEV const half *I, DEV u8 *pool, DEV const int *kt) { HEAD const int P = p.a[0] + G, n = p.a[1]; KVP(2) DEV u8 *b = KVB(P / SP, T); put(K + ((size_t)T * n + G) * 256, 256, b + P % SP * KB, Q4); put(V + ((size_t)T * n + G) * 256, 256, b + (SP + P % SP) * KB, Q4); if (T == 0 && P % 4 == 3) put(I + (size_t)(P / 4 - p.a[0] / 4) * 128, 128, b + 2 * SP * KB + P % SP / 4 * IB, Q4); }
// pieces -> keys and values in half precision, for texts so short that every token reads everything
KERN(k_open, DEV const u8 *pool, DEV const int *kt, DEV half *K, DEV half *V) { HEAD const int n = p.a[1]; KVP(2) DEV const u8 *b = KVB(G / SP, T); open(b + G % SP * KB, 256, K + ((size_t)T * n + G) * 256, Q4); open(b + (SP + G % SP) * KB, 256, V + ((size_t)T * n + G) * 256, Q4); }
#ifdef __METAL_VERSION__
FN float4 fp4(u32 c) { const uint4 n = uint4(c) >> uint4(0, 4, 8, 12); const float4 v = float4((uint4(0xc8643210u) >> ((n & 7u) << 2)) & 15u) * .5f; return select(v, -v, (n & 8u) != 0u); }
FN float4 some(DEV const u8 *b, int i, int n, int Q4) { return Q4 ? fp4(((DEV const ushort *)b)[i]) * scale8(b[n / 2 + i / 4]) : float4(((DEV const half4 *)b)[i]); }      // numbers 4 i to 4 i + 3 of n
#define SIMD uint L_ [[thread_index_in_simdgroup]], uint S_ [[simdgroup_index_in_threadgroup]]
// how much 8 tokens like 4 groups of 4 positions: one SIMD group per group of positions
KERN(k_rank, DEV const half *q, DEV const u8 *pool, DEV const int *kt, DEV float *s, SIMD) {
    const int W = p.a[0], m = p.a[1], nb = (W + 3) / 4, i = G_ % nb * 4 + S_, t0 = G_ / nb * 8, L = L_; KVP(2) if (i >= W) return; const int sg = SP / 4; const float4 k = some(KVB(i / sg, 0) + 2 * SP * KB + i % sg * IB, L, 128, Q4);
    for (int t = t0; t < min(m, t0 + 8); t++) { float4 d; ALL for (int h = 0; h < 4; h++) d[h] = dot(float4(((DEV const half4 *)(q + ((size_t)t * 4 + h) * 128))[L]), k); d = max(simd_sum(d), 0.f); if (L == 0) s[(size_t)t * W + i] = d.x + d.y + d.z + d.w; }
}
// the 512 groups that a token likes most: their limit is found by halving the range of the numbers. o: how many, then piece x 256 + place. 256 threads per token
KERN(k_pick, DEV const float *s, DEV int *o, SIMD) {
    LOCAL atomic_uint c; const int g = (p.a[0] + G_ + 1) / 4, W = p.a[1], sg = p.a[3] / 4, T = T_; DEV int *l = o + ((size_t)p.a[2] + G_) * 513; if (T == 0) l[0] = min(g, 512); if (g <= 512) { for (int j = T; j < g; j += 256) l[1 + j] = j / sg << 8 | j % sg; return; }
    DEV const float *v = s + (size_t)G_ * W; u32 lo = 0, hi = 0x7f800000u; for (int i = 0; i < 31 && hi - lo > 1; i++) { const u32 md = lo + (hi - lo) / 2; const float f = BITF(md); if (T == 0) atomic_store_explicit(&c, 0, memory_order_relaxed); BAR u32 a = 0; for (int j = T; j < g; j += 256) a += v[j] >= f; a = simd_sum(a); if (L_ == 0) atomic_fetch_add_explicit(&c, a, memory_order_relaxed); BAR a = atomic_load_explicit(&c, memory_order_relaxed); BAR if (a >= 512) lo = md; else hi = md; if (a == 512) break; }
    const float f = BITF(lo); if (T == 0) atomic_store_explicit(&c, 0, memory_order_relaxed); BAR for (int e = 0; e < 2; e++) { for (int j = T; j < g; j += 256) if (e ? v[j] == f : v[j] > f) { const u32 a = atomic_fetch_add_explicit(&c, 1, memory_order_relaxed); if (a < 512) l[1 + a] = j / sg << 8 | j % sg; } BAR }
}
// two heads of a token read the chosen positions and the last ones that are not in a full group yet. The sum of the values is kept with the largest score so far taken out of all scores
KERN(k_read, DEV const half *Q, DEV const u8 *pool, DEV const int *kt, DEV const int *o, DEV float *O, SIMD, uint N_ [[simdgroups_per_threadgroup]]) {
    const int n = p.a[1], t = G_ % n, h0 = G_ / n * 2, g = h0 / 8, at = p.a[0] + t, L = L_; KVP(2) DEV const int *l = o + (size_t)t * 513; const int ng = l[0] * 4, b0 = (at + 1) / 4 * 4, P = ng + at + 1 - b0; float4 q[2][2], a[2][2]; float2 m = -INFINITY, z = 0;
    ALL for (int h = 0; h < 2; h++) { DEV const half4 *x = (DEV const half4 *)(Q + ((size_t)(h0 + h) * n + t) * 256) + L; q[h][0] = float4(x[0]) / 16.f; q[h][1] = float4(x[32]) / 16.f; a[h][0] = a[h][1] = 0; }
    for (int j = S_; j < P; j += N_) { int s, e; if (j < ng) { const int x = l[1 + j / 4]; s = x >> 8; e = (x & 255) * 4 + j % 4; } else { const int i = b0 + j - ng; s = i / SP; e = i % SP; } DEV const u8 *b = KVB(s, g) + e * KB; const float4 k0 = some(b, L, 256, Q4), k1 = some(b, L + 32, 256, Q4);
        const float2 r = simd_sum(float2(dot(q[0][0], k0) + dot(q[0][1], k1), dot(q[1][0], k0) + dot(q[1][1], k1))), w = max(m, r), f = exp(m - w), u = exp(r - w); b += SP * KB; const float4 v0 = some(b, L, 256, Q4), v1 = some(b, L + 32, 256, Q4); ALL for (int h = 0; h < 2; h++) { a[h][0] = a[h][0] * f[h] + v0 * u[h]; a[h][1] = a[h][1] * f[h] + v1 * u[h]; } z = z * f + u; m = w; }
    LOCAL float2 M[16], Z[16]; LOCAL float4 C[16][32]; if (L == 0) { M[S_] = m; Z[S_] = z; } BAR float2 w = -INFINITY, y = 0; for (u32 i = 0; i < N_; i++) w = max(w, M[i]); for (u32 i = 0; i < N_; i++) y += Z[i] * exp(M[i] - w); const float2 f = exp(m - w);
    ALL for (int h = 0; h < 2; h++) ALL for (int c = 0; c < 2; c++) { C[S_][L] = a[h][c] * f[h]; BAR if (S_ == 0) { float4 r = 0; for (u32 i = 0; i < N_; i++) r += C[i][L]; ((DEV float4 *)(O + ((size_t)(h0 + h) * n + t) * 256))[c * 32 + L] = r / y[h]; } BAR }
}
#endif
KERN(k_soft, DEV const float *sc, DEV half *o) {
    HEAD LOCAL float A[128]; LOCAL float R[2]; const int n = p.a[0], W = p.a[1], at = p.a[2] + G % n; DEV const float *x = sc + (size_t)G * W; DEV half *y = o + (size_t)G * W; float a = -1e30f;
    for (int j = T; j <= at; j += 128) a = max(a, x[j]); A[T] = a; BAR if (T == 0) { for (int k = 1; k < 128; k++) a = max(a, A[k]); R[0] = a; } BAR a = 0; for (int j = T; j <= at; j += 128) a += exp(x[j] - R[0]); A[T] = a; BAR if (T == 0) { a = 0; for (int k = 0; k < 128; k++) a += A[k]; R[1] = 1.f / a; } BAR
    for (int j = T; j < W; j += 128) y[j] = half(j <= at ? exp(x[j] - R[0]) * R[1] : 0.f);
}
KERN(k_aout, DEV const float *a, DEV const float *yq, DEV float *o) { HEAD const int n = p.a[0], m = G % n + p.a[2], h = G / n + p.a[1]; for (int k = T; k < 256; k += 64) o[(size_t)m * 4096 + h * 256 + k] = a[(size_t)G * 256 + k] * sig(yq[(size_t)m * 8192 + h * 512 + 256 + k]); }
// experts: first the expert that all tokens use, then those the router picked
KERN(k_mo, DEV const float *x, DEV const float *sg, DEV const float *y, DEV u8 *rows, DEV const int *td) { HEAD LOCAL float A[128]; LOCAL float R[1]; float a = 0; for (int k = T; k < 2048; k += 128) a += x[(size_t)G * 2048 + k] * sg[k]; A[T] = a; BAR if (T == 0) { a = 0; for (int k = 0; k < 128; k++) a += A[k]; R[0] = sig(a); } BAR DEV float *o = PIECE(float, rows, td[p.a[0] + G], 32768); for (int k = T; k < 2048; k += 128) o[k] = R[0] * y[(size_t)G * 2048 + k]; }
KERN(k_gather, DEV const half *x, DEV const int *who, DEV half *y) { HEAD DEV const u32 *a = (DEV const u32 *)(x + (size_t)who[G] * 2048); DEV u32 *b = (DEV u32 *)(y + (size_t)G * 2048); for (int k = T; k < 1024; k += 64) b[k] = a[k]; }
KERN(k_adde, DEV const float *y, DEV const int *tk, DEV const int *at, DEV const int *row, DEV const float *w, DEV u8 *rows, DEV const int *td) { HEAD DEV float *o = PIECE(float, rows, td[tk[G]], 32768); for (int k = T; k < 2048; k += 128) { float t = o[k]; for (int j = at[G]; j < at[G + 1]; j++) t += w[j] * y[(size_t)row[j] * 2048 + k]; o[k] = t; } }
#ifdef __METAL_VERSION__
// a job: up to 64 tokens of one expert (always a multiple of 8). Every group unpacks 32 rows of the expert, 128 columns at a time, and each of its two SIMD groups multiplies them with 32 tokens in blocks of 8 x 8; so an expert is read once, and nothing unpacked goes through the memory
KERN(k_xmul, DEV const u8 *pool, DEV const int *tb, DEV const int *lv, DEV const u8 *lut, DEV const float *un, DEV const int *jb, DEV const half *x, DEV float *y, uint S_ [[simdgroup_index_in_threadgroup]]) {
    HEAD LOCAL half4 w[32][32]; LOCAL half lt[32]; const int dn = p.a[0], RB = dn ? 64 : 32, C4 = dn ? 128 : 512, R = dn ? 2048 : 1024, j = G / RB, r = G % RB, e = jb[j * 3], r0 = jb[j * 3 + 1] + (int)S_ * 32, n = (jb[j * 3 + 2] - (int)S_ * 32) / 8, L = lv[e], V = T % 32, l0 = T / 32 * 8; DEV const int *t = tb + e * 41; DEV const half *sc = PIECE(const half, pool, t[0], 0) + (dn ? 16384 : 0) + r * C4 + l0;
    if (T < 32) lt[T] = half((int(lut[e * 128 + dn * 64 + T]) - 128) * un[e * 2 + dn] * p.f[0]); simdgroup_float8x8 s[16]; ALL for (int c = 0; c < 16; c++) s[c] = make_filled_simdgroup_matrix<float, 8>(0.f); const int v1 = (dn ? 32768 : 0) + r * 2 * C4 + V;
    for (int g = 0; g < C4 / 32; g++) { BAR for (int h = 0; h < 2; h++) { const int v0 = v1 + h * C4 + g * 32, q0 = v0 / 6144, o0 = (v0 - q0 * 6144) * 8 + l0 / 2; DEV const half *f = sc + h * (C4 / 2) + g * 16; uint4 u = 0, z = 0; ALL for (int i = 0; i < 5; i++) if (i <= L) { const uint4 a = (uint4(*PIECE(const uint, pool, t[1 + i * 8 + q0], o0)) >> uint4(0, 1, 2, 3)) & 0x11111111u; if (i < 4) u |= a << i; else z = a; }      // u: a number of 4 bits for each of 8 rows, one word per column; z: the fifth bit
            ALL for (int l = 0; l < 8; l++) { const uint4 q = ((u >> (l * 4)) & 15) | (((z >> (l * 4)) & 1) << 4); w[h * 16 + l0 + l][V] = half4(lt[q.x], lt[q.y], lt[q.z], lt[q.w]) * f[l]; } } BAR
        DEV const half *in = x + (size_t)r0 * (C4 * 4) + g * 128; LOCAL const half *m = (LOCAL const half *)w;
        for (int k = 0; k < 128; k += 8) { simdgroup_half8x8 a[4], b; ALL for (int i = 0; i < 4; i++) simdgroup_load(a[i], m + i * 1024 + k, 128, 0, true); ALL for (int c = 0; c < 4; c++) if (c < n) { simdgroup_load(b, in + (size_t)c * (C4 * 32) + k, C4 * 4); ALL for (int i = 0; i < 4; i++) simdgroup_multiply_accumulate(s[c * 4 + i], b, a[i], s[c * 4 + i]); } } }
    ALL for (int c = 0; c < 4; c++) if (c < n) ALL for (int i = 0; i < 4; i++) simdgroup_store(s[c * 4 + i], y + (size_t)(r0 + c * 8) * R + r * 32 + i * 8, R);
}
#endif
