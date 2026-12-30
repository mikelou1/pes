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
// v: 32 numbers of thread L of SIMD group S, already with their signs and scaled
template <int J, int K> static inline void had_(PRIV half *v, DEV half *o, LOCAL half *b, int L, int S) {
    const int M = K * 32, t = S * 32 + L;
    ALL for (int h = 1; h < J; h <<= 1) ALL for (int j = 0; j < J; j++) if (!(j & h)) { const half x = v[j], y = v[j + h]; v[j] = x + y; v[j + h] = x - y; }
    ALL for (int h = 1; h < 32; h <<= 1) { const half f = L & h ? -1.h : 1.h; ALL for (int j = 0; j < J; j++) v[j] = f * v[j] + simd_shuffle_xor(v[j], ushort(h)); }
    ALL for (int j = 0; j < J; j++) b[j * M + t] = v[j]; BAR
    ALL for (int i = 0; i < J / K; i++) { const int j = S * (J / K) + i; half u[K]; ALL for (int q = 0; q < K; q++) u[q] = b[j * M + q * 32 + L]; ALL for (int h = 1; h < K; h <<= 1) ALL for (int q = 0; q < K; q++) if (!(q & h)) { const half x = u[q], y = u[q + h]; u[q] = x + y; u[q + h] = x - y; } ALL for (int q = 0; q < K; q++) o[j * M + q * 32 + L] = u[q]; }
}
template <int K> static inline void rot_(DEV const float *in, DEV const float *sg, DEV half *o, LOCAL half *b, float sc, int L, int S) { half v[32]; ALL for (int j = 0; j < 32; j++) { const int k = j * K * 32 + S * 32 + L; v[j] = half(in[k] * sg[k] * sc); } had_<32, K>(v, o, b, L, S); }
// short rows: 32 threads each and no memory of the group; a[4]: how many rows there are, because a group takes several
template <int J> static inline void small_(DEV const float *in, DEV const float *sg, DEV half *o, constant Par &p, int L) {
    const int N = J * 32, md = p.a[3]; const float sc = p.f[0]; float v[J];
    ALL for (int j = 0; j < J; j++) { const int k = j * 32 + L; float a = in[k]; if (md == 1) a = silu(a * .25f); else if (md == 2) a = silu(a) * in[N + k]; v[j] = a * sg[k] * sc; }
    ALL for (int h = 1; h < J; h <<= 1) ALL for (int j = 0; j < J; j++) if (!(j & h)) { const float x = v[j], y = v[j + h]; v[j] = x + y; v[j + h] = x - y; }
    ALL for (int h = 1; h < 32; h <<= 1) { const float f = L & h ? -1.f : 1.f; ALL for (int j = 0; j < J; j++) v[j] = f * v[j] + simd_shuffle_xor(v[j], ushort(h)); }
    ALL for (int j = 0; j < J; j++) o[j * 32 + L] = half(v[j]);
}
KERN(k_rot, DEV const float *x, DEV const float *sg, DEV half *y, uint L_ [[thread_index_in_simdgroup]], uint S_ [[simdgroup_index_in_threadgroup]], uint NS_ [[simdgroups_per_threadgroup]]) {
    LOCAL half b[4096]; const int N = p.a[0]; if (N >= 2048) { DEV const float *in = x + (size_t)G_ * p.a[1]; DEV half *o = y + (size_t)G_ * N; if (N == 4096) rot_<4>(in, sg, o, b, p.f[0], L_, S_); else rot_<2>(in, sg, o, b, p.f[0], L_, S_); return; }
    const int r = G_ * NS_ + S_; if (r >= p.a[4]) return; if (N == 512) small_<16>(x + (size_t)r * p.a[1], sg, y + (size_t)r * N, p, L_); else small_<8>(x + (size_t)r * p.a[1], sg, y + (size_t)r * N, p, L_);
}
// The first half of a gate in one step, because memory is what limits it: streams += share x o (a[1]: 0 nothing, 1 the sum of the experts, 2 the attention's output), every stream at the same loudness, how much of the result each stream gets, rotation
KERN(k_gate, DEV u8 *rows, DEV const int *td, DEV const float *inj, DEV const float *y, DEV const float *w1, DEV const half *iw, DEV const float *sg, DEV half *nm, DEV float *ij, DEV half *out, uint L_ [[thread_index_in_simdgroup]], uint S_ [[simdgroup_index_in_threadgroup]]) {
    LOCAL half b[8192]; LOCAL float4 A[8], D[8]; const int t = S_ * 32 + L_, md = p.a[1]; DEV float *h = PIECE(float, rows, td[G_], 0); float v[32]; float4 a = 0, d = 0;
    if (md) { DEV const float *o = md == 2 ? y + (size_t)G_ * 2048 : h + 8192; ALL for (int i = 0; i < 8; i++) { const float z = o[i * 256 + t]; ALL for (int s = 0; s < 4; s++) { const int k = (s * 8 + i) * 256 + t; const float x = h[k] + inj[(size_t)G_ * 4 + s] * z; h[k] = x; v[s * 8 + i] = x; a[s] += x * x; } } }
    else ALL for (int j = 0; j < 32; j++) { const float x = h[j * 256 + t]; v[j] = x; a[j / 8] += x * x; }
    a = simd_sum(a); if (L_ == 0) A[S_] = a; BAR a = 0; ALL for (int i = 0; i < 8; i++) a += A[i]; const float4 R = 1.f / sqrt(a / 2048.f + 1e-6f); DEV half *n = nm + (size_t)G_ * 8192; const float sc = p.f[0]; half u[32];
    ALL for (int j = 0; j < 32; j++) { const int k = j * 256 + t; const float x = v[j] * R[j / 8] * w1[k]; n[k] = half(x); d += x * float4(iw[k], iw[8192 + k], iw[16384 + k], iw[24576 + k]); u[j] = half(x * sg[k] * sc); }
    d = simd_sum(d); if (L_ == 0) D[S_] = d; had_<32, 8>(u, out + (size_t)G_ * 8192, b, L_, S_); if (t < 4) { float z = 0; for (int i = 0; i < 8; i++) z += D[i][t]; ij[(size_t)G_ * 4 + t] = 2.f * sig(z / 4.f); }
}
// The second half: the four streams mixed into one input, and its rotation
KERN(k_mix, DEV const float *u, DEV const half *nm, DEV const float *sg, DEV float *x, DEV half *xh, DEV half *out, uint L_ [[thread_index_in_simdgroup]], uint S_ [[simdgroup_index_in_threadgroup]]) {
    LOCAL half b[2048]; const size_t g = (size_t)G_ * 8192, o = (size_t)G_ * 2048; half v[32]; ALL for (int j = 0; j < 32; j++) { const int k = j * 64 + S_ * 32 + L_; float z = 0; ALL for (int s = 0; s < 4; s++) z += sig(u[g + s * 2048 + k]) * float(nm[g + s * 2048 + k]); z *= .25f; x[o + k] = z; xh[o + k] = half(z); v[j] = half(z * sg[k] * p.f[0]); } had_<32, 2>(v, out + o, b, L_, S_);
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
// Blocks of 16 tokens: the stored state is read once per block. What a token changes is added at once to what all later tokens of the block will read, from a table of their products
KERN(k_delta, DEV half *S, DEV const float *c, DEV const float *qk, DEV const float *de, DEV const float *be, DEV float *o) {
    HEAD LOCAL half4 K4[128][8]; LOCAL half (&K)[128][32] = *(LOCAL half (*)[128][32])&K4; LOCAL float4 M4[16][8]; const int h = G, n = p.a[0]; DEV half *B = S + (size_t)h * 16384 + T;
    for (int m0 = 0; m0 < n; m0 += 16) { const int nn = min(16, n - m0); DEV const float *q0 = c + (size_t)m0 * 8192 + h / 2 * 128 + T; BAR for (int i = 0; i < 16; i++) { K[T][i] = i < nn ? half(q0[(size_t)i * 8192 + 2048]) : half(0); K[T][16 + i] = i < nn ? half(q0[(size_t)i * 8192]) : half(0); } BAR
        for (int w = T; w < 128; w += 128) { const int i = w / (8), j = w % (8); float4 s = 0; for (int r = 0; r < 128; r++) s += float(K[r][i]) * float4(K4[r][j]); M4[i][j] = s; } float4 u[8]; ALL for (int i = 0; i < 8; i++) u[i] = 0; for (int r = 0; r < 128; r += 2) { const float s = B[r * 128], z = B[r * 128 + 128]; ALL for (int i = 0; i < 8; i++) u[i] += s * float4(K4[r][i]) + z * float4(K4[r + 1][i]); } BAR
        float4 e[4]; ALL for (int i = 0; i < 4; i++) e[i] = 0; float C = 1; for (int i = 0; i < nn; i++) { const float y = u[i / 4][i % 4], z = u[4 + i / 4][i % 4]; const int m = m0 + i; const float f = de[m * 32 + h], x = (c[(size_t)m * 8192 + 4096 + h * 128 + T] - f * y) * be[m * 32 + h]; o[(size_t)m * 4096 + h * 128 + T] = f * z + qk[m * 16 + h / 2] * x;
            C *= f; ALL for (int j = 0; j < 4; j++) e[j] *= f; e[i / 4][i % 4] = x; ALL for (int j = 0; j < 8; j++) u[j] = u[j] * f + x * M4[i][j]; }
        for (int r = 0; r < 128; r++) { float s = C * float(B[r * 128]); ALL for (int i = 0; i < 4; i++) s += dot(float4(K4[r][i]), e[i]); B[r * 128] = half(s); } }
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
// index keys of groups a[0] .. -> half precision, 128 each
KERN(k_ikey, DEV const u8 *pool, DEV const int *kt, DEV half *o) { const int i = G_ * 128 + T_, g0 = p.a[0], n = p.a[1]; KVP(2) if (i >= n) return; const int sg = SP / 4, e = g0 + i; open(KVB(e / sg, 0) + 2 * SP * KB + e % sg * IB, 128, o + (size_t)i * 128, Q4); }
// how much a token likes a group: the sum of what its 4 heads like, without the negative ones. a: groups in all, first group, groups here, tokens, row length
KERN(k_like, DEV const float *d, DEV float *s) { const int W = p.a[0], g0 = p.a[1], h = p.a[2], m = p.a[3], n = p.a[4], j = G_ * 256 + T_, t = j / h, i = j % h; if (t >= m) return; d += (size_t)t * 4 * n + i; s[(size_t)t * W + g0 + i] = max(d[0], 0.f) + max(d[n], 0.f) + max(d[(size_t)2 * n], 0.f) + max(d[(size_t)3 * n], 0.f); }
// the 512 groups that a token likes most: their limit is found digit by digit (11, 10 and 10 bits of the numbers), counting how often every digit occurs. o: how many, then piece x 256 + place. 256 threads per token
KERN(k_pick, DEV const float *s, DEV int *o, SIMD) {
    LOCAL atomic_uint h[2048]; LOCAL u32 B[8]; LOCAL u32 found[2]; LOCAL atomic_uint c; const int g = (p.a[0] + G_ + 1) / 4, W = p.a[1], sg = p.a[3] / 4, T = T_; DEV int *l = o + ((size_t)p.a[2] + G_) * 513; if (T == 0) l[0] = min(g, 512); if (g <= 512) { for (int j = T; j < g; j += 256) l[1 + j] = j / sg << 8 | j % sg; return; }
    DEV const float *v = s + (size_t)G_ * W; u32 lo = 0, above = 0;
    for (int e = 0; e < 3; e++) { const int sh = 20 - 10 * e, nb = e ? 1024 : 2048, w = nb / 256; for (int k = 0; k < w; k++) atomic_store_explicit(&h[T * w + k], 0, memory_order_relaxed); BAR
        for (int j = T; j < g; j += 256) { const u32 b = FBIT(v[j]); if (e == 0) atomic_fetch_add_explicit(&h[2047 - (b >> 20)], 1, memory_order_relaxed); else if (b >> (sh + 10) == lo) atomic_fetch_add_explicit(&h[1023 - (b >> sh & 1023u)], 1, memory_order_relaxed); } BAR
        u32 a[8], q = 0; for (int k = 0; k < w; k++) q += a[k] = atomic_load_explicit(&h[T * w + k], memory_order_relaxed); u32 z = simd_prefix_exclusive_sum(q); if (L_ == 31) B[S_] = z + q; BAR z += above; for (u32 k = 0; k < S_; k++) z += B[k];
        if (z < 512 && z + q >= 512) for (int k = 0; k < w; k++) { if (z + a[k] >= 512) { found[0] = nb - 1 - (T * w + k); found[1] = z; break; } z += a[k]; } BAR
        lo = e ? lo << 10 | found[0] : found[0]; above = found[1]; BAR }
    const float f = BITF(lo); if (T == 0) atomic_store_explicit(&c, 0, memory_order_relaxed); BAR for (int e = 0; e < 2; e++) { for (int j = T; j < g; j += 256) if (e ? v[j] == f : v[j] > f) { const u32 a = atomic_fetch_add_explicit(&c, 1, memory_order_relaxed); if (a < 512) l[1 + a] = j / sg << 8 | j % sg; } BAR }
}
// The 8 heads that share keys and values read the chosen positions and the last ones that are not in a full group yet, in two steps, so that every position is taken apart only once: first the scores of all positions, then the sum of the values. a[6]: first token, a[7]: tokens
FN half4 raw4(u32 c) { const ushort x = c; return as_type<half4>((ushort4(x << 9, x << 5, x << 1, x >> 3) & 0xe00) | (ushort4(x << 12, x << 8, x << 4, x) & 0x8000)); }      // the 4 bits are those of a half precision number, 2^14 times too small. The factor comes later, in full precision: Metal may swap the factors of a product, and in half precision this one could overflow
#define PLACE const int n = p.a[1], t = p.a[6] + G_ % p.a[7], g = G_ / p.a[7], at = p.a[0] + t, L = L_; KVP(2) DEV const int *l = o + (size_t)t * 513; const int ng = l[0], b0 = (at + 1) / 4 * 4, W = ng + (at + 1 > b0);
#define GROUP int s, e, c = 4; if (j < ng) { const int x = l[1 + j]; s = x >> 8; e = (x & 255) * 4; } else { s = b0 / SP; e = b0 % SP; c = at + 1 - b0; } DEV const u8 *b = KVB(s, g) + e * KB;
KERN(k_score, DEV const half *Q, DEV const u8 *pool, DEV const int *kt, DEV const int *o, DEV float4 *R, SIMD, uint N_ [[simdgroups_per_threadgroup]]) {
    PLACE half4 q[8][2]; ALL for (int h = 0; h < 8; h++) { DEV const half4 *x = (DEV const half4 *)(Q + ((size_t)(g * 8 + h) * n + t) * 256) + L; q[h][0] = x[0] * 16.h; q[h][1] = x[32] * 16.h; } R += (size_t)G_ * 4112;
    for (int j = S_; j < W; j += N_) { GROUP ALL for (int i = 0; i < 4; i++) { float4 r[2]; DEV const u8 *y = b + i * KB; half4 k0, k1; float s0 = Q4 ? 64.f : 1 / 256.f, s1 = s0; if (Q4) { k0 = raw4(((DEV const ushort *)y)[L]); k1 = raw4(((DEV const ushort *)y)[L + 32]); s0 *= scale8(y[128 + L / 4]); s1 *= scale8(y[136 + L / 4]); } else { k0 = ((DEV const half4 *)y)[L]; k1 = ((DEV const half4 *)y)[L + 32]; }
        ALL for (int u = 0; u < 2; u++) { float4 d; ALL for (int h = 0; h < 4; h++) d[h] = float(dot(q[u * 4 + h][0], k0)) * s0 + float(dot(q[u * 4 + h][1], k1)) * s1; r[u] = simd_sum(d); } if (L < 2) R[(j * 4 + i) * 2 + L] = i < c ? r[L] : float4(-INFINITY); } }
}
KERN(k_sum, DEV const u8 *pool, DEV const int *kt, DEV const int *o, DEV float *O, DEV const float4 *R, SIMD, uint N_ [[simdgroups_per_threadgroup]]) {
    PLACE float4 a[8][2]; float4 m[2] = {-INFINITY, -INFINITY}, z[2] = {0, 0}; R += (size_t)G_ * 4112; LOCAL float4 M[16][2]; ALL for (int h = 0; h < 8; h++) a[h][0] = a[h][1] = 0;
    for (int j = T_; j < W * 4; j += N_ * 32) { m[0] = max(m[0], R[j * 2]); m[1] = max(m[1], R[j * 2 + 1]); } m[0] = simd_max(m[0]); m[1] = simd_max(m[1]); if (L == 0) { M[S_][0] = m[0]; M[S_][1] = m[1]; } BAR for (u32 i = 0; i < N_; i++) { m[0] = max(m[0], M[i][0]); m[1] = max(m[1], M[i][1]); }
    for (int j = S_; j < W; j += N_) { GROUP b += SP * KB; ALL for (int i = 0; i < 4; i++) if (i < c) { const float4 r0 = R[(j * 4 + i) * 2] - m[0], r1 = R[(j * 4 + i) * 2 + 1] - m[1], x = max(r0, r1); if (max(max(x.x, x.y), max(x.z, x.w)) < -14.f) continue;      // no head gives this position any weight
        const float4 f[2] = {exp(r0), exp(r1)}; z[0] += f[0]; z[1] += f[1]; DEV const u8 *y = b + i * KB; float4 v0, v1; float s0 = 1, s1 = 1; if (Q4) { v0 = float4(raw4(((DEV const ushort *)y)[L])); v1 = float4(raw4(((DEV const ushort *)y)[L + 32])); s0 = scale8(y[128 + L / 4]) * 16384.f; s1 = scale8(y[136 + L / 4]) * 16384.f; } else { v0 = float4(((DEV const half4 *)y)[L]); v1 = float4(((DEV const half4 *)y)[L + 32]); }
        ALL for (int u = 0; u < 2; u++) { const float4 w0 = f[u] * s0, w1 = f[u] * s1; ALL for (int h = 0; h < 4; h++) { a[u * 4 + h][0] += v0 * w0[h]; a[u * 4 + h][1] += v1 * w1[h]; } } } }
    LOCAL float4 Z[16][2]; LOCAL float4 C[16][32]; if (L == 0) { Z[S_][0] = z[0]; Z[S_][1] = z[1]; } BAR
    ALL for (int u = 0; u < 2; u++) { float4 y = 0; for (u32 i = 0; i < N_; i++) y += Z[i][u]; ALL for (int h = 0; h < 4; h++) ALL for (int c = 0; c < 2; c++) { C[S_][L] = a[u * 4 + h][c]; BAR if (S_ == 0) { float4 r = 0; for (u32 i = 0; i < N_; i++) r += C[i][L]; ((DEV float4 *)(O + ((size_t)(g * 8 + u * 4 + h) * n + t) * 256))[c * 32 + L] = r / y[h]; } BAR } }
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
// a job: up to 64 tokens of one expert (always a multiple of 8). Every SIMD group multiplies 16 rows of an expert with up to N x 8 tokens. A thread unpacks only the weights that it multiplies itself: of 16 columns the 4 that lie in one number, for 2 rows; the 8 x 8 squares take the columns in that order.
// pt: the values of two neighbours at once, for every combination of their bits; P: how many bits a weight has
template <int N, int P> static inline void xm_(DEV const u8 *pool, DEV const int *t, DEV const half *sc, LOCAL const half2 *pt, DEV const half *x, DEV float *y, int v0, int C4, int R, int row, int nt, uint l) {
    const uint q4 = l >> 2, fm = (q4 & 4) + ((l >> 1) & 3), fn = (q4 & 2) * 2 + (l & 1) * 2, w = fn >> 1; const bool odd = fm & 1; const uint sh = fm * 4; simdgroup_float8x8 s[N * 2]; ALL for (int c = 0; c < N * 2; c++) s[c] = make_filled_simdgroup_matrix<float, 8>(0.f);
    const int xs = C4 * 4; DEV const half4 *in = (DEV const half4 *)(x + fn * xs) + (fm >> 1); half2 f = 0;
    for (int g = 0; g < C4 / 4; g++) {
        const int v = v0 + g * 4 + w, q = v / 6144, o = (v - q * 6144) * 8; if ((g & 7) == 0) f = half2(sc[g * 2 + fm], sc[g * 2 + 8 + fm]);       // one factor per row and 128 columns
        uint2 a = 0, b = 0; ALL for (int i = 0; i < P; i++) { const uint2 z = *PIECE(const uint2, pool, t[1 + i * 8 + q], o) >> sh; a |= (z & 3) << (2 * i); b |= ((z >> 2) & 3) << (2 * i); }
        simdgroup_half8x8 A[2][2]; ALL for (int h = 0; h < 2; h++) { reinterpret_cast<thread half2 &>(A[0][h].thread_elements()) = pt[a[h]] * f[h]; reinterpret_cast<thread half2 &>(A[1][h].thread_elements()) = pt[b[h]] * f[h]; }
        ALL for (int c = 0; c < N; c++) { const half4 u = in[(size_t)c * xs * 2 + g * 4], z = in[(size_t)c * xs * 2 + xs / 4 + g * 4]; simdgroup_half8x8 B0, B1; reinterpret_cast<thread half2 &>(B0.thread_elements()) = odd ? half2(u.y, z.y) : half2(u.x, z.x); reinterpret_cast<thread half2 &>(B1.thread_elements()) = odd ? half2(u.w, z.w) : half2(u.z, z.z);
            ALL for (int h = 0; h < 2; h++) { simdgroup_multiply_accumulate(s[c * 2 + h], A[0][h], B0, s[c * 2 + h]); simdgroup_multiply_accumulate(s[c * 2 + h], A[1][h], B1, s[c * 2 + h]); } } }
    ALL for (int c = 0; c < N; c++) if (c < nt) ALL for (int h = 0; h < 2; h++) { const float2 e = reinterpret_cast<thread float2 &>(s[c * 2 + h].thread_elements()); DEV float *o = y + (size_t)(c * 8 + fn) * R + row + h * 8 + fm; o[0] = e.x; o[R] = e.y; }
}
template <int N> static inline void xl_(DEV const u8 *pool, DEV const int *t, DEV const half *sc, LOCAL const half2 *pt, DEV const half *x, DEV float *y, int v0, int C4, int R, int row, int nt, uint l, int L) {
    if (L == 1) xm_<N, 2>(pool, t, sc, pt, x, y, v0, C4, R, row, nt, l); else if (L == 2) xm_<N, 3>(pool, t, sc, pt, x, y, v0, C4, R, row, nt, l); else if (L == 3) xm_<N, 4>(pool, t, sc, pt, x, y, v0, C4, R, row, nt, l); else xm_<N, 5>(pool, t, sc, pt, x, y, v0, C4, R, row, nt, l);
}
KERN(k_xmul, DEV const u8 *pool, DEV const int *tb, DEV const int *lv, DEV const u8 *lut, DEV const float *un, DEV const int *jb, DEV const half *x, DEV float *y, uint S_ [[simdgroup_index_in_threadgroup]], uint L_ [[thread_index_in_simdgroup]], uint NS_ [[simdgroups_per_threadgroup]]) {
    HEAD LOCAL half2 pt[1024]; const int dn = p.a[0], C4 = dn ? 128 : 512, R = dn ? 2048 : 1024, per = R / 16 / (int)NS_, j = G / per, k = (G % per) * NS_ + S_, e = jb[j * 3], r0 = jb[j * 3 + 1], n = jb[j * 3 + 2] / 8, L = lv[e]; DEV const int *t = tb + e * 41; DEV const u8 *lu = lut + e * 128 + dn * 64; const float m = un[e * 2 + dn] * p.f[0];
    const int all = 4 << (2 * L); for (int i = T; i < all; i += NS_ * 32) { int a = 0, b = 0; for (int z = 0; z <= L; z++) { a |= ((i >> (2 * z)) & 1) << z; b |= ((i >> (2 * z + 1)) & 1) << z; } pt[i] = half2(half((int(lu[a]) - 128) * m), half((int(lu[b]) - 128) * m)); } BAR
    DEV const half *sc = PIECE(const half, pool, t[0], 0) + (dn ? 16384 : 0) + k * (C4 / 2); const int v0 = (dn ? 32768 : 0) + k * C4; x += (size_t)r0 * C4 * 4; y += (size_t)r0 * R;
    if (n > 4) xl_<8>(pool, t, sc, pt, x, y, v0, C4, R, k * 16, n, L_, L); else if (n > 2) xl_<4>(pool, t, sc, pt, x, y, v0, C4, R, k * 16, n, L_, L); else if (n > 1) xl_<2>(pool, t, sc, pt, x, y, v0, C4, R, k * 16, n, L_, L); else xl_<1>(pool, t, sc, pt, x, y, v0, C4, R, k * 16, n, L_, L);
}
#endif
