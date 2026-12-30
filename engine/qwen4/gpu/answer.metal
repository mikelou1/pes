// The steps of one pass while an answer is written, on Apple graphics. Added to steps.h, compiled when the program starts (needs Metal 3.2, macOS 15).
// One pass is one long list of steps for the GPU. At the router of every layer the GPU tells the processor (tell) and waits in a small loop (hold) until the processor has written down which experts to use.
// All numbers lie where the processor has them too (qwen4.h), so every pass can be calculated by either of them.
#pragma METAL internals : enable
#ifndef __METAL_MEMORY_SCOPE_SYSTEM__
#define __METAL_MEMORY_SCOPE_SYSTEM__ 3
namespace metal { constexpr constant metal::thread_scope thread_scope_system = static_cast<thread_scope>(__METAL_MEMORY_SCOPE_SYSTEM__); }
#endif
constant int B_ [[function_constant(0)]];        // bits per weight of a core matrix
constant int N_ [[function_constant(1)]];        // tokens
constant int CS [[function_constant(2)]];        // SIMD groups that share the columns of a block of 16 rows: a single one would wait too long for its memory
constant int TS [[function_constant(3)]];        // parts of the tokens, at most 5 each
constant int NQ = (N_ + TS - 1) / TS;
constant int NV = (N_ + 3) / 4;
constant int NMAX = 20, RING = 32;               // as in qwen4.h: most tokens in a pass (NM), positions that are remembered (RG)
#define POS uint3 G [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint l [[thread_index_in_simdgroup]], uint T [[thread_index_in_threadgroup]], uint NS [[simdgroups_per_threadgroup]]
#define EVERY threadgroup_barrier(mem_flags::mem_threadgroup)
struct Pw { int a[12]; float f[4]; };

// ---------------------------------------------------------------- matrices of the core. Order of the weights: matrix_arm.h. A thread takes 8 rows x 4 columns at a time
static inline void codes(device const uint4 *q, int u, int h, thread uint4 &a, thread uint4 &b) {
    if (B_ == 2) { const uint4 z = q[u] >> (4 * h); a = z & 0x03030303u; b = (z >> 2) & 0x03030303u; }
    else if (B_ == 3) { const uint4 z = q[u] >> (4 * h), y = q[2] >> (4 * u + 2 * h); a = (z & 0x03030303u) | ((y & 0x01010101u) << 2); b = ((z >> 2) & 0x03030303u) | ((y << 1) & 0x04040404u); }
    else { const uint4 z = q[2 * u + h]; a = z & 0x0f0f0f0fu; b = (z >> 4) & 0x0f0f0f0fu;
        if (B_ == 5) { const uint4 y = q[4] >> (4 * u + 2 * h); a |= (y & 0x01010101u) << 4; b |= (y & 0x02020202u) << 3; }
        if (B_ == 6) { const uint4 y = q[4 + u] >> (4 * h); a |= (y & 0x03030303u) << 4; b |= (y & 0x0c0c0c0cu) << 2; } }
}
static inline half4 sizes(uint c, constant half *S) { return half4(S[c & 0xff], S[c >> 8 & 0xff], S[c >> 16 & 0xff], S[c >> 24]); }
template <class X4> static inline void rows8(device const uchar *c, constant half *S1, X4 X, int xs, int v0, int v1, uint l, thread float4 (&A)[5][2]) {
    const int h = l & 1; for (int v = v0 + (l >> 1); v < v1; v += 16) {
        uint4 a, b; codes((device const uint4 *)(c + (size_t)(v >> 1) * 16 * B_), v & 1, h, a, b); half4 w[8]; ALL for (int k = 0; k < 4; k++) { w[k] = sizes(a[k], S1); w[4 + k] = sizes(b[k], S1); }
        ALL for (int t = 0; t < NQ; t++) { const half4 x = X[(size_t)t * xs + v]; A[t][0] += float4(half4(dot(w[0], x), dot(w[1], x), dot(w[2], x), dot(w[3], x))); A[t][1] += float4(half4(dot(w[4], x), dot(w[5], x), dot(w[6], x), dot(w[7], x))); } }
}
// 16 threads hold sums for the same 8 rows: every thread gives half of its sums away until one row is left. Row of thread l < 16: see row16
static inline float fold8(float4 u, float4 v, uint l) { float4 a = l & 2 ? v : u; a += simd_shuffle_xor(l & 2 ? u : v, 2); float2 b = l & 4 ? a.zw : a.xy; b += simd_shuffle_xor(l & 4 ? a.xy : a.zw, 4); float d = l & 8 ? b.y : b.x; d += simd_shuffle_xor(l & 8 ? b.x : b.y, 8); return d + simd_shuffle_xor(d, 16); }
static inline int row16(uint l) { return (l & 1) * 8 + (l >> 1 & 1) * 4 + (l >> 2 & 1) * 2 + (l >> 3 & 1); }
#define SPLITS const int per = NS / (CS * TS), cs = sg % CS, ts = sg / CS % TS, i = G.x * per + sg / (CS * TS), nv = p.a[1], RB = p.a[0] / 16, s = i / RB, r = i % RB, t0 = ts * NQ, w0 = nv / CS; float4 A[5][2]; ALL for (int t = 0; t < NQ; t++) A[t][0] = A[t][1] = 0;
#define FINISH(F) ALL for (int t = 0; t < NQ; t++) { const float d = fold8(A[t][0], A[t][1], l); if (l < 16) Q[sg][l][t] = d; } EVERY; \
    if (cs == 0 && l < 16) { const int row = row16(l); ALL for (int t = 0; t < NQ; t++) if (t0 + t < N_) { float d = 0; ALL for (int j = 0; j < CS; j++) d += Q[sg + j][l][t]; const int o = p.a[6] ? (p.a[5] + t0 + t) % p.a[6] : t0 + t; Y[(size_t)o * p.a[4] + s * p.a[0] + r * 16 + row] = d * (F); } }
// a: rows, columns of a segment / 4, segments, step of x / 4, step of y; the rows of y are a ring of a6 rows that begins at a5 (a6 = 0: no ring)
kernel void mat(device const uchar *C [[buffer(0)]], device const float *S [[buffer(1)]], constant half *S1 [[buffer(2)]], device const half4 *X [[buffer(3)]], device float *Y [[buffer(4)]], constant Pw &p [[buffer(5)]], POS) {
    threadgroup float Q[16][16][5]; SPLITS rows8(C + (size_t)i * nv * 8 * B_, S1, X + (size_t)t0 * p.a[3] + s * nv, p.a[3], cs * w0, (cs + 1) * w0, l, A); FINISH(S[r * 16 + row])
}
// second matrix of a gate: its input is the first one's output, after silu and a rotation, both done here once per group of threads. D: 4 x 256 sums per token
kernel void matup(device const uchar *C [[buffer(0)]], device const float *S [[buffer(1)]], constant half *S1 [[buffer(2)]], device const float *D [[buffer(3)]], device float *Y [[buffer(4)]], device const float *sgn [[buffer(5)]], constant Pw &p [[buffer(6)]], POS) {
    threadgroup float Q[16][16][5]; threadgroup half x[NMAX][256];
    for (int m = sg; m < N_; m += NS) { float v[8]; ALL for (int j = 0; j < 8; j++) { const int k = j * 32 + l; float a = 0; ALL for (int q = 0; q < 4; q++) a += D[(size_t)m * 1024 + q * 256 + k]; v[j] = silu(a * .25f) * sgn[k]; } ALL for (int h = 1; h < 8; h <<= 1) ALL for (int j = 0; j < 8; j++) if (!(j & h)) { const float a = v[j], b = v[j + h]; v[j] = a + b; v[j + h] = a - b; } ALL for (int h = 1; h < 32; h <<= 1) { const float f = l & h ? -1.f : 1.f; ALL for (int j = 0; j < 8; j++) v[j] = f * v[j] + simd_shuffle_xor(v[j], ushort(h)); } ALL for (int j = 0; j < 8; j++) x[m][j * 32 + l] = half(v[j]); } EVERY;
    SPLITS rows8(C + (size_t)i * nv * 8 * B_, S1, (threadgroup const half4 *)&x[t0][0], 64, cs * w0, (cs + 1) * w0, l, A); FINISH(S[r * 16 + row])
}
// 8.3 bpw: scale and zero for every 128 weights of a row
kernel void mat8(device const uchar *C [[buffer(0)]], device const float *S [[buffer(1)]], device const float *Z [[buffer(2)]], device const half4 *X [[buffer(3)]], device float *Y [[buffer(4)]], constant Pw &p [[buffer(5)]], POS) {
    threadgroup float Q[16][16][5]; SPLITS const int h = l & 1; device const float4 *S4 = (device const float4 *)S, *Z4 = (device const float4 *)Z;
    for (int v = cs * w0 + (l >> 1); v < (cs + 1) * w0; v += 16) { device const uint4 *q = (device const uint4 *)(C + ((size_t)r * nv + v) * 64) + 2 * h; const uint4 a = q[0], b = q[1]; const size_t g = (size_t)r * (nv / 8) + v / 32 * 4 + 2 * h; const float4 s0 = S4[g], s1 = S4[g + 1], z0 = Z4[g], z1 = Z4[g + 1];
        ALL for (int t = 0; t < NQ; t++) { const float4 x = float4(X[(size_t)(t0 + t) * p.a[3] + v]); const float e = x.x + x.y + x.z + x.w; float4 d0, d1; ALL for (int k = 0; k < 4; k++) { d0[k] = dot(float4(as_type<uchar4>(a[k])), x); d1[k] = dot(float4(as_type<uchar4>(b[k])), x); } A[t][0] += (d0 - z0 * e) * s0; A[t][1] += (d1 - z1 * e) * s1; } }
    FINISH(1.f)
}

// ---------------------------------------------------------------- the list of work for the experts of a layer, in words. The processor writes it, hold copies it to J
// 0: length in pieces of 16 bytes, 1: jobs, 2: uses, 3 to 6: where the uses, the first entry of every token, the entries of the tokens and those that came late begin. From 16 on: jobs of 48 words
// job: 41 pieces of memory, 41: parts, 42: table of sizes, 43: first use, 44: uses (at most 4).  use: token, layer.  entry: use, share (float), layer
#define JW 48
#define ENTRY(j) const uint row = e[(j) * 3]; const float w = as_type<float>(e[(j) * 3 + 1]);
// streams += what the last half of a layer has given.  a0: 1 the experts, 2 the attention;  a1: which shares
template <int J> static inline void take(thread float (&v)[J * 4], int t, int st, int m, int md, int in, device const float4 *IJ, device const float *YO, device const float *SY, device const float *EY, device const uint *Jb, device const float *SG) {      // J numbers per stream, st apart
    float z[J]; if (md == 2) { ALL for (int i = 0; i < J; i++) z[i] = YO[(size_t)m * 2048 + i * st + t]; }
    else { const float q = SG[m]; ALL for (int i = 0; i < J; i++) z[i] = q * SY[(size_t)m * 2048 + i * st + t]; device const uint *at = Jb + Jb[4], *e = Jb + Jb[5]; for (uint j = at[m]; j < at[m + 1]; j++) { ENTRY(j) device const float *y = EY + (size_t)row * 2048 + t; ALL for (int i = 0; i < J; i++) z[i] += w * y[i * st]; } }
    const float4 f = IJ[in * NMAX + m]; ALL for (int s = 0; s < 4; s++) ALL for (int i = 0; i < J; i++) v[s * J + i] += f[s] * z[i];
    if (md == 1) { device const uint *at = Jb + Jb[4] + NMAX + 1, *e = Jb + Jb[6]; for (uint j = at[m]; j < at[m + 1]; j++) { ENTRY(j) const float4 g = IJ[e[j * 3 + 2] * NMAX + m] * w; device const float *y = EY + (size_t)row * 2048 + t; ALL for (int i = 0; i < J; i++) { const float x = y[i * st]; ALL for (int s = 0; s < 4; s++) v[s * J + i] += g[s] * x; } } }
}
#define GIVEN device const float4 *IJ [[buffer(1)]], device const float *YO [[buffer(2)]], device const float *SY [[buffer(3)]], device const float *EY [[buffer(4)]], device const uint *Jb [[buffer(5)]], device const float *SG [[buffer(6)]]
#define GIVEN_ device const float4 *IJ, device const float *YO, device const float *SY, device const float *EY, device const uint *Jb, device const float *SG
kernel void addin(device float *H [[buffer(0)]], GIVEN, constant Pw &p [[buffer(7)]], POS) { device float *h = H + (size_t)G.x * 8192; const int t = T; float v[32]; ALL for (int j = 0; j < 32; j++) v[j] = h[j * 256 + t]; take<8>(v, t, 256, G.x, p.a[0], p.a[1], IJ, YO, SY, EY, Jb, SG); ALL for (int j = 0; j < 32; j++) h[j * 256 + t] = v[j]; }
// words -> four equal streams
kernel void begin(device const float *E [[buffer(0)]], device float *H [[buffer(1)]], constant Pw &p [[buffer(2)]], POS) { for (int k = T; k < 2048; k += 256) { const float x = E[(size_t)G.x * 2048 + k]; ALL for (int s = 0; s < 4; s++) H[(size_t)G.x * 8192 + s * 2048 + k] = x; } }
// first half of a gate: every stream at the same loudness, how much of the result each stream will get (a2: where to), rotation.  a0 = 0: nothing to add
template <int J, int K> static inline void gate_(device float *H, GIVEN_, device const float *w1, device const half *iw, device const float *sgn, device half *nm, device half *out, device float4 *IO, constant Pw &p, uint3 G, uint sg, uint l, uint T, threadgroup half *b, threadgroup float4 *A, threadgroup float4 *D) {
    const int W = K * 32, t = T; device float *h = H + (size_t)G.x * 8192; float v[J]; ALL for (int j = 0; j < J; j++) v[j] = h[j * W + t];
    if (p.a[0]) { take<J / 4>(v, t, W, G.x, p.a[0], p.a[1], IJ, YO, SY, EY, Jb, SG); ALL for (int j = 0; j < J; j++) h[j * W + t] = v[j]; }
    float4 a = 0, d = 0; ALL for (int j = 0; j < J; j++) a[j / (J / 4)] += v[j] * v[j]; a = simd_sum(a); if (l == 0) A[sg] = a; EVERY; a = 0; ALL for (int i = 0; i < K; i++) a += A[i]; const float4 R = 1.f / sqrt(a / 2048.f + 1e-6f); device half *n = nm + (size_t)G.x * 8192; half u[J];
    ALL for (int j = 0; j < J; j++) { const int k = j * W + t; const float x = v[j] * R[j / (J / 4)] * w1[k]; n[k] = half(x); d += x * float4(iw[k], iw[8192 + k], iw[16384 + k], iw[24576 + k]); u[j] = half(x * sgn[k]); }
    d = simd_sum(d); if (l == 0) D[sg] = d; had_<J, K>(u, out + (size_t)G.x * 8192, b, l, sg); if (T == 0) { float4 z = 0; ALL for (int i = 0; i < K; i++) z += D[i]; IO[p.a[2] * NMAX + G.x] = 2.f / (1.f + exp(-z / 4.f)); }
}
kernel void gate(device float *H [[buffer(0)]], GIVEN, device const float *w1 [[buffer(7)]], device const half *iw [[buffer(8)]], device const float *sgn [[buffer(9)]], device half *nm [[buffer(10)]], device half *out [[buffer(11)]], device float4 *IO [[buffer(12)]], constant Pw &p [[buffer(13)]], POS) {      // 512 threads per token
    threadgroup half b[8192]; threadgroup float4 A[16], D[16]; gate_<16, 16>(H, IJ, YO, SY, EY, Jb, SG, w1, iw, sgn, nm, out, IO, p, G, sg, l, T, b, A, D);
}
// second half: the four streams mixed into one input: as it is, and rotated. 256 threads per token.  gs, sh: share of the expert that all tokens use (a0 = 1)
#define MIXED(J_) half v[8]; float d = 0; const size_t g = (size_t)G.x * 8192, o = (size_t)G.x * 2048; ALL for (int j = 0; j < 8; j++) { const int k = j * 256 + T; float z = 0; ALL for (int s = 0; s < 4; s++) z += sig(u[g + s * 2048 + k]) * float(nm[g + s * 2048 + k]); z *= .25f; J_ v[j] = half(z * sgn[k]); }
kernel void mixin(device const float *u [[buffer(0)]], device const half *nm [[buffer(1)]], device const float *sgn [[buffer(2)]], device half *xh [[buffer(3)]], device half *out [[buffer(4)]], device const float *gs [[buffer(5)]], device float *sh [[buffer(6)]], constant Pw &p [[buffer(7)]], POS) {
    threadgroup half b[2048]; threadgroup float D[8]; MIXED(if (p.a[0]) d += z * gs[k]; xh[o + k] = half(z);) if (p.a[0]) { d = simd_sum(d); if (l == 0) D[sg] = d; } had_<8, 8>(v, out + o, b, l, sg); if (p.a[0] && T == 0) { d = 0; ALL for (int i = 0; i < 8; i++) d += D[i]; sh[G.x] = sig(d); }
}
// the same after the last layer. Tokens looked at again (the first a1) keep a tenth of what the first look gave.  a0: first position
kernel void lastin(device const float *u [[buffer(0)]], device const half *nm [[buffer(1)]], device const float *sgn [[buffer(2)]], volatile coherent(system) device float *x [[buffer(3)]], device float *old [[buffer(4)]], device half *out [[buffer(5)]], constant Pw &p [[buffer(6)]], POS) {
    threadgroup half b[2048]; device float *f = old + (size_t)((p.a[0] + int(G.x)) % RING) * 2048; const bool sec = int(G.x) < p.a[1]; MIXED(if (sec) z = .9f * z + .1f * f[k]; else f[k] = z; x[o + k] = z;) d = 0; atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system); had_<8, 8>(v, out + o, b, l, sg);
}
// output layer: best score of every block of 16 rows, then the 64 blocks (or a few more) with the best ones: the 64 best rows are among them.  a: tokens, blocks
kernel void maxes(device const float4 *Y [[buffer(0)]], device float *M [[buffer(1)]], constant Pw &p [[buffer(2)]], POS) { const uint i = G.x * NS * 32 + T; if (i >= uint(p.a[0] * p.a[1])) return; const float4 a = max(max(Y[(size_t)i * 4], Y[(size_t)i * 4 + 1]), max(Y[(size_t)i * 4 + 2], Y[(size_t)i * 4 + 3])); M[i] = max(max(a.x, a.y), max(a.z, a.w)); }
// o, 2048 words per token: how many blocks (at most 96), their numbers, from word 128 on their scores. The limit is found by counting the first 11 bits of the scores, then the next 10
kernel void tops(device const float *M [[buffer(0)]], device const float *Y [[buffer(1)]], volatile coherent(system) device uint *o [[buffer(2)]], constant Pw &p [[buffer(3)]], POS) {
    threadgroup atomic_uint h[2048], c; threadgroup uint Bs[8], found[2]; const int B = p.a[1]; device const uint *v = (device const uint *)M + (size_t)G.x * B; uint lo = 0, above = 0;
#define KEY(b) ((b) ^ (uint(int(b) >> 31) | 0x80000000u))
    for (int e = 0; e < 2; e++) { const int w = e ? 4 : 8, nb = w * 256; for (int k = 0; k < w; k++) atomic_store_explicit(&h[T * w + k], 0, memory_order_relaxed); EVERY; for (int j = T; j < B; j += 256) { const uint b = KEY(v[j]); if (!e) atomic_fetch_add_explicit(&h[2047 - (b >> 21)], 1, memory_order_relaxed); else if (b >> 21 == lo) atomic_fetch_add_explicit(&h[1023 - (b >> 11 & 1023u)], 1, memory_order_relaxed); } EVERY;
        uint a[8], q = 0; for (int k = 0; k < w; k++) q += a[k] = atomic_load_explicit(&h[T * w + k], memory_order_relaxed); uint z = simd_prefix_exclusive_sum(q); if (l == 31) Bs[sg] = z + q; EVERY; z += above; for (uint k = 0; k < sg; k++) z += Bs[k];
        if (z < 64 && z + q >= 64) for (int k = 0; k < w; k++) { if (z + a[k] >= 64) { found[0] = nb - 1 - (T * w + k); found[1] = z; break; } z += a[k]; } EVERY; lo = e ? lo << 10 | found[0] : found[0]; above = found[1]; EVERY; }
    if (T == 0) atomic_store_explicit(&c, 0, memory_order_relaxed); EVERY; volatile coherent(system) device uint *t = o + (size_t)G.x * 2048; device const uint *y = (device const uint *)Y + (size_t)G.x * B * 16;
    for (int j = T; j < B; j += 256) if (KEY(v[j]) >> 11 >= lo) { const uint a = atomic_fetch_add_explicit(&c, 1, memory_order_relaxed); if (a < 96) { t[1 + a] = j; for (int k = 0; k < 16; k++) t[128 + a * 16 + k] = y[j * 16 + k]; } } EVERY; if (T == 0) t[0] = min(atomic_load_explicit(&c, memory_order_relaxed), 96u); atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system);
}
kernel void rot4(device const float *x [[buffer(0)]], device const float *sgn [[buffer(1)]], device half *y [[buffer(2)]], constant Pw &p [[buffer(3)]], POS) { threadgroup half b[4096]; rot_<4>(x + (size_t)G.x * 4096, sgn, y + (size_t)G.x * 4096, b, 1.f, l, sg); }
// between the two matrices of an expert: silu(first half) x second half, rotated. One row per SIMD group.  a0: rows (0: as many as the list has uses)
kernel void mid(device const float *g [[buffer(0)]], device const float *sgn [[buffer(1)]], device half *o [[buffer(2)]], device const uint *Jb [[buffer(3)]], constant Pw &p [[buffer(4)]], POS) {
    const uint r = G.x * NS + sg; if (r >= (p.a[0] ? uint(p.a[0]) : Jb[2])) return; device const float *x = g + (size_t)r * 1024; float v[16]; ALL for (int j = 0; j < 16; j++) { const int k = j * 32 + l; v[j] = silu(x[k]) * x[512 + k] * sgn[k]; }
    ALL for (int h = 1; h < 16; h <<= 1) ALL for (int j = 0; j < 16; j++) if (!(j & h)) { const float a = v[j], b = v[j + h]; v[j] = a + b; v[j + h] = a - b; } ALL for (int h = 1; h < 32; h <<= 1) { const float f = l & h ? -1.f : 1.f; ALL for (int j = 0; j < 16; j++) v[j] = f * v[j] + simd_shuffle_xor(v[j], ushort(h)); } ALL for (int j = 0; j < 16; j++) o[(size_t)r * 512 + j * 32 + l] = half(v[j]);
}

// ---------------------------------------------------------------- gated delta attention, one head per group of 128 threads. Every thread looks after one column of the head's memory S
// a: position of the first token, tokens that are not worked into S yet, is it time to do so? Not in every pass: S is in half precision, and small changes one by one would be rounded away
kernel void delta(device half *S [[buffer(0)]], device const float *R [[buffer(1)]], device float *UK [[buffer(2)]], device float *UD [[buffer(3)]], device float *UC [[buffer(4)]], device const float *cw [[buffer(5)]], device const float *ab [[buffer(6)]], device const float *Al [[buffer(7)]], device const float *dt [[buffer(8)]], device const float *Z [[buffer(9)]], device const float *nw [[buffer(10)]], device float *O [[buffer(11)]], constant Pw &p [[buffer(12)]], POS) {
    threadgroup half4 K4[128][10]; threadgroup half4 KO[128][5]; threadgroup float4 M4[NMAX][10]; threadgroup float A[4][2 * NMAX]; const int h = G.x, p0 = p.a[0], r0 = p.a[1], RV = (r0 + 3) / 4, fold = p.a[2], cq = h / 2 * 128 + T, ck = 2048 + cq, cv = 4096 + h * 128 + T; float q[NMAX], k[NMAX], v[NMAX];
    ALL for (int m = 0; m < N_; m++) { float a = 0, b = 0, c = 0; ALL for (int j = 0; j < 4; j++) { const int w = p0 + m - 3 + j; if (w < 0) continue; device const float *x = R + (size_t)(w % RING) * 8192; a += cw[j * 8192 + cq] * x[cq]; b += cw[j * 8192 + ck] * x[ck]; c += cw[j * 8192 + cv] * x[cv]; } q[m] = silu(a); k[m] = silu(b); v[m] = silu(c); }
    ALL for (int m = 0; m < N_; m++) { const float2 s = simd_sum(float2(q[m] * q[m], k[m] * k[m])); if (l == 0) { A[sg][2 * m] = s.x; A[sg][2 * m + 1] = s.y; } } EVERY;
    threadgroup half *kr = (threadgroup half *)&K4[T][0], *qr = (threadgroup half *)&K4[T][NV]; ALL for (int m = 0; m < NV * 4; m++) kr[m] = qr[m] = 0; ALL for (int m = 0; m < N_; m++) { float2 s = 0; ALL for (int i = 0; i < 4; i++) s += float2(A[i][2 * m], A[i][2 * m + 1]); s = 1.f / sqrt(s + 1e-6f); q[m] *= s.x / sqrt(128.f); k[m] *= s.y; kr[m] = half(k[m]); qr[m] = half(q[m]); }
    float4 dd[5]; ALL for (int i = 0; i < 5; i++) { dd[i] = 0; KO[T][i] = 0; } float C = 1; for (int i = r0 - 1; i >= 0; i--) { const int w = (p0 - r0 + i) % RING; dd[i / 4][i % 4] = C * UD[(size_t)w * 4096 + h * 128 + T]; ((threadgroup half *)&KO[T][0])[i] = half(UK[(size_t)w * 2048 + cq]); C *= UC[w * 32 + h]; } EVERY;
    for (int w = T; w < N_ * 2 * NV; w += 128) { const int i = w / (2 * NV), j = w % (2 * NV); float4 s = 0; for (int r = 0; r < 128; r++) s += float(((threadgroup half *)&K4[r][0])[i]) * float4(K4[r][j]); M4[i][j] = s; } EVERY;
    float4 u[10]; ALL for (int j = 0; j < 2 * NV; j++) u[j] = 0; device half *B = S + (size_t)h * 16384 + T;
    for (int r = 0; r < 128; r += 8) { float s[8]; ALL for (int i = 0; i < 8; i++) s[i] = B[(r + i) * 128]; if (r0) ALL for (int i = 0; i < 8; i++) { float x = C * s[i]; for (int j = 0; j < RV; j++) x += dot(float4(KO[r + i][j]), dd[j]); if (fold) B[(r + i) * 128] = half(x); s[i] = x; } ALL for (int i = 0; i < 8; i++) ALL for (int j = 0; j < 2 * NV; j++) u[j] += s[i] * float4(K4[r + i][j]); }
    float o[NMAX]; ALL for (int i = 0; i < N_; i++) { const float x0 = ab[(size_t)i * 64 + h] + dt[h], f = exp(-Al[h] * (x0 > 20.f ? x0 : log(1.f + exp(x0)))), be = sig(ab[(size_t)i * 64 + 32 + h]), y = u[i / 4][i % 4], z = u[NV + i / 4][i % 4], x = (v[i] - f * y) * be; const int w = (p0 + i) % RING; o[i] = f * z + M4[i][NV + i / 4][i % 4] * x; UD[(size_t)w * 4096 + h * 128 + T] = x; if (!(h & 1)) UK[(size_t)w * 2048 + cq] = k[i]; if (T == 0) UC[w * 32 + h] = f; ALL for (int j = 0; j < 2 * NV; j++) u[j] = u[j] * f + x * M4[i][j]; }
    EVERY; ALL for (int m = 0; m < N_; m++) { const float s = simd_sum(o[m] * o[m]); if (l == 0) A[sg][m] = s; } EVERY; ALL for (int m = 0; m < N_; m++) { float s = 0; ALL for (int i = 0; i < 4; i++) s += A[i][m]; const size_t at = (size_t)m * 4096 + h * 128 + T; O[at] = o[m] / sqrt(s / 128.f + 1e-6f) * nw[T] * sig(Z[at]); }
}

// ---------------------------------------------------------------- full attention
static inline float2 turn(float x, float y, float a) { const float c = precise::cos(a), s = precise::sin(a); return float2(x * c - y * s, y * c + x * s); }
static inline void put16(threadgroup const float *x, device uchar *o, int i, int n, int Q4) {      // numbers 16 i .. of n, by one thread
    if (!Q4) { ALL for (int k = 0; k < 16; k++) ((device half *)o)[i * 16 + k] = half(x[i * 16 + k]); return; } float m = 0; ALL for (int k = 0; k < 16; k++) m = max(m, fabs(x[i * 16 + k])); const int b = clamp((int)((as_type<uint>(m / 6.f) + (1u << 19)) >> 20) - (107 << 3), 0, 255); const float r = 1.f / scale8(b);
    ALL for (int k = 0; k < 8; k++) { int c[2]; ALL for (int j = 0; j < 2; j++) { const float v = x[i * 16 + k * 2 + j], a = fabs(v) * r; c[j] = (a >= .25f) + (a >= .75f) + (a >= 1.25f) + (a >= 1.75f) + (a >= 2.5f) + (a >= 3.5f) + (a >= 5.f) + (v < 0 ? 8 : 0); } o[i * 8 + k] = c[0] | c[1] << 4; } o[n / 2 + i] = b;
}
// new keys, values and index keys -> the KV cache.  a: first position, tokens, positions per piece, layers with a cache, this one, NVFP4?, added to a position (after pictures), is there an index?
kernel void keysin(device const float *Kv [[buffer(0)]], device const float *kn [[buffer(1)]], device const float *inv [[buffer(2)]], device const float *Ix [[buffer(3)]], device const float *ixn [[buffer(4)]], device float *ring [[buffer(5)]], device uchar *pool [[buffer(6)]], device const int *kt [[buffer(7)]], constant Pw &p [[buffer(8)]], POS) {
    threadgroup float x[3][512]; const int m = G.x, P = p.a[0] + m, SP = p.a[2], NF = p.a[3], fi = p.a[4], Q4 = p.a[5], KB = Q4 ? 144 : 512, IB = Q4 ? 72 : 256; const bool grp = p.a[7] && P % 4 == 3; const float pos = P + p.a[6];
    if (sg < 2) { device const float *a = Kv + (size_t)m * 1024 + sg * 256; float v[8]; ALL for (int j = 0; j < 8; j++) v[j] = a[j * 32 + l]; float s = 0; ALL for (int j = 0; j < 8; j++) s += v[j] * v[j]; s = 1.f / sqrt(simd_sum(s) / 256.f + 1e-6f); ALL for (int j = 0; j < 8; j++) v[j] *= s * kn[j * 32 + l]; const float2 r = turn(v[0], v[1], pos * inv[l]); v[0] = r.x; v[1] = r.y; ALL for (int j = 0; j < 8; j++) { x[sg][j * 32 + l] = v[j]; x[sg][256 + j * 32 + l] = a[512 + j * 32 + l]; } }
    else if (p.a[7]) { float v[4]; ALL for (int j = 0; j < 4; j++) { const float y = Ix[(size_t)m * 640 + 512 + j * 32 + l]; ring[(size_t)(P % RING) * 128 + j * 32 + l] = y; v[j] = y / 4; } if (grp) { for (int q = 1; q < 4; q++) ALL for (int j = 0; j < 4; j++) v[j] += (q <= m ? Ix[(size_t)(m - q) * 640 + 512 + j * 32 + l] : ring[(size_t)((P - q) % RING) * 128 + j * 32 + l]) / 4; float s = 0; ALL for (int j = 0; j < 4; j++) s += v[j] * v[j]; s = 1.f / sqrt(simd_sum(s) / 128.f + 1e-6f); ALL for (int j = 0; j < 4; j++) v[j] *= s * ixn[128 + j * 32 + l]; const float2 r = turn(v[0], v[1], (pos - 3) * inv[l]); v[0] = r.x; v[1] = r.y; ALL for (int j = 0; j < 4; j++) x[2][j * 32 + l] = v[j]; } }
    EVERY; if (sg < 2) { device uchar *b = KVB(P / SP, sg); if (l < 16) put16(x[sg], b + P % SP * KB, l, 256, Q4); else put16(x[sg] + 256, b + (SP + P % SP) * KB, l - 16, 256, Q4); } else if (grp && l < 8) put16(x[2], KVB(P / SP, 0) + 2 * SP * KB + P % SP / 4 * IB, l, 128, Q4);
}
// questions of the heads (a2 = 256 numbers, a3: step of a head, a4: step of a token), one head per SIMD group.  a: first position, tokens, .., .., .., heads, added to a position, order of the result: 0 head after head, 1 token after token
kernel void ask(device const float *Y [[buffer(0)]], device const float *w [[buffer(1)]], device const float *inv [[buffer(2)]], device half *O [[buffer(3)]], constant Pw &p [[buffer(4)]], POS) {
    const int i = G.x * NS + sg, H = p.a[5], m = i / H, h = i % H, D = p.a[2]; if (m >= p.a[1]) return; device const float *a = Y + (size_t)m * p.a[4] + h * p.a[3]; float v[8]; for (int j = 0; j < D / 32; j++) v[j] = a[j * 32 + l]; float s = 0; for (int j = 0; j < D / 32; j++) s += v[j] * v[j]; s = 1.f / sqrt(simd_sum(s) / D + 1e-6f); for (int j = 0; j < D / 32; j++) v[j] *= s * w[j * 32 + l];
    const float2 r = turn(v[0], v[1], (p.a[0] + m + p.a[6]) * inv[l]); v[0] = r.x; v[1] = r.y; device half *o = O + (size_t)(p.a[7] ? m * H + h : h * p.a[1] + m) * D; for (int j = 0; j < D / 32; j++) o[j * 32 + l] = half(v[j]);
}
// long texts: how much every token likes every group of 4 positions, one group per SIMD group.  a: tokens, groups, positions per piece, layers with a cache, this one, NVFP4?
kernel void likes(device const half4 *Q [[buffer(0)]], device const uchar *pool [[buffer(1)]], device const int *kt [[buffer(2)]], device float *O [[buffer(3)]], constant Pw &p [[buffer(4)]], POS) {
    const int g = G.x * NS + sg, W = p.a[1], SP = p.a[2], NF = p.a[3], fi = p.a[4], Q4 = p.a[5], KB = Q4 ? 144 : 512, IB = Q4 ? 72 : 256, SG = SP / 4; if (g >= W) return; const float4 k = some(KVB(g / SG, 0) + 2 * SP * KB + g % SG * IB, l, 128, Q4);
    ALL for (int m = 0; m < N_; m++) { float4 d; ALL for (int h = 0; h < 4; h++) d[h] = dot(float4(Q[(size_t)(m * 4 + h) * 32 + l]), k); d = max(simd_sum(d), 0.f); if (l == 0) O[(size_t)m * W + g] = d.x + d.y + d.z + d.w; }
}

// ---------------------------------------------------------------- layer with the n-gram rows (as k_ng1 and k_ng2, but the last positions are a ring).  a0: first position
kernel void ngr1(device float *H [[buffer(0)]], device const float *a [[buffer(1)]], device const float *b [[buffer(2)]], device const float *nk [[buffer(3)]], device const float *nq [[buffer(4)]], device const float *nc [[buffer(5)]], device float *R [[buffer(6)]], constant Pw &p [[buffer(7)]], POS) {
    threadgroup float4 A[4]; const int m = G.x / 4, o = G.x % 4 * 2048; device float *h = H + (size_t)m * 8192 + o; device const float *x = a + (size_t)m * 8192 + o, *y = b + (size_t)m * 2048; device float *z = R + (size_t)((p.a[0] + m) % RING) * 8192 + o; float4 s = 0;
    for (int k = T; k < 2048; k += 128) s += float4(x[k] * x[k], h[k] * h[k], x[k] * nk[o + k] * h[k] * nq[o + k], y[k] * y[k]); s = simd_sum(s); if (l == 0) A[sg] = s; EVERY; s = A[0] + A[1] + A[2] + A[3]; float g = s.z / sqrt(s.x / 2048.f + 1e-6f) / sqrt(s.y / 2048.f + 1e-6f) / sqrt(2048.f); const float q = sqrt(max(fabs(g), 1e-6f)); g = sig(g < 0 ? -q : q); const float r = 1.f / sqrt(s.w * g * g / 2048.f + 1e-6f);
    for (int k = T; k < 2048; k += 128) { const float w = g * y[k]; h[k] += w; z[k] = w * r * nc[o + k]; }
}
kernel void ngr2(device float *H [[buffer(0)]], device const float *pw [[buffer(1)]], device const float *R [[buffer(2)]], constant Pw &p [[buffer(3)]], POS) { device float *h = H + (size_t)G.x * 8192; for (int k = T; k < 8192; k += 256) { float s = 0; ALL for (int j = 0; j < 4; j++) { const int w = p.a[0] + int(G.x) - (3 - j) * 3; if (w >= 0) s += pw[j * 8192 + k] * R[(size_t)(w % RING) * 8192 + k]; } h[k] += silu(s); } }

// ---------------------------------------------------------------- talking to the processor
// router values and lengths of the last layer's experts -> memory that the processor reads, then the number of this step.  a: values, number, are there lengths?, where they go
kernel void tell(device const float *yr [[buffer(0)]], device const float *len [[buffer(1)]], device const uint *Jb [[buffer(2)]], volatile coherent(system) device float *o [[buffer(3)]], volatile coherent(system) device uint *flag [[buffer(4)]], constant Pw &p [[buffer(5)]], POS) {
    const int n = p.a[2] ? Jb[2] : 0, W = NS * 32; for (int k = T; k < p.a[0]; k += W) o[k] = yr[k]; for (int k = T; k < n; k += W) o[p.a[3] + k] = len[k];
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system); threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup); if (T == 0) { flag[0] = p.a[1]; atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system); }
}
kernel void mark(volatile coherent(system) device uint *flag [[buffer(0)]], constant Pw &p [[buffer(1)]]) { flag[0] = p.a[0]; atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system); }      // only to know how long the experts take
// keeps the GPU awake between two passes: after a rest it would need up to 3 ms to start.  a0: number, a1: most rounds
kernel void idle(volatile coherent(system) device uint *flag [[buffer(0)]], device uint *o [[buffer(1)]], constant Pw &p [[buffer(2)]]) { int i = 0; for (; i < p.a[1]; i++) { atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system); if (int(flag[0]) == p.a[0]) break; } o[0] = i; }
// waits for the processor's list (flag 64), copies it, and says how many groups of threads the next steps need.  a0: number, a1: most rounds, a2, a3: groups per job for the two matrices of an expert. If the processor does not come: flag 128 and an empty list
kernel void hold(volatile coherent(system) device uint *flag [[buffer(0)]], volatile coherent(system) device const uint4 *in [[buffer(1)]], device uint4 *J [[buffer(2)]], device uint *ind [[buffer(3)]], constant Pw &p [[buffer(4)]], POS) {
    threadgroup uint go[1]; const uint W = NS * 32; if (T == 0) { int v = 0; for (int i = 0; i < p.a[1]; i++) { atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system); v = int(flag[64]); if (v == p.a[0] || v == 0x7fffffff) break; } go[0] = v == p.a[0]; if (!go[0]) flag[128] = p.a[0]; } EVERY;      // 0x7fffffff: the processor has given up this pass
    const uint4 h = go[0] ? in[0] : uint4(0); for (uint k = T; k < h.x; k += W) J[k] = in[k]; if (T == 0) { const uint n[4] = {h.y * p.a[2], h.y * p.a[3], (h.z + 7) / 8, (h.z + 7) / 8}; ALL for (int i = 0; i < 4; i++) { ind[i * 3] = n[i]; ind[i * 3 + 1] = ind[i * 3 + 2] = 1; } if (!go[0]) { J[0] = uint4(0, 0, 0, 16); J[1] = uint4(16, 16, 16, 0); for (int i = 4; i < 32; i++) J[i] = 0; } }
}

// ---------------------------------------------------------------- experts. Order of the bits: matrix.h. 8 SIMD groups: 2 blocks of 16 rows of the first matrix (4 groups share the columns), 8 blocks of the second one
// POOL: the processor fills pieces again as soon as their layer is done, so the GPU must not find old values in its own caches
#define POOL coherent(system) device const
// pt: the values of two neighbours at once, for every combination of their bits
template <int K, int P> static inline void xrows(POOL uchar *pool, device const uint *t, POOL half4 *sc, threadgroup const half2 *pt, thread device const half4 *const *x, int V, int v0, int v1, uint l, thread float4 (&A)[4][2]) {
    const int h = l & 1; for (int v = v0 + (l >> 1); v < v1; v += 16) {
        const int at = V + v, q = at / 6144, o = (at - q * 6144) * 8 + h * 4; uint z[5]; ALL for (int i = 0; i < 5; i++) z[i] = i < P ? *(POOL uint *)(pool + (size_t)t[1 + i * 8 + q] * 49152 + o) : 0; const float4 s0 = float4(sc[v / 32 * 4 + 2 * h]), s1 = float4(sc[v / 32 * 4 + 2 * h + 1]);
        const uint a0 = (z[0] & 0x33333333u) | ((z[1] & 0x33333333u) << 2), b0 = ((z[0] >> 2) & 0x33333333u) | (z[1] & 0xccccccccu), a1 = (z[2] & 0x33333333u) | ((z[3] & 0x33333333u) << 2), b1 = ((z[2] >> 2) & 0x33333333u) | (z[3] & 0xccccccccu); half4 w[8];
        ALL for (int r = 0; r < 8; r++) { uint a = (a0 >> (4 * r)) & 15, b = (b0 >> (4 * r)) & 15; if (P > 2) { a |= ((a1 >> (4 * r)) & 15) << 4; b |= ((b1 >> (4 * r)) & 15) << 4; } if (P > 4) { a |= ((z[4] >> (4 * r)) & 3) << 8; b |= ((z[4] >> (4 * r + 2)) & 3) << 8; } w[r] = half4(pt[a], pt[b]); }
        ALL for (int k = 0; k < K; k++) { const half4 e = x[k][v]; A[k][0] += float4(half4(dot(w[0], e), dot(w[1], e), dot(w[2], e), dot(w[3], e))) * s0; A[k][1] += float4(half4(dot(w[4], e), dot(w[5], e), dot(w[6], e), dot(w[7], e))) * s1; } }
}
template <int K> static inline void xpart(int P, POOL uchar *pool, device const uint *t, POOL half4 *sc, threadgroup const half2 *pt, thread device const half4 *const *x, int V, int v0, int v1, uint l, thread float4 (&A)[4][2]) {
    if (P == 2) xrows<K, 2>(pool, t, sc, pt, x, V, v0, v1, l, A); else if (P == 3) xrows<K, 3>(pool, t, sc, pt, x, V, v0, v1, l, A); else if (P == 4) xrows<K, 4>(pool, t, sc, pt, x, V, v0, v1, l, A); else xrows<K, 5>(pool, t, sc, pt, x, V, v0, v1, l, A); }
// a0: 0 first matrix (X: inputs of the layers), 1 second (X: one row per use)
kernel void expert(POOL uchar *pool [[buffer(0)]], device const uint *Jb [[buffer(1)]], device const half *Lb [[buffer(2)]], device const half4 *X [[buffer(3)]], device float *Y [[buffer(4)]], constant Pw &p [[buffer(5)]], POS) {
    threadgroup half2 pt[1024]; threadgroup float Q[32][16][4]; const int dn = p.a[0], cs = dn ? 1 : 4, bl = NS / cs, per = (dn ? 128 : 64) / bl, j = G.x / per, r = G.x % per * bl + sg / cs, c = sg % cs, nv = dn ? 128 : 512, R = dn ? 2048 : 1024; device const uint *t = Jb + 16 + j * JW, *us = Jb + Jb[3]; const int L = t[41], u0 = t[43], n = t[44]; device const half *lb = Lb + ((size_t)t[42] * 2 + dn) * 128 + (L - 1) * 32;
    for (int i = T; i < (4 << (2 * L)); i += NS * 32) { int a = 0, b = 0; ALL for (int z = 0; z < 5; z++) { a |= ((i >> (2 * z)) & 1) << z; b |= ((i >> (2 * z + 1)) & 1) << z; } pt[i] = half2(lb[a], lb[b]); } EVERY;
    device const half4 *x[4]; ALL for (int k = 0; k < 4; k++) { const int u = u0 + min(k, n - 1); x[k] = dn ? X + (size_t)u * 128 : X + ((size_t)us[u * 2 + 1] * NMAX + us[u * 2]) * 512; } float4 A[4][2]; ALL for (int k = 0; k < 4; k++) A[k][0] = A[k][1] = 0;
    POOL half4 *sc = (POOL half4 *)(pool + (size_t)t[0] * 49152) + (dn ? 4096 : 0) + r * (nv / 8); const int V = (dn ? 32768 : 0) + r * nv, v0 = c * (nv / cs), v1 = v0 + nv / cs;
    if (n == 1) xpart<1>(L + 1, pool, t, sc, pt, x, V, v0, v1, l, A); else if (n == 2) xpart<2>(L + 1, pool, t, sc, pt, x, V, v0, v1, l, A); else if (n == 3) xpart<3>(L + 1, pool, t, sc, pt, x, V, v0, v1, l, A); else xpart<4>(L + 1, pool, t, sc, pt, x, V, v0, v1, l, A);
    for (int k = 0; k < n; k++) { const float d = fold8(A[k][0], A[k][1], l); if (l < 16) Q[sg][l][k] = d; } EVERY; if (c == 0 && l < 16) for (int k = 0; k < n; k++) { float d = 0; for (int i = 0; i < cs; i++) d += Q[sg + i][l][k]; Y[(size_t)(u0 + k) * R + r * 16 + row16(l)] = d; }
}
kernel void lengths(device const float *Y [[buffer(0)]], device const uint *Jb [[buffer(1)]], device float *o [[buffer(2)]], constant Pw &p [[buffer(3)]], POS) { const uint u = G.x * NS + sg; if (u >= Jb[2]) return; device const float4 *y = (device const float4 *)(Y + (size_t)u * 2048); float s = 0; ALL for (int j = 0; j < 16; j++) { const float4 v = y[j * 32 + l]; s += dot(v, v); } s = simd_sum(s); if (l == 0) o[u] = sqrt(s); }
