// Products of the core for many tokens on the matrix units that the graphics part has since the M5. Added to steps.metal only there (needs Metal 4); older chips use mulbig.
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
// R rows x M tokens in one group of 128 threads. KB columns are unpacked into the memory of the group, then multiplied for all these tokens. Parameters as in mulbig, a5: tokens left, f: 1 / largest size in the table, and its inverse
template <int M, int R, int KB> static inline void product(device const uint *C, device const uchar *S, constant float *Tb, device const half *X, device float *Y, constant Par &p, threadgroup half *W, uint3 G, uint T) {
    const uint K = p.a[0], r0 = G.y * R, t0 = p.a[2] + G.x * M, end = p.a[2] + p.a[5], last = p.a[1] - 1, w = T & 3; const half mid = half((1 << B_) - 1) * .5h; const int ex = B_ == 8 ? 0 : B_ - 4;
    constexpr auto d = matmul2d_descriptor(M, R, KB, false, true, true, matmul2d_descriptor::mode::multiply_accumulate); matmul2d<d, execution_simdgroups<4>> op;
    typedef tensor<device half, extents<int, KB, M>, tensor_inline> TX; typedef tensor<threadgroup half, extents<int, KB, R>, tensor_inline> TW; auto c = op.template get_destination_cooperative_tensor<TX, TW, float>(); ALL for (ushort i = 0; i < c.get_capacity(); i++) c[i] = 0;
    for (uint k = 0; k < K; k += KB / 32) {
        ALL for (int a = 0; a < R / 32; a++) ALL for (int g = 0; g < KB / 32; g++) {      // a thread unpacks 8 weights of a group
            const uint r = (T >> 2) + a * 32, i = min(r0 + r, last) * K + k + g; device const uint *q = C + (size_t)i * B_; const half s = half(Tb[S[i]] * p.f[0]); half4 u, v;
            if (B_ == 8) { u = half4(as_type<uchar4>(q[2 * w])); v = half4(as_type<uchar4>(q[2 * w + 1])); }
            else { uint e = q[w] & 0x0f0f0f0fu, o = (q[w] >> 4) & 0x0f0f0f0fu; if (ex) { const uint m = ex == 1 ? 0x01010101u : 0x03030303u, h = 2 * w; e = (e << ex) | ((q[4 + h * ex / 8] >> (h * ex & 7)) & m); o = (o << ex) | ((q[4 + (h + 1) * ex / 8] >> ((h + 1) * ex & 7)) & m); } const half4 a = half4(as_type<uchar4>(e)), b = half4(as_type<uchar4>(o)); u = half4(a.x, b.x, a.y, b.y); v = half4(a.z, b.z, a.w, b.w); }
            threadgroup half4 *y = (threadgroup half4 *)(W + r * KB + g * 32 + w * 8); y[0] = (u - mid) * s; y[1] = (v - mid) * s; }
        threadgroup_barrier(mem_flags::mem_threadgroup); TX a((device half *)X + (size_t)t0 * p.a[3] + k * 32, extents<int, KB, M>(), array<int, 2>({1, p.a[3]})); TW b(W, extents<int, KB, R>()); op.run(a, b, c); threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    ALL for (ushort i = 0; i < c.get_capacity(); i++) { const auto q = c.get_multidimensional_index(i); const uint r = r0 + q[0], t = t0 + q[1]; if (r > last || t >= end) continue; float v = c[i] * p.f[1]; const size_t o = (size_t)t * p.a[4] + r; if (O_ == 2) v = act(v); if (O_) ((device half *)Y)[o] = half(v); else Y[o] = v; }
}
#define PRODUCT(M, R, KB) kernel void product##M(device const uint *C [[buffer(0)]], device const uchar *S [[buffer(1)]], constant float *Tb [[buffer(2)]], device const half *X [[buffer(3)]], device float *Y [[buffer(4)]], constant Par &p [[buffer(5)]], threadgroup half *W [[threadgroup(0)]], uint3 G [[threadgroup_position_in_grid]], uint T [[thread_index_in_threadgroup]]) { product<M, R, KB>(C, S, Tb, X, Y, p, W, G, T); }
PRODUCT(16, 64, 128) PRODUCT(32, 32, 128) PRODUCT(64, 64, 128) PRODUCT(128, 32, 128)
// Experts that more than 8 tokens want: M tokens (up to j.n of them are used), R rows in a group of 128 threads (16 tokens need 64 rows, with fewer the units give wrong numbers). Every thread unpacks the 32 weights of one or two words, 128 columns lie in the memory of the group at a time. Parts and tables as in expert. 64: keeps small sizes in the range of half; a2: first use in the buffer between the two matrices
template <int M, int R> static inline void many(device const Job *J, device const Use *U, device const half *X, device half *Y, constant Par &p, threadgroup half *W, uint3 G, uint T) {
    const int two = O_, K = O_ ? 128 : 24, WD = O_ ? 768 : 4096; device const Job &j = J[p.a[1] + G.y]; const int r0 = G.x * R, i0 = two ? 98304 : 0, g0 = T & 3;
    device const uint2 *sb = (device const uint2 *)j.p1 + i0; device const uchar *st = j.p1 + 8 * NG + i0; device const float *tb = (device const float *)(j.p1 + 9 * NG) + two * 2048;
    constexpr auto d = matmul2d_descriptor(M, R, 128, false, true, true, matmul2d_descriptor::mode::multiply_accumulate); matmul2d<d, execution_simdgroups<4>> op;
    typedef tensor<device half, extents<int, 128, M>, tensor_inline> TX; typedef tensor<threadgroup half, extents<int, 128, R>, tensor_inline> TW; auto c = op.template get_destination_cooperative_tensor<TX, TW, float>(); ALL for (ushort i = 0; i < c.get_capacity(); i++) c[i] = 0;
    for (int k = 0; k < K; k += 4) {
        ALL for (int h = 0; h < R / 32; h++) {
        const int r = (T >> 2) + h * 32, i = (r0 + r) * K + k + g0; const uint2 v = sb[i]; device const float *q = tb + st[i] * 8; const float z = q[0] * 64; const uint n = v.x, B = v.y; threadgroup half *o = W + r * 128 + g0 * 32;
        if (L_ == 3) {
            const uint C = j.p2[i0 + i], E = j.p3[i0 + i], m0 = ~B & E, m1 = (~B & C) | (B & ~C & E), m2 = B & (~C | E), m3 = B & C; const uint c1 = m0, c2 = c1 | m1, c3 = c2 | m2, v0 = m0, v1 = m1 ^ (n & c1), v2 = m2 ^ (n & c2), v3 = m3 ^ (n & c3), v4 = ~(n & (c3 | m3));
            const uint e = (v0 & 0x55555555u) | ((v1 & 0x55555555u) << 1), u = ((v0 >> 1) & 0x55555555u) | (v1 & 0xaaaaaaaau), f = (v2 & 0x55555555u) | ((v3 & 0x55555555u) << 1), h = ((v2 >> 1) & 0x55555555u) | (v3 & 0xaaaaaaaau);
            const uint y[4] = {(e & 0x33333333u) | ((f & 0x33333333u) << 2), (u & 0x33333333u) | ((h & 0x33333333u) << 2), ((e >> 2) & 0x33333333u) | (f & 0xccccccccu), ((u >> 2) & 0x33333333u) | (h & 0xccccccccu)}; const half s = half(.5f * z);
            ALL for (int g = 0; g < 8; g++) { const uint a = ((g < 4 ? y[g] : y[g - 4] >> 4) & 0x0f0f0f0fu) | (((v4 >> g) & 0x01010101u) << 4); const half4 w = (half4(as_type<uchar4>(a)) - 16.h) * s; o[g] = w.x; o[g + 8] = w.y; o[g + 16] = w.z; o[g + 24] = w.w; }
        } else {
            const uint C = L_ == 2 ? j.p2[i0 + i] : 0; const half u0 = half(q[L_ == 1 ? 1 : 3] * z), dc = L_ == 2 ? half(q[4] * z) - u0 : 0, db = half(q[L_ == 1 ? 2 : 5] * z) - u0, dd = L_ == 2 ? half(q[6] * z) - half(q[4] * z) - db : 0; const int far = int(q[7]);
            ALL for (int g = 0; g < 8; g++) { const half4 b = half4(as_type<uchar4>((B >> g) & 0x01010101u)); half4 w; if (L_ == 1) w = b * db + u0; else { const half4 a = half4(as_type<uchar4>((C >> g) & 0x01010101u)); w = (a * dd + db) * b + (a * dc + u0); } w = as_type<half4>(as_type<ushort4>(w) ^ (ushort4(as_type<uchar4>((n >> g) & 0x01010101u)) << 15)); o[g] = w.x; o[g + 8] = w.y; o[g + 16] = w.z; o[g + 24] = w.w; }
            if (far >= 0) o[far] = half((n >> far & 1 ? -6.f : 6.f) * z);
        } }
        threadgroup_barrier(mem_flags::mem_threadgroup); TW b(W, extents<int, 128, R>());
        TX a((device half *)X + (size_t)(j.use - p.a[2]) * (K * 32) + k * 32, extents<int, 128, M>(), array<int, 2>({1, K * 32})); op.run(a, b, c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    ALL for (ushort i = 0; i < c.get_capacity(); i++) { const auto q = c.get_multidimensional_index(i); const int t = q[1]; if (t >= j.n) continue; const float v = c[i] * (1 / 64.f); Y[(size_t)(j.use + t - (two ? 0 : p.a[2])) * WD + r0 + q[0]] = half(two ? v : act(v)); }
}
#define MANY(M) kernel void many##M(device const Job *J [[buffer(0)]], device const Use *U [[buffer(1)]], device const half *X [[buffer(2)]], device half *Y [[buffer(3)]], constant Par &p [[buffer(4)]], threadgroup half *W [[threadgroup(0)]], uint3 G [[threadgroup_position_in_grid]], uint T [[thread_index_in_threadgroup]]) { many<M, M == 16 ? 64 : 32>(J, U, X, Y, p, W, G, T); }
MANY(16) MANY(32) MANY(64)
// the inputs of the first matrix, copied in the order of the uses.  a0: first use
kernel void inputs(device const Use *U [[buffer(0)]], device const half *X [[buffer(1)]], device half *Y [[buffer(2)]], constant Par &p [[buffer(3)]], uint3 G [[threadgroup_position_in_grid]], uint T [[thread_index_in_threadgroup]]) { ((device half4x4 *)(Y + (size_t)G.x * 768))[T] = ((device const half4x4 *)(X + (size_t)U[p.a[0] + G.x].tok * 768))[T]; }
// index for 32 tokens (128 rows of 128 numbers) and 32 positions in one group of 128 threads. Parameters as in rank; positions after a token get a value too, but limit does not look at them
kernel void rankbig(device const half *q [[buffer(0)]], device const uchar *K [[buffer(1)]], device const float *w [[buffer(2)]], device float *s [[buffer(3)]], constant Par &p [[buffer(4)]], threadgroup half *W [[threadgroup(0)]], threadgroup half *S [[threadgroup(1)]], uint3 G [[threadgroup_position_in_grid]], uint T [[thread_index_in_threadgroup]]) {
    const int i0 = G.x * 32, end = p.a[0] + p.a[3] + p.a[4], i = i0 + (T >> 2), t0 = p.a[3] + G.y * 32; device const uchar *b = K + (size_t)min(i, end - 1) * p.a[2];      // a thread unpacks 32 numbers of one position
    ALL for (uint g = 0; g < 8; g++) { const uint l = (T & 3) * 8 + g; ((threadgroup half4 *)(W + (T >> 2) * 128))[l] = half4(O_ ? fp4(((device const ushort *)b)[l]) * scale8(b[64 + l / 4]) : float4(((device const half4 *)b)[l])); }
    threadgroup_barrier(mem_flags::mem_threadgroup); constexpr auto d = matmul2d_descriptor(128, 32, 128, false, true, true, matmul2d_descriptor::mode::multiply_accumulate); matmul2d<d, execution_simdgroups<4>> op;
    typedef tensor<device half, extents<int, 128, 128>, tensor_inline> TX; typedef tensor<threadgroup half, extents<int, 128, 32>, tensor_inline> TW; auto c = op.template get_destination_cooperative_tensor<TX, TW, float>(); ALL for (ushort x = 0; x < c.get_capacity(); x++) c[x] = 0;
    TX a((device half *)q + (size_t)t0 * 512, extents<int, 128, 128>()); TW e(W, extents<int, 128, 32>()); op.run(a, e, c); ALL for (ushort x = 0; x < c.get_capacity(); x++) { const auto z = c.get_multidimensional_index(x); S[z[1] * 32 + z[0]] = half(max(c[x], 0.f) * 0.04419417382415922f); }
    threadgroup_barrier(mem_flags::mem_threadgroup); ALL for (uint x = T; x < 1024; x += 128) { const int g = x >> 5, r = x & 31; if (i0 + r >= end || (int)G.y * 32 + g >= p.a[4]) continue; s[(size_t)(G.y * 32 + g) * p.a[1] + i0 + r] = dot(float4(S[g * 128 + r], S[g * 128 + 32 + r], S[g * 128 + 64 + r], S[g * 128 + 96 + r]), ((device const packed_float4 *)w)[t0 + g]); }
}
// attention of one token: 16 query heads, 64 positions at a time (their keys, then their values, in two halves of 128 numbers).  Parameters as in attend
kernel void attendbig(device const half *Q [[buffer(0)]], device const uchar *K [[buffer(1)]], device const uchar *V [[buffer(2)]], device const int *chosen [[buffer(3)]], device half *O [[buffer(4)]], constant Par &p [[buffer(5)]], threadgroup half *W [[threadgroup(0)]], threadgroup float *S [[threadgroup(1)]], threadgroup half *E [[threadgroup(2)]], POS) {
    const int t = G.y; device const int *L = chosen + (size_t)t * (MOST + 1); const int P = p.a[2] ? L[0] : p.a[0] + t + 1; threadgroup float F[16]; float top[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY}, sum[4] = {0, 0, 0, 0};      // a SIMD group looks after 4 heads
    constexpr auto d1 = matmul2d_descriptor(16, 64, 128, false, true, true, matmul2d_descriptor::mode::multiply_accumulate), d2 = matmul2d_descriptor(16, 128, 64, false, false, true, matmul2d_descriptor::mode::multiply_accumulate); matmul2d<d1, execution_simdgroups<4>> o1; matmul2d<d2, execution_simdgroups<4>> o2;
    typedef tensor<device half, extents<int, 128, 16>, tensor_inline> TQ; typedef tensor<threadgroup half, extents<int, 128, 64>, tensor_inline> TW; typedef tensor<threadgroup half, extents<int, 64, 16>, tensor_inline> TE;
    auto e = o1.template get_destination_cooperative_tensor<TQ, TW, float>(); auto a = o2.template get_destination_cooperative_tensor<TE, TW, float>(); auto b = o2.template get_destination_cooperative_tensor<TE, TW, float>(); ALL for (ushort i = 0; i < a.get_capacity(); i++) a[i] = b[i] = 0;
    TW w(W, extents<int, 128, 64>()); TE x(E, extents<int, 64, 16>());
    for (int j0 = 0; j0 < P; j0 += 64) {
        const int j = j0 + (T >> 1); const size_t i = (size_t)(p.a[2] ? L[1 + min(j, P - 1)] : min(j, P - 1)) * p.a[1]; threadgroup half4 *o = (threadgroup half4 *)(W + (T >> 1) * 128) + (T & 1) * 16;
        auto open = [&](device const uchar *k, int h) { ALL for (uint g = 0; g < 16; g++) { const uint q = (T & 1) * 16 + g; o[g] = O_ ? half4(fp4(((device const ushort *)k)[2 * q + h]) * scale8(k[128 + (q >> 2) * 2 + h])) : ((device const half4 *)k)[h * 32 + q]; } threadgroup_barrier(mem_flags::mem_threadgroup); };
        ALL for (ushort i = 0; i < e.get_capacity(); i++) e[i] = 0;
        for (int h = 0; h < 2; h++) { open(K + i, h); TQ q((device half *)Q + (size_t)t * 4096 + h * 128, extents<int, 128, 16>(), array<int, 2>({1, 256})); o1.run(q, w, e); threadgroup_barrier(mem_flags::mem_threadgroup); }
        ALL for (ushort i = 0; i < e.get_capacity(); i++) { const auto z = e.get_multidimensional_index(i); S[z[1] * 64 + z[0]] = e[i] / 16.f; } threadgroup_barrier(mem_flags::mem_threadgroup);
        ALL for (int g = 0; g < 4; g++) { const int h = sg * 4 + g; threadgroup float *s = S + h * 64; const float u = j0 + (int)l < P ? s[l] : -INFINITY, v = j0 + 32 + (int)l < P ? s[32 + l] : -INFINITY, m = max(top[g], simd_max(max(u, v))), y = exp(u - m), z = exp(v - m), f = exp(top[g] - m); E[h * 64 + l] = half(y); E[h * 64 + 32 + l] = half(z); sum[g] = sum[g] * f + simd_sum(y + z); top[g] = m; if (l == 0) F[h] = f; }
        threadgroup_barrier(mem_flags::mem_threadgroup); ALL for (ushort i = 0; i < a.get_capacity(); i++) { const float f = F[a.get_multidimensional_index(i)[1]]; a[i] *= f; b[i] *= f; }
        open(V + i, 0); o2.run(x, w, a); threadgroup_barrier(mem_flags::mem_threadgroup); open(V + i, 1); o2.run(x, w, b); threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (l == 0) ALL for (int g = 0; g < 4; g++) F[sg * 4 + g] = 1 / sum[g]; threadgroup_barrier(mem_flags::mem_threadgroup);
    ALL for (ushort i = 0; i < a.get_capacity(); i++) { const auto z = a.get_multidimensional_index(i); const int h = z[1]; device half *y = O + (size_t)t * 4096 + h * 256 + z[0]; y[0] = half(a[i] * F[h]); y[128] = half(b[i] * F[h]); }
}
