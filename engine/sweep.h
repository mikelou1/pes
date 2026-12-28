// Reads a prompt in one sweep. All its tokens are known, so the program goes through the model layer by layer with up to thousands of tokens at once:
//   - every expert that is not in RAM is read from the SSD at most once per sweep and used for all tokens that want it;
//   - while one layer is calculated, the SSD already reads what the next layers will most likely need;
//   - every core matrix is unpacked once for 64 tokens, every expert once for all its tokens;
//   - no second look (nothing is missing that was worth waiting for) and no output layer (the next word is known).
// The state of a token (48 KB) lies in the RAM of the experts, which is given back after the prompt.
// The result is what the writing part needs: keys, values, states and convolution rings up to the last token, the MTP head's keys, and the scores of the experts.
#pragma once
#include "gpu.h"
#include <dlfcn.h>
static constexpr int NB = 72;                                                                    // tokens per step of the core
#ifdef __aarch64__
static constexpr int PK = 4;                                                                     // tokens per loop of the matrices
static inline void spack(const int8_t *const *q, int n, int C, int32_t *o) { for (int m = 0; m < n; m++) memcpy(o + (size_t)m * (C / 4), q[m], C); }
static inline const int32_t *sat(const int32_t *p, int v) { return p + v; }
template <int M> static void dense_(const uint8_t *w, int nv, const int32_t *x, int C4, int32_t (*o)[16]) {
    Acc<M> A; for (int m = 0; m < M; m++) for (int i = 0; i < 4; i++) A.a[m][i] = vld1q_s32(o[m] + 4 * i); for (int v = 0; v < nv; v += 4, w += 256) { int8x16_t X[M]; for (int m = 0; m < M; m++) X[m] = vld1q_s8((const int8_t *)(x + (size_t)m * C4 + v)); uint8x16x4_t t = vld1q_u8_x4(w); A.template add<0>(t.val, X); t = vld1q_u8_x4(w + 64); A.template add<1>(t.val, X); t = vld1q_u8_x4(w + 128); A.template add<2>(t.val, X); t = vld1q_u8_x4(w + 192); A.template add<3>(t.val, X); }
    for (int m = 0; m < M; m++) for (int i = 0; i < 4; i++) vst1q_s32(o[m] + 4 * i, A.a[m][i]); }
static void dense(int M, const uint8_t *w, int nv, const int32_t *x, int C4, int32_t (*o)[16]) { switch (M) { case 1: dense_<1>(w, nv, x, C4, o); break; case 2: dense_<2>(w, nv, x, C4, o); break; case 3: dense_<3>(w, nv, x, C4, o); break; default: dense_<4>(w, nv, x, C4, o); } }
template <int B> static void unq(const uint8_t *c, const uint8_t *lut, int nv, uint8_t *o) {
    const uint8x16_t lo = vld1q_u8(SP.lo[B]), hi = vld1q_u8(SP.hi[B]), ms = vdupq_n_u8((1 << B) - 1); const int8x16_t sr = vld1q_s8(SP.r[B]), sl = vld1q_s8(SP.l[B]); const uint8x16x4_t T = vld1q_u8_x4(lut); const uint8x16x2_t T2 = {{T.val[0], T.val[1]}};
    for (int i = 0; i < nv * 4; i++) { const uint8x16_t r = vld1q_u8(c + i * 2 * B), q = vandq_u8(vorrq_u8(vshlq_u8(vqtbl1q_u8(r, lo), sr), vshlq_u8(vqtbl1q_u8(r, hi), sl)), ms); vst1q_u8(o + 16 * i, B <= 4 ? vqtbl1q_u8(T.val[0], q) : B == 5 ? vqtbl2q_u8(T2, q) : vqtbl4q_u8(T, q)); } }
static void unpack_q(const Mat &A, const uint8_t *c, int nv, uint8_t *o) { switch (A.b) { case 2: unq<2>(c, A.lut, nv, o); break; case 3: unq<3>(c, A.lut, nv, o); break; case 4: unq<4>(c, A.lut, nv, o); break; case 5: unq<5>(c, A.lut, nv, o); break; default: unq<6>(c, A.lut, nv, o); } }
template <int L> static void une(const uint8_t *const *p, const Lut &T, int nv, uint8_t *o) {
    const uint8x16x2_t lut = vld1q_u8_x2(T.t[L - 1]); const uint8x16_t bit = vld1q_u8(BT.bit), ms = vdupq_n_u8((2 << L) - 1); uint8x16_t ix[8]; for (int j = 0; j < 8; j++) ix[j] = vld1q_u8(BT.ix[j]);
    for (int v = 0; v < nv; v += 2) { uint8x16_t P[5]; for (int i = 0; i <= L; i++) P[i] = vld1q_u8(p[i] + v * 8); for (int j = 0; j < 8; j++) { uint8x16_t q = vtstq_u8(vqtbl1q_u8(P[L], ix[j]), bit); for (int k = L - 1; k >= 0; k--) q = vsliq_n_u8(vtstq_u8(vqtbl1q_u8(P[k], ix[j]), bit), q, 1); q = vandq_u8(q, ms); vst1q_u8(o + v * 64 + j * 16, L <= 3 ? vqtbl1q_u8(lut.val[0], q) : vqtbl2q_u8(lut, q)); } } }
#else
static constexpr int PK = 12;
static inline void spack(const int8_t *const *q, int n, int C, int32_t *o) { for (int m = 0; m < n; m++) { const int32_t *s = (const int32_t *)q[m]; for (int v = 0; v < C / 4; v++) o[(size_t)v * PK + m] = s[v]; } }
static inline const int32_t *sat(const int32_t *p, int v) { return p + (size_t)v * PK; }
template <int M> static void dense_(const uint8_t *w, int nv, const int32_t *x, int32_t (*o)[16]) {
    I a[M]; for (int m = 0; m < M; m++) a[m] = _mm512_loadu_si512(o[m]);
    for (int v = 0; v < nv; v++, x += PK) { const I ww = _mm512_loadu_si512(w + (size_t)v * 64);
        #pragma GCC unroll 12
        for (int m = 0; m < M; m++) a[m] = _mm512_dpbusd_epi32(a[m], ww, _mm512_set1_epi32(x[m])); }
    for (int m = 0; m < M; m++) _mm512_storeu_si512(o[m], a[m]); }
static void dense(int M, const uint8_t *w, int nv, const int32_t *x, int, int32_t (*o)[16]) { switch (M) {
    #define Q(m) case m: dense_<m>(w, nv, x, o); break;
    Q(1) Q(2) Q(3) Q(4) Q(5) Q(6) Q(7) Q(8) Q(9) Q(10) Q(11) default: dense_<12>(w, nv, x, o);
    #undef Q
    } }
static void unpack_q(const Mat &A, const uint8_t *c, int nv, uint8_t *o) { const int B = A.b; const I pi = _mm512_load_si512(SP.p[B]), ms = _mm512_load_si512(SP.m[B]), lut = _mm512_load_si512(A.lut); for (int v = 0; v < nv; v++) _mm512_storeu_si512(o + (size_t)v * 64, _mm512_permutexvar_epi8(_mm512_multishift_epi64_epi8(ms, _mm512_permutexvar_epi8(pi, _mm512_loadu_si512(c + (size_t)v * 8 * B))), lut)); }
template <int L> static void une(const uint8_t *const *p, const Lut &T, int nv, uint8_t *o) { const bool u = L == 1; const I c0 = u ? _mm512_set1_epi8(T.c0) : _mm512_setzero_si512(), ch = _mm512_set1_epi8(u ? T.ch : 1), cl = _mm512_set1_epi8(u ? T.cl : 2), c2 = _mm512_set1_epi8(4), c3 = _mm512_set1_epi8(8), c4 = _mm512_set1_epi8(16), lut = _mm512_load_si512(T.t[L - 1]); for (int v = 0; v < nv; v++) _mm512_storeu_si512(o + (size_t)v * 64, unpack<L>(p, v * 8, c0, ch, cl, c2, c3, c4, lut)); }
#endif
struct Set { int C = 0; int8_t *q = nullptr; Vec8 v[NB]; int32_t *pk = nullptr; };                // the inputs of up to NB tokens at 8 bits
struct MJ { const Mat *A; const Set *x; float *y; int ys; };
static void mblock(const MJ &j, int i, int n, uint8_t *buf) {                                    // block i of a core matrix (16 rows) for n tokens
    const Mat &A = *j.A; const int s = i / (A.R / 16), r = i % (A.R / 16), C4 = j.x->C / 4; const size_t tile = (size_t)C4 * PK; alignas(64) int32_t o[PK][16];
    if (A.b == 8) { const uint8_t *c = A.c + (size_t)r * A.C * 16; const float *sc = A.sc + (size_t)r * A.C / 8, *z = A.z + (size_t)r * A.C / 8;
        for (int a = 0; a < n; a += PK) { const int M = std::min(PK, n - a); F t[PK]; for (int m = 0; m < M; m++) t[m] = _mm512_setzero_ps(); const int32_t *x = j.x->pk + a / PK * tile;
            for (int g = 0; g < A.C / 128; g++) { memset(o, 0, sizeof o); dense(M, c + g * 2048, 32, sat(x, g * 32), C4, o); const F S = _mm512_loadu_ps(sc + g * 16), zz = _mm512_loadu_ps(z + g * 16); for (int m = 0; m < M; m++) { const Vec8 &v = j.x->v[a + m]; t[m] = _mm512_fmadd_ps(_mm512_mul_ps(S, _mm512_set1_ps(v.s[g])), _mm512_fnmadd_ps(zz, _mm512_set1_ps(v.sum[g]), _mm512_cvtepi32_ps(_mm512_loadu_si512(o[m]))), t[m]); } }
            for (int m = 0; m < M; m++) _mm512_storeu_ps(j.y + (size_t)(a + m) * j.ys + r * 16, t[m]); } return; }
    const int cs = A.C / A.S, nv = cs / 4, g0 = s * cs / 128, ng = std::max(1, cs / 128); unpack_q(A, A.c + (size_t)i * A.blk(), nv, buf); const F sc = _mm512_mul_ps(_mm512_loadu_ps(A.sc + r * 16), _mm512_set1_ps(A.unit));
    for (int a = 0; a < n; a += PK) { const int M = std::min(PK, n - a); for (int m = 0; m < M; m++) { int32_t t = 0; for (int g = 0; g < ng; g++) t += j.x->v[a + m].sum[g0 + g]; for (int k = 0; k < 16; k++) o[m][k] = -128 * t; }
        dense(M, buf, nv, sat(j.x->pk + a / PK * tile, s * nv), C4, o); for (int m = 0; m < M; m++) _mm512_storeu_ps(j.y + (size_t)(a + m) * j.ys + s * A.R + r * 16, _mm512_mul_ps(_mm512_mul_ps(sc, _mm512_set1_ps(j.x->v[a + m].s[0])), _mm512_cvtepi32_ps(_mm512_loadu_si512(o[m])))); }
}
static void xblock(const Exp &e, bool down, int r, int n, const Vec8 *const *v, const int32_t *pk, float *y, int ys, uint8_t *buf) {      // block r of an expert for n tokens
    const Lut &T = down ? *e.ld : *e.lg; const size_t v0 = down ? GUV + r * 128 : r * 512; const uint16_t *sc = e.sc + (down ? 16384 + r * 64 : r * 256); const int ng = down ? 4 : 16, C4 = ng * 32, L = (int)(v0 / 6144) < e.part ? e.L : e.L - 1; const uint8_t *p[5]; for (int i = 0; i <= L; i++) p[i] = e.p[i][v0 / 6144] + v0 % 6144 * 8;
    switch (L) { case 1: une<1>(p, T, C4, buf); break; case 2: une<2>(p, T, C4, buf); break; case 3: une<3>(p, T, C4, buf); break; default: une<4>(p, T, C4, buf); } F S[16]; for (int g = 0; g < ng; g++) S[g] = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(sc + g * 16))); alignas(64) int32_t o[PK][16];
    for (int a = 0; a < n; a += PK) { const int M = std::min(PK, n - a); F t[PK]; for (int m = 0; m < M; m++) t[m] = _mm512_setzero_ps(); const int32_t *x = pk + (size_t)(a / PK) * C4 * PK;
        for (int g = 0; g < ng; g++) { for (int m = 0; m < M; m++) _mm512_storeu_si512(o[m], _mm512_set1_epi32(-128 * v[a + m]->sum[g])); dense(M, buf + (size_t)g * 2048, 32, sat(x, g * 32), C4, o); for (int m = 0; m < M; m++) t[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_loadu_si512(o[m])), S[g], t[m]); }
        for (int m = 0; m < M; m++) _mm512_storeu_ps(y + (size_t)(a + m) * ys + r * 16, _mm512_mul_ps(t[m], _mm512_set1_ps(v[a + m]->s[0] * T.unit[L - 1]))); }
}
struct Pr { int a[8] = {}; float f[2] = {}; };                                                    // the numbers a step of the graphics card gets
struct Sweep {
    static constexpr int DB = 16, XT = 48; static constexpr size_t MEM = 20 << 20; Sim &Z; Net &N; Ram &R; const Rows &W; int C = 0, p0 = 0, cur = 0; bool routed = false; std::atomic<bool> *halt = nullptr;
    float *nm, *yd, *yu, *xx, *qr, *yz, *yab, *go, *yo, *yq, *ykv, *yix, *yr, *shg, *shy, *vp; Set VA, VB, VX, VG, VO, VS; float ia[NB][4], de[NB][32], be[NB][32], sgt[NB]; std::vector<int> sel[NB]; size_t bytes = 0;
    // one memory for both: processor and graphics part take experts from the same queue. The processor adds up in its own rows (oc), because the graphics part adds to those of the tokens
    struct Part { int x, a, b; };                                                                 // tokens [a, b) of an expert
    bool both() const { return gp && ga.unified && TP.T > 2 && !getenv("GPUONLY"); } std::vector<int> oc; std::vector<uint8_t> os; std::vector<Part> pq; std::atomic<bool> qk{false}; long trow = 0; void qlock() { while (qk.exchange(true, std::memory_order_acquire)) _mm_pause(); } void qfree() { qk.store(false, std::memory_order_release); }
    float *co(int i) const { return (float *)(R.pool + (size_t)oc[i / 6] * BL) + i % 6 * HD; }
    bool grab(Part &q) {                                                                          // the processor takes from the end: small experts
        qlock(); bool ok = true; if (!pq.empty()) { q = pq.back(); pq.pop_back(); } else if (rn.load() > rt.load()) { q = rq[--rn]; Xp &x = xp[q.x]; trow -= x.n; const int m = (x.n + XT - 1) / XT; x.left = m; for (int i = 0; i < m; i++) { const Part a = {q.x, (int)((long)x.n * i / m), (int)((long)x.n * (i + 1) / m)}; if (i) pq.push_back(a); else q = a; } } else ok = false; qfree(); return ok; }
    std::vector<int> tb, eb; std::vector<Vec8> vm; std::vector<std::array<float, 4>> inj; std::vector<std::array<float, 8>> gw, vb, vr; std::vector<std::array<int16_t, 8>> ix; std::unique_ptr<std::atomic<bool>[]> lk; int lkn = 0;
    double tcore = 0, texp = 0, twait = 0, tend = 0, mb = 0, price = 1; long nread = 0, ncalc = 0, nskip = 0;
    float *hy(int i) const { return (float *)(R.pool + (size_t)tb[i] * BL); } float *mo(int i) const { return hy(i) + H4; } uint8_t *raw(int i) const { return (uint8_t *)(hy(i) + H4 + HD); }
    uint8_t *mem = nullptr; template <class X> X *big(size_t n) { n = (n * sizeof(X) + 4095) & ~(size_t)4095; if (!mem) mem = huge(MEM); if (bytes + n > MEM) abort(); X *p = (X *)(mem + bytes); bytes += n; return p; }
    void set(Set &s, int C_) { s.C = C_; s.q = big<int8_t>((size_t)NB * C_); for (int m = 0; m < NB; m++) s.v[m].q = s.q + (size_t)m * C_; s.pk = big<int32_t>((size_t)(NB + PK - 1) / PK * PK * (C_ / 4)); }
    Sweep(Sim &z, const Rows &w, int card = 0) : Z(z), N(z.N), R(z.R), W(w) { bf.resize(NK); if (card && gopen(card)) return; nm = big<float>(NB * H4); yd = big<float>(NB * 1024); yu = big<float>(NB * H4); xx = big<float>(NB * HD); qr = big<float>((NB + 9) * H4); yz = big<float>(NB * 4096); yab = big<float>(NB * 64); go = big<float>(NB * 4096); yo = big<float>(NB * HD); yq = big<float>(NB * H4); ykv = big<float>(NB * 1024); yix = big<float>(NB * 640); yr = big<float>(NB * 512); shg = big<float>(NB * 1024); shy = big<float>(NB * HD); vp = yz; set(VA, H4); set(VB, 256); set(VX, HD); set(VG, HD); set(VO, 4096); set(VS, 512); }
    // ---------------------------------------------------------------- the core on the processor
    static uint8_t *scratch(int at = 0) { static thread_local uint8_t *b = huge(2 << 20); return b + ((size_t)at << 10); }      // 2 MB for every thread: 0 weights of a block, 64 inputs, 192 outputs, 832 attention
    void pack(std::initializer_list<Set *> L, int n) { struct P { Set *s; int g, a; }; static std::vector<P> t; t.clear(); for (Set *s : L) for (int g = 0; g < n; g += PK) t.push_back({s, g, 0}); TP.run([&](int q) { for (size_t i = q; i < t.size(); i += TP.T) { const int g = t[i].g, M = std::min(PK, n - g); const int8_t *x[PK]; for (int m = 0; m < M; m++) x[m] = t[i].s->v[g + m].q; spack(x, M, t[i].s->C, t[i].s->pk + (size_t)g * (t[i].s->C / 4)); } }); }
    void mats(std::initializer_list<MJ> L, int n) { const MJ *j = L.begin(); int at[8] = {0}, k = 0; for (auto &x : L) { at[k + 1] = at[k] + x.A->nb(); k++; } std::atomic<int> nx{0}; TP.run([&](int) { uint8_t *b = scratch(); for (;;) { int i = nx.fetch_add(2, std::memory_order_relaxed); const int e = std::min(i + 2, at[k]); if (i >= at[k]) return; for (; i < e; i++) { int q = 0; while (i >= at[q + 1]) q++; mblock(j[q], i - at[q], n, b); } } }); }
    template <class A, class B> void gate(const Gate &g, int c0, int n, A &&pre, B &&post, float (*ij)[4]) {
        each(n, [&](int m) { float *h0 = hy(c0 + m), *n0 = nm + (size_t)m * H4; alignas(64) float r[H4]; float part[4][4]; for (int s = 0; s < 4; s++) { pre(m, s); Net::rms(h0 + s * HD, g.w1 + s * HD, n0 + s * HD, HD); for (int q = 0; q < 4; q++) part[s][q] = doth(n0 + s * HD, g.iw + q * H4 + s * HD, HD); } rotate(n0, N.s8192, r, H4); round8(r, H4, VA.v[m]); for (int q = 0; q < 4; q++) ij[m][q] = 2 / (1 + std::exp(-(part[0][q] + part[1][q] + part[2][q] + part[3][q]) / 4)); }); mk(1);
        pack({&VA}, n); mk(16); mats({{g.dn, &VA, yd, 1024}}, n); mk(2);
        each(n, [&](int m) { float *a = yd + m * 1024; for (int k = 0; k < 256; k += 16) { F t = _mm512_loadu_ps(a + k); for (int s = 1; s < g.dn->S; s++) t = _mm512_add_ps(t, _mm512_loadu_ps(a + s * 256 + k)); _mm512_storeu_ps(a + k, silu512(_mm512_mul_ps(t, _mm512_set1_ps(.25f)))); } alignas(64) float r[256]; rotate(a, N.s256, r, 256); round8(r, 256, VB.v[m]); }); mk(3);
        pack({&VB}, n); mk(16); mats({{g.up, &VB, yu, H4}}, n); mk(4);
        each(n, [&](int m) { const float *u = yu + (size_t)m * H4, *b = nm + (size_t)m * H4; float *x = xx + m * HD; for (int k = 0; k < HD; k += 16) { F t = _mm512_setzero_ps(); for (int s = 0; s < 4; s++) t = _mm512_fmadd_ps(sig512(_mm512_loadu_ps(u + s * HD + k)), _mm512_loadu_ps(b + s * HD + k), t); _mm512_storeu_ps(x + k, _mm512_mul_ps(t, _mm512_set1_ps(.25f))); } post(m); }); mk(5);
    }
    static void fold(uint16_t *B, const float *const *K, const float *const *D, const float *dc, int n) {      // state = decay x state + the updates of n tokens
        float c[RG], A = 1; for (int i = n - 1; i >= 0; i--) { c[i] = A; A *= dc[i]; } const F cc = _mm512_set1_ps(A);
        for (int a = 0; a < 128; a++) { F w[RG]; for (int i = 0; i < n; i++) w[i] = _mm512_set1_ps(c[i] * K[i][a]); uint16_t *s = B + a * 128; for (int b = 0; b < 128; b += 16) { F x = _mm512_mul_ps(cc, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(s + b)))); for (int i = 0; i < n; i++) x = _mm512_fmadd_ps(w[i], _mm512_loadu_ps(D[i] + b), x); _mm256_storeu_si256((__m256i *)(s + b), _mm512_cvtps_ph(x, 0)); } }
    }
    void settle(int p) {                                                                         // works the open updates of the writing part into the states
        for (int l = 0; l < QL; l++) { const Lay &y = N.L[l]; if (!y.lin) continue; const int b0 = N.bp[y.li], n = p - b0; if (n > 0) { const size_t lr = (size_t)y.li * RG; TP.run([&](int t) { for (int h = 32 * t / TP.T; h < 32 * (t + 1) / TP.T; h++) { const float *K[RG], *D[RG]; float dc[RG]; for (int i = 0; i < n; i++) { const size_t r = lr + (b0 + i) % RG; K[i] = N.uk + r * 2048 + h / 2 * 128; D[i] = N.ud + r * 4096 + h * 128; dc[i] = N.udc[r * 32 + h]; } fold(N.S16 + ((size_t)y.li * 32 + h) * 16384, K, D, dc, n); } }); } N.bp[y.li] = p; }
    }
    void head(const Lay &y, int h, int n) {                                                      // one head of the gated delta attention for n tokens in a row
        float *mem = (float *)scratch(832); float (*v)[3][128] = (float (*)[3][128])mem, (*x)[128] = (float (*)[128])(mem + NB * 384), (*ms)[128] = (float (*)[128])(mem + NB * 512); uint16_t *B = N.S16 + ((size_t)y.li * 32 + h) * 16384; const int ch[3] = {h / 2 * 128, 2048 + h / 2 * 128, 4096 + h * 128};
        for (int m = 0; m < n; m++) { const float *q = qr + (size_t)m * H4; for (int i = 0; i < 3; i++) for (int k = 0; k < 128; k += 16) { F s = _mm512_setzero_ps(); for (int j = 0; j < 4; j++) s = _mm512_fmadd_ps(_mm512_loadu_ps(y.cw + j * H4 + ch[i] + k), _mm512_loadu_ps(q + (size_t)j * H4 + ch[i] + k), s); _mm512_storeu_ps(v[m][i] + k, silu512(s)); }
            const F sq = _mm512_set1_ps(1 / std::sqrt(dotf(v[m][0], v[m][0], 128) + 1e-6f) / std::sqrt(128.f)), sk = _mm512_set1_ps(1 / std::sqrt(dotf(v[m][1], v[m][1], 128) + 1e-6f)); for (int k = 0; k < 128; k += 16) { _mm512_storeu_ps(v[m][0] + k, _mm512_mul_ps(_mm512_loadu_ps(v[m][0] + k), sq)); _mm512_storeu_ps(v[m][1] + k, _mm512_mul_ps(_mm512_loadu_ps(v[m][1] + k), sk)); } }
        for (int a = 0; a < n; a += DB) { const int g = std::min(DB, n - a); const float *kq[2 * DB]; F pq[2 * DB][8]; const float *K[DB], *D[DB]; float dc[DB]; for (int i = 0; i < g; i++) { kq[2 * i] = v[a + i][1]; kq[2 * i + 1] = v[a + i][0]; K[i] = v[a + i][1]; D[i] = x[a + i]; dc[i] = de[a + i][h]; } Net::scan_n(B, kq, pq, 2 * g);
            for (int i = 0; i < g; i++) { const int m = a + i; const float *k = v[m][1], *q = v[m][0]; float A = 1, c[DB]; for (int j = i - 1; j >= 0; j--) { c[j] = A; A *= dc[j]; } const F cc = _mm512_set1_ps(A); F s[8], o[8]; for (int b = 0; b < 8; b++) { s[b] = _mm512_mul_ps(cc, pq[2 * i][b]); o[b] = _mm512_mul_ps(cc, pq[2 * i + 1][b]); }
                for (int j = 0; j < i; j++) { const F f = _mm512_set1_ps(c[j] * dotf(k, K[j], 128)), z = _mm512_set1_ps(c[j] * dotf(q, K[j], 128)); for (int b = 0; b < 8; b++) { const F d = _mm512_loadu_ps(D[j] + b * 16); s[b] = _mm512_fmadd_ps(f, d, s[b]); o[b] = _mm512_fmadd_ps(z, d, o[b]); } }
                const F dd = _mm512_set1_ps(dc[i]), be_ = _mm512_set1_ps(be[m][h]), qk = _mm512_set1_ps(dotf(q, k, 128)); for (int b = 0; b < 8; b++) { const F e = _mm512_mul_ps(_mm512_fnmadd_ps(s[b], dd, _mm512_loadu_ps(v[m][2] + b * 16)), be_); _mm512_storeu_ps(x[m] + b * 16, e); _mm512_storeu_ps(ms[m] + b * 16, _mm512_fmadd_ps(qk, e, _mm512_mul_ps(dd, o[b]))); } }
            fold(B, K, D, dc, g); }
        for (int m = 0; m < n; m++) { float *g = go + (size_t)m * 4096 + h * 128; const float *z = yz + (size_t)m * 4096 + h * 128; Net::rms(ms[m], y.nw, g, 128); for (int b = 0; b < 128; b += 16) _mm512_storeu_ps(g + b, _mm512_mul_ps(_mm512_loadu_ps(g + b), sig512(_mm512_loadu_ps(z + b)))); }
    }
    void ngram(const Lay &y, int c0, int n) {
        const int p = p0 + c0; for (int j = 0; j < 9; j++) { const int q = p - 9 + j; if (q >= 0) memcpy(qr + (size_t)j * H4, N.pring + (size_t)(q % RG) * H4, H4 * 4); else memset(qr + (size_t)j * H4, 0, H4 * 4); }
        each(n, [&](int m) { alignas(64) float t[HD]; Rows::wide(raw(c0 + m) + 4096, t); round8(t, HD, VG.v[m], true); }); pack({&VG}, n); mats({{y.kp, &VG, yu, H4}, {y.vp, &VG, yo, HD}}, n);
        each(n, [&](int m) { float *h = hy(c0 + m); alignas(64) float k[HD], q[HD], gv[HD]; float *r = qr + (size_t)(m + 9) * H4; const float *a = yu + (size_t)m * H4, *b = yo + m * HD; for (int s = 0; s < 4; s++) { Net::rms(a + s * HD, y.nk + s * HD, k, HD); Net::rms(h + s * HD, y.nq + s * HD, q, HD); float g = dotf(k, q, HD) / std::sqrt((float)HD); g = (g < 0 ? -1.f : 1.f) * std::sqrt(std::max(std::fabs(g), 1e-6f)); const F f = _mm512_set1_ps(1 / (1 + std::exp(-g))); for (int i = 0; i < HD; i += 16) { const F x = _mm512_mul_ps(f, _mm512_loadu_ps(b + i)); _mm512_store_ps(gv + i, x); _mm512_storeu_ps(h + s * HD + i, _mm512_add_ps(_mm512_loadu_ps(h + s * HD + i), x)); } Net::rms(gv, y.nc + s * HD, r + s * HD, HD); } });
        each(n, [&](int m) { float *h = hy(c0 + m); for (int k = 0; k < H4; k += 16) { F s = _mm512_setzero_ps(); for (int j = 0; j < 4; j++) s = _mm512_fmadd_ps(_mm512_loadu_ps(y.pw + j * H4 + k), _mm512_loadu_ps(qr + (size_t)(m + j * 3) * H4 + k), s); _mm512_storeu_ps(h + k, _mm512_add_ps(_mm512_loadu_ps(h + k), silu512(s))); } });
        for (int j = std::max(0, n - 9); j < n; j++) memcpy(N.pring + (size_t)((p + j) % RG) * H4, qr + (size_t)(j + 9) * H4, H4 * 4);
    }
    void tile(int l, int c0, int n) { mk(0);                                                            // one layer without its experts, for n tokens from place c0 of the block on
        const Lay &y = N.L[l]; const int p = p0 + c0; const auto pre = [&](int m, int s) { if (l) Net::add1(hy(c0 + m) + s * HD, mo(c0 + m), inj[c0 + m][s]); }; const auto no = [](int, int) {}; const auto post = [&](int m) { alignas(64) float r[HD]; rotate(xx + m * HD, N.s2048, r, HD); round8(r, HD, VX.v[m]); if (y.lin) round8(xx + m * HD, HD, VG.v[m], true); };
        if (y.kp) { each(n, [&](int m) { for (int s = 0; s < 4; s++) pre(m, s); }); ngram(y, c0, n); gate(y.a, c0, n, no, post, ia); } else gate(y.a, c0, n, pre, post, ia);
        if (y.lin) {
            const size_t lr = (size_t)y.li * RG; for (int j = 0; j < 3; j++) { const int q = p - 3 + j; if (q >= 0) memcpy(qr + (size_t)j * H4, N.ring + (lr + q % RG) * H4, H4 * 4); else memset(qr + (size_t)j * H4, 0, H4 * 4); }
            pack({&VX, &VG}, n); mk(16); mats({{y.qkv, &VX, qr + 3 * H4, H4}, {y.z, &VX, yz, 4096}, {y.ab, &VG, yab, 64}}, n); mk(6);
            for (int m = 0; m < n; m++) for (int k = 0; k < 32; k += 16) { const float *c = yab + m * 64; const F x = _mm512_add_ps(_mm512_loadu_ps(c + k), _mm512_loadu_ps(y.dt + k)); alignas(64) float t[16]; _mm512_store_ps(t, x); for (int i = 0; i < 16; i++) t[i] = t[i] > 20 ? t[i] : std::log1p(std::exp(t[i])); _mm512_storeu_ps(de[m] + k, exp512(_mm512_mul_ps(_mm512_sub_ps(_mm512_setzero_ps(), _mm512_loadu_ps(y.Al + k)), _mm512_load_ps(t)))); _mm512_storeu_ps(be[m] + k, sig512(_mm512_loadu_ps(c + 32 + k))); } mk(7);
            std::atomic<int> nx{0}; TP.run([&](int) { for (int h; (h = nx.fetch_add(1)) < 32;) head(y, h, n); }); N.bp[y.li] = p + n; for (int j = std::max(0, n - 3); j < n; j++) memcpy(N.ring + (lr + (p + j) % RG) * H4, qr + (size_t)(j + 3) * H4, H4 * 4); mk(8);
        } else {
            pack({&VX}, n); mats({{y.q, &VX, yq, H4}, {y.kv, &VX, ykv, 1024}, {y.ix, &VX, yix, 640}}, n); mk(18); each(n, [&](int m) { N.keys(y, m, p + m); }); const bool far = N.IG; if (far) for (int m = 0; m < n; m++) N.igroup(y, m, p + m); if (far && p + n > Net::PICK * 4) each(n, [&](int m) { N.choose(y, m, p + m, sel[m]); }); else for (auto &x : sel) x.clear();
            std::atomic<int> nx{0}; TP.run([&](int) { for (int i; (i = nx.fetch_add(1)) < 4 * n;) N.attend(y, i % 4 * 4, i / 4, p + i / 4, far ? &sel[i / 4] : nullptr); }); mk(9);
        }
        each(n, [&](int m) { alignas(64) float r[4096]; rotate(go + (size_t)m * 4096, N.s4096, r, 4096); round8(r, 4096, VO.v[m]); }); pack({&VO}, n); mk(10); mats({{y.out, &VO, yo, HD}}, n); mk(11);
        gate(y.m, c0, n, [&](int m, int s) { Net::add1(hy(c0 + m) + s * HD, yo + m * HD, ia[m][s]); }, [&](int m) { alignas(64) float r[HD]; const float *x = xx + m * HD; rotate(x, N.s2048, r, HD); round8(r, HD, VX.v[m]); round8(x, HD, VG.v[m], true); sgt[m] = 1 / (1 + std::exp(-dotf(x, y.sg, HD))); Vec8 &v = vm[c0 + m]; int8_t *q = v.q; v = VX.v[m]; v.q = q; memcpy(q, VX.v[m].q, HD); }, (float (*)[4])&inj[c0]);
        pack({&VX, &VG}, n); mats({{y.rt, &VG, yr, 512}, {y.gu, &VX, shg, 1024}}, n); each(n, [&](int m) { middle(shg + m * 1024, VS.v[m]); }); pack({&VS}, n); mats({{y.sd, &VS, shy, HD}}, n); mk(12);
        each(n, [&](int m) { const int i = c0 + m; float *o = mo(i); const F s = _mm512_set1_ps(sgt[m]); for (int k = 0; k < HD; k += 16) _mm512_storeu_ps(o + k, _mm512_mul_ps(s, _mm512_loadu_ps(shy + m * HD + k))); picks(l, i, yr + m * 512); }); mk(17);
    }
    void picks(int l, int i, const float *a) { const Cfg &c = R.c; const float *lb = N.L[l].lb; Net::pick(a, nullptr, ix[i].data(), gw[i].data()); for (int k = 0; k < 8; k++) { const int e = ix[i][k]; const double w = gw[i][k] * std::exp(a[256 + e] + lb[e]), d = Dlow(c, w, l); vr[i][k] = d; vb[i][k] = std::max(Dskip(c, w, l) - d * c.er[1], 0.0); } }
    void middle(const float *g, Vec8 &o) const { alignas(64) float t[512], r[512]; for (int k = 0; k < 512; k += 16) _mm512_store_ps(t + k, _mm512_mul_ps(silu512(_mm512_loadu_ps(g + k)), _mm512_loadu_ps(g + 512 + k))); rotate(t, N.s512, r, 512); round8(r, 512, o); }
    // ---------------------------------------------------------------- experts: what is needed, what is read, who calculates
    struct Buf { int a = 0, b = 0, st = 0; std::vector<int> bl; }; std::vector<Buf> bf;        // parts [a, b) of an expert on the way from the SSD: st 1 wanted, 2 being read, 3 there
    struct Xp { std::vector<int> pcs; int k = 0, n = 0, L = 0; const int *who = nullptr; Exp e; std::vector<int> held; std::atomic<int> left{0}; }; Xp xp[NE]; int xof[NE];
    std::vector<Part> rq; std::atomic<int> rn{0}, rt{0}, open{0}; std::vector<int> who; std::mutex mx; std::condition_variable cv; std::deque<int> want; std::vector<std::pair<int, int>> sp[NL]; size_t si[NL]; int sl = 0, floor_ = 0; bool quit = false; double cap0 = 0; std::vector<std::thread> rd_;
    void calc(const Part &q) {                                                                   // an expert for some of its tokens
        Xp &x = xp[q.x]; const int n = q.b - q.a; float *g = (float *)scratch(192), *y = g + XT * 1024; int32_t *pk = (int32_t *)scratch(64); int8_t *hq = (int8_t *)scratch(168); static thread_local Vec8 h[XT]; const Vec8 *v[XT], *w[XT]; uint8_t *b = scratch();
        const auto pk_ = [&](const Vec8 *const *a, int Cc) { for (int i = 0; i < n; i += PK) { const int8_t *t[PK]; const int M = std::min(PK, n - i); for (int m = 0; m < M; m++) t[m] = a[i + m]->q; spack(t, M, Cc, pk + (size_t)i * (Cc / 4)); } };
        for (int i = 0; i < n; i++) { v[i] = &vm[x.who[q.a + i] >> 3]; h[i].q = hq + i * 512; w[i] = &h[i]; } pk_(v, HD); for (int r = 0; r < 64; r++) xblock(x.e, false, r, n, v, pk, g, 1024, b); for (int i = 0; i < n; i++) middle(g + i * 1024, h[i]); pk_(w, 512); for (int r = 0; r < 128; r++) xblock(x.e, true, r, n, w, pk, y, HD, b);
        for (int i = 0; i < n; i++) { const int t = x.who[q.a + i] >> 3; const float f = gw[t][x.who[q.a + i] & 7]; while (lk[t].exchange(true, std::memory_order_acquire)) _mm_pause(); if (gp && !os[t]) { memset(co(t), 0, HD * 4); os[t] = 1; } Net::add1(gp ? co(t) : mo(t), y + i * HD, f); lk[t].store(false, std::memory_order_release); }
        if (--x.left == 0) { { std::lock_guard<std::mutex> l(mx); done(x); } cv.notify_all(); open--; }
    }
    void done(Xp &x) {                                                                           // its tokens are finished: keep it in RAM instead of something less useful, or let it go
        R.drop(x.held); x.held.clear(); Buf &f = bf[x.k]; if (!f.st) return; Dev &s = R.s; size_t at = 0; s.on = true; s.ha[x.k] = s.lev[x.k] ? 0 : 1e30f;
        for (int L = f.a; L < f.b; L++) { const std::vector<int> b(f.bl.begin() + at, f.bl.begin() + at + R.cnt(L)); at += R.cnt(L); if (s.lev[x.k] != L) break; s.lg.clear(); const bool ok = land(R.c, R.T, s, x.k); R.note(x.k, b); if (!ok) break; } R.drop(f.bl); f = Buf();
    }
    void ready(Xp &x) {                                                              // all its parts are there
        const Buf &f = bf[x.k]; std::vector<int> b(R.have[x.k].begin(), R.have[x.k].begin() + R.off(R.s.lev[x.k] ? std::min<int>(x.L, R.s.lev[x.k]) : 0) / BL); if (!R.s.lev[x.k]) b.clear(); x.held = b; R.hold(b); if (f.st == 3) { b.insert(b.end(), f.bl.begin(), f.bl.end()); x.L = f.b; } x.e = R.view(b, x.L, Z.lu(x.k, 0), Z.lu(x.k, 1)); const int XT = gp ? 1 << 30 : Sweep::XT; if (gp) x.pcs = b; if (both()) { x.left = 1; qlock(); rq[rn] = {int(&x - xp), 0, x.n}; rn++; trow += x.n; qfree(); ncalc++; return; }
        const int m = (int)(((long)x.n + XT - 1) / XT); x.left = m; const int at = rn.load(std::memory_order_relaxed); for (int i = 0; i < m; i++) rq[at + i] = {int(&x - xp), (int)((long)x.n * i / m), (int)((long)x.n * (i + 1) / m)}; rn.store(at + m, std::memory_order_release); ncalc++;
    }
    bool guess_next(int &k) {                                                                    // the most useful expert of the next layers that is likely to be needed
        for (; sl < NL; sl++) { while (si[sl] < sp[sl].size()) { const auto &q = sp[sl][si[sl]]; const int e = q.first, L = R.s.lev[e]; if (bf[e].st || L >= q.second) { si[sl]++; continue; } if ((int)freeb() - (int)((R.off(q.second) - R.off(L)) / BL) < floor_) return false; bf[e].a = L; bf[e].b = q.second; k = e; si[sl]++; return true; } } return false; }
    size_t freeb() const { return R.freeb.size(); }
    void reader() {
        std::unique_lock<std::mutex> g(mx);
        for (;;) {
            int k = -1; cv.wait(g, [&] { if (quit) return true; if (!want.empty()) { const Buf &f = bf[want.front()]; if ((int)freeb() >= (int)((R.off(f.b) - R.off(f.a)) / BL)) { k = want.front(); want.pop_front(); return true; } return false; } return guess_next(k); }); if (quit) return;
            Buf &f = bf[k]; f.st = 2; const size_t a = R.off(f.a), n = R.off(f.b) - a; f.bl = R.take(n / BL); if (R.s.lev[k]) R.s.ha[k] = 1e30f; iovec v[41]; for (size_t i = 0; i < f.bl.size(); i++) v[i] = {R.pool + (size_t)f.bl[i] * BL, BL}; const double m = n * 1e-6; double t = 0; if (R.hold_) { t = std::max(tend, now() - .05) + m / R.c.ssd; tend = t; } g.unlock();
            const off_t at = (off_t)k * 41 * BL + a; if (preadv(R.fd, v, f.bl.size(), at) != (ssize_t)n) { perror("experts.bin"); abort(); }
#ifdef __linux__
            posix_fadvise(R.fd, at, n, POSIX_FADV_DONTNEED);
#endif
            if (t > 0) { const double w = t - now(); if (w > .2) Pool::usleep_((w - .15) * 1000); while (now() < t) _mm_pause(); } g.lock(); mb += m; nread++; f.st = 3; if (k / NE < cur || (routed && k / NE == cur && xof[k % NE] < 0)) { toss(k); cv.notify_all(); } else if (routed && k / NE == cur) ready(xp[xof[k % NE]]);
        }
    }
    void experts(int l) {
        const Cfg &c = R.c; Dev &s = R.s; const double Wp = c.w2 * price, Xp_ = c.x2 * price, lim = c.um / (c.ram * std::max(1., c.ssd)); int n[NE + 1] = {}; double sb[NE] = {}, sr[NE] = {}, eb_[NH][NE] = {}, er_[NH][NE] = {};
        for (int i = 0; i < C; i++) { for (int q = 0; q < 8; q++) { const int e = ix[i][q]; n[e + 1]++; sb[e] += vb[i][q]; sr[e] += vr[i][q]; } }
        for (int j = 0; j < NH; j++) if (c.ab[j] != 0 || c.ar[j] != 0) for (int i = 0; i < C; i++) { const double f = std::exp2(-(double)(C - i) / c.hl[j]); for (int q = 0; q < 8; q++) { const int e = ix[i][q]; eb_[j][e] += f * std::min<double>(vb[i][q], c.cb); er_[j][e] += f * std::min<double>(vr[i][q], c.cr); } }
        for (int e = 0; e < NE; e++) n[e + 1] += n[e]; who.resize((size_t)C * 8); { int at[NE]; memcpy(at, n, sizeof at); for (int i = 0; i < C; i++) for (int q = 0; q < 8; q++) who[at[ix[i][q]]++] = i * 8 + q; }
        rq.resize((size_t)C * 8 / XT + 2 * NE + 8); rn = rt = 0; trow = 0; std::vector<std::pair<double, int>> now_, dem; { std::lock_guard<std::mutex> g(mx);
            for (int e = 0; e < NE; e++) { const int k = l * NE + e; float b = 0, r = 0; for (int j = 0; j < NH; j++) if (c.ab[j] != 0 || c.ar[j] != 0) { const float f = std::exp2(-(double)C / c.hl[j]); s.Eb[j][k] = s.Eb[j][k] * f + eb_[j][e]; s.Er[j][k] = s.Er[j][k] * f + er_[j][e]; b += c.ab[j] * s.Eb[j][k]; r += c.ar[j] * s.Er[j][k]; } s.Sb[k] = b; s.Sr[k] = r; }
            int x = 0; for (int e = 0; e < NE; e++) { const int k = l * NE + e, L = s.lev[k], m = n[e + 1] - n[e]; Buf &f = bf[k]; xof[e] = -1; if (!m) { if (f.st == 3) toss(k); continue; } int G = L; if (!L && sb[e] / c.sz[0] >= Wp) G = 1; while (G && G < (int)c.nl && sr[e] * R.T.dn[G] >= Xp_) G++; if (f.st) G = std::max(G, f.b); if (G == L && L && sb[e] / c.sz[0] < lim) G = 0; if (!G) { nskip += m; continue; }
                Xp &p = xp[x]; p.k = k; p.n = m; p.who = &who[n[e]]; xof[e] = x++; if (f.st) { p.L = f.b; if (f.st == 3) now_.push_back({-m, e}); } else if (G == L) { p.L = L; if (L > 1) { int a = 1; while (a < L && sr[e] * R.T.dn[a] >= lim) a++; p.L = a; } now_.push_back({-m, e}); } else { p.L = G; f.a = L; f.b = G; f.st = 1; if (L) s.ha[k] = 1e30f; dem.push_back({-(L ? sr[e] * R.T.dn[L] : sb[e] / c.sz[0]), k}); } }
            open = x; std::sort(now_.begin(), now_.end()); std::sort(dem.begin(), dem.end()); for (auto &q : dem) want.push_back(q.second); routed = true; for (auto &q : now_) ready(xp[xof[q.second]]); sl = l + 1; }
        cv.notify_all(); if (both()) { shared_(l); return; } if (gp) { gexperts(l); return; } static double idle[64][8]; TP.run([&](int t) { double w = 0, a = 0; for (;;) { int i = rt.load(std::memory_order_relaxed); if (i < rn.load(std::memory_order_acquire)) { if (rt.compare_exchange_weak(i, i + 1)) { if (a > 0) { w += now() - a; a = 0; } calc(rq[i]); } } else { if (open.load() == 0) break; if (a == 0) a = now(); _mm_pause(); } } if (a > 0) w += now() - a; idle[t][0] = w; }); twait += idle[0][0];
    }
    void toss(int k) { Buf &f = bf[k]; R.drop(f.bl); f = Buf(); R.s.ha[k] = R.s.lev[k] ? 0 : 1e30f; }
#include "gsweep.h"
    void begin(int n) { vm.resize(n); inj.resize(n); gw.resize(n); vb.resize(n); vr.resize(n); ix.resize(n); if (lkn < n) { lk.reset(new std::atomic<bool>[n]); lkn = n; } for (int i = 0; i < n; i++) { lk[i] = false; if (!eb.empty()) vm[i].q = (int8_t *)(R.pool + (size_t)eb[i / 24] * BL + i % 24 * HD); } }
    // how long the core of four layers takes for n tokens (made-up input; only before the first prompt)
    double try4(int n) {
        C = n; p0 = 0; N.reset(); tb = R.take(n); if (!gp) eb = R.take((n + 23) / 24); else eb.clear(); begin(n); each(n, [&](int m) { uint16_t *w = (uint16_t *)raw(m); uint32_t x = m * 2654435761u + 1; for (int i = 0; i < 2 * HD; i++) { x = x * 1664525u + 1013904223u; w[i] = 0x3c00 | (x >> 31 << 15) | (x >> 24 & 0xff); } }); if (gp) gstart(); else each(n, [&](int i) { float *h = hy(i); Rows::wide(raw(i), h); for (int q = 1; q < 4; q++) memcpy(h + q * HD, h, HD * 4); });
        const double t = now(); for (int l = 0; l < 4; l++) core(l); const double d = now() - t; R.drop(tb); R.drop(eb); tb.clear(); eb.clear(); N.reset(); return d; }
    void core(int l) { if (gp) { gcore(l); return; } float *a[4] = {N.yq, N.ykv, N.yix, N.go}; N.yq = yq; N.ykv = ykv; N.yix = yix; N.go = go; for (int i = 0; i < C; i += NB) tile(l, i, std::min(NB, C - i)); N.yq = a[0]; N.ykv = a[1]; N.yix = a[2]; N.go = a[3]; }
    // ---------------------------------------------------------------- one block of the prompt: tokens [from, from + n), which are the places p0 .. p0 + n - 1 of the text
    bool block(const int *text, int from, int n) {
        const Cfg &c = R.c; Dev &s = R.s; C = n; p0 = from; const double t0 = now(); R.state = 0; while (!R.parked) _mm_pause(); { R.mu.lock(); for (auto &x : R.stage) R.drop(x.b); R.stage.clear(); s.part.clear(); s.pend.clear(); s.landed.clear(); for (auto &h : R.landed) R.drop(h.second); R.landed.clear(); s.need.clear(); for (int l = 0; l < 2 * NL; l++) unpin(s, l); s.cur = -1; R.mu.unlock(); }
        // RAM for the tokens and for experts on their way: from the least useful experts
        const int nq = gp && !both() ? 0 : (n + 23) / 24, no = both() ? (n + 5) / 6 : 0, buf = std::max(6 * 41, std::min(R.nb / 10, (int)(160e6 / BL))), need = n + nq + no + buf; cap0 = R.c.cap; while ((int)freeb() < need) { float w; const int v = worst_held(s, -1, w); if (v < 0) break; const int L = s.lev[v] - 1; setlev(c, R.T, s, v, L); s.used -= c.sz[L]; std::vector<int> &h = R.have[v]; std::vector<int> x(h.end() - R.cnt(L), h.end()); h.resize(h.size() - R.cnt(L)); R.drop(x); } R.c.cap = s.used; tb = R.take(n); eb = R.take(nq); oc = R.take(no); os.assign(n, 0); floor_ = 4 * 41;
        begin(n);
        // the rows of the words first, then the n-gram rows while the first layers are calculated. Small reads: the SSD is only fast with many of them at once
        rows_.start(n, [this, text, from, n](int i) { const int j = i % n; int t[3]; for (int q = 0; q < 3; q++) t[q] = from + j - q < 0 ? W.pad : text[from + j - q]; W.piece(i / n, t, raw(j)); }); rows_.words(); if (!gp) each(n, [&](int i) { float *h = hy(i); Rows::wide(raw(i), h); for (int q = 1; q < 4; q++) memcpy(h + q * HD, h, HD * 4); });
        // what the next layers will most likely need, from how often each expert was used lately
        { double kb = 0, kr = 0; for (int j = 0; j < NH; j++) { kb += c.ab[j] * c.hl[j] / std::log(2.); kr += c.ar[j] * c.hl[j] / std::log(2.); } for (int l = 0; l < NL; l++) { std::vector<std::pair<double, std::pair<int, int>>> o; for (int e = 0; e < NE; e++) { const int k = l * NE + e, L = s.lev[k]; const double b = s.Sb[k] / kb * n, r = s.Sr[k] / kr * n; int G = L; if (!L && b / c.sz[0] >= c.w2 * price) G = 1; while (G && G < (int)c.nl && r * R.T.dn[G] >= c.x2 * price) G++; if (G > L) o.push_back({-(L ? r * R.T.dn[L] : b / c.sz[0]), {k, G}}); } std::sort(o.begin(), o.end()); sp[l].clear(); for (auto &x : o) sp[l].push_back(x.second); si[l] = 0; } }
        settle(from); if (gp) gstart(); cur = 0; routed = false; sl = 0; quit = false; tend = now(); want.clear(); for (int i = 0; i < (R.hold_ ? 1 : 4); i++) rd_.emplace_back([this] { Pool::loose(); reader(); });
        bool ok = true; double t = now(); tpre += t - t0; for (int l = 0; l < NL && ok; l++) {
            { std::lock_guard<std::mutex> g(mx); cur = l; routed = false; sl = std::max(sl, l); } cv.notify_all(); if (N.L[l].kp) rows_.join(); core(l); double u = now(); tcore += u - t; t = u; experts(l); u = now(); texp += u - t; t = u; if (halt && *halt) ok = false; }
        rows_.join(); { std::lock_guard<std::mutex> g(mx); quit = true; } cv.notify_all(); for (auto &x : rd_) x.join(); rd_.clear(); for (int k = 0; k < NK; k++) if (bf[k].st) toss(k); if (gp) gend(); else each(n, [&](int m) { for (int q = 0; q < 4; q++) Net::add1(hy(m) + q * HD, mo(m), inj[m][q]); }); R.rd += mb; tall += now() - t0; return ok;
    }
    double tall = 0, tpre = 0;
    struct Early { std::vector<std::thread> th; std::atomic<int> nx{0}, dn{0}; int n = 0; ~Early() { join(); } void join() { for (auto &x : th) x.join(); th.clear(); }
        template <class F> void start(int n_, F f) { join(); n = n_; nx = dn = 0; for (int i = std::min(48, n); i--;) th.emplace_back([this, f] { Pool::loose(); for (int i; (i = nx.fetch_add(1)) < n * 17;) { f(i); if (i < n) dn++; } }); }
        void words() { while (dn.load() < n) std::this_thread::yield(); } } rows_;
    void finish() { R.drop(tb); R.drop(eb); R.drop(oc); oc.clear(); tb.clear(); eb.clear(); R.c.cap = cap0; mb = 0; }
    void probe(int *out) {                                                                       // test only: the model's pick after every token of the block
        static Net::Best best[NM]; static std::vector<uint8_t> row(NM * 64 * 4096); for (int a = 0; a < C; a += 16) { const int n = std::min(16, C - a); for (int m = 0; m < n; m++) memcpy(N.hy + (size_t)m * H4, hy(a + m), H4 * 4); N.gated(N.mix, n, [](int, int) {}, [&](int m) { alignas(64) float r[HD]; rotate(N.xx + m * HD, N.s2048, r, HD); round8(r, HD, N.vz[m]); }, nullptr, false, false); N.top64(n, best);
            each(n * 64, [&](int i) { if (pread(R.fr, &row[(size_t)i * 4096], 4096, (off_t)best[i / 64].h[i % 64].second * 4096) != 4096) abort(); }); each(n, [&](int m) { float bv = -1e30f; for (int i = 0; i < 64; i++) { alignas(64) float w[HD]; Rows::wide(&row[((size_t)m * 64 + i) * 4096], w); const float v = dotf(w, N.xx + m * HD, HD); if (v > bv) { bv = v; out[a + m] = best[m].h[i].second; } } }); }
    }
};
