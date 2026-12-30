// Reads a prompt in one sweep. All its tokens are known, so the program goes through the model layer by layer with up to thousands of tokens at once:
//   - every expert that is not in RAM is read from the SSD at most once per sweep and used for all tokens that want it;
//   - while one layer is calculated, the SSD already reads what the next layers will most likely need;
//   - every core matrix is unpacked once for 64 tokens, every expert once for all its tokens;
//   - no second look (nothing is missing that was worth waiting for) and no output layer (the next word is known).
// The state of a token (48 KB) lies in the RAM of the experts, which is given back after the prompt.
// The result is what the writing part needs: keys, values, states and convolution rings up to the last token, the MTP head's keys, and the scores of the experts.
#pragma once
#include "gpu/picture.h"
#include <dlfcn.h>
static constexpr int NB = 72;                                                                    // tokens per step of the core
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
#ifdef PES_SME
// the same for a whole matrix of an expert on the matrix unit
static void xgroups(const Exp &e, bool down, int n, const Vec8 *const *v, int8_t *in, float *y, int ys, uint8_t *buf) {
    const Lut &T = down ? *e.ld : *e.lg; const int ng = down ? 4 : 16, Cc = ng * 128, nb = down ? 128 : 64, B = down ? 32 : 8; alignas(64) static thread_local int32_t add[128 * 16]; alignas(64) float ts[128], S[2048];
    for (int a = 0; a < n; a += 16) { const int8_t *q[16]; const int M = std::min(16, n - a); for (int m = 0; m < 16; m++) { const Vec8 *z = m < M ? v[a + m] : nullptr; q[m] = z ? z->q : nullptr; ts[a + m] = z ? z->s[0] : 0; for (int g = 0; g < ng; g++) add[a * ng + g * 16 + m] = z ? -128 * z->sum[g] : 0; } sgroup(q, M, Cc, in + (size_t)a * Cc); }
    for (int r0 = 0; r0 < nb; r0 += B) {
        for (int r = r0; r < r0 + B; r++) { const size_t v0 = down ? GUV + r * 128 : r * 512; const uint16_t *sc = e.sc + (down ? 16384 + r * 64 : r * 256); const int L = (int)(v0 / 6144) < e.part ? e.L : e.L - 1; const uint8_t *p[5]; for (int i = 0; i <= L; i++) p[i] = e.p[i][v0 / 6144] + v0 % 6144 * 8; uint8_t *o = buf + (size_t)(r - r0) * 16 * Cc;
            switch (L) { case 1: une<1>(p, T, Cc / 4, o); break; case 2: une<2>(p, T, Cc / 4, o); break; case 3: une<3>(p, T, Cc / 4, o); break; default: une<4>(p, T, Cc / 4, o); }
            for (int g = 0; g < ng * 16; g += 16) _mm512_store_ps(S + (r - r0) * ng * 16 + g, _mm512_mul_ps(_mm512_set1_ps(T.unit[L - 1]), _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(sc + g))))); }
        sme_expert(buf, B, ng, in, n, add, ts, S, y + r0 * 16, ys); }
}
// which threads use the matrix unit: those on a core whose group has a fast one. That shows in the time per token, measured for every core as it goes
struct Unit {
    bool on = sme_here(); std::atomic<float> best[64]; std::atomic<float> top{0}; std::atomic<uint32_t> no[64]; Unit() { for (auto &x : best) x = 0; for (auto &x : no) x = 0; }
    static int at() { size_t c = 0; pthread_cpu_number_np(&c); return c & 63; }
    bool fast() const { const float b = best[at()]; return b == 0 || b > .4f * top; } bool use(int n) { return on && n >= 8 && (fast() || (n >= 24 && ++no[at()] % 256 == 0)); }      // a slow core gets another try now and then
    void took(int cpu, int n, double ms) { if (cpu != at() || n < 24) return; const float r = n / ms; if (r > best[cpu]) best[cpu] = r; if (r > top) top = r; }
}; static Unit unit;
#endif
struct Pr { int a[8] = {}; float f[2] = {}; };                                                    // the numbers a step of the graphics card gets
struct Sweep {
    std::function<const uint8_t *(int)> pic; int k3 = 0;                                         // only for texts with pictures: the row of a picture token instead of a word row; the first of the three kernels that know its places
    static constexpr int DB = 16, XT = (128 + PK - 1) / PK * PK; static constexpr int PIECE = 128, FEWG = 8; static constexpr size_t MEM = 32 << 20; Sim &Z; Net &N; Ram &R; const Rows &W; int C = 0, p0 = 0, cur = 0; bool routed = false; std::atomic<bool> *halt = nullptr;
    float *nm, *yd, *yu, *xx, *qr, *yz, *yab, *go, *yo, *yq, *ykv, *yix, *yr, *shg, *shy, *vp; Set VA, VB, VX, VG, VO, VS; float ia[NB][4], de[NB][32], be[NB][32], sgt[NB]; std::vector<int> sel[NB]; size_t bytes = 0;
    // one memory for both: processor and graphics part take experts from the same queue. The processor adds up in its own rows (oc), because the graphics part adds to those of the tokens
    struct Part { int e, a, b; };                                                                 // rows [a, b) of an expert: a row is a token that wants it
    bool both() const { return gp && ga.unified && TP.T > 2 && !getenv("GPUONLY"); } std::vector<int> oc; std::vector<uint8_t> os; std::atomic<bool> qk{false}, none{false}; std::atomic<long> trow{0}; int pend[NE]; void qlock() { while (qk.exchange(true, std::memory_order_acquire)) _mm_pause(); } void qfree() { qk.store(false, std::memory_order_release); }
    float *co(int i) const { return (float *)(R.pool + (size_t)oc[i / 6] * BL) + i % 6 * HD; }
#ifdef PES_SME
    int part_() const { return !unit.on ? 64 : unit.fast() ? PIECE : 24; }                                // rows per piece of work: fewer for the slow cores, so that nobody waits for them
#else
    static int part_() { return XT; }
#endif
    // work for the processor. While tokens are still to come: the expert with the most rows, and not for a few rows, because every time costs the unpacking. After that the small ones, if the graphics part takes the large ones
    bool grab(Part &q) {
        if (trow.load(std::memory_order_relaxed) < 1 || none.load(std::memory_order_acquire)) return false; qlock(); const bool early = seen < C, small = !early && both(); int b = -1; for (int e = 0; e < NE; e++) if (pend[e] > 0 && (b < 0 || (small ? pend[e] < pend[b] : pend[e] > pend[b]))) b = e;
        const bool ok = b >= 0 && (!early || pend[b] >= FEWG); if (ok) { Xp &x = xp[b]; const int n = pend[b], pt = part_(), m = (n + pt - 1) / pt, k = std::min(n, ((n + m - 1) / m + PK - 1) / PK * PK); q = {b, x.at, x.at + k}; x.at += k; pend[b] -= k; trow -= k; if (early) st_[0] += k; st_[1 + early]++; } else none.store(true, std::memory_order_release); qfree(); return ok; }
    std::vector<int> tb, eb; std::vector<Vec8> vm; std::vector<std::array<float, 4>> inj; std::vector<std::array<float, 8>> gw, vb, vr; std::vector<std::array<int16_t, 8>> ix; std::unique_ptr<std::atomic<bool>[]> lk; int lkn = 0;
    double tcore = 0, texp = 0, twait = 0, tend = 0, mb = 0, price = 1; long nread = 0, ncalc = 0, nskip = 0;
    float *hy(int i) const { return (float *)(R.pool + (size_t)tb[i] * BL); } float *mo(int i) const { return hy(i) + H4; } uint8_t *raw(int i) const { return (uint8_t *)(hy(i) + H4 + HD); }
    uint8_t *mem = nullptr; template <class X> X *big(size_t n) { n = (n * sizeof(X) + 4095) & ~(size_t)4095; if (!mem) mem = huge(MEM); if (bytes + n > MEM) abort(); X *p = (X *)(mem + bytes); bytes += n; return p; }
    void set(Set &s, int C_) { s.C = C_; s.q = big<int8_t>((size_t)NB * C_); for (int m = 0; m < NB; m++) s.v[m].q = s.q + (size_t)m * C_; s.pk = big<int32_t>((size_t)(NB + PK - 1) / PK * PK * (C_ / 4)); }
    Sweep(Sim &z, const Rows &w, int card = 0) : Z(z), N(z.N), R(z.R), W(w) { bf.resize(NK); if (card && gopen(card)) return; nm = big<float>(NB * H4); yd = big<float>(NB * 1024); yu = big<float>(NB * H4); xx = big<float>(NB * HD); qr = big<float>((NB + 9) * H4); yz = big<float>(NB * 4096); yab = big<float>(NB * 64); go = big<float>(NB * 4096); yo = big<float>(NB * HD); yq = big<float>(NB * H4); ykv = big<float>(NB * 1024); yix = big<float>(NB * 640); yr = big<float>(NB * 512); shg = big<float>(NB * 1024); shy = big<float>(NB * HD); vp = yz; set(VA, H4); set(VB, 256); set(VX, HD); set(VG, HD); set(VO, 4096); set(VS, 512); }
    // ---------------------------------------------------------------- the core on the processor
    static uint8_t *scratch(int at = 0) { static thread_local uint8_t *b = huge(3 << 20); return b + ((size_t)at << 10); }      // 2 MB for every thread: 0 weights of some blocks, 256 inputs, 384 inputs of the second matrix, 416 outputs; or 64 inputs, 192 outputs, 832 attention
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
    void picks(int l, int i, const float *a) { const Cfg &c = R.c; const float *lb = N.L[l].lb; Net::pick(a, nullptr, ix[i].data(), gw[i].data()); if (ix[i][0] == ix[i][1]) { fprintf(stderr, "pes: invalid numbers in layer %d of a prompt\n", l); _exit(9); } for (int k = 0; k < 8; k++) { const int e = ix[i][k]; const double w = gw[i][k] * std::exp(a[256 + e] + lb[e]), d = Dlow(c, w, l); vr[i][k] = d; vb[i][k] = std::max(Dskip(c, w, l) - d * c.er[1], 0.0); } }
    void middle(const float *g, Vec8 &o) const { alignas(64) float t[512], r[512]; for (int k = 0; k < 512; k += 16) _mm512_store_ps(t + k, _mm512_mul_ps(silu512(_mm512_loadu_ps(g + k)), _mm512_loadu_ps(g + 512 + k))); rotate(t, N.s512, r, 512); round8(r, 512, o); }
    // ---------------------------------------------------------------- experts: what is needed, what is read, who calculates
    struct Buf { int a = 0, b = 0, st = 0; std::vector<int> bl; }; std::vector<Buf> bf;        // parts [a, b) of an expert on the way from the SSD: st 1 wanted, 2 being read, 3 there
    struct Xp { std::vector<int> pcs, held; int k = 0, L = 0, st = 0, n = 0, at = 0, fin = 0; Exp e; }; Xp xp[NE];      // st: 0 open, 1 waits for the SSD, 2 can be calculated, 3 not wanted; n rows, of them at given out and fin finished
    static constexpr int FEW = 8; std::vector<uint32_t> who; std::atomic<int> open{0}, seen{0}; double sb[NE], sr[NE], eb_[NH][NE], er_[NH][NE];      // seen: tokens of this layer whose experts are known
    std::mutex mx; std::condition_variable cv; std::deque<int> want; std::vector<std::pair<int, int>> sp[NL]; size_t si[NL]; int sl = 0, floor_ = 0; bool quit = false; double cap0 = 0; std::vector<std::thread> rd_;
    void calc(const Part &q) {                                                                   // an expert for some of its tokens
        Xp &x = xp[q.e]; const uint32_t *rw = &who[(size_t)q.e * C + q.a]; const int n = q.b - q.a; float *g = (float *)scratch(576), *y = g + XT * 1024; int32_t *pk = (int32_t *)scratch(256); int8_t *hq = (int8_t *)scratch(512); static thread_local Vec8 h[XT]; const Vec8 *v[XT], *w[XT]; uint8_t *b = scratch();
        const auto pk_ = [&](const Vec8 *const *a, int Cc) { for (int i = 0; i < n; i += PK) { const int8_t *t[PK]; const int M = std::min(PK, n - i); for (int m = 0; m < M; m++) t[m] = a[i + m]->q; spack(t, M, Cc, pk + (size_t)i * (Cc / 4)); } };
        for (int i = 0; i < n; i++) { v[i] = &vm[rw[i] >> 3]; h[i].q = hq + i * 512; w[i] = &h[i]; }
#ifdef PES_SME
        if (unit.use(n)) { const double t0 = now(); const int cpu = unit.at(); xgroups(x.e, false, n, v, (int8_t *)pk, g, 1024, b); for (int i = 0; i < n; i++) middle(g + i * 1024, h[i]); xgroups(x.e, true, n, w, (int8_t *)pk, y, HD, b); unit.took(cpu, n, now() - t0); } else
#endif
        { pk_(v, HD); for (int r = 0; r < 64; r++) xblock(x.e, false, r, n, v, pk, g, 1024, b); for (int i = 0; i < n; i++) middle(g + i * 1024, h[i]); pk_(w, 512); for (int r = 0; r < 128; r++) xblock(x.e, true, r, n, w, pk, y, HD, b); }
        for (int i = 0; i < n; i++) { const int t = rw[i] >> 3; const float f = gw[t][rw[i] & 7]; while (lk[t].exchange(true, std::memory_order_acquire)) _mm_pause(); if (gp && !os[t]) { memset(co(t), 0, HD * 4); os[t] = 1; } Net::add1(gp ? co(t) : mo(t), y + i * HD, f); lk[t].store(false, std::memory_order_release); }
        ended(x, n);
    }
    void ended(Xp &x, int n) { bool all; { std::lock_guard<std::mutex> l(mx); x.fin += n; all = seen == C && x.fin == x.n; if (all) done(x); } if (all) { cv.notify_all(); open--; } }
    void done(Xp &x) {                                                                           // its tokens are finished: keep it in RAM instead of something less useful, or let it go
        R.drop(x.held); x.held.clear(); Buf &f = bf[x.k]; if (!f.st) return; Dev &s = R.s; size_t at = 0; s.on = true; s.ha[x.k] = s.lev[x.k] ? 0 : 1e30f;
        for (int L = f.a; L < f.b; L++) { const std::vector<int> b(f.bl.begin() + at, f.bl.begin() + at + R.cnt(L)); at += R.cnt(L); if (s.lev[x.k] != L) break; s.lg.clear(); const bool ok = land(R.c, R.T, s, x.k); R.note(x.k, b); if (!ok) break; } R.drop(f.bl); f = Buf();
    }
    void ready(Xp &x) {                                                              // all its parts are there
        const Buf &f = bf[x.k]; std::vector<int> b(R.have[x.k].begin(), R.have[x.k].begin() + R.off(R.s.lev[x.k] ? std::min<int>(x.L, R.s.lev[x.k]) : 0) / BL); if (!R.s.lev[x.k]) b.clear(); x.held = b; R.hold(b); if (f.st == 3) { b.insert(b.end(), f.bl.begin(), f.bl.end()); x.L = f.b; } x.e = R.view(b, x.L, Z.lu(x.k, 0), Z.lu(x.k, 1)); if (gp) x.pcs = b; const int e = x.k % NE; qlock(); x.st = 2; pend[e] = x.n - x.at; trow += pend[e]; none = false; qfree(); ncalc++;
    }
    bool guess_next(int &k) {                                                                    // the most useful expert of the next layers that is likely to be needed
        for (; sl < NL; sl++) { while (si[sl] < sp[sl].size()) { const auto &q = sp[sl][si[sl]]; const int e = q.first, L = R.s.lev[e]; if (bf[e].st || L >= q.second || (e / NE == cur && xp[e % NE].st)) { si[sl]++; continue; } if ((int)freeb() - (int)((R.off(q.second) - R.off(L)) / BL) < floor_) return false; bf[e].a = L; bf[e].b = q.second; k = e; si[sl]++; return true; } } return false; }

    size_t freeb() const { return R.freeb.size(); }
    void reader() {
        std::unique_lock<std::mutex> g(mx);
        for (;;) {
            int k = -1; bool dm = false; cv.wait(g, [&] { if (quit) return true; if (!want.empty()) { const Buf &f = bf[want.front()]; if ((int)freeb() >= (int)((R.off(f.b) - R.off(f.a)) / BL)) { k = want.front(); want.pop_front(); dm = true; return true; } return false; } return guess_next(k); }); if (quit) return;
            Buf &f = bf[k]; f.st = 2; const size_t a = R.off(f.a), n = R.off(f.b) - a; f.bl = R.take(n / BL); if (R.s.lev[k]) R.s.ha[k] = 1e30f; iovec v[41]; for (size_t i = 0; i < f.bl.size(); i++) v[i] = {R.pool + (size_t)f.bl[i] * BL, BL}; const double m = n * 1e-6; double t = 0; if (R.hold_) { t = std::max(tend, now() - .05) + m / R.c.ssd; tend = t; } g.unlock();
            const off_t at = (off_t)k * 41 * BL + a; if (preadv(R.fd, v, f.bl.size(), at) != (ssize_t)n) { perror("experts.bin"); abort(); }
#ifdef __linux__
            posix_fadvise(R.fd, at, n, POSIX_FADV_DONTNEED);
#endif
            if (t > 0) { const double w = t - now(); if (w > .2) Pool::usleep_((w - .15) * 1000); while (now() < t) _mm_pause(); } g.lock(); mb += m; nread++; f.st = 3; if (k / NE < cur || (k / NE == cur && xp[k % NE].st == 3)) { toss(k); cv.notify_all(); } else if (k / NE == cur && xp[k % NE].st == 1) ready(xp[k % NE]);
        }
    }
    void fresh(int l) { std::lock_guard<std::mutex> g(mx); cur = l; routed = false; sl = std::max(sl, l); seen = 0; open = 1; trow = 0; none = false; for (int e = 0; e < NE; e++) { Xp &x = xp[e]; x.k = l * NE + e; x.st = x.n = x.at = x.fin = pend[e] = 0; sb[e] = sr[e] = 0; } memset(eb_, 0, sizeof eb_); memset(er_, 0, sizeof er_); }
    // The experts of the tokens [a, b) are known. Which experts are used, and with how many parts, follows from the sums over all tokens of the block.
    // Before the last tokens the sums are estimated from those seen so far: an expert in RAM can start if it would stay as it is, and a missing one is asked for if the tokens seen so far are already enough for it
    void route(int l, int a, int b) {
        const Cfg &c = R.c; Dev &s = R.s; const double Wp = c.w2 * price, Xp_ = c.x2 * price, lim = c.um / (c.ram * std::max(1., c.ssd)); double f_[NH]; bool some = false; std::unique_lock<std::mutex> g(mx); qlock();
        for (int i = a; i < b; i++) for (int q = 0; q < 8; q++) { const int e = ix[i][q]; Xp &x = xp[e]; who[(size_t)e * C + x.n++] = i * 8 + q; if (x.st == 2) { pend[e]++; trow++; } sb[e] += vb[i][q]; sr[e] += vr[i][q]; } none = false; qfree();
        for (int j = 0; j < NH; j++) if (c.ab[j] != 0 || c.ar[j] != 0) for (int i = a; i < b; i++) { const double f = std::exp2(-(double)(C - i) / c.hl[j]); for (int q = 0; q < 8; q++) { const int e = ix[i][q]; eb_[j][e] += f * std::min<double>(vb[i][q], c.cb); er_[j][e] += f * std::min<double>(vr[i][q], c.cr); } }
        const int now_ = seen + b - a; const bool last = now_ == C; const double up = (double)C / now_; std::vector<std::pair<double, int>> dem; if (last) for (int j = 0; j < NH; j++) f_[j] = std::exp2(-(double)C / c.hl[j]);
        for (int e = 0; e < NE; e++) { Xp &x = xp[e]; const int k = x.k, L = s.lev[k]; Buf &f = bf[k];
            if (last) { float b = 0, r = 0; for (int j = 0; j < NH; j++) if (c.ab[j] != 0 || c.ar[j] != 0) { const float w = f_[j]; s.Eb[j][k] = s.Eb[j][k] * w + eb_[j][e]; s.Er[j][k] = s.Er[j][k] * w + er_[j][e]; b += c.ab[j] * s.Eb[j][k]; r += c.ar[j] * s.Er[j][k]; } s.Sb[k] = b; s.Sr[k] = r; }
            if (last && x.st) { int G = L; if (!L && sb[e] / c.sz[0] >= Wp) G = 1; while (G && G < (int)c.nl && sr[e] * R.T.dn[G] >= Xp_) G++; if (G == L && L > 1 && !f.st) { int a = 1; while (a < L && sr[e] * R.T.dn[a] >= lim) a++; G = a; } st_[3] += x.n; if (x.L < G) st_[4] += x.n; if (x.L > G) st_[5] += x.n; }
            if (x.st || (!last && x.n < FEW)) continue; if (!x.n) { x.st = 3; if (f.st == 3) { toss(k); some = true; } continue; }
            const auto parts = [&](double b, double r) { int G = L; if (!L && b / c.sz[0] >= Wp) G = 1; while (G && G < (int)c.nl && r * R.T.dn[G] >= Xp_) G++; return G; }; const double b = sb[e] * up, r = sr[e] * up; int G = parts(b, r); if (f.st) G = std::max(G, f.b); if (G == L && L && b / c.sz[0] < lim) G = 0;
            if (!G) { if (last) { nskip += x.n; x.st = 3; } continue; } if (!last && !f.st && G > L && parts(sb[e], sr[e]) == L) continue;
            open++; x.st = 1; if (f.st) { x.L = f.b; if (f.st == 3) ready(x); } else if (G == L) { x.L = L; if (L > 1) { int a = 1; while (a < L && r * R.T.dn[a] >= lim) a++; x.L = a; } ready(x); } else { x.L = G; f.a = L; f.b = G; f.st = 1; if (L) s.ha[k] = 1e30f; dem.push_back({-(L ? r * R.T.dn[L] : b / c.sz[0]), k}); } }
        std::sort(dem.begin(), dem.end()); for (auto &q : dem) want.push_back(q.second); qlock(); seen = now_; none = false; qfree(); int fin = 0;
        if (last) { routed = true; sl = l + 1; for (Xp &x : xp) if (x.st == 2 && x.fin == x.n) { done(x); fin++; } } g.unlock(); if (some || fin || last || !dem.empty()) cv.notify_all(); if (last) open -= fin + 1;
    }
    void experts(int l) {
        route(l, 0, C); if (gp) { gexperts(l); return; } static double idle[64][8]; TP.run([&](int t) { double w = 0, a = 0; Part q; for (;;) { if (grab(q)) { if (a > 0) { w += now() - a; a = 0; } calc(q); } else { if (open.load() == 0) break; if (a == 0) a = now(); _mm_pause(); } } if (a > 0) w += now() - a; idle[t][0] = w; }); twait += idle[0][0];
    }
    void toss(int k) { Buf &f = bf[k]; R.drop(f.bl); f = Buf(); R.s.ha[k] = R.s.lev[k] ? 0 : 1e30f; }
#include "prompt_gpu.h"
    void begin(int n) { vm.resize(n); inj.resize(n); gw.resize(n); vb.resize(n); vr.resize(n); ix.resize(n); if (lkn < n) { lk.reset(new std::atomic<bool>[n]); lkn = n; } who.resize((size_t)NE * n); for (int i = 0; i < n; i++) { lk[i] = false; if (!eb.empty()) vm[i].q = (int8_t *)(R.pool + (size_t)eb[i / 24] * BL + i % 24 * HD); } }
    // how long the core of four layers takes for n tokens (made-up input; only before the first prompt)
    double try4(int n) {
        C = n; p0 = 0; N.reset(); tb = R.take(n); if (!gp) eb = R.take((n + 23) / 24); else eb.clear(); begin(n); each(n, [&](int m) { uint16_t *w = (uint16_t *)raw(m); uint32_t x = m * 2654435761u + 1; for (int i = 0; i < 2 * HD; i++) { x = x * 1664525u + 1013904223u; w[i] = 0x3c00 | (x >> 31 << 15) | (x >> 24 & 0xff); } }); if (gp) gstart(); else each(n, [&](int i) { float *h = hy(i); Rows::wide(raw(i), h); for (int q = 1; q < 4; q++) memcpy(h + q * HD, h, HD * 4); });
        const double t = now(); for (int l = 0; l < 4; l++) core(l); const double d = now() - t; R.drop(tb); R.drop(eb); tb.clear(); eb.clear(); N.reset(); return d; }
    void core(int l) { if (gp) { gcore(l); return; } float *a[4] = {N.yq, N.ykv, N.yix, N.go}; N.yq = yq; N.ykv = ykv; N.yix = yix; N.go = go; for (int i = 0; i < C; i += NB) tile(l, i, std::min(NB, C - i)); N.yq = a[0]; N.ykv = a[1]; N.yix = a[2]; N.go = a[3]; }
    // ---------------------------------------------------------------- one block of the prompt: tokens [from, from + n), which are the places p0 .. p0 + n - 1 of the text
    bool block(const int *text, int from, int n) {
        const Cfg &c = R.c; Dev &s = R.s; C = n; p0 = from; const double t0 = now(); R.state = 0; while (!R.parked) _mm_pause(); { R.mu.lock(); for (auto &x : R.stage) R.drop(x.b); R.stage.clear(); s.part.clear(); s.pend.clear(); s.landed.clear(); for (auto &h : R.landed) R.drop(h.second); R.landed.clear(); s.need.clear(); for (int l = 0; l < 2 * NL; l++) unpin(s, l); s.cur = -1; R.mu.unlock(); }
        // RAM for the tokens and for experts on their way: from the least useful experts. Many tokens need more than 160 MB of experts per layer, and with too little room the SSD has to wait
        const int nq = gp && !both() ? 0 : (n + 23) / 24, no = both() ? (n + 5) / 6 : 0, buf = std::max(6 * 41, n < 2048 ? std::min((R.nb - R.nlent) / 10, (int)(160e6 / BL)) : std::min((R.nb - R.nlent) / 6, (int)(250e6 / BL))), need = n + nq + no + buf; cap0 = R.c.cap; while ((int)freeb() < need) { float w; const int v = worst_held(s, -1, w); if (v < 0) break; const int L = s.lev[v] - 1; setlev(c, R.T, s, v, L); s.used -= c.sz[L]; std::vector<int> &h = R.have[v]; std::vector<int> x(h.end() - R.cnt(L), h.end()); h.resize(h.size() - R.cnt(L)); R.drop(x); } R.c.cap = s.used; tb = R.take(n); eb = R.take(nq); oc = R.take(no); os.assign(n, 0); floor_ = 4 * 41;
        begin(n);
        // the rows of the words first, then the n-gram rows while the first layers are calculated. Small reads: the SSD is only fast with many of them at once
        next_.join(); const bool had = W.small && (int)seen_.size() >= n + 2 && from == ahead0 && std::equal(seen_.begin(), seen_.begin() + n + 2, text + from - 2);      // read while the block before was calculated
        rows_.start(n, 17, 48, [this, text, from, n, had](int i) { const int j = i % n; if (i < n && pic) if (const uint8_t *r = pic(from + j)) { memcpy(raw(j), r, 4096); return; } if (i >= n && had) { Rows::bf16(&ahead[((size_t)j * 16 + i / n - 1) * 72], raw(j) + 4096 + (i / n - 1) * 256); return; } int t[3]; for (int q = 0; q < 3; q++) t[q] = from + j - q < 0 ? W.pad : text[from + j - q]; W.piece(i / n, t, raw(j)); }); rows_.words(); if (!gp) each(n, [&](int i) { float *h = hy(i); Rows::wide(raw(i), h); for (int q = 1; q < 4; q++) memcpy(h + q * HD, h, HD * 4); });
        // what the next layers will most likely need, from how often each expert was used lately
        { double kb = 0, kr = 0; for (int j = 0; j < NH; j++) { kb += c.ab[j] * c.hl[j] / std::log(2.); kr += c.ar[j] * c.hl[j] / std::log(2.); } for (int l = 0; l < NL; l++) { std::vector<std::pair<double, std::pair<int, int>>> o; for (int e = 0; e < NE; e++) { const int k = l * NE + e, L = s.lev[k]; const double b = s.Sb[k] / kb * n, r = s.Sr[k] / kr * n; int G = L; if (!L && b / c.sz[0] >= c.w2 * price) G = 1; while (G && G < (int)c.nl && r * R.T.dn[G] >= c.x2 * price) G++; if (G > L) o.push_back({-(L ? r * R.T.dn[L] : b / c.sz[0]), {k, G}}); } std::sort(o.begin(), o.end()); sp[l].clear(); for (auto &x : o) sp[l].push_back(x.second); si[l] = 0; } }
        settle(from); if (gp) gstart(); cur = 0; routed = false; sl = 0; quit = false; tend = now(); want.clear(); for (int i = 0; i < (R.hold_ ? 1 : 4); i++) rd_.emplace_back([this] { Pool::loose(); reader(); });
        bool ok = true; double t = now(); tpre += t - t0; for (int l = 0; l < NL && ok; l++) {
            fresh(l); cv.notify_all(); if (N.L[l].kp) { rows_.join(); if (const int m = std::min(n, end - from - n); W.small && m > 0 && ahead0 != from + n) { ahead0 = from + n; seen_.assign(text + from + n - 2, text + from + n + m); ahead.resize((size_t)m * 1152); next_.start(m, 16, 24, [this, m](int i) { const int j = i % m, t[3] = {seen_[j + 2], seen_[j + 1], seen_[j]}; W.piece(i / m + 1, t, nullptr, &ahead[((size_t)j * 16 + i / m) * 72]); }); } } double u; if (both()) u = layer(l); else { core(l); u = now(); } tcore += u - t; t = u; if (!both()) experts(l); u = now(); texp += u - t; t = u; if (halt && *halt) ok = false; }
        rows_.join(); { std::lock_guard<std::mutex> g(mx); quit = true; } cv.notify_all(); for (auto &x : rd_) x.join(); rd_.clear(); for (int k = 0; k < NK; k++) if (bf[k].st) toss(k); if (gp) gend(); else each(n, [&](int m) { for (int q = 0; q < 4; q++) Net::add1(hy(m) + q * HD, mo(m), inj[m][q]); }); R.rd += mb; tall += now() - t0; if (!ok) { next_.stop(); ahead0 = -1; } return ok;
    }
    double tall = 0, tpre = 0; long st_[8] = {};
    struct Early { std::vector<std::thread> th; std::atomic<int> nx{0}, dn{0}; std::atomic<bool> halt{false}; int n = 0; ~Early() { stop(); } void join() { for (auto &x : th) x.join(); th.clear(); } void stop() { halt = true; join(); }
        template <class F> void start(int n_, int k, int threads, F f) { join(); n = n_; nx = dn = 0; halt = false; for (int i = std::min(threads, n); i--;) th.emplace_back([this, f, k] { Pool::loose(); for (int i; !halt && (i = nx.fetch_add(1)) < n * k;) { f(i); if (i < n) dn++; } }); }
        void words() { while (dn.load() < n) std::this_thread::yield(); } } rows_, next_; int end = 0, ahead0 = -1; std::vector<int> seen_; std::vector<uint8_t> ahead;                  // next_: the n-gram rows of the block after this one. end: where the text ends
    void finish() { R.drop(tb); R.drop(eb); R.drop(oc); oc.clear(); tb.clear(); eb.clear(); R.c.cap = cap0; mb = 0; }
    void probe(int *out) {                                                                       // test only: the model's pick after every token of the block
        static Net::Best best[NM]; static uint8_t *const row = huge(NM * 64 * 4096); for (int a = 0; a < C; a += 16) { const int n = std::min(16, C - a); for (int m = 0; m < n; m++) memcpy(N.hy + (size_t)m * H4, hy(a + m), H4 * 4); N.gated(N.mix, n, [](int, int) {}, [&](int m) { alignas(64) float r[HD]; rotate(N.xx + m * HD, N.s2048, r, HD); round8(r, HD, N.vz[m]); }, nullptr, false, false); N.top64(n, best);
            each(n * 64, [&](int i) { if (pread(R.fr, &row[(size_t)i * 4096], 4096, (off_t)best[i / 64].h[i % 64].second * 4096) != 4096) abort(); }); each(n, [&](int m) { float bv = -1e30f; for (int i = 0; i < 64; i++) { alignas(64) float w[HD]; Rows::wide(&row[((size_t)m * 64 + i) * 4096], w); const float v = dotf(w, N.xx + m * HD, HD); if (v > bv) { bv = v; out[a + m] = best[m].h[i].second; } } }); }
    }
};
