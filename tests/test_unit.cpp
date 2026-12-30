// The matrix unit of the M4 and newer (SME2), which `pes` uses for prompts: its loops against the normal ones, on random weights. Then the speed of both on one core.   ./test_unit
#include <random>
#define main pes_main
#include "../engine/qwen4/pes.cpp"
#undef main
static std::mt19937 Q(1); static float nrm() { static std::normal_distribution<float> d; return d(Q); } static int bad = 0; static double worst = 0;
struct In { std::vector<Vec8> v; std::vector<const Vec8 *> p; In(int N, int C) { v.resize(N); for (auto &a : v) { std::vector<float> x(C); for (float &f : x) f = nrm(); a.q = (int8_t *)huge(C + 64); round8(x.data(), C, a, false); p.push_back(&a); } } ~In() { for (auto &a : v) munmap(a.q, 0); } };
static void cmp(const char *what, const std::vector<float> &a, const std::vector<float> &b) { double e = 0, n = 1e-30; for (size_t i = 0; i < b.size(); i++) { e = std::max(e, (double)std::fabs(a[i] - b[i])); n = std::max(n, (double)std::fabs(b[i])); } worst = std::max(worst, e / n); if (!(e / n < 2e-5)) { bad++; printf("WRONG %s: %.2g\n", what, e / n); } }
int main() {
#ifdef PES_SME
    if (!sme_here()) { puts("no matrix unit here (M4 or newer): nothing to test"); return 0; }
    for (int b = 2; b <= 6; b++) {                                                                // core
        const int Rw = 256, C = 2048, nv = C / 4; Mat A; A.R = Rw; A.C = C; A.b = b; A.S = 1; A.unit = .013f; for (int i = 0; i < 64; i++) A.lut[i] = i < 1 << b ? 1 + Q() % 255 : A.lut[i - (1 << b)]; std::vector<float> sc(Rw); for (float &f : sc) f = std::fabs(nrm()); A.sc = sc.data(); uint8_t *c = huge(A.nb() * A.blk() + 4096); for (size_t i = 0; i < A.nb() * A.blk(); i++) c[i] = Q(); A.c = c;
        for (int n : {1, 7, 16, 17, 40, 100, 256}) for (int nb : {1, 2, 5, 16}) {
            In in(n, C); std::vector<float> o((size_t)n * Rw), r((size_t)n * Rw); std::vector<float *> y(n); for (int m = 0; m < n; m++) y[m] = &r[(size_t)m * Rw]; for (int a = 0; a < n; a += 8) for (int i = 0; i < nb; i++) mat_block(A, i, std::min(8, n - a), in.p.data() + a, y.data() + a);
            int8_t *g = (int8_t *)huge((size_t)(n + 15) / 16 * 16 * C); uint8_t *w = huge((size_t)nb * nv * 64); std::vector<int32_t> add((n + 31) / 16 * 16 + 16); std::vector<float> ts(add.size()), s(nb * 16 + 16), big((size_t)(n + 32) * Rw); for (int a = 0; a < n; a += 16) { const int8_t *q[16]; const int M = std::min(16, n - a); for (int m = 0; m < M; m++) { q[m] = in.v[a + m].q; ts[a + m] = in.v[a + m].s[0]; for (int e = 0; e < C / 128; e++) add[a + m] -= 128 * in.v[a + m].sum[e]; } sgroup(q, M, C, g + (size_t)a * C); }
            for (int i = 0; i < nb; i++) { unpack_q(A, A.c + (size_t)i * A.blk(), nv, w + (size_t)i * nv * 64); for (int k = 0; k < 16; k++) s[i * 16 + k] = sc[i * 16 + k] * A.unit; } sme_core(w, nb, nv, g, (size_t)16 * C, n, add.data(), ts.data(), s.data(), big.data(), Rw); std::copy(big.begin(), big.begin() + o.size(), o.begin()); cmp("core", o, r); }
    }
    uint8_t *mem = huge(41 * 49152); Lut T[2]; float lv[128]; for (int w = 0; w < 2; w++) { for (float &f : lv) f = nrm(); for (int L = 0; L < 4; L++) if (!L) { lv[1] = -lv[2]; lv[3] = -lv[0]; } mk_lut(lv, T[w]); } for (size_t i = 49152; i < (size_t)41 * 49152; i++) mem[i] = Q();
    for (int i = 0; i < 24576; i++) { const float f = .01f + .01f * std::fabs(nrm()); float a[16]; for (float &q : a) q = f; uint16_t h[16]; _mm256_storeu_si256((__m256i *)h, _mm512_cvtps_ph(_mm512_loadu_ps(a), 0)); ((uint16_t *)mem)[i] = h[0]; }
    for (int L = 1; L <= 4; L++) { Exp e; e.L = L; e.lg = &T[0]; e.ld = &T[1]; e.sc = (const uint16_t *)mem; for (int p = 0; p < 5; p++) for (int i = 0; i < 8; i++) e.p[p][i] = mem + (size_t)(1 + p * 8 + i) * 49152;      // experts
        for (int down = 0; down < 2; down++) for (int n : {1, 8, 24, 40, 128}) { const int C = down ? 512 : 2048, nb = down ? 128 : 64, R_ = nb * 16; In in(n, C); std::vector<float> o((size_t)(n + 32) * R_), r((size_t)n * R_); std::vector<float *> y(n); for (int m = 0; m < n; m++) y[m] = &r[(size_t)m * R_]; for (int a = 0; a < n; a += 8) for (int i = 0; i < nb; i++) exp_block(e, down, i, std::min(8, n - a), in.p.data() + a, y.data() + a);
            int8_t *g = (int8_t *)huge((size_t)144 * C); uint8_t *w = huge(1 << 20); xgroups(e, down, n, in.p.data(), g, o.data(), R_, w); o.resize(r.size()); cmp(down ? "expert down" : "expert gate/up", o, r); }
        const int n = 128; In in(n, 2048); std::vector<float> o((size_t)n * 1024); std::vector<float *> y(n); for (int m = 0; m < n; m++) y[m] = &o[(size_t)m * 1024]; int8_t *g = (int8_t *)huge((size_t)144 * 2048); uint8_t *w = huge(1 << 20); const auto rate = [&](auto &&f) { double best = 1e30; for (int k = 0; k < 20; k++) { const double t = now(); f(); best = std::min(best, now() - t); } return n * 2048. * 1024 / best * 1e-6; };
        printf("  expert %.3f bpw, 128 tokens, billion products per second on one core: normal %5.0f, matrix unit %5.0f\n", L + 1.125, rate([&] { for (int a = 0; a < n; a += 8) for (int i = 0; i < 64; i++) exp_block(e, false, i, 8, in.p.data() + a, y.data() + a); }), rate([&] { xgroups(e, false, n, in.p.data(), g, o.data(), 1024, w); })); }
    printf("%s, largest difference %.1g\n", bad ? "FAILED" : "all loops right", worst); fflush(stdout); _exit(bad > 0);
#else
    puts("no matrix unit here (M4 or newer): nothing to test"); return 0;
#endif
}
