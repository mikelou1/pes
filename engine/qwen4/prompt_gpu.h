    // ---------------------------------------------------------------- the same sweep on a graphics card (part of Sweep). The processor decides and reads the SSD; the card calculates everything between two routers.
    // Up to NT tokens per step of the core. The experts are read where they lie in RAM; the state of the tokens lies in their pieces (one memory) or on the card.
    GpuApi ga; bool gp = false; int NT = 0, BE = 0, BR = 0, Cm = 0; size_t gbytes = 0; enum { GR = 16 << 20 }; uint8_t *rg = nullptr; size_t rat = 0; std::vector<int> ts, td, ident; std::vector<int> gli, gfi;
    struct GB { void *b = nullptr; Arg at(size_t o = 0) const { return {b, o}; } }; GB gPool, gCore, gRing, gRows, gInv, gS, gKt, NM_, A8, YD, YU, XX, XH, XR, QR, YZ, YAB, C3, QK, DE, BE_, MS, GO, OR, YO, SG, SM, SY, YKV, YIX, QH, SC, PH_, SEL, WL, VXg, INJ, IA, YR, RC, PC, IC, WE, XG, GU, GM, GY; const uint8_t *core0 = nullptr; size_t wl[12]; std::vector<float> yrh;
    GB dev(size_t n) { n = (n + 16383) & ~(size_t)16383; gbytes += n; return dry ? GB{} : GB{ga.alloc(n)}; }
    Arg C_(const void *p) const { return gCore.at((const uint8_t *)p - core0); }
    template <class X> Arg tab(const std::vector<X> &v) { return tab(v.data(), v.size()); }
    template <class X> Arg tab(const X *v, size_t n) { rat = (rat + 255) & ~(size_t)255; if (rat + n * sizeof(X) > GR) { ga.wait(ga.mark()); rat = 0; } memcpy(rg + rat, v, n * sizeof(X)); const Arg a = gRing.at(rat); rat += n * sizeof(X); return a; }
    enum Kn {
#define X(k) k,
        GPU_KERNELS(X) GPU_APPLE(X)
#undef X
    };
    void go_(int k, int groups, int threads, std::initializer_list<Arg> a, Pr p = {}) { if (groups < 1) return; const double t = prof ? now() : 0; ga.run(k, groups, threads, a.begin(), a.size(), &p); if (prof) { ga.wait(ga.mark()); pt[k] += tick(t); pc[k]++; } }
    double b0_ = 0; double tick(double t) { const double b = ga.busy(), d = b - b0_; b0_ = b; return b > 0 ? d * 1e3 : now() - t; }
    bool prof = getenv("GPUPROF"); double pt[64] = {}; long pc[64] = {}; void gem(Arg W, int R_, int C_, int wt, Arg X, int n, int xs, Arg Y, int ys, float al, int w = 50) { const double t = prof ? now() : 0; ga.gemm(W, R_, C_, wt, X, n, xs, Y, ys, al); if (prof) { ga.wait(ga.mark()); pt[w] += tick(t); pc[w]++; } }
    void show() const { static const char *nm[] = {
#define X(k) #k,
        GPU_KERNELS(X) GPU_APPLE(X)
#undef X
        }; for (int i = 0; i < 64; i++) if (pc[i]) fprintf(stderr, "   %-12s %6.0f ms %7ld times\n", i < (int)(sizeof nm / sizeof *nm) ? nm[i] : i < 50 ? "pictures" : i == 50 ? "core x" : i == 51 ? "attention x" : i == 53 ? "search x" : i == 52 ? "experts x" : "other x", pt[i], pc[i]); }
    static std::string folder() { Dl_info i; std::string f = "."; if (dladdr((void *)now_ms, &i) && i.dli_fname) { f = i.dli_fname; const size_t q = f.rfind('/'); f = q == std::string::npos ? "." : f.substr(0, q); } return f; }      // where the program lies
    PicRooms rooms() const { const size_t r = BR, h = HD; return {{WL.at(), wlen}, {GY.at(), r * h * 4}, {WE.at(), (size_t)5 * H4 * h / 2}, {GU.at(), r * 4096}, {XG.at(), r * h * 2}, {SC.at(), sca}, {PH_.at(), sca / 2}, {GM.at(), r * 1024}, {YU.at(), (size_t)NT * H4 * 4}, 0}; }      // memory that is free between two prompts, for the picture part
    bool gopen(int card) {
        std::string f = folder() + "/gpu";
#ifdef __APPLE__
        const char *so = "/libpes_gpu.dylib";
#else
        const char *so = "/libpes_gpu.so";
#endif
        void *lib = dlopen((f + so).c_str(), RTLD_NOW); if (!lib) { if (getenv("GPULOG")) fprintf(stderr, "%s\n", dlerror()); return false; } auto o = (int (*)(GpuApi *, const char *))dlsym(lib, "pes_gpu"); if (!o || !o(&ga, f.c_str()) || !ga.unified) return false;      // the KV cache is read where it lies, so the card must share the memory of the processor
        for (int big = ga.unified ? 0 : 1; big >= 0; big--) { dry = true; lay(big); if (!ga.unified && gbytes * 1e-9 > ga.free_gb) continue; dry = false; lay(big); if (ga.ok()) { yrh.resize((size_t)Cm * 512); return gp = true; } ga.end(); }
        return false; }
    // the memory of the card: `big` for 1,024 tokens at a time and up to 8,192 per sweep, otherwise 256 and 2,048. dry: only adds up how much it is
    bool dry = false; GB sha(void *p, size_t n, int in_place) { if (!in_place && !ga.unified) gbytes += n; void *has = ga.unified ? Z.card_has(p) : nullptr; return dry ? GB{} : GB{has ? has : ga.share(p, n, in_place)}; }
    void lay(bool big) {
        gbytes = 0; NT = big ? 1024 : 256; bytes = 0; BE = ga.unified ? 64 : big ? 32 : 8; BR = big ? 8192 : ga.unified ? 4096 : 2048; Cm = std::min(BR, N.TM); const size_t H = 4, h = 2; core0 = N.W.parts[0].b; gCore = sha((void *)core0, (N.W.parts[0].n + 4095) & ~(size_t)4095, 0); if (!dry) ga.up(gCore.b, 0, N.W.parts[0].n);
        if (!dry && !rg) { rg = huge(GR); for (int l = 0; l < NL; l++) { gli.push_back(N.L[l].li); gfi.push_back(N.L[l].fi); } } gPool = sha(R.pool, (size_t)R.nb * BL, 1); gRing = sha(rg, GR, 1); gRows = ga.unified ? gPool : dev((size_t)Cm * BL);
        const int nf = QL - N.nlin; gS = sha(N.S16, (size_t)N.nlin * 32 * 32768, 0); gKt = dev((size_t)(N.TM / N.SP + 8) * 2 * N.NF * 4);
        gInv = dev(256); if (!dry) ga.write(gInv.at(), N.inv, 128); const size_t n = NT; NM_ = dev(n * H4 * H); A8 = dev(n * H4 * h); YD = dev(n * 256 * H); YU = dev(n * H4 * H); XX = dev(n * HD * H); XH = dev(n * HD * h); XR = dev(n * HD * h); QR = dev((n + 9) * H4 * H); YZ = dev(n * 4096 * H); YAB = dev(n * 64 * H); C3 = dev(n * H4 * H); QK = dev(n * 16 * H); DE = dev(n * 32 * H); BE_ = dev(n * 32 * H); MS = dev(n * 4096 * H); GO = dev(n * 4096 * H); OR = dev(n * 4096 * h); YO = dev(n * HD * H); SG = dev(n * 1024 * H); SM = dev(n * 512 * h); SY = dev(n * HD * H); YKV = dev(n * 1024 * H); YIX = dev((n + 3) * 640 * H); QH = dev(n * 4096 * h);
        sca = big ? 256 << 20 : 32 << 20; SC = dev(sca); PH_ = dev(sca / 2); SEL = dev(n * 513 * 4); VXg = dev((size_t)Cm * HD * h); INJ = dev((size_t)Cm * 16); IA = dev((size_t)Cm * 16); YR = dev((size_t)Cm * 512 * H); RC = dev((size_t)N.nlin * 3 * H4 * H); PC = dev(9 * H4 * H); IC = dev((size_t)nf * 3 * 640 * H); WE = dev(ga.unified ? (size_t)5 * H4 * HD / 4 * h : (size_t)BE * 3145728 * h); XG = dev((size_t)(BR + 8) * HD * h); GU = dev((size_t)BR * 1024 * H); GM = dev((size_t)(BR + 8) * 512 * h); GY = dev((size_t)BR * HD * H);
        size_t m = 0; for (int l = 0; l < NL; l++) { size_t a = 0; for (const Mat *q : mats_(l)) if (q) a += (size_t)q->R * q->C * h; m = std::max(m, a); } WL = dev(m); wlen = m;
#ifdef PES_SME
        if (ga.unified && unit.on) smem();
#endif
    }
    size_t sca = 0, wlen = 0; std::array<const Mat *, 12> mats_(int l) const { const Lay &y = N.L[l]; return {y.a.dn, y.a.up, y.m.dn, y.m.up, y.lin ? y.qkv : y.q, y.lin ? y.z : y.kv, y.lin ? y.ab : y.ix, y.out, y.rt, y.gu, y.sd, nullptr}; }
    void unpack(const Mat &A, Arg w) { if (A.b == 8) go_(k_un8, A.R * A.C / 4096, 64, {C_(A.c), C_(A.sc), C_(A.z), w}, {{A.R, A.C}}); else go_(k_unq, A.R * A.C / 4096, 64, {C_(A.c), tab(A.lut, 64), C_(A.sc), w}, {{A.R, A.C, A.S, A.b}, {A.unit}}); }
    void mul(int l, int j, Arg x, int n, Arg y, int ys, bool rot = true) { const Mat &A = *mats_(l)[j]; gem(WL.at(wl[j]), A.R, A.C, 0, x, n, A.C, y, ys, rot ? std::sqrt((float)A.C) : 1.f); }
    void rot(Arg x, int xs, int N_, Arg y, int n, int mode = 0) { const float *s = N_ == 8192 ? N.s8192 : N_ == 4096 ? N.s4096 : N_ == 2048 ? N.s2048 : N_ == 512 ? N.s512 : N.s256; const bool few = ga.unified && N_ < 2048; const int t = few ? 256 : ga.unified ? N_ / 32 : std::min(256, N_ / 16); go_(k_rot, few ? (n + 7) / 8 : n, t, {x, C_(s), y}, {{N_, xs, t, mode, n}, {1 / std::sqrt((float)N_)}}); }
    // a gate: ij gets the shares of the streams, out the rotated input. Before it the streams get their share (in) of the last result: from 1 the sum of the experts, 2 the attention's output, 0 nothing
    void ggate(int l, const Gate &g, int j, int c0, int n, Arg ij, Arg out, int from, Arg in) {
        const Arg t = tab(td.data() + c0, n); if (ga.unified) go_(k_gate, n, 256, {gRows.at(), t, in, YO.at(), C_(g.w1), C_(g.iw), C_(N.s8192), NM_.at(), ij, A8.at()}, {{0, from}, {1 / std::sqrt((float)H4)}}); else { if (from) go_(k_add, n, 128, {gRows.at(), t, in, YO.at()}, {{0, from - 1}}); go_(k_gin, n, 128, {gRows.at(), t, C_(g.w1), C_(g.iw), NM_.at(), ij}, {{0, 1}}); rot(NM_.at(), H4, H4, A8.at(), n); }
        mul(l, j, A8.at(), n, YD.at(), 256); rot(YD.at(), 256, 256, XH.at(), n, 1); mul(l, j + 1, XH.at(), n, YU.at(), H4); if (ga.unified) go_(k_mix, n, 64, {YU.at(), NM_.at(), C_(N.s2048), XX.at(), XH.at(), out}, {{}, {1 / std::sqrt((float)HD)}}); else { go_(k_gout, n, 128, {YU.at(), NM_.at(), XX.at(), XH.at()}); rot(XX.at(), HD, HD, out, n); } }
    void gcopy(Arg a, Arg b, size_t n) { go_(k_copy, (int)((n / 4 + 255) / 256), 256, {a, b}, {{(int)(n / 4)}}); }
#ifdef PES_SME
#include "prompt_share.h"
#else
    struct Front { GB q, b, c, ix; };
#endif
    void gtile(int l, int c0, int n, const Front *hf_ = nullptr, const GB *to = nullptr) {               // hf_: the first half is there already; to: the attention's output goes there and the second half to the processor
        const Lay &y = N.L[l]; const int p = p0 + c0; const Arg t = tab(td.data() + c0, n), rows = gRows.at(), in = INJ.at((size_t)c0 * 16); if (l && y.kp) go_(k_add, n, 128, {rows, t, in, YO.at()});
        if (y.kp) { go_(k_ngin, n, 128, {gPool.at(), tab(ts.data() + c0, n), XH.at()}); unpack(*y.kp, WE.at()); unpack(*y.vp, WE.at((size_t)H4 * HD * 2)); gem(WE.at(), H4, HD, 0, XH.at(), n, HD, YU.at(), H4, 1); gem(WE.at((size_t)H4 * HD * 2), HD, HD, 0, XH.at(), n, HD, YO.at(), HD, 1); gcopy(PC.at(), QR.at(), 9 * H4 * 4); go_(k_ng1, n * 4, 64, {rows, t, YU.at(), YO.at(), C_(y.nk), C_(y.nq), C_(y.nc), QR.at((size_t)9 * H4 * 4)}); go_(k_ng2, n, 128, {rows, t, C_(y.pw), QR.at()}); gcopy(QR.at((size_t)n * H4 * 4), PC.at(), 9 * H4 * 4); }
        const Arg ia = IA.at((size_t)c0 * 16); if (!hf_) ggate(l, y.a, 0, c0, n, ia, XR.at(), l && !y.kp ? 1 : 0, in); const GB &Q = hf_ ? hf_->q : QR, &Zz = hf_ ? hf_->b : y.lin ? YZ : YKV, &Ab = hf_ ? hf_->c : YAB, &Ix = hf_ ? hf_->ix : YIX;
        if (y.lin) { const size_t q3 = (size_t)3 * H4 * 4; const Arg rc = RC.at((size_t)y.li * q3); gcopy(rc, Q.at(), q3); if (!hf_) { mul(l, 4, XR.at(), n, Q.at(q3), H4); mul(l, 5, XR.at(), n, Zz.at(), 4096); mul(l, 6, XH.at(), n, Ab.at(), 64, false); } go_(k_conv, n, ga.unified ? 256 : 64, {C_(y.cw), Q.at(), C3.at()}); go_(k_qk, n, 16, {C3.at(), QK.at()}); go_(k_decay, n, 32, {Ab.at(), C_(y.Al), C_(y.dt), DE.at(), BE_.at()}); go_(k_delta, ga.unified ? 32 : 64, ga.unified ? 128 : 64, {gS.at((size_t)y.li * 32 * 32768), C3.at(), QK.at(), DE.at(), BE_.at(), MS.at()}, {{n}}); go_(k_dout, n, 32, {MS.at(), C_(y.nw), Zz.at(), to ? to->at() : GO.at()}); gcopy(Q.at((size_t)n * H4 * 4), rc, q3); }
        else { const size_t i3 = 3 * 640 * 4; const int P = p + n, far = N.IG && P > Net::PICK * 4; const Arg pool = gPool.at(), kt = gKt.at(), nk = PH_.at(), nv = PH_.at((size_t)n * 1024), ni = PH_.at((size_t)n * 2048), ic = IC.at((size_t)y.fi * i3); if (!hf_) { mul(l, 4, XR.at(), n, Q.at(), H4); mul(l, 5, XR.at(), n, Zz.at(), 1024); } if (N.IG) { gcopy(ic, Ix.at(), i3); if (!hf_) mul(l, 6, XR.at(), n, Ix.at(i3), 640); } std::vector<int> pl; if (N.mp) for (int q = p - 3; q < P; q++) for (int i = 0; i < 3; i++) pl.push_back(q < 0 ? 0 : N.place(q, i)); const Arg p0_ = N.mp ? tab(pl) : Arg{}, p3 = {p0_.b, p0_.o + 36};      // the places, from three tokens before the first one on
            if (N.mp) { go_(k3, n, 2, {Zz.at(), C_(y.kn), gInv.at(), nk, nv, p3}, {{0, n}}); go_(k3 + 1, n, 16, {Q.at(), C_(y.qn), gInv.at(), QH.at(), p3}, {{p, 256, H4, 512, n}}); } else { go_(k_keys, n, 2, {Zz.at(), C_(y.kn), gInv.at(), nk, nv}, {{p, n}}); go_(k_query, n, 16, {Q.at(), C_(y.qn), gInv.at(), QH.at()}, {{p, 256, H4, 512, n}}); }
            const Arg w = N.IG ? tab(&N.ixn[(size_t)y.fi * 256], 256) : Arg{}; if (N.IG) { if (N.mp) go_(k3 + 2, (n + 31) / 32, 32, {Ix.at(), {w.b, w.o + 512}, gInv.at(), ni, p0_}, {{p % 4, n}}); else go_(k_group, (n + 31) / 32, 32, {Ix.at(), {w.b, w.o + 512}, gInv.at(), ni}, {{p, n}}); gcopy(Ix.at((size_t)n * 640 * 4), ic, i3); }
            go_(k_pack, n, 2, {nk, nv, ni, pool, kt}, {{p, n, N.SP, N.NF, y.fi, N.fp4}});
            if (far) {                                                                            // every token picks 512 groups of 4 positions and reads only those
                if (N.mp) go_(k3 + 1, n, 4, {Ix.at(i3), w, gInv.at(), XG.at(), p3}, {{p, 128, 640, 128, 0}}); else go_(k_query, n, 4, {Ix.at(i3), w, gInv.at(), XG.at()}, {{p, 128, 640, 128, 0}});
                static constexpr int GI = 16384; const int g = P / 4; const auto up = [](int h) { return (h + 1023) & ~1023; };      // so many groups at a time, rounded up so that Apple's product meets only a few sizes
                const int st = std::max(1, std::min<int>(n, sca / ((size_t)4 * (g + 4 * std::min(up(g), GI))))); for (int a = 0; a < n; a += st) { const int m = std::min(st, n - a);
                    const Arg d = SC.at((size_t)m * g * 4); const bool all = g <= 4 * GI; for (int g0 = 0; g0 < g; g0 += GI) { const int h = std::min(GI, g - g0); const Arg K = PH_.at(all ? (size_t)g0 * 256 : 0); if (!a || !all) go_(k_ikey, (h + 127) / 128, 128, {pool, kt, K}, {{g0, h, N.SP, N.NF, y.fi, N.fp4}}); gem(K, up(h), 128, 0, XG.at((size_t)a * 1024), 4 * m, 128, d, up(h), 1, 53); go_(k_like, (int)(((size_t)m * h + 255) / 256), 256, {d, SC.at()}, {{g, g0, h, m, up(h)}}); }
                    go_(k_pick, m, 256, {SC.at(), SEL.at()}, {{p + a, g, a, N.SP}}); if (g > 65536) ga.mark(); }
                { const int st = std::min<int>(n, sca / (2 * 4112 * 16)); for (int a = 0; a < n; a += st) { const int m = std::min(st, n - a); go_(k_score, 2 * m, 256, {QH.at(), pool, kt, SEL.at(), SC.at()}, {{p, n, N.SP, N.NF, y.fi, N.fp4, a, m}}); go_(k_sum, 2 * m, 256, {pool, kt, SEL.at(), YU.at(), SC.at()}, {{p, n, N.SP, N.NF, y.fi, N.fp4, a, m}}); } }
                go_(k_aout, 16 * n, 64, {YU.at(), Q.at(), (to ? to->at() : MS.at())}, {{n, 0, 0}}); }
            else { const size_t kr = (size_t)P * 512; go_(k_open, P, 2, {pool, kt, WE.at(), WE.at(2 * kr)}, {{0, P, N.SP, N.NF, y.fi, N.fp4}});
                const int st = std::max(1, std::min<int>(n, sca / ((size_t)8 * P * 4))); for (int g = 0; g < 2; g++) for (int a = 0; a < n; a += st) { const int m = std::min(st, n - a); Arg q = QH.at((size_t)g * 8 * n * 512); if (m < n) { for (int h = 0; h < 8; h++) gcopy(QH.at(((size_t)(g * 8 + h) * n + a) * 512), GO.at((size_t)h * m * 512), (size_t)m * 512); q = GO.at(); } gem(WE.at(g * kr), P, 256, 0, q, 8 * m, 256, SC.at(), P, 1 / 16.f, 51); go_(k_soft, 8 * m, 128, {SC.at(), PH_.at()}, {{m, P, p + a}}); gem(WE.at((2 + g) * kr), 256, P, 1, PH_.at(), 8 * m, P, YU.at(), 256, 1, 51); go_(k_aout, 8 * m, 64, {YU.at(), Q.at(), (to ? to->at() : MS.at())}, {{m, g * 8, a}}); } }
        }
        if (to) return; rot(y.lin ? GO.at() : MS.at(), 4096, 4096, OR.at(), n); mul(l, 7, OR.at(), n, YO.at(), HD); const Arg v = VXg.at((size_t)c0 * HD * 2); ggate(l, y.m, 2, c0, n, in, v, 2, ia); mul(l, 8, XH.at(), n, YR.at((size_t)c0 * 2048), 512, false); mul(l, 9, v, n, SG.at(), 1024); rot(SG.at(), 1024, 512, SM.at(), n, 2); mul(l, 10, SM.at(), n, SY.at(), HD); go_(k_mo, n, 128, {XX.at(), C_(y.sg), SY.at(), rows, t}); }
    void gcore(int l) { size_t o = 0; const auto M = mats_(l); for (int j = 0; j < 11; j++) { wl[j] = o; unpack(*M[j], WL.at(o)); o += (size_t)M[j]->R * M[j]->C * 2; } for (int i = 0; i < C; i += NT) { gtile(l, i, std::min(NT, C - i)); ga.mark(); } ga.read(yrh.data(), YR.at(), (size_t)C * 2048); rat = 0; each(C, [&](int i) { picks(l, i, &yrh[(size_t)i * 512]); }); }
    // experts that are ready, several at a time
    static int up8(int n) { return (n + 7) & ~7; }
    long gsend(const std::vector<Part> &B) {
        const int nb = B.size(); static std::vector<int> t, lv, wh, tk, at, row, ord, wp, ps; static std::vector<uint8_t> lt; static std::vector<float> un, w; t.assign(nb * 41, 0); lv.resize(nb); lt.resize(nb * 128); un.resize(nb * 2); wh.clear(); ord.clear(); wp.clear(); ps.clear();                  // wp: the tokens with every expert filled up to a multiple of 8, ps: where the real ones are
        for (int i = 0; i < nb; i++) { const Xp &x = xp[B[i].e]; const int xn = B[i].b - B[i].a; const uint32_t *rw = &who[(size_t)B[i].e * C + B[i].a]; std::copy(x.pcs.begin(), x.pcs.end(), t.begin() + i * 41); lv[i] = x.L; memcpy(&lt[i * 128], x.e.lg->t[x.L - 1], 64); memcpy(&lt[i * 128 + 64], x.e.ld->t[x.L - 1], 64); un[i * 2] = x.e.lg->unit[x.L - 1]; un[i * 2 + 1] = x.e.ld->unit[x.L - 1]; for (int j = 0; j < xn; j++) { wh.push_back(rw[j] >> 3); ord.push_back(rw[j]); ps.push_back(wp.size()); wp.push_back(rw[j] >> 3); } if (ga.unified) while (wp.size() % 8) wp.push_back(wp.back()); }
        const int nr = wh.size(); static std::vector<int> cn; cn.assign(C + 1, 0); for (int q : wh) cn[q + 1]++; tk.clear(); at.assign(1, 0); for (int q = 0; q < C; q++) { if (cn[q + 1]) { tk.push_back(q); at.push_back(at.back() + cn[q + 1]); } cn[q + 1] += cn[q]; } row.resize(nr); w.resize(nr); for (int j = 0; j < nr; j++) { const int k = cn[wh[j]]++; row[k] = ps[j]; w[k] = gw[wh[j]][ord[j] & 7]; }
        const Arg ad[4] = {tab(tk), tab(at), tab(row), tab(w)};
        if (ga.unified) { static std::vector<int> jb; jb.clear(); int a = 0; for (int i = 0; i < nb; i++) for (int n = up8(B[i].b - B[i].a), k; n; n -= k) { k = n >= 56 ? std::min(n, 64) : 32; while (k > n && n < 56) k >>= 1; jb.push_back(i); jb.push_back(a); jb.push_back(k); a += k; } const int nj = jb.size() / 3; const Arg p_ = gPool.at(), t_ = tab(t), l_ = tab(lv), u_ = tab(lt), n_ = tab(un), j_ = tab(jb); go_(k_gather, a, 64, {VXg.at(), tab(wp), XG.at()}); go_(k_xmul, nj * 32, 64, {p_, t_, l_, u_, n_, j_, XG.at(), GU.at()}, {{0}, {std::sqrt((float)HD)}}); rot(GU.at(), 1024, 512, GM.at(), a, 2); go_(k_xmul, nj * 64, 64, {p_, t_, l_, u_, n_, j_, GM.at(), GY.at()}, {{1}, {std::sqrt(512.f)}}); go_(k_adde, tk.size(), 128, {GY.at(), ad[0], ad[1], ad[2], ad[3], gRows.at(), tab(td)}); return ga.mark(); }
        go_(k_une, nb * 768, 64, {gPool.at(), tab(t), tab(lv), tab(lt), tab(un), WE.at()}); go_(k_gather, nr, 64, {VXg.at(), tab(wh), XG.at()}); size_t a = 0; for (int i = 0; i < nb; i++) { const int n = B[i].b - B[i].a; gem(WE.at((size_t)i * 6291456), 1024, HD, 0, XG.at(a * HD * 2), n, HD, GU.at(a * 4096), 1024, std::sqrt((float)HD), 52); a += n; }
        rot(GU.at(), 1024, 512, GM.at(), nr, 2); a = 0; for (int i = 0; i < nb; i++) { const int n = B[i].b - B[i].a; gem(WE.at((size_t)i * 6291456 + 4194304), HD, 512, 0, GM.at(a * 1024), n, 512, GY.at(a * HD * 4), HD, std::sqrt(512.f), 52); a += n; } go_(k_adde, tk.size(), 128, {GY.at(), ad[0], ad[1], ad[2], ad[3], gRows.at(), tab(td)}); return ga.mark();
    }
    // work for the graphics part: whole experts, those with the most rows first, up to `most` rows
    int front(std::vector<Part> &B, long most, int least = 1) { int r = 0; B.clear(); qlock(); while ((int)B.size() < BE) { int b = 0; for (int e = 1; e < NE; e++) if (pend[e] > pend[b]) b = e; const int n = pend[b]; if (n < least || (!B.empty() && r + up8(n) > most)) break; Xp &x = xp[b]; B.push_back({b, x.at, x.at + n}); x.at += n; pend[b] = 0; trow -= n; r += up8(n); } qfree(); return r; }
    typedef std::deque<std::pair<long, std::vector<Part>>> Fly; bool landed_(Fly &fly) { if (fly.empty() || !ga.done(fly.front().first)) return false; for (const Part &q : fly.front().second) ended(xp[q.e], q.b - q.a); fly.pop_front(); return true; }
    void gexperts(int l) {
        Fly fly; std::vector<Part> B; double a = 0; while (open.load() > 0) { if (fly.size() < 3 && front(B, BR)) { if (fly.empty() && a > 0) twait += now() - a; a = 0; const long m = gsend(B); fly.push_back({m, B}); continue; } if (landed_(fly)) { if (fly.empty()) a = now(); continue; } if (fly.empty() && a == 0) a = now(); _mm_pause(); }
    }
    // One layer with graphics part and processor. The graphics part gets the whole core at once, in steps of NT tokens. As soon as a step is done, the processor looks up the experts of its tokens and starts with them.
    // After the core the graphics part takes experts too, those with many tokens, and the processor the others. Returns when the core was done
    static constexpr int GMIN = 128, GMOST = 512, GLEAST = 24;                                   // what the graphics part takes of the experts during the core: from so many open rows on, so many rows at most, experts with at least so many

    double layer(int l) {
        const int nt = (C + NT - 1) / NT; std::vector<long> mk_(nt); std::vector<std::atomic<int>> left(nt); std::atomic<int> td_{0}, nx{0}; std::atomic<bool> look{false}; double tc = 0; size_t o = 0; const auto M = mats_(l); for (int j = 0; j < 11; j++) { wl[j] = o; unpack(*M[j], WL.at(o)); o += (size_t)M[j]->R * M[j]->C * 2; }
        int sub = 0; const auto size = [&](int i) { return std::min(NT, C - i * NT); }; for (int i = 0; i < nt; i++) left[i] = size(i);
#ifdef PES_SME
        const bool cf = front_(l), cb = back_(l); std::vector<char> fh(nt, 0), bh(nt, 0); const auto bk_ = [&](int i) { return (bool)bh[i]; };      // steps whose first half and whose second half the processor calculates: decided when the time comes, so that both sides always have work
        int nh = 0, at_[FK], own[BK], slot_[64]; bool rd[FK] = {}; for (int &x : at_) x = -1; for (int &x : own) x = -1; std::atomic<int> nback{0}; std::deque<int> bq;
        // (under `look`) gives the graphics part all steps that are ready and starts the next halves on the processor
        const auto feed = [&](int fin) {
            if (fin >= 0 && bk_(fin)) bq.push_back(fin); for (Job &j : jb) if (j.ready.load(std::memory_order_acquire) >= 0) { own[j.slot] = -1; j.ready = -1; j.busy = false; nback--; } for (Job &j : jf) if (j.ready.load(std::memory_order_acquire) >= 0) { rd[j.slot] = true; j.ready = -1; j.busy = false; }
            for (int q = 0; q < BJ; q++) if (Job &j = jb[q]; !j.busy && !bq.empty()) { const int i = bq.front(); bq.pop_front(); j.busy = true; begin(j, l, i, slot_[i], i * NT, size(i)); }
            // never more than AHEAD steps wait for the graphics part. It takes a step whole if the processor has not started its first half, and gives the second half away if none is waiting there
            while (sub < nt && sub - td_.load() < AHEAD) { int k = -1, f = -1; const bool h = fh[sub]; if (h) { for (int q = 0; q < FK; q++) if (at_[q] == sub && rd[q]) f = q; if (f < 0) break; } if (cb && bq.empty()) { for (int q = 0; q < BK; q++) if (own[q] < 0) k = q; if (k >= 0) { own[k] = sub; slot_[sub] = k; bh[sub] = 1; nback++; } } gtile(l, sub * NT, size(sub), h ? &fr[f] : nullptr, k >= 0 ? &bg[k] : nullptr); mk_[sub++] = ga.mark(); }
            nh = std::max(nh, sub + (sub > 0)); if (cf) for (int q = 0; q < FJ; q++) if (Job &j = jf[q]; !j.busy && nh < nt) { int f = -1; for (int k = 0; k < FK; k++) if (at_[k] < td_.load()) f = k; if (f < 0) break; j.busy = true; rd[f] = false; at_[f] = nh; fh[nh] = 1; begin(j, l, nh, f, nh * NT, size(nh)); nh++; } };
        std::atomic<int> sub_{0}; const auto part = [&] { const bool f = unit.fast(); int s = 0; if (sub_.load(std::memory_order_relaxed) - td_.load(std::memory_order_relaxed) < 2) for (Job &j : jf) if ((s = step(j, f))) return s; for (Job &j : jb) if ((s = step(j, f))) return s; for (Job &j : jf) if ((s = step(j, f))) return s; return 0; };
#else
        const std::atomic<int> nback{0}; std::atomic<int> sub_{0}; const auto bk_ = [](int) { return false; }; const auto feed = [&](int) { while (sub < nt) { gtile(l, sub * NT, size(sub)); mk_[sub++] = ga.mark(); } }; const auto part = [] { return 0; };
#endif
        feed(-1); const float *yr_ = (const float *)ga.at(YR.at()); const uint16_t *v = (const uint16_t *)ga.at(VXg.at()); const float f = std::sqrt((float)HD);
        // (under `look`) experts for the graphics part. While it still waits for the next step of the core: a few with many tokens. After the core as many as possible, a third of what is left at a time
        Fly fly; std::vector<Part> B; std::atomic<int> nf{0}; const auto more = [&] {
            if (landed_(fly)) { nf = fly.size(); return true; } const bool core = td_.load(std::memory_order_relaxed) < nt; if (core ? sub > td_.load(std::memory_order_relaxed) || !fly.empty() || trow < GMIN : fly.size() >= 2 || (trow <= 200 && !fly.empty())) return false;
            if (!front(B, core ? GMOST : std::min<long>(BR, std::max<long>(160, trow * 3 / 10)), core ? GLEAST : 1)) return false; const long m = gsend(B); fly.push_back({m, B}); nf = fly.size(); return true; };
        TP.run([&](int t) {
            Part q; double a = 0;
            for (;;) {
                if ((td_.load(std::memory_order_acquire) < nt || nback.load() > 0 || nf.load(std::memory_order_relaxed) || trow.load(std::memory_order_relaxed) > 0) && !look.exchange(true, std::memory_order_acquire)) { bool g_ = false; const int i = td_.load(); const bool fin = i < sub && ga.done(mk_[i]); if (fin) { if (i == nt - 1) tc = now(); td_.store(i + 1, std::memory_order_release); } feed(fin ? i : -1); g_ = more(); sub_.store(sub, std::memory_order_relaxed); look.store(false, std::memory_order_release); if (g_) { if (a > 0) { twait += now() - a; a = 0; } continue; } }
                const int k = td_.load(std::memory_order_acquire), z = std::min(C, k * NT); int i = nx.load(std::memory_order_relaxed);
                if (i < z) { if (bk_(i / NT)) { nx.compare_exchange_strong(i, std::min(C, (i / NT + 1) * NT)); continue; } if (!nx.compare_exchange_strong(i, std::min(i + 16, z))) continue; const int e = std::min(i + 16, z), w = i / NT; for (int m = i; m < e; m++) { picks(l, m, yr_ + (size_t)m * 512); alignas(64) float x[HD]; for (int k = 0; k < HD; k += 16) _mm512_store_ps(x + k, _mm512_mul_ps(_mm512_set1_ps(f), _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(v + (size_t)m * HD + k))))); round8(x, HD, vm[m]); }
                    if (left[w].fetch_sub(e - i, std::memory_order_acq_rel) == e - i) route(l, w * NT, std::min(C, (w + 1) * NT)); continue; }
                if (part()) continue;
                if (grab(q)) { calc(q); continue; } if (!t && k == nt && !nf.load(std::memory_order_relaxed)) { if (a == 0) a = now(); } else a = 0;
                if (open.load() == 0) return; _mm_pause();
                } });
        ga.wait(ga.mark()); rat = 0; each(C, [&](int i) { if (os[i]) { Net::add1(mo(i), co(i), 1); os[i] = 0; } });
        return tc;
    }
    void gstart() {
        ts.assign(tb.begin(), tb.end()); if (ga.unified) td = ts; else { td.resize(C); for (int i = 0; i < C; i++) td[i] = i; } rat = 0; if ((int)ts.size() > Cm) abort(); std::vector<float> r((size_t)std::max(N.nlin * 3, 9) * H4, 0.f); for (int i = 0; i < N.nlin; i++) for (int j = 0; j < 3; j++) { const int q = p0 - 3 + j; if (q >= 0) memcpy(&r[(size_t)(i * 3 + j) * H4], N.ring + ((size_t)i * RG + q % RG) * H4, H4 * 4); } ga.write(RC.at(), r.data(), (size_t)N.nlin * 3 * H4 * 4);
        std::fill(r.begin(), r.end(), 0.f); for (int j = 0; j < 9; j++) { const int q = p0 - 9 + j; if (q >= 0) memcpy(&r[(size_t)j * H4], N.pring + (size_t)(q % RG) * H4, H4 * 4); } ga.write(PC.at(), r.data(), (size_t)9 * H4 * 4); const int nf = QL - N.nlin; if (N.IG) { std::fill(r.begin(), r.end(), 0.f); for (int i = 0; i < nf; i++) for (int j = 0; j < 3; j++) { const int q = p0 - 3 + j; if (q >= 0) memcpy(&r[(size_t)(i * 3 + j) * 640 + 512], &N.ixr[((size_t)i * RG + q % RG) * 128], 512); } ga.write(IC.at(), r.data(), (size_t)nf * 3 * 640 * 4); }
        ga.up(gS.b, 0, (size_t)N.nlin * 32 * 32768); if ((int)N.kt.size() > (N.TM / N.SP + 8) * 2 * N.NF) abort(); ga.write(gKt.at(), N.kt.data(), N.kt.size() * 4); go_(k_rows, C, 128, {gPool.at(), tab(ts), gRows.at(), tab(td)}); }
    void gend() {                                                                                 // the last sum, and the state back to where the writing part expects it
        const Arg t = tab(td); go_(k_add, C, 128, {gRows.at(), t, INJ.at(), YO.at()}); if (!ga.unified) go_(k_back, C, 128, {gRows.at(), t, gPool.at(), tab(ts)}); const int p = p0 + C, nf = QL - N.nlin; std::vector<float> r((size_t)std::max(N.nlin * 3, 9) * H4); ga.read(r.data(), RC.at(), (size_t)N.nlin * 3 * H4 * 4); for (int i = 0; i < N.nlin; i++) for (int j = 0; j < 3; j++) if (p - 3 + j >= 0) memcpy(N.ring + ((size_t)i * RG + (p - 3 + j) % RG) * H4, &r[(size_t)(i * 3 + j) * H4], H4 * 4);
        ga.read(r.data(), PC.at(), (size_t)9 * H4 * 4); for (int j = 0; j < 9; j++) if (p - 9 + j >= 0) memcpy(N.pring + (size_t)((p - 9 + j) % RG) * H4, &r[(size_t)j * H4], H4 * 4); if (N.IG) { ga.read(r.data(), IC.at(), (size_t)nf * 3 * 640 * 4); for (int i = 0; i < nf; i++) for (int j = 0; j < 3; j++) if (p - 3 + j >= 0) memcpy(&N.ixr[((size_t)i * RG + (p - 3 + j) % RG) * 128], &r[(size_t)(i * 3 + j) * 640 + 512], 512); }
        ga.down(gS.b, 0, (size_t)N.nlin * 32 * 32768); for (int l = 0; l < QL; l++) if (N.L[l].lin) N.bp[N.L[l].li] = p; }
