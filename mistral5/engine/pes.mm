// Mistral 5 Nano on a Mac with Apple silicon. The graphics part calculates everything, the processor decides which expert parts stay in memory, are read from the SSD, or are left out.
//   clang++ -O3 -std=c++20 -fobjc-arc pes.mm -o pes-engine -framework Metal -framework Foundation -framework ImageIO -framework CoreGraphics
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <libproc.h>
#include <deque>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <numeric>
#include <poll.h>
#include <sys/mman.h>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include "policy.h"
using std::string; using std::vector; using namespace pes;
#define die(...) (fprintf(stderr, __VA_ARGS__), fputc('\n', stderr), exit(1))
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
constexpr int MOST = 2304, SC = 8 << 20;                                 // most positions a token reads, room for the values of positions
constexpr int H = 3072, DQ = 16896, NT = 5, VOC = 262144, ND = 8;      // state, numbers of the Gated Delta Product per token, layers the draft model looks at, words, most tokens in one step while writing
struct Par { int a[12]; float f[8]; };

// ---------------------------------------------------------------- graphics part
struct Ref { id<MTLBuffer> b; size_t o = 0; Ref at(size_t x) const { return {b, o + x}; } char *p() const { return (char *)b.contents + o; } };
struct Gpu {
    std::function<void()> idle;                                     // what the processor does while it waits
    id<MTLDevice> d; id<MTLCommandQueue> q; id<MTLLibrary> lib; id<MTLSharedEvent> ev; id<MTLCommandBuffer> cb, last; id<MTLComputeCommandEncoder> en; uint64_t sig = 0; std::map<string, id<MTLComputePipelineState>> ps; vector<id<MTLBuffer>> all, pools; size_t used = 0; double busy = 0; std::mutex mu; vector<id<MTLCommandBuffer>> sent;
    void open(const string &src) { d = MTLCreateSystemDefaultDevice(); if (!d) die("no graphics part found"); q = [d newCommandQueue]; ev = [d newSharedEvent]; NSError *e = nil; NSString *s = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:src.c_str()] encoding:NSUTF8StringEncoding error:&e]; if (!s) die("%s is missing", src.c_str()); lib = [d newLibraryWithSource:s options:nil error:&e]; if (!lib) die("%s", e.localizedDescription.UTF8String); first = src; }
    string first; id<MTLLibrary> lib2;                                // kernels for pictures (names with v_), compiled when the first one arrives
    void more(const string &file) { NSError *e = nil; const string dir = first.substr(0, first.rfind('/') + 1); NSString *t[2]; int i = 0; for (const string &f : {first, dir + file}) { t[i] = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:f.c_str()] encoding:NSUTF8StringEncoding error:&e]; if (!t[i++]) die("%s is missing", f.c_str()); } lib2 = [d newLibraryWithSource:[t[0] stringByAppendingString:t[1]] options:nil error:&e]; if (!lib2) die("%s", e.localizedDescription.UTF8String); }
    Ref mem(size_t n) { id<MTLBuffer> b = [d newBufferWithLength:(n + 16383) & ~(size_t)16383 options:MTLResourceStorageModeShared]; if (!b) die("not enough memory for %.2f GB", n / 1e9); used += b.length; all.push_back(b); change(b, true); return {b, 0}; }
    void drop(Ref r) { change(r.b, false); used -= r.b.length; all.erase(std::find(all.begin(), all.end(), r.b)); }      // the system gets the memory back when the last Ref is gone; nothing may be running
    id<MTLComputePipelineState> pipe(const char *name, int N = 1, int B = 4, int O = 0, int L = 1) {
        string k = string(name) + "/" + std::to_string(N) + "/" + std::to_string(B) + "/" + std::to_string(O) + "/" + std::to_string(L); auto i = ps.find(k); if (i != ps.end()) return i->second;
        MTLFunctionConstantValues *v = [MTLFunctionConstantValues new]; int c[4] = {N, B, O, L}; for (int j = 0; j < 4; j++) [v setConstantValue:&c[j] type:MTLDataTypeInt atIndex:j]; NSError *e = nil; id<MTLFunction> f = [(name[0] == 'v' && name[1] == '_' ? lib2 : lib) newFunctionWithName:[NSString stringWithUTF8String:name] constantValues:v error:&e]; if (!f) die("%s: %s", name, e.localizedDescription.UTF8String); id<MTLComputePipelineState> p = [d newComputePipelineStateWithFunction:f error:&e]; if (!p) die("%s: %s", name, e.localizedDescription.UTF8String); if (getenv("GPULOG")) fprintf(stderr, "%s: up to %lu threads\n", k.c_str(), (unsigned long)p.maxTotalThreadsPerThreadgroup); return ps[k] = p; }
    void begin() { if (!cb) { cb = [q commandBufferWithUnretainedReferences]; en = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; } }
    void run(id<MTLComputePipelineState> p, std::initializer_list<Ref> r, const Par &a, int gx, int gy = 1, int th = 128) { if (gx < 1 || gy < 1) return; begin(); [en setComputePipelineState:p]; int i = 0; for (auto &x : r) [en setBuffer:x.b offset:x.o atIndex:i++]; [en setBytes:&a length:sizeof a atIndex:i]; [en dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(th, 1, 1)]; if (prof) timed(p); }
    void timed(id<MTLComputePipelineState> p) { id<MTLCommandBuffer> c = cb; send(); [c waitUntilCompleted]; for (auto &x : ps) if (x.second == p) { auto &z = cost[x.first]; z.first += (c.GPUEndTime - c.GPUStartTime) * 1e3; z.second++; } }
    bool prof = false; std::map<string, std::pair<double, int>> cost;      // time of every kernel, only for tuning (PROF=1)
    bool fixed = false;                                             // macOS 15 and later: all memory is registered once for the whole queue, otherwise for every command buffer
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    id set = nil; void change(id<MTLBuffer> b, bool in) { if (!set) return; if (@available(macOS 15.0, *)) { id<MTLResidencySet> r = set; if (in) [r addAllocation:b]; else [r removeAllocation:b]; [r commit]; } }
#else
    void change(id<MTLBuffer>, bool) {}
#endif
    void keepAll() {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) { MTLResidencySetDescriptor *k = [MTLResidencySetDescriptor new]; k.initialCapacity = all.size(); NSError *e = nil; id<MTLResidencySet> r = [d newResidencySetWithDescriptor:k error:&e]; if (!r) return; for (auto &b : all) [r addAllocation:b]; [r commit]; [r requestResidency]; [q addResidencySet:r]; set = r; fixed = true; }
#endif
    }
    void bar() { if (en) [en memoryBarrierWithScope:MTLBarrierScopeBuffers]; }
    uint64_t send() { if (!cb) return sig; [en endEncoding]; en = nil; [cb encodeSignalEvent:ev value:++sig]; [cb commit]; sent.push_back(cb); cb = nil; return sig; }
    void wait(uint64_t s) { const double t = now(); while (ev.signaledValue < s) { if (now() - t > 20000) { for (auto c : sent) if (c.status == MTLCommandBufferStatusError) die("graphics part: %s", c.error.localizedDescription.UTF8String); die("the graphics part does not answer"); } if (idle) idle(); __builtin_arm_yield(); } size_t k = 0; while (k < sent.size() && sent[k].status == MTLCommandBufferStatusCompleted) { busy += (sent[k].GPUEndTime - sent[k].GPUStartTime) * 1e3; k++; } sent.erase(sent.begin(), sent.begin() + k); }
};
static Gpu g;

// ---------------------------------------------------------------- files
struct Reader {                                                    // several reads at the same time, in pieces, so that an urgent one never waits long. Order: 0 now, 1 and 2 the next two blocks, 3 spare time
    static constexpr size_t PIECE = 1 << 19; struct T { Load l; int fd; char *p; size_t n; off_t o; size_t next = 0; int open = 0; }; std::deque<T *> q[4]; vector<Load> done; vector<std::thread> th; std::mutex m; std::condition_variable cv; bool stop = false; std::atomic<int> ready{0}, live{0};
    void start(int n) { for (int i = 0; i < n; i++) th.emplace_back([this] { std::unique_lock<std::mutex> k(m); for (;;) {
        int c = 0; cv.wait(k, [&] { if (stop) return true; for (c = 0; c < 4; c++) if (q[c].size()) return true; return false; }); if (stop) return; T *t = q[c].front(); size_t a = t->next, z = std::min(t->n, a + PIECE); t->next = z; t->open++; if (z == t->n) q[c].pop_front(); k.unlock();
        while (a < z) { const ssize_t r = pread(t->fd, t->p + a, z - a, t->o + a); if (r <= 0) die("the SSD could not be read"); a += r; } k.lock(); if (!--t->open && t->next == t->n) { done.push_back(t->l); delete t; ready++; } } }); }
    void add(int c, const Load &l, int fd, char *p, size_t n, off_t o) { { std::lock_guard<std::mutex> k(m); q[c].push_back(new T{l, fd, p, n, o}); live++; } cv.notify_all(); }
    template <class F> void collect(F &&f) { if (!ready) return; vector<Load> d; { std::lock_guard<std::mutex> k(m); d.swap(done); ready = 0; } for (auto &l : d) { live--; f(l); } }
    // reads for block b that wait: the needed ones move to list `to`, the others are called off if they have not started
    template <class F> void aim(int b, const vector<float> &need, int to, F &&off) { vector<Load> x; { std::lock_guard<std::mutex> k(m); for (int c = 1; c < 4; c++) { std::deque<T *> r; for (T *t : q[c]) { if (t->l.m != b) r.push_back(t); else if (need[t->l.e] > 0 || t->next) (c > to ? q[to] : r).push_back(t); else { x.push_back(t->l); delete t; } } q[c].swap(r); } } for (auto &l : x) { live--; off(l); } }
    ~Reader() { { std::lock_guard<std::mutex> k(m); stop = true; } cv.notify_all(); for (auto &t : th) t.join(); }
};
static Reader rd;
static int fileIn(const string &f, bool direct) { const int fd = open(f.c_str(), O_RDONLY); if (fd < 0) die("%s is missing", f.c_str()); if (direct) fcntl(fd, F_NOCACHE, 1); return fd; }
struct Mat { int bits = 0, rows, groups; size_t c, s, t; float top = 0; };
struct Pack { Ref m; std::map<string, Mat> mat; std::map<string, size_t> vec; string blocks;      // core.bin + core.idx, draft.bin + draft.idx
    void load(const string &f) { std::ifstream in(f + ".idx"); if (!in) die("%s.idx is missing", f.c_str()); string l; while (std::getline(in, l)) { std::istringstream s(l); string k, n; s >> k >> n; if (k == "m") { Mat a; int cols; s >> a.bits >> a.rows >> cols >> a.c >> a.s >> a.t; a.groups = cols / 32; mat[n] = a; } else if (k == "v") { size_t c, o; s >> c >> o; vec[n] = o; } else if (k == "blocks") blocks = n; } const int fd = fileIn(f + ".bin", true); const size_t n = lseek(fd, 0, SEEK_END); m = g.mem(n); rd.add(0, Load{-1, 0, 0, 0}, fd, m.p(), n, 0); while (rd.live) { rd.collect([](const Load &) {}); usleep(100); } close(fd); for (auto &x : mat) { const float *t = (const float *)m.at(x.second.t).p(); for (int i = 0; i < 256; i++) x.second.top = std::max(x.second.top, std::fabs(t[i])); } }
    Ref v(const string &n) const { auto i = vec.find(n); if (i == vec.end()) die("%s is missing in the model file", n.c_str()); return m.at(i->second); }
    const Mat &w(const string &n) const { auto i = mat.find(n); if (i == mat.end()) die("%s is missing in the model file", n.c_str()); return i->second; }
};
static Pack core;
static float sg(float x) { return 1.f / (1.f + std::exp(-x)); }

// matrix x tokens: x half [n][xs], y [n][ys] in float (O 0), half (1) or half after the activation (2)
static void mul(const Pack &P, const string &name, Ref x, int xs, Ref y, int ys, int n, int O, int rows = 0) {
    const Mat &a = P.w(name); const int R = rows ? rows : a.rows; Par p{{a.groups, R, 0, xs, ys}}; for (int t = 0; t < n;) { const int L = n - t, N = L < 32 || R % 32 ? L > 4 && R % 32 == 0 ? 8 : std::min(L, 4) : L < 64 ? 32 : 64, k = std::max(1, L / N); p.a[5] = L; if (N > 8) { p.f[0] = 1 / a.top; p.f[1] = a.top; } p.a[2] = t; g.run(g.pipe(N > 8 ? "mulbig" : N > 4 ? "mulsome" : "mul", N, a.bits, O), {P.m.at(a.c), P.m.at(a.s), P.m.at(a.t), x, y}, p, k, (R + 31) / 32); t += N * k; } }

#include "pictures.h"
// ---------------------------------------------------------------- the model
struct Block { bool star; int moe = -1; bool ffn; string n; float rx[3], sx[3], ry[3], w1[6], w2[6]; int tap = -1; vector<float> bias; };
struct Model {
    vector<Block> B; int ctx, NC, room4 = 0, room0 = 8192; bool fp4 = true; size_t kvB = 144, ixB = 72;                    // ctx: longest text; room4: positions the KV cache has room for now, room0: at the start; kvB, ixB: bytes of a key or a value, and of an index key
    Policy pol; vector<int> fx; vector<Ref> poolA, poolB; size_t perA, perB; int na, nb; int words; vector<float> wt; Ref fin; float rf[3];
    Ref h, x, s, s1, raw, cv, bt, dc, rt, gt, out, og, y1, y2, hid, rl, z, jobs, uses, list, eh, eo, zz, qa, iq, iw, sc, lim, kv, lg, feat; vector<Ref> S, r0, r1, r2, K, V, I;
    std::function<void(int, int)> after;                             // work for the graphics part while the processor picks the words
    int stood = 0, len = 0; float prompt = 6;                        // prompt: factor on the price while a prompt is read
    double tR = 0, tC = 0, tW = 0, tL = 0, tG = 0; long steps = 0; vector<float> chance;
    Ref slot(int p, int i) const { const auto &v = p ? poolB : poolA; const size_t per = p ? perB : perA; return v[i / per].at((i % per) * (size_t)(p ? BB : BA)); }
    void open(const string &dir, int c, int chunk) {
        core.load(dir + "/core"); ctx = c; NC = chunk; words = fileIn(dir + "/words.bin", false); wt.resize(256); if (pread(words, wt.data(), 1024, 0) != 1024) die("words.bin cannot be read");
        int l = 0, m = 0, gd = 0, st = 0;
        for (size_t i = 0; i + 1 < core.blocks.size(); i += 2) { Block b; b.star = core.blocks[i] == '*'; const char f = core.blocks[i + 1]; b.ffn = f != '.'; b.n = "b" + std::to_string(l++) + "."; if (f == 'E') b.moe = m++; auto rdv = [&](const char *k, float *o) { const float *q = (const float *)core.v(b.n + k).p(); for (int j = 0; j < 3; j++) o[j] = sg(q[j]); }; auto wr = [&](const char *k, float *o) { const float *q = (const float *)core.v(b.n + k).p(); for (int j = 0; j < 3; j++) { o[j] = 1 - .1f * sg(-q[3 + j]); o[3 + j] = 2 * sg(q[j]); } };
            rdv("ar", b.rx); wr("aw", b.w1); if (b.ffn) { rdv("fr", b.ry); wr("fw", b.w2); } if (b.moe >= 0) { rdv("sr", b.sx); const float *q = (const float *)core.v(b.n + "bias").p(); b.bias.assign(q, q + NE); } if (b.star) st++; else gd++; if (b.moe >= 0) at.push_back(B.size()); B.push_back(b); }
        if (m != NM) die("the model file has %d blocks with experts", m); { const float *q = (const float *)core.v("tap").p(); for (int i = 0; i < 4; i++) B[(int)q[i]].tap = i; const float *r = (const float *)core.v("read").p(); for (int j = 0; j < 3; j++) rf[j] = sg(r[j]); }
        const size_t F = 4, U = (size_t)NC * TOPK; h = g.mem(NC * H * 3 * F); x = g.mem(NC * H * 2); s = g.mem(NC * H * 2); raw = g.mem((size_t)NC * DQ * 2); cv = g.mem((size_t)NC * DQ * 2); bt = g.mem(NC * 72 * F); dc = g.mem(NC * 24 * F); rt = g.mem(NC * 96 * F); gt = g.mem(NC * 1536 * F); out = g.mem(NC * 1536 * F); og = g.mem(NC * 4096 * 2); y1 = g.mem(NC * H * F); y2 = g.mem(NC * H * F); hid = g.mem((size_t)NC * 12288 * 2); rl = g.mem((size_t)NC * NE * 3 * F); s1 = g.mem((size_t)NC * H * 2 * 2); z = g.mem(NC * 768 * 2);
        jobs = g.mem(U * 40); uses = g.mem(U * 8); list = g.mem(U * 4); eh = g.mem(U * 4096 * 2); eo = g.mem(U * 768 * 2); zz = g.mem(NC * 768 * 2); qa = g.mem((size_t)NC * 4096 * 2); iq = g.mem(NC * 512 * 2); iw = g.mem(NC * 256); sc = g.mem((size_t)SC * F); lim = g.mem((size_t)NC * (MOST + 1) * 4); kv = g.mem((size_t)NC * 640 * 2); lg = g.mem((size_t)ND * VOC * F); feat = g.mem((size_t)NC * NT * H * 2);
        for (int i = 0; i < gd; i++) { S.push_back(g.mem(24 * 64 * 128 * 4)); r0.push_back(g.mem(16 * DQ * 2)); r1.push_back(g.mem(16 * DQ * 2)); r2.push_back(g.mem(16 * 96 * 4)); } if (!fp4) { kvB = 512; ixB = 256; } room4 = room0 = std::min(room0, ctx); for (int i = 0; i < st; i++) { K.push_back(g.mem(room4 * kvB)); V.push_back(g.mem(room4 * kvB)); I.push_back(g.mem(room4 * ixB)); }
        { std::ifstream f(dir + "/policy.bin", std::ios::binary); pol.err.resize(NM * NE * 3); pol.prior.resize(NM * NE); f.read((char *)pol.err.data(), pol.err.size() * 4); f.read((char *)pol.prior.data(), pol.prior.size() * 4); if (!f) die("policy.bin is missing or too short"); }
        fixed = g.used; folder = dir; }
    string folder;
    double room = 0, part1 = .75; vector<std::pair<double, double>> prices;      // room: GB for expert parts while the KV cache has its first size; part1: share of it for the first parts; prices: the price for some amounts of memory for experts
    void slots(double gb, int &a, int &b) const { a = std::min((int)(gb * 1e9 * part1 / BA), NM * NE); b = std::min((int)(gb * 1e9 * (1 - part1) / BB), 2 * NM * NE); }
    void resize(int p, int n) {                                      // slots of a pool, in buffers of about 30 MB. The parts in them must have been moved out before
        auto &v = p ? poolB : poolA; const size_t per = p ? perB : perA, sz = p ? BB : BA, want = (n + per - 1) / per; while (v.size() > want) { g.drop(v.back()); v.pop_back(); }
        for (size_t i = v.size() ? v.size() - 1 : 0; i < want; i++) { const size_t m = std::min(per, n - i * per) * sz; if (i < v.size() && v[i].b.length == ((m + 16383) & ~(size_t)16383)) continue; const Ref r = g.mem(m); if (i < v.size()) { memcpy(r.p(), v[i].p(), std::min((size_t)v[i].b.length, m)); g.drop(v[i]); v[i] = r; } else v.push_back(r); }
        (p ? nb : na) = n; g.pools.clear(); for (auto *q : {&poolA, &poolB}) for (auto &r : *q) g.pools.push_back(r.b); }
    void setPrice() { if (prices.empty()) return; const double x = (na * (double)BA + nb * (double)BB) / 1e9; size_t i = 1; while (i + 1 < prices.size() && prices[i].first < x) i++; if (prices.size() < 2) { pol.price = prices[0].second; return; } const auto &a = prices[i - 1], &b = prices[i]; const double f = std::clamp((x - a.first) / (b.first - a.first), 0., 1.); pol.price = std::exp(std::log(a.second) * (1 - f) + std::log(b.second) * f); }
    // The KV cache grows with the text, and expert parts make room for it. fresh: a new text begins, so a large cache may shrink again
    void fit(int need, bool fresh) {
        need = std::min(need, ctx); int c = room4; if (need > room4) c = std::max(need, room4 + std::max(4096, room4 / 4)); else if (fresh && need < room4 / 2) c = std::max(room0, need); c = std::min((c + 1023) & ~1023, ctx); if (c == room4) return;
        release(); g.wait(g.send()); const bool sp = spare; spare = false; while (rd.live) { collect(); usleep(50); } spare = sp; const bool more = c > room4; int a, b; slots(room - (c - room0) * (double)(2 * kvB + ixB) * K.size() / 1e9, a, b); if (a < 1 || b < 1) die("not enough memory for a text of %d tokens", need);
        auto pools = [&] { vector<Policy::Move> mv; pol.resize(0, a, mv); pol.resize(1, b, mv); for (auto &m : mv) memcpy(slot(m.p, m.to).p(), slot(m.p, m.from).p(), m.p ? BB : BA); resize(0, a); resize(1, b); }; if (more) pools();
        for (size_t i = 0; i < K.size(); i++) for (auto *v : {&K, &V, &I}) { const size_t z = v == &I ? ixB : kvB; const Ref r = g.mem(c * z); memcpy(r.p(), (*v)[i].p(), std::min({len, room4, c}) * z); g.drop((*v)[i]); (*v)[i] = r; } room4 = c; if (!more) pools(); setPrice(); }
    void fill(double gb, double share) {                             // room for expert parts, and the ones that ordinary text uses most
        const string &dir = folder; if (gb < .2) die("too little memory: %.2f GB are needed without experts", g.used / 1e9); room = gb; part1 = share; int a, b; slots(gb, a, b); const double all = (g.used + (double)a * BA + (double)b * BB) / 1e9, most = g.d.recommendedMaxWorkingSetSize / 1e9; if (all > most) die("%.1f GB is more than the graphics part may use on this computer (%.1f GB)", all, most); perA = 16; perB = 36; resize(0, a); resize(1, b); setPrice();
        have.assign(NM, false); for (int i = 0; i < NM; i++) { char f[300]; snprintf(f, sizeof f, "%s/experts/E%02d.bin", dir.c_str(), i); const int fd = ::open(f, O_RDONLY); if (fd >= 0) { fcntl(fd, F_NOCACHE, 1); have[i] = true; } else if (!getenv("PES_PARTIAL")) die("%s is missing", f); fx.push_back(fd); }
        pol.init(na, nb); pol.have = have; pol.warm(); for (int k = 0; k < NM * NE; k++) for (int p = 0; p < 3; p++) if (pol.x[k].slot[p] >= 0) load({k / NE, k % NE, p, pol.x[k].slot[p]}, 0); while (rd.live) { collect(); usleep(200); } chance.assign(NC, 1.f); g.keepAll(); g.idle = [this] { collect(); }; }
    vector<bool> have; size_t fixed = 0;
    void load(const Load &q, int c) { rd.add(c, q, fx[q.m], slot(q.part > 0, q.slot).p(), Policy::size(q.part), (off_t)q.e * (BA + 2 * BB) + (q.part ? BA + (off_t)(q.part - 1) * BB : 0)); }
    vector<int> busy; bool soon = true, spare = true; int far = 2;                // busy: experts the graphics part is working with, their parts must stay
    void release() { for (int k : busy) pol.x[k].lock--; busy.clear(); }
    void collect() { rd.collect([&](const Load &l) { pol.arrived(l); }); Load q; while (spare && !full && rd.live < 2 && pol.next(q)) load(q, 3); }
    void reset() { for (auto &a : S) memset(a.p(), 0, 24 * 64 * 128 * 4); stood = len = 0; }
    void word(int t, float *o) const { uint8_t b[3168]; if (pread(words, b, 3168, 1024 + (off_t)t * 3168) != 3168) die("words.bin cannot be read"); for (int i = 0; i < 96; i++) { const float f = wt[b[3072 + i]]; for (int j = 0; j < 32; j++) o[i * 32 + j] = (b[i * 32 + j] - 127.5f) * f; } }
    void readmix(const float *a, Ref w, Ref o, int step, int n) { Par p{{step}, {a[0], a[1], a[2], 1e-5f}}; g.run(g.pipe("readmix"), {h, w, o}, p, n); }
    void addmix(const float *a, Ref u, Ref v, bool two, int n) { Par p{{two}}; for (int i = 0; i < 6; i++) p.f[i] = a[i]; g.run(g.pipe("addmix"), {h, u, v}, p, n); }
    void gdp(const Block &b, int i, Ref in, int xs, int n, int c, int save) {
        const string &N = b.n; mul(core, N + "q", in, xs, raw, DQ, n, 1); mul(core, N + "k", in, xs, raw.at(3072 * 2), DQ, n, 1); mul(core, N + "v", in, xs, raw.at(12288 * 2), DQ, n, 1); mul(core, N + "gate", in, xs, gt, 1536, n, 0); mul(core, N + "beta", in, xs, bt, 72, n, 0); mul(core, N + "decay", in, xs, dc, 24, n, 0); g.bar();
        g.run(g.pipe("conv"), {raw, r0[i], core.v(N + "conv"), cv}, Par{{c}}, 33, n); g.begin(); { auto p = g.pipe("rates"); [g.en setComputePipelineState:p]; int k = 0; for (Ref r : {bt, dc, core.v(N + "alog"), core.v(N + "dt"), rt}) [g.en setBuffer:r.b offset:r.o atIndex:k++]; [g.en dispatchThreads:MTLSizeMake(96, n, 1) threadsPerThreadgroup:MTLSizeMake(96, 1, 1)]; } g.bar();
        g.run(g.pipe("recur"), {S[i], r1[i], r2[i], cv, rt, out}, Par{{stood, c, n, save}}, 24, 1, 256); g.bar(); g.run(g.pipe("outgate"), {out, gt, core.v(N + "onorm"), og}, Par{}, 6, n); g.run(g.pipe("keep"), {raw, cv, rt, r0[i], r1[i], r2[i]}, Par{{c, n}}, std::min(n, ND)); g.bar(); mul(core, N + "o", og, 1536, y1, H, n, 0); g.bar(); }
    void star(const Block &b, int i, Ref in, int xs, int n, int c) {
        const string &N = b.n; const bool idx = c + n > 2048; const Ref k = fp4 ? kv : K[i].at(c * kvB), v = fp4 ? kv.at(512) : V[i].at(c * kvB), ik = fp4 ? kv.at(1024) : I[i].at(c * ixB); const int ks = fp4 ? 640 : 256, is = fp4 ? 640 : 128;
        mul(core, N + "q", in, xs, qa, 4096, n, 1); mul(core, N + "k", in, xs, k, ks, n, 1); mul(core, N + "v", in, xs, v, ks, n, 1); mul(core, N + "ik", in, xs, iw, 128, n, 1); g.bar();
        g.run(g.pipe("norm"), {iw, core.v(N + "ikw"), core.v(N + "ikb"), ik}, Par{{128, 128, is}, {1e-6f}}, n, 1, 32); if (fp4) { g.run(g.pipe("pack"), {k, K[i].at(c * kvB)}, Par{{256, ks, (int)kvB}}, n, 1, 32); g.run(g.pipe("pack"), {v, V[i].at(c * kvB)}, Par{{256, ks, (int)kvB}}, n, 1, 32); } if (idx) g.run(g.pipe("norm"), {in, core.v(N + "iqw"), core.v(N + "iqb"), og}, Par{{H, xs, H}, {1e-6f}}, n, 1, 32); g.bar(); if (fp4) { g.run(g.pipe("pack"), {ik, I[i].at(c * ixB)}, Par{{128, is, (int)ixB}}, n, 1, 32); g.bar(); }
        if (idx) { mul(core, N + "iq", og, H, iq, 512, n, 1); mul(core, N + "iw", in, xs, iw, 4, n, 0); g.bar(); const int P = c + n, R = std::min(n, SC / P); for (int t = 0; t < n; t += R) { const int m = std::min(R, n - t); g.run(g.pipe("rank", 1, 4, fp4), {iq, I[i], iw, sc}, Par{{c, P, (int)ixB, t}}, (c + t + m + 3) / 4, m); g.bar(); g.begin(); [g.en setThreadgroupMemoryLength:16 atIndex:0]; g.run(g.pipe("limit"), {sc, lim}, Par{{c, P, 0, t}}, m, 1, 256); g.bar(); } }
        g.run(g.pipe("attend", 1, 4, fp4), {qa, K[i], V[i], lim, og}, Par{{c, (int)kvB, idx}}, 16, n, 256); g.bar(); mul(core, N + "o", og, 4096, y1, H, n, 0); g.bar(); }
    struct JobG { uint64_t p1, p2, p3; int use, n, a, b; }; struct Use { int tok; float w; }; vector<Load> loads; vector<Job> need; double lv[4] = {0}; bool full = false; int cap = 3;      // full: every expert in all parts (for checks)
    int cnt[17][4]; int first[17][4]; int nu = 0;
    vector<int> at; vector<Job> ex[2]; vector<float> ew[2];            // at: place of the blocks with experts; ex, ew: what the next two of them will probably want
    bool there() { for (auto &j : need) if (pol.level(at2 * NE + j.e) < j.lev) return false; return true; } int at2 = 0;
    void choose(int m, int n) {
        at2 = m;                                      // which experts the tokens want, what is read, and the lists for the graphics part
        struct U { int e, t; float w; }; static vector<U> v; static vector<float> w2; auto wants = [&](const float *r, int m) {      // the 10 best experts of every token
            const vector<float> &bias = B[at[m]].bias; v.clear(); w2.assign(NE, 0.f); need.clear(); loads.clear(); for (int t = 0; t < n; t++) { float s[NE], q[NE]; int o[NE]; for (int e = 0; e < NE; e++) { s[e] = sg(r[t * NE + e]); q[e] = s[e] + bias[e]; o[e] = e; } std::partial_sort(o, o + TOPK, o + NE, [&](int a, int c) { return q[a] > q[c]; }); float a = 0; for (int k = 0; k < TOPK; k++) a += s[o[k]]; for (int k = 0; k < TOPK; k++) { const float w = s[o[k]] / a * 3.16f; v.push_back({o[k], t, w}); w2[o[k]] += w * w * chance[t]; } } for (int e = 0; e < NE; e++) if (w2[e] > 0) need.push_back({e, 0, w2[e]}); };
        auto off = [&](const Load &l) { pol.cancel(l); }; const float *r = (const float *)rl.p(); release();
        for (int k = far; k; k--) if (soon && !full && m + k < NM && have[m + k]) { wants(r + (size_t)k * n * NE, m + k); ex[k - 1] = need; ew[k - 1] = w2; }
        wants(r, m); if (have[m]) { rd.aim(m, w2, 0, off); if (full) pol.everything(m, need, loads, cap); else pol.decide(m, need, loads); } for (auto &q : loads) load(q, 0); for (auto &j : need) if (j.lev) { busy.push_back(m * NE + j.e); pol.x[m * NE + j.e].lock++; }
        for (int k = 1; k <= far; k++) if (soon && !full && m + k < NM && have[m + k]) { rd.aim(m + k, ew[k - 1], k, off); loads.clear(); pol.expect(m + k, ex[k - 1], loads, k == 1 ? pol.soon : pol.soon2); for (auto &q : loads) load(q, k); }
        int lev[NE] = {0}; for (auto &j : need) lev[j.e] = j.lev; std::sort(v.begin(), v.end(), [&](const U &a, const U &c) { return a.e != c.e ? a.e < c.e : a.t < c.t; }); int *L = (int *)list.p(); std::fill(L, L + n * TOPK, -1); static vector<int> fill; fill.assign(n, 0); Use *u = (Use *)uses.p(); nu = 0; static vector<JobG> T[17][4]; for (auto &a : T) for (auto &c : a) c.clear();
        for (size_t i = 0; i < v.size();) { size_t k = i; while (k < v.size() && v[k].e == v[i].e) k++; const int e = v[i].e, l = lev[e]; for (size_t q = i; q < k; q++) { lv[l]++; } if (l) { const auto &X = pol.x[m * NE + e]; auto ad = [&](int p) -> uint64_t { if (p >= l) return 0; const Ref a = slot(p > 0, X.slot[p]); return a.b.gpuAddress + a.o; }; for (size_t q = i, c; q < k; q += c) { const size_t z = k - q; c = z >= 16 ? 16 : z >= 8 ? 8 : z == 4 ? 2 : std::min(z, (size_t)3); T[c][l].push_back({ad(0), ad(1), ad(2), nu, (int)c}); for (size_t y = 0; y < c; y++) { u[nu] = {v[q + y].t, v[q + y].w}; L[v[q + y].t * TOPK + fill[v[q + y].t]++] = nu; nu++; } } } i = k; }
        JobG *J = (JobG *)jobs.p(); int a = 0; for (int c = 1; c < 17; c++) for (int l = 1; l < 4; l++) { first[c][l] = a; cnt[c][l] = T[c][l].size(); for (auto &j : T[c][l]) J[a++] = j; } }
    // one step: n tokens from position c on. logits of the last `want` tokens go to lg
    void step(const int *tok, int n, int c, int want) {
        if (c + n > ctx) die("the text is longer than the context"); if (c + n > room4) fit(c + n, false); const double t0 = now(); float *o = (float *)h.p(); for (int t = 0; t < n; t++) { float *q = o + (size_t)t * 3 * H; if (const float *r = tok[t] < 0 ? Pics.row(c + t) : nullptr) memcpy(q, r, H * 4); else word(std::max(tok[t], 0), q); memcpy(q + H, q, H * 4); memcpy(q + 2 * H, q, H * 4); } const bool big = n > ND; const int save = big ? c + n : c > stood ? c : -1; int gi = 0, si = 0; tW += now() - t0; pol.t += n; pol.scale = big ? prompt : 1;
        for (auto &b : B) {
            const Ref in = b.tap >= 0 ? feat.at((size_t)b.tap * H * 2) : x; const int xs = b.tap >= 0 ? NT * H : H; const bool E = b.moe >= 0; uint64_t e1 = 0; readmix(b.rx, core.v(b.n + "an"), in, xs, n);
            if (E) { readmix(b.sx, core.v(b.n + "sn"), s, H, n); for (int k = 1; k <= far; k++) if (soon && !full && b.moe + k < NM) { const Block &q = B[at[b.moe + k]]; readmix(q.sx, core.v(q.n + "sn"), s1.at((size_t)(k - 1) * n * H * 2), H, n); } g.bar(); mul(core, b.n + "router", s, H, rl, NE, n, 0); for (int k = 1; k <= far; k++) if (soon && !full && b.moe + k < NM) mul(core, B[at[b.moe + k]].n + "router", s1.at((size_t)(k - 1) * n * H * 2), H, rl.at((size_t)k * n * NE * 4), NE, n, 0); mul(core, b.n + "down", s, H, z, 768, n, 1); g.bar(); e1 = g.send(); } else g.bar();
            if (b.star) star(b, si++, in, xs, n, c); else gdp(b, gi++, in, xs, n, c, save); addmix(b.w1, y1, y1, false, n); g.bar(); if (!b.ffn) continue;
            readmix(b.ry, core.v(b.n + "fn"), x, H, n); g.bar(); mul(core, b.n + "w1", x, H, hid, core.w(b.n + "w1").rows, n, 2); g.bar(); mul(core, b.n + "w2", hid, core.w(b.n + "w1").rows, y1, H, n, 0);
            if (E) { g.send(); double a = now(); g.wait(e1); const double d = now(); tG += d - a; choose(b.moe, n); a = now(); tC += a - d; collect(); if (!there()) { while (!there()) { collect(); __builtin_arm_yield(); } tR += now() - a; tL++; } g.begin(); if (g.pools.size() && !g.fixed) [g.en useResources:g.pools.data() count:g.pools.size() usage:MTLResourceUsageRead];
                for (int two = 0; two < 2; two++) { for (int k = 1; k < 17; k++) for (int l = 1; l < 4; l++) if (cnt[k][l]) { const bool few = k < 4 && l < 3; if (few || k > 4) { g.begin(); [g.en setThreadgroupMemoryLength:4096 atIndex:0]; [g.en setThreadgroupMemoryLength:4096 atIndex:1]; } g.run(g.pipe(k > 4 ? "expertsome" : few ? "expertfew" : "expert", k, 4, two, l), {jobs, uses, two ? eh : z, two ? eo : eh}, Par{{two, first[k][l]}}, two ? 24 : k > 4 ? 128 : 32, cnt[k][l]); } g.bar(); }
                g.run(g.pipe("gather"), {list, uses, eo, core.v(b.n + "en"), zz}, Par{{TOPK}}, n, 1, 32); g.bar(); mul(core, b.n + "up", zz, 768, y2, H, n, 0); }
            g.bar(); addmix(b.w2, y1, y2, E, n); g.bar(); }
        readmix(rf, core.v("norm"), feat.at((size_t)4 * H * 2), NT * H, n); g.bar(); if (want) mul(core, "output", feat.at(((size_t)(n - want) * NT + 4) * H * 2), NT * H, lg, VOC, want, 0); const uint64_t e = g.send(); if (after) { after(c, n); g.send(); } const double a = now(); g.wait(e); tG += now() - a; release(); stood = big ? c + n : c > stood ? c : stood; len = c + n; steps++; }
};
static Model M;
#include "draft.h"
#include "../../engine/keep.h"
#include "answer.h"
