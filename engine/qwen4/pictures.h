// Pictures in a text. In the token ids every picture is one placeholder (PAD) between two marks; here it becomes one PAD per picture token, whose word row is replaced by what the vision tower makes of the picture.
// Everything for that is in gpu/picture.mm and vision.bin, and is opened only when a request has a picture: a program that only gets text runs exactly as if this file did not exist.
// Places: a text token has the same number for time, row and column, the tokens of a picture have the same time and their own row and column, and the text after a picture goes on after its longer side.
#pragma once
#include "gpu/picture.h"
struct Shots {
    static constexpr int PAD = 248056;
    struct One { int at, n, gh, gw; uint64_t id; std::vector<uint8_t> rows; };
    std::vector<One> v; std::vector<int> pos; PictureApi a = {}; PicRooms R; bool on = false;
    const uint8_t *row(int j) const { for (auto &p : v) if (j >= p.at && j < p.at + p.n) return p.rows.empty() ? nullptr : &p.rows[(size_t)(j - p.at) * 4096]; return nullptr; }
    static bool bytes(const std::string &s, std::vector<uint8_t> &o) {                           // base64
        static int8_t t[256]; if (!t['B']) { memset(t, -1, sizeof t); const char *c = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"; for (int i = 0; i < 64; i++) t[(uint8_t)c[i]] = i; } o.clear(); o.reserve(s.size() / 4 * 3); uint32_t x = 0; int n = 0; for (uint8_t c : s) { if (c == '=') break; if (t[c] < 0) return false; x = x << 6 | t[c]; if (++n % 4 == 0) { o.push_back(x >> 16); o.push_back(x >> 8); o.push_back(x); } } if (n % 4 == 1) return false; if (n % 4 == 2) o.push_back(x >> 4); if (n % 4 == 3) { o.push_back(x >> 10); o.push_back(x >> 2); } return !o.empty(); }
    // the picture part, with the memory and the graphics card of the prompt part
    std::string start(Sweep *s) {
        if (on) return ""; if (!s || !s->gp || !s->ga.unified) return "pictures need the GPU (start without --no-gpu)"; const std::string f = Sweep::folder() + "/gpu"; void *lib = dlopen((f + "/libpes_picture.dylib").c_str(), RTLD_NOW); auto o = lib ? (int (*)(PictureApi *))dlsym(lib, "pes_picture") : nullptr; if (!o || !o(&a)) return "the part for pictures could not be loaded";
        static const char *nm[] = {
#define X(k) #k,
            PIC_KERNELS(X)
#undef X
        }; s->k3 = s->ga.more((f + "/tower.h").c_str(), nm, sizeof nm / sizeof *nm) + 7; if (s->k3 < 7) { s->k3 = 0; return "the part for pictures could not be compiled for the GPU"; } R = s->rooms(); R.kernels = s->k3 - 7; on = true; return ""; }
    // the pictures of a request -> ids with all their tokens, and the places. The rows come later, only for pictures that are not known from the text before
    std::string open(const GpuApi &g, const std::vector<std::pair<int, std::string>> &in, std::vector<int> &ids, std::vector<void *> &h, int limit) {
        std::vector<int> o; std::vector<uint8_t> b; size_t k = 0; char why[200] = ""; v.clear(); pos.clear(); int p = 0;
        for (int t : ids) { if (t != PAD) { o.push_back(t); for (int q = 0; q < 3; q++) pos.push_back(p); p++; continue; } if (k >= in.size()) return "there are more places for pictures than pictures"; if (!bytes(in[k].second, b)) return "a picture is not valid base64"; One x; void *q = a.open(b.data(), b.size(), in[k].first, g.at ? (uint8_t *)g.at(R.weights.b) : nullptr, g.at ? R.weights.n : 0, &x.gh, &x.gw, why); if (!q) return why; h.push_back(q); k++; x.at = o.size(); x.n = x.gh * x.gw / 4; x.id = 1469598103934665603ull; for (uint8_t c : b) x.id = (x.id ^ c) * 1099511628211ull; x.id ^= (uint64_t)x.gh << 32 | x.gw;
            if ((int)o.size() + x.n >= limit) return "the text with its pictures is too long, the limit is " + std::to_string(limit - 1) + " tokens"; const int H = x.gh / 2, W_ = x.gw / 2; for (int i = 0; i < H; i++) for (int j = 0; j < W_; j++) { o.push_back(PAD); pos.push_back(p); pos.push_back(p + i); pos.push_back(p + j); } p += std::max(H, W_); v.push_back(std::move(x)); }
        if (k != in.size()) return "there are more pictures than places for them"; ids.swap(o); return ""; }
};
