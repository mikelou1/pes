// Conversations on the SSD. The program works on one text at a time; what it knows of the others lies in files, so that nothing is read twice and no RAM is needed for it.
// The KV cache is written once per position. The recurrent layers cannot go back to an earlier place, so their state is kept at some places ("shots"): after the system prompt, at the end of a longer prompt, every 16,384 tokens of a long one, and where a conversation was left.
// The files have no name: only this program can open them, and the system deletes them when it ends.
#pragma once
#include <fcntl.h>
#include <sys/statvfs.h>
#include <sys/uio.h>
#include <unistd.h>
#include <cerrno>
#include <cstdio>
#include <functional>
#include <list>
#include <memory>
#include <string>
struct Keep {
    struct Shot { int p, at; bool mark; };                                                      // state after p tokens, its number in the file; marks (the end of a system prompt) stay
    using Pics = std::vector<std::pair<int, uint64_t>>;                                          // pictures of a text: place and what they show
    struct Talk { int fd = -1; std::vector<int> t; Pics pics; int kv = 0, last = 0; std::vector<Shot> s; double used = 0; ~Talk() { if (fd >= 0) close(fd); } };      // kv: positions of the KV cache in the file; last: end of the last prompt
    struct Hit { Talk *t = nullptr; int p = 0; bool live = false, on = false; };                 // live: it is in RAM; on: the same conversation goes on, else a new one starts with the same words
    static constexpr int MOST = 8, SHORT = 512, STEP = 16384, TALKS = 16; int per = 1; double limit = 0, wrote = 0, seen = 0; std::string dir; std::list<std::unique_ptr<Talk>> all; Talk *cur = nullptr; size_t zs = 0, zk = 0;
    // what a model has to say about itself
    std::function<std::vector<iovec>(int)> state;                                               // everything it needs to go on after p tokens, besides the KV cache
    std::function<std::vector<iovec>(int)> slab;                                                // one stretch of the KV cache, `per` positions long
    std::function<void(int)> room_for, settle, set;                                             // make room for a new text of n tokens (the beginning of the cache stays) | finish open work, so that state(n) is right | the state after p tokens has been read (0: start from nothing)
    static size_t bytes(const std::vector<iovec> &v) { size_t n = 0; for (auto &x : v) n += x.iov_len; return n; }
    void start() {
        const char *d = getenv("PES_KEEP_DIR"), *g = getenv("PES_KEEP_GB");
#ifdef __APPLE__
        if (!d) d = getenv("TMPDIR");
#endif
        dir = d ? d : "/var/tmp"; struct statvfs f; const double room = statvfs(dir.c_str(), &f) ? 0 : (double)f.f_bavail * f.f_frsize; limit = g ? atof(g) * 1e9 : std::min(8e9, room / 10); if (limit < 1e9) limit = 0; }
    bool off() const { return limit <= 0; }
    static bool io(int fd, std::vector<iovec> v, off_t at, bool out) {
        for (size_t i = 0; i < v.size();) { const int c = (int)std::min<size_t>(v.size() - i, 512); ssize_t r = out ? pwritev(fd, &v[i], c, at) : preadv(fd, &v[i], c, at); if (r < 0 && errno == EINTR) continue; if (r <= 0) return false; at += r;
            while (r > 0) { const size_t k = std::min<size_t>(r, v[i].iov_len); v[i].iov_base = (char *)v[i].iov_base + k; v[i].iov_len -= k; r -= k; if (!v[i].iov_len) i++; } } return true; }
    static int common(const std::vector<int> &a, const std::vector<int> &b) { const int n = std::min(a.size(), b.size()); return std::mismatch(a.begin(), a.begin() + n, b.begin()).first - a.begin(); }
    static int same(const Talk &t, const std::vector<int> &ids, const Pics &pics) {              // tokens at the beginning that are the same, pictures included
        int n = common(t.t, ids); for (size_t i = 0; i < std::max(t.pics.size(), pics.size()); i++) { const int a = i < t.pics.size() ? t.pics[i].first : 1 << 30, b = i < pics.size() ? pics[i].first : 1 << 30; if (a != b || t.pics[i].second != pics[i].second) { n = std::min({n, a, b}); break; } } return n; }
    Hit find(const std::vector<int> &ids, const Pics &pics, int n) const {                        // n: tokens of the text in RAM that are done
        Hit h; for (auto &t : all) { const int m = std::min(same(*t, ids, pics), (int)ids.size() - 1); const bool on = m >= t->last && t->last > 0; if (t.get() == cur && n > 0 && n <= m && n >= h.p) h = {t.get(), n, true, true}; for (auto &x : t->s) if (x.p <= m && (x.p > h.p || (x.p == h.p && !h.live && on))) h = {t.get(), x.p, false, on}; } return h; }
    size_t size(const Talk &t) const { return t.s.size() * zs + (size_t)((t.kv + per - 1) / per) * zk; }
    void drop(Talk *t) { if (t == cur) cur = nullptr; all.remove_if([&](auto &x) { return x.get() == t; }); }
    bool room(size_t need, const Talk *not_) {                                                  // the conversation that rested longest makes room
        for (;;) { double u = need; Talk *old = nullptr; for (auto &t : all) { u += size(*t); if (t.get() != cur && t.get() != not_ && (!old || t->used < old->used)) old = t.get(); } if (u <= limit && all.size() <= TALKS) return true; if (!old) return u <= limit; drop(old); } }
    Talk *fresh() { all.push_back(std::make_unique<Talk>()); cur = all.back().get(); return cur; }
    bool file(Talk &t) {
        if (t.fd >= 0) return true; std::string f = dir + "/pes_XXXXXX"; t.fd = mkstemp(&f[0]); if (t.fd < 0) return false; unlink(f.c_str());
#ifdef __APPLE__
        fcntl(t.fd, F_NOCACHE, 1);
#endif
        return true; }
    bool shot(int p, bool mark, const Talk *not_ = nullptr, int stay = -1) {                     // keeps the state after p tokens of the text in RAM. stay: a place that is needed soon
        if (off() || !cur || p < 16) return false; Talk &t = *cur; for (auto &x : t.s) if (x.p == p) { x.mark |= mark; return true; } const std::vector<iovec> v = state(p); zs = bytes(v); int at = 0;
        if ((int)t.s.size() >= MOST) { size_t o = t.s.size(); for (size_t i = 0; i < t.s.size(); i++) if (!t.s[i].mark && t.s[i].p != stay && (o == t.s.size() || t.s[i].p < t.s[o].p)) o = i; if (o == t.s.size()) return false; at = t.s[o].at; t.s.erase(t.s.begin() + o); }
        else for (bool used = true; used;) { used = false; for (auto &x : t.s) used |= x.at == at; at += used; }
        if (!room(zs, not_) || !file(t) || !io(t.fd, v, (off_t)at * zs, true)) return false; wrote += zs; t.s.push_back({p, at, mark}); return true; }
    off_t place(int i) const { return (off_t)MOST * zs + (off_t)i * zk; }
    bool flush(int n, const Talk *not_ = nullptr) {                                              // the KV cache of the text in RAM, as far as it is not in the file yet
        Talk &t = *cur; zk = bytes(slab(0)); const int a = t.kv / per, b = (n + per - 1) / per; if (b <= a) return true; if (!room((size_t)(b - a) * zk, not_) || !file(t)) return false; for (int i = a; i < b; i++) if (!io(t.fd, slab(i), place(i), true)) return false; wrote += (double)(b - a) * zk; t.kv = n; return true; }
    bool load(const Talk &t, int p, bool kv) {                                                  // the state after p tokens, and the KV cache up to there
        const Shot *s = nullptr; for (auto &x : t.s) if (x.p == p) s = &x; if (!s || !io(t.fd, state(p), (off_t)s->at * zs, false)) return false; seen += zs; if (kv) for (int i = 0; i * per < p; i++) { if (!io(t.fd, slab(i), place(i), false)) return false; seen += zk; } return true; }
    void leave(int n, const Hit &h) {                                                            // another text comes: this one goes to the SSD, if it is long enough to be worth it. n: tokens of it that are done
        Talk *t = cur; if (!t) return; bool ok = !off() && (n >= SHORT || !t->s.empty()); if (ok && n > 0) { settle(n); shot(n, false, h.t, h.t == t ? h.p : -1); } const int to = newest(); ok = ok && to > 0 && flush(to, h.t); if (!ok) drop(t); cur = nullptr; }
    // finds the longest known beginning of a text and gets it ready; says how many tokens that are. n: tokens of the text in RAM that are done
    int resume(const std::vector<int> &ids, const Pics &pics, int n) {
        const int np = ids.size(); Hit h = find(ids, pics, n); shared = 0; for (auto &t : all) shared = std::max(shared, same(*t, ids, pics)); if (!h.live) {
            const bool here = h.t && h.t == cur; if (!(here && h.on)) leave(n, h); if (h.t && std::none_of(all.begin(), all.end(), [&](auto &x) { return x.get() == h.t; })) h = Hit(); room_for(np); const bool ok = h.t && load(*h.t, h.p, !here);
            if (ok && h.on) { cur = h.t; auto &s = h.t->s; s.erase(std::remove_if(s.begin(), s.end(), [&](auto &x) { return x.p > h.p; }), s.end()); h.t->kv = std::min(h.t->kv, h.p); } else { if (h.t) h.t->used = ++clock; if (cur) cur = nullptr; fresh(); }
            n = ok ? h.p : 0; set(n); }
        cur->t = ids; cur->pics = pics; cur->last = np - 1; cur->used = ++clock; return n; }
    double clock = 0; int shared = 0;                                                            // shared: where this text parts from the earlier ones. Other texts will probably part from it there, too, so its state is worth keeping
    std::vector<int> stops(std::vector<int> marks, int n, int np) const {                         // the places between n and np where the state is worth keeping
        marks.push_back(shared); std::sort(marks.begin(), marks.end()); std::vector<int> v; int last = std::max(n, newest()); for (int m : marks) if (m - last >= SHORT && m < np - 1) v.push_back(last = m); return v; }
    // One line for the program that shows what goes on: s <tokens read> <of> <conversations on the SSD> <of> <MB of them> <MB they may take> <MB of the KV cache> <MB for experts> <MB read from the SSD since the start>
    std::string line(int done, int of, double cache, double experts, double read) const { int k = 0; double u = 0; for (auto &t : all) { const size_t z = size(*t); k += z > 0; u += z; } char b[200]; snprintf(b, sizeof b, "s %d %d %d %d %.1f %.1f %.1f %.1f %.1f", done, of, k, TALKS, u / 1e6, limit / 1e6, cache, experts, read); return b; }
    int newest() const { int p = 0; if (cur) for (auto &x : cur->s) p = std::max(p, x.p); return p; }
};
