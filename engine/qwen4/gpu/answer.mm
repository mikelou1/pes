// clang++ -O2 -std=c++17 -fobjc-arc -shared answer.mm -o libpes_answer.dylib -framework Metal -framework Foundation
#import <Metal/Metal.h>
#include <ctime>
#include <deque>
#include <mutex>
#include <string>
#include <vector>
#include "answer.h"
static id<MTLDevice> dv; static id<MTLCommandQueue> qu; static id<MTLLibrary> lib; static id<MTLCommandBuffer> cb; static id<MTLComputeCommandEncoder> en; static std::vector<id<MTLBuffer>> keep; static std::vector<id<MTLComputePipelineState>> ps; static std::deque<std::pair<long, id<MTLCommandBuffer>>> fl; static long last = 0, over = 0; static double tb = 0;
static void say(const char *what, NSError *e) { if (getenv("GPULOG")) fprintf(stderr, "GPU, %s: %.2000s\n", what, e ? e.localizedDescription.UTF8String : "is missing"); }      // the program goes on without the GPU, so nobody needs to read this
static id<MTLBuffer> B(void *b) { return (__bridge id<MTLBuffer>)b; }
static void *hold(id<MTLBuffer> b) { if (!b) return nullptr; keep.push_back(b); return (__bridge void *)b; }
static void *a_alloc(size_t n) { return hold([dv newBufferWithLength:(n + 16383) & ~(size_t)16383 options:MTLResourceStorageModeShared]); }
static void *a_share(void *p, size_t n) { return hold([dv newBufferWithBytesNoCopy:p length:(n + 16383) & ~(size_t)16383 options:MTLResourceStorageModeShared deallocator:nil]); }
static void *a_step(const char *name, const int *c, int n, int threads) { @autoreleasepool {
    MTLFunctionConstantValues *v = [MTLFunctionConstantValues new]; for (int i = 0; i < 4; i++) { const int x = i < n ? c[i] : 1; [v setConstantValue:&x type:MTLDataTypeInt atIndex:i]; } NSError *e = nil; id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:name] constantValues:v error:&e]; id<MTLComputePipelineState> p = f ? [dv newComputePipelineStateWithFunction:f error:&e] : nil;
    if (!p) { say(name, e); return nullptr; } if ((int)p.maxTotalThreadsPerThreadgroup < threads) { say("too few threads", nil); return nullptr; } if (getenv("GPUSTEPS")) fprintf(stderr, "%s: up to %lu threads\n", name, (unsigned long)p.maxTotalThreadsPerThreadgroup); { static std::mutex mu; std::lock_guard<std::mutex> g(mu); ps.push_back(p); } return (__bridge void *)p; } }
static void begin() { if (!cb) { cb = [qu commandBufferWithUnretainedReferences]; en = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; } }
static void put(void *s, const Place *a, int n, const void *par) { begin(); [en setComputePipelineState:(__bridge id<MTLComputePipelineState>)s]; for (int i = 0; i < n; i++) if (a[i].b) [en setBuffer:B(a[i].b) offset:a[i].o atIndex:i]; [en setBytes:par length:64 atIndex:n]; }
static void a_run(void *s, const Place *a, int n, const void *par, int groups, int threads) { put(s, a, n, par); [en dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)]; }
static void a_run_as(void *s, const Place *a, int n, const void *par, Place g, int threads) { put(s, a, n, par); [en dispatchThreadgroupsWithIndirectBuffer:B(g.b) indirectBufferOffset:g.o threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)]; }
static void a_bar() { if (en) [en memoryBarrierWithScope:MTLBarrierScopeBuffers]; }
static double up() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-6; }
static std::deque<double> sent; static bool logs = getenv("GPUSENT") != nullptr;
static long a_send() { @autoreleasepool { if (!cb) return last; [en endEncoding]; en = nil; if (logs) sent.push_back(up()); [cb commit]; if (logs) sent.push_back(up()); fl.push_back({++last, cb}); cb = nil; return last; } }
static bool bad = false; static void check(id<MTLCommandBuffer> c) { if (c.status == MTLCommandBufferStatusError) { bad = true; say("a list of steps", c.error); } tb += (c.GPUEndTime - c.GPUStartTime) * 1e3; if (logs) { static long k = 0; const double a = sent[0], b = sent[1]; sent.pop_front(); sent.pop_front(); if (++k > 300 && k < 330) fprintf(stderr, "list %ld at %.3f: commit took %.3f, driver from %.3f to %.3f, GPU from %.3f to %.3f ms\n", k, a, b - a, c.kernelStartTime * 1e3 - a, c.kernelEndTime * 1e3 - a, c.GPUStartTime * 1e3 - a, c.GPUEndTime * 1e3 - a); } }
static int a_done(long m) { while (over < m && !fl.empty() && fl.front().second.status >= MTLCommandBufferStatusCompleted) { check(fl.front().second); over = fl.front().first; fl.pop_front(); } return over >= m; }
static void a_wait(long m) { while (over < m && !fl.empty()) { [fl.front().second waitUntilCompleted]; check(fl.front().second); over = fl.front().first; fl.pop_front(); } }
static id set; static void a_seal() { if (@available(macOS 15.0, *)) { MTLResidencySetDescriptor *k = [MTLResidencySetDescriptor new]; k.initialCapacity = keep.size(); NSError *e = nil; id<MTLResidencySet> r = [dv newResidencySetWithDescriptor:k error:&e]; if (!r) return; for (auto &b : keep) [r addAllocation:b]; [r commit]; [r requestResidency]; [qu addResidencySet:r]; set = r; } }
static void a_end() { @autoreleasepool { a_wait(a_send()); if (@available(macOS 15.0, *)) if (set) { [qu removeResidencySet:(id<MTLResidencySet>)set]; [(id<MTLResidencySet>)set endResidency]; } set = nil; bad = false; keep.clear(); ps.clear(); lib = nil; qu = nil; dv = nil; } }
extern "C" int pes_answer(AnswerApi *g, const char *folder) { @autoreleasepool {
    if (@available(macOS 15.0, *)) {
        dv = MTLCreateSystemDefaultDevice(); if (!dv || !dv.hasUnifiedMemory) return 0; NSMutableString *s = [NSMutableString new]; for (const char *f : {"/steps.h", "/answer.metal"}) { NSString *t = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:(std::string(folder) + f).c_str()] encoding:NSUTF8StringEncoding error:nil]; if (!t) return 0; [s appendString:t]; }
        NSError *e = nil; MTLCompileOptions *o = [MTLCompileOptions new]; o.languageVersion = MTLLanguageVersion3_2; lib = [dv newLibraryWithSource:s options:o error:&e]; if (!lib) { say("the steps", e); return 0; } qu = [dv newCommandQueue];
        *g = {"", 0, dv.maxBufferLength * 1e-9, a_alloc, a_share, [](void *b) { return B(b).contents; }, a_step, a_run, a_run_as, a_bar, a_send, a_done, a_wait, [] { return tb; }, a_seal, a_end, [] { return (int)bad; }, dv.recommendedMaxWorkingSetSize * 1e-9}; snprintf(g->name, sizeof g->name, "%s", dv.name.UTF8String); return 1; }
    return 0; } }
