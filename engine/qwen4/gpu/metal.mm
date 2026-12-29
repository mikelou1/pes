// Apple part.   clang++ -O2 -std=c++17 -fobjc-arc -shared metal.mm -o libpes_gpu.dylib -framework Metal -framework MetalPerformanceShaders -framework Foundation
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <map>
#include <string>
#include <tuple>
#include <vector>
#include "gpu.h"
static id<MTLDevice> dv; static id<MTLCommandQueue> qu; static id<MTLCommandBuffer> cb; static id<MTLComputeCommandEncoder> en; static std::vector<id<MTLComputePipelineState>> ps; static std::vector<id<MTLBuffer>> keep; static std::map<long, id<MTLCommandBuffer>> fl; static long mk_ = 0; static std::map<std::tuple<int, int, int, int, float>, MPSMatrixMultiplication *> mm;
static const char *const nm[] = {
#define X(k) #k,
    GPU_KERNELS(X) GPU_APPLE(X)
#undef X
};
static id<MTLBuffer> B(void *b) { return (__bridge id<MTLBuffer>)b; }
static void open_() { if (!cb) { cb = [qu commandBufferWithUnretainedReferences]; } }
static void stop_() { if (en) { [en endEncoding]; en = nil; } }
static double tb_ = 0; static void ck(id<MTLCommandBuffer> c) { tb_ += c.GPUEndTime - c.GPUStartTime; if (c.status == MTLCommandBufferStatusError) { fprintf(stderr, "graphics part: %s\n", c.error.localizedDescription.UTF8String); exit(1); } }
static bool bad = false; static void *hold(id<MTLBuffer> b) { if (!b) { bad = true; return nullptr; } keep.push_back(b); return (__bridge void *)b; }
static void *g_alloc(size_t n) { return hold([dv newBufferWithLength:n options:MTLResourceStorageModeShared]); }
static void *g_share(void *h, size_t n, int) { return hold([dv newBufferWithBytesNoCopy:h length:(n + 16383) & ~(size_t)16383 options:MTLResourceStorageModeShared deallocator:nil]); }
static long g_mark() { @autoreleasepool { open_(); stop_(); [cb commit]; fl[++mk_] = cb; cb = nil; return mk_; } }
static int g_done(long m) { auto i = fl.find(m); if (i == fl.end()) return 1; if (i->second.status < MTLCommandBufferStatusCompleted) return 0; ck(i->second); fl.erase(i); return 1; }
static void g_wait(long m) { auto i = fl.find(m); if (i == fl.end()) return; [i->second waitUntilCompleted]; for (auto j = fl.begin(); j != fl.end() && j->first <= m;) { ck(j->second); j = fl.erase(j); } }
static void all() { g_wait(g_mark()); }
static void g_up(void *, size_t, size_t) {}
static void g_down(void *, size_t, size_t) { all(); }
static void g_read(void *h, Arg a, size_t n) { all(); memcpy(h, (char *)B(a.b).contents + a.o, n); }
static int g_ok() { return !bad; }
static void g_end() { all(); keep.clear(); mm.clear(); bad = false; }
static void g_write(Arg a, const void *h, size_t n) { if (bad) return; all(); memcpy((char *)B(a.b).contents + a.o, h, n); }
static void g_run(int k, int groups, int threads, const Arg *a, int n, const void *par) { @autoreleasepool { open_(); if (!en) en = [cb computeCommandEncoder]; [en setComputePipelineState:ps[k]]; for (int i = 0; i < n; i++) [en setBuffer:B(a[i].b) offset:a[i].o atIndex:i]; [en setBytes:par length:40 atIndex:n]; [en dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)]; } }
static MPSMatrix *mx(Arg a, int r, int c, int s, MPSDataType t) { return [[MPSMatrix alloc] initWithBuffer:B(a.b) offset:a.o descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:r columns:c rowBytes:(NSUInteger)s * (t == MPSDataTypeFloat16 ? 2 : 4) dataType:t]]; }
static void g_gemm(Arg W, int R, int C, int wt, Arg X, int n, int xs, Arg Y, int ys, float al) { @autoreleasepool { open_(); stop_(); auto &m = mm[{R, C, wt, n, al}]; if (!m) m = [[MPSMatrixMultiplication alloc] initWithDevice:dv transposeLeft:NO transposeRight:!wt resultRows:n resultColumns:R interiorColumns:C alpha:al beta:0]; [m encodeToCommandBuffer:cb leftMatrix:mx(X, n, C, xs, MPSDataTypeFloat16) rightMatrix:wt ? mx(W, C, R, R, MPSDataTypeFloat16) : mx(W, R, C, C, MPSDataTypeFloat16) resultMatrix:mx(Y, n, R, ys, MPSDataTypeFloat32)]; } }
static int g_more(const char *file, const char *const *names, int n) { @autoreleasepool {
    NSError *e = nil; NSString *s = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:file] encoding:NSUTF8StringEncoding error:&e]; if (!s) return -1; id<MTLLibrary> l = [dv newLibraryWithSource:s options:nil error:&e]; if (!l) { fprintf(stderr, "graphics part: %s\n", e.localizedDescription.UTF8String); return -1; } const int at = (int)ps.size();
    for (int i = 0; i < n; i++) { id<MTLComputePipelineState> p = [dv newComputePipelineStateWithFunction:[l newFunctionWithName:[NSString stringWithUTF8String:names[i]]] error:&e]; if (p && getenv("GPULOG")) fprintf(stderr, "%s: up to %lu threads\n", names[i], (unsigned long)p.maxTotalThreadsPerThreadgroup); if (!p) { fprintf(stderr, "graphics part, %s: %s\n", names[i], e.localizedDescription.UTF8String); return -1; } ps.push_back(p); } return at; } }
extern "C" int pes_gpu(GpuApi *g, const char *folder) { @autoreleasepool {
    dv = MTLCreateSystemDefaultDevice(); if (!dv || !dv.hasUnifiedMemory) return 0; if (g_more((std::string(folder) + "/steps.h").c_str(), nm, sizeof nm / sizeof *nm) < 0) return 0; qu = [dv newCommandQueue];
    *g = {1, dv.recommendedMaxWorkingSetSize * 1e-9, "", g_alloc, g_share, g_up, g_down, g_read, g_write, g_run, g_gemm, g_mark, g_done, g_wait, g_ok, g_end, [] { return tb_; }, [](Arg a) { return (void *)((char *)B(a.b).contents + a.o); }, g_more}; snprintf(g->name, sizeof g->name, "%s", dv.name.UTF8String); return 1; } }
