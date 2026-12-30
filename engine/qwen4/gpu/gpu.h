// What a graphics card part offers to the program (libpes_gpu.so or .dylib, loaded at the start if it is there; without it everything runs on the processor)
#pragma once
#include <cstddef>
#define GPU_KERNELS(X) X(k_rows) X(k_back) X(k_ngin) X(k_copy) X(k_add) X(k_gin) X(k_rot) X(k_gout) X(k_unq) X(k_un8) X(k_une) X(k_ng1) X(k_ng2) X(k_conv) X(k_qk) X(k_decay) X(k_delta) X(k_dout) X(k_keys) X(k_query) X(k_group) X(k_pack) X(k_open) X(k_soft) X(k_aout) X(k_mo) X(k_gather) X(k_adde)
#define GPU_APPLE(X) X(k_xmul) X(k_ikey) X(k_like) X(k_pick) X(k_score) X(k_sum) X(k_gate) X(k_mix)                                                                 // only there: Apple's own matrix product is slow for small matrices
struct Arg { void *b; size_t o; };                                                               // a buffer and a place in it, in bytes
struct GpuApi {
    int unified;                                                                                 // 1: processor and graphics card share one memory
    double free_gb; char name[128];
    void *(*alloc)(size_t);                                                                      // memory of the graphics card
    void *(*share)(void *, size_t, int);                                                         // memory of the program: 1 read where it lies, 0 has a copy on the card (up, down), if the memory is not one anyway
    void (*up)(void *, size_t, size_t); void (*down)(void *, size_t, size_t);                    // copies the bytes [offset, offset + n) of such memory (down waits first)
    void (*read)(void *, Arg, size_t); void (*write)(Arg, const void *, size_t);                 // any memory of the card, waits first
    void (*run)(int kernel, int groups, int threads, const Arg *, int n, const void *par);
    void (*gemm)(Arg W, int R, int C, int wt, Arg X, int n, int xs, Arg Y, int ys, float alpha);   // Y[n][R] = alpha x W X[n][C]; X, W half precision, Y single; wt: W lies as [C][R]
    long (*mark)(); int (*done)(long); void (*wait)(long);                                       // everything up to here: start it, is it finished, wait for it
    int (*ok)(); void (*end)();                                                                  // 0 after a request for memory that failed; gives all memory back
    double (*busy)();                                                                            // seconds that the card has worked (Apple), or 0
    void *(*at)(Arg);                                                                            // one memory: where it lies for the processor
    int (*more)(const char *file, const char *const *names, int n);                              // compiles further kernels; returns the number of the first one, or -1
};
extern "C" int pes_gpu(GpuApi *, const char *folder);
