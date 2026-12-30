// What the GPU offers for the passes that write an answer (libpes_answer.dylib). Steps between two calls of bar() may run at the same time
#pragma once
#include <cstddef>
struct Place { void *b; size_t o; };                                                              // a buffer and a place in it, in bytes
struct AnswerApi {
    char name[128]; int cores; double most_gb;
    void *(*alloc)(size_t); void *(*share)(void *, size_t); void *(*at)(void *);                  // new memory, memory of the program, where a buffer lies
    void *(*step)(const char *kernel, const int *constants, int n, int threads);                  // a kernel for given constants; 0 if it cannot be compiled or this GPU has no room for so many threads per group
    void (*run)(void *step, const Place *, int n, const void *par, int groups, int threads);      // par: 64 bytes
    void (*run_as)(void *step, const Place *, int n, const void *par, Place groups, int threads); // the number of groups lies in memory
    void (*bar)(); long (*send)(); int (*done)(long); void (*wait)(long); double (*busy)();       // send: everything up to here starts; busy: ms that the GPU has worked
    void (*seal)();                                                                               // all memory is known: the GPU keeps it ready
    void (*end)();                                                                                // the program goes on without the GPU: gives everything back
    int (*bad)(); double most;                                                                    // 1 after an error; GB that the GPU should use at most
};
extern "C" int pes_answer(AnswerApi *, const char *folder);
