// What the picture part offers to the program (libpes_picture.dylib). It is loaded with the first picture; a program that only gets text never opens it.
#pragma once
#include "gpu.h"
#include <cstdint>
struct Room { Arg b; size_t n; };                                                                // working memory of the prompt part. Pictures are read before the prompt, so both can use the same
struct PicRooms { Room weights, state, kv, q, out, score, prob, in, tmp; int kernels; };           // kernels: number of the first one of tower.h
struct PictureApi {
    void *(*open)(const uint8_t *file, size_t n, int most, uint8_t *room, size_t rooms, int *gh, int *gw, char *why);      // PNG, JPEG, HEIC, WebP ... -> patches of 16 x 16, at most `most` tokens of 2 x 2 patches. room: memory that may be used meanwhile. why: 200 characters, if it cannot be read
    int (*read)(const GpuApi *, const PicRooms *, const char *model, void *picture, uint8_t *rows, const volatile bool *stop, char *why);      // -> one row (bf16, 4,096 bytes) per token; 0 if that did not work
    void (*close)(void *picture);
};
#define PIC_KERNELS(X) X(v_un8) X(v_norm) X(v_split) X(v_soft) X(v_join) X(v_addb) X(v_gelu) X(k3_keys) X(k3_query) X(k3_group)
enum { PIC_LONGEST = 1792 };                                                                     // tokens of a picture for which the working memory is enough
extern "C" int pes_picture(PictureApi *);
