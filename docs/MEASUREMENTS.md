# How everything was measured

What to expect on your Mac is on the pages of the models: [Qwen4-35B](../Qwen4-35B.md) and [NemoChonk-Nano](../NemoChonk-Nano.md). This page has the methods and all numbers.

- [Qwen4-35B](#qwen4-35b): [the numbers](#the-numbers), [the PLE table](#the-ple-table), [reading a long question](#reading-a-long-question), [missing experts come from the SSD](#missing-experts-come-from-the-ssd), [long texts](#long-texts), [the KV cache and quality](#the-kv-cache-and-quality), [what 90% means](#what-90-means)
- [NemoChonk-Nano](#nemochonk-nano)
- [On your own Mac](#on-your-own-mac)

Two things are measured:

- **Speed:** tokens per second of the model's own answers to eight questions, 256 tokens each. Six questions are about text and two about code, so it is **mostly text**. All programs guess tokens ahead.
- **Same next token** (top-1): in how many places of a text the most likely next token is the same as in the original model. The texts are web texts of 1,024 tokens.

## Qwen4-35B

Mac mini M4 with 16 GB, macOS 15.3.1, its own SSD (about 2 GB/s).

### The numbers

| Memory for the model | 4 GB | 4 GB, `--quality 90` | 5 GB | 6 GB | 7 GB | 8 GB |
|---|---|---|---|---|---|---|
| *Tokens per second* | | | | | | |
| **pes** | **45.9** | 24.2 | **36.4** | **42.0** | **47.2** | **50.1** |
| **pes**, on code only | 55.9 | 28.8 | 42.2 | 48.4 | 55.0 | 59.0 |
| [Strata](https://github.com/Niko1221/Strata) 0.2.44 | – | – | – | 7.9 | 10.2 | 11.8 |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) b13759 | – | – | – | 6.6 | 7.5 | 8.5 |
| [oMLX](https://github.com/jundot/omlx) 0.8.9 | – | – | – | 8.1 | 8.8 | 10.0 |
| *Same next token as the original model* | | | | | | |
| **pes** | **85.8%** | 89.9% | **90.2%** | **90.3%** | **90.4%** | **90.4%** |
| Strata 0.2.44 | – | – | – | 89.8% | 89.8% | 89.8% |
| llama.cpp b13759 (4 texts) | – | – | – | 89.6% | 89.6% | 89.6% |
| oMLX 0.8.9 (4 texts) | – | – | – | 86.4% | 86.4% | 86.4% |
| *GB really used* | | | | | | |
| **pes** | 3.7 | 3.7 | 4.7 | 5.7 | 6.7 | 7.7 |
| Strata 0.2.44 | – | – | – | 6.0 | 7.0 | 8.1 |
| llama.cpp b13759 | – | – | – | 6.4 | 7.1 | 8.8 |
| oMLX 0.8.9 | – | – | – | 6.1 | 7.1 | 8.1 |

With 6 to 8 GB, the agreement of `pes` and Strata is from 16 texts, all other values are from four. "–" was not tested. macOS kept another 4 to 5.5 GB of oMLX's files in free RAM, which is not counted. In the chart on the [page of the model](../Qwen4-35B.md#what-speed-to-expect), the agreement of all programs is from four web texts.

All programs guess tokens ahead (MTP) and ran unchanged on the same Mac. Strata and llama.cpp used the GSQ-RCO file Q3_K_XL, oMLX its own file oQ3e-mtp. With 4 and 5 GB, only `pes` was tested. On code, `pes` is mostly 18 to 31% faster than on text.

### The PLE table

The PLE table is the n-gram table on the SSD. `pes` was measured with the original one in BF16, the others with a smaller one. The download comes with the 4.5 bpw one for `pes`. With it and 6 GB, 90.2% of the next tokens are the same on the 16 texts (BF16: 90.3%), and the speed stays the same. The points below 85% with 4 and 5 GB were measured with the 4.5 bpw table and the KV cache in NVFP4.

### Reading a long question

Seconds for about 1,000 tokens on the same Mac mini:

| Memory for the model | 6 GB | 8 GB |
|---|---|---|
| **pes** | 3.0 | 2.9 |
| oMLX 0.8.9 | 9.0 | 8.3 |
| llama.cpp b13759 | 12.7 | 11.4 |
| Strata 0.2.44 | 97.5 | 60.5 |

Strata reads faster on macOS 26, which was not tested. On macOS 15 it takes only eight tokens at a time.

`pes` read four web texts, the others one to three. Tokens that `pes` reads per second, by the length of the text:

| Memory for the model | 4 GB | 5 GB | 6 GB | 7 GB | 8 GB |
|---|---|---|---|---|---|
| 1,000 tokens | 343 | 326 | 335 | 339 | 341 |
| 8,000 tokens | 321 | 322 | 328 | 325 | 329 |
| 32,000 tokens | 307 | 305 | 309 | 306 | 310 |
| 128,000 tokens | 265 (106,000) | 271 | 275 | 273 | 277 |

### Missing experts come from the SSD

macOS can keep files that were read recently in free RAM (the file cache). Then a program would seem to need less memory than it does. `pes` switches this off for the experts, so recently read ones are not kept in RAM outside the limit.

We checked it with 6, 7 and 8 GB and four answers each. macOS counts for every program how many bytes really came from the SSD (`ri_diskio_bytesread`):

| Memory for the model | 6 GB | 7 GB | 8 GB |
|---|---|---|---|
| Read from the SSD, of the data that `pes` asked for | 102.6% | 102.7% | 102.9% |
| Of the expert file in the file cache, before and after every answer | 0 GB | 0 GB | 0 GB |

So all requested data was read from the SSD. It is a little more than 100%, because rows of the PLE table are read, too. The counter does see the cache: when the same 268 MB are read twice with the cache on, the second time costs 0 MB from the SSD. With it off, it costs all 268 MB again.

### Long texts

For every length a new conversation starts with the text, then come the eight questions, with answers of 256 tokens. The speeds are for the default quality, without thinking. The 4.5 bpw PLE table in these runs was rounded by Unsloth, not by us. It has the same size and format. The table is on the [page of the model](../Qwen4-35B.md#long-texts).

**Why the answers get slower.** The time per token was split with the five memory sizes: every MB from the SSD costs 0.61 to 0.64 ms at every length, and the rest is calculation.

| Text before the question | short | 8,000 | 32,000 | 128,000 |
|---|---|---|---|---|
| MB from the SSD per token, with 6 GB | 31 | 35 | 38 | 47 |
| Calculation per token | 5.1 ms | 5.9 ms | 6.6 ms | 9.4 ms |

- **More from the SSD.** The KV cache takes 0.9 GB from the experts at 128,000 tokens. That explains about a quarter of the additional MB, because with 5 instead of 6 GB a short question needs 36 instead of 31 MB per token. The rest comes with the text itself: with it, the answers need more experts that are not in memory.
- **More calculation.** For every new token, the model searches the index of the whole text.
- **Nothing stays behind.** After a text of 8,000 or 32,000 tokens, the same questions in a new conversation were answered with 41.7 and 41.9 tokens per second, and with 42.1 without a text before them (6 GB).

### The KV cache and quality

With the cache in NVFP4 and the PLE table in 4.5 bpw (both are the default), `--quality 90` and 4 to 8 GB, 89.1 to 90.6% of the next tokens are the same as in the original model, 90.0% on average (four web texts of 1,024 tokens). [The numbers](#the-numbers) had an fp16 cache and the original PLE table. With those it is 90.4% on the same texts. At the default of 4 GB it is 85.8% with both. The speed on short texts is the same: 41.6 tokens per second with NVFP4 and 41.8 with fp16 (6 GB).

### What 90% means

This is about the [chart with normal quantizations](../Qwen4-35B.md#what-90-means). The normal files were measured on 128 web texts of 1,024 tokens, `pes` on 4 to 16 of them. The Unsloth files were rebuilt from their recipe with the rounding of llama.cpp, and all files got our importance table, so the original files can differ a little. Unsloth's own numbers come from other texts. The PLE table is not counted.

## NemoChonk-Nano

MacBook Pro M5 Max with 48 GB, macOS 26.5, where `pes` was limited to 8, 10, 11 and 17 GB. The numbers are on the [page of the model](../NemoChonk-Nano.md#what-speed-to-expect).

- The SSD of this Mac reads 13 GB/s, several times faster than in most Macs. With a slower SSD, `pes` is slower and more memory helps more. On a Mac with 16 GB it had only short tests (Mac mini M4, 8 GB for the model, answers of 64 to 77 tokens): 18.5 to 20.2 tokens per second, and 90.1% on one text.
- The speeds are the average of two runs, which differed by up to 9%.
- `pes` guesses tokens ahead with the draft model DFlash2.
- Same next token: eight web texts of 1,024 tokens.

## On your own Mac

```bash
pes bench qwen4 --ram 6GB --texts 16
```

This measures the speed and the agreement with the original model on 16 web texts. The speed on these texts is a little different from the numbers above: about 29, 37 and 45 tokens per second with 6, 7 and 8 GB on the Mac mini. Close other programs while it runs.
