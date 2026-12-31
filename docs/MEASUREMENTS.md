# How everything was measured

What to expect on your Mac is on the pages of the models: [Qwen4-35B](../Qwen4-35B.md) and [NemoChonk-Nano](../NemoChonk-Nano.md). This page has the methods and all numbers.

- [Qwen4-35B](#qwen4-35b): [the numbers](#the-numbers), [the PLE table](#the-ple-table), [reading a long question](#reading-a-long-question), [missing experts come from the SSD](#missing-experts-come-from-the-ssd), [long texts](#long-texts), [the KV cache and quality](#the-kv-cache-and-quality), [what 90% means](#what-90-means)
- [NemoChonk-Nano](#nemochonk-nano)
- [On your own Mac](#on-your-own-mac)

Two things are measured:

- **Speed:** average tokens per second of the model's own answers to eight questions, 256 tokens each: all tokens divided by the time for writing them. The peak speed is higher. Six questions are about text and two about code, so it is **mostly text**. All programs guess tokens ahead.
- **Same next token** (top-1): in how many places of a text the most likely next token is the same as in the original model. The texts are web texts of 1,024 tokens.

**Memory:** `--ram` limits the whole program. The server in Python needs up to 0.2 GB of it with Qwen4 and 0.2 to 0.5 GB with NemoChonk-Nano. The rows "GB really used" below are the engine alone, without the server.

## Qwen4-35B

Mac mini M4 with 16 GB, macOS 15.3.1, its own SSD (about 2 GB/s).

### The numbers

| Memory for the model | 4 GB | 4 GB, `--quality 90` | 5 GB | 6 GB | 7 GB | 8 GB |
|---|---|---|---|---|---|---|
| *Average tokens per second* | | | | | | |
| **pes** | **47.5** | 24.5 | **39.6** | **46.4** | **52.3** | **55.6** |
| **pes**, on code only | 61.3 | 29.7 | 50.8 | 57.0 | 59.3 | 62.9 |
| [Strata](https://github.com/Niko1221/Strata) 0.2.44 | – | – | – | 7.9 | 10.2 | 11.8 |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) b13759 | – | – | – | 6.6 | 7.5 | 8.5 |
| [oMLX](https://github.com/jundot/omlx) 0.8.9 | – | – | – | 8.1 | 8.8 | 10.0 |
| *Same next token as the original model* | | | | | | |
| **pes** | **85.5%** | 89.0% | **89.0%** | **89.7%** | **89.9%** | **89.6%** |
| Strata 0.2.44 | – | – | – | 89.8% | 89.8% | 89.8% |
| llama.cpp b13759 (4 texts) | – | – | – | 89.6% | 89.6% | 89.6% |
| oMLX 0.8.9 (4 texts) | – | – | – | 86.4% | 86.4% | 86.4% |
| *GB really used* | | | | | | |
| **pes** | 3.7 | 3.7 | 4.7 | 5.7 | 6.7 | 7.7 |
| Strata 0.2.44 | – | – | – | 6.0 | 7.0 | 8.1 |
| llama.cpp b13759 | – | – | – | 6.4 | 7.1 | 8.8 |
| oMLX 0.8.9 | – | – | – | 6.1 | 7.1 | 8.1 |

The agreement of `pes` at its default and of Strata is from 16 texts. All other settings of `pes`, also in the chart, were measured on four of them. These four are a little easier, so their values are lowered by the difference at the default (0.3 to 0.9 points). The other programs without 16 texts have four. "–" was not tested. macOS kept another 4 to 5.5 GB of oMLX's files in free RAM, which is not counted.

All programs guess tokens ahead (MTP) and ran unchanged on the same Mac. Strata and llama.cpp used the GSQ-RCO file Q3_K_XL, oMLX its own file oQ3e-mtp. With 4 and 5 GB, only `pes` was tested. On code, `pes` is 17 to 39% faster than on text.

### The PLE table

The PLE table is the n-gram table on the SSD. The numbers above are with a table in 4.5 bpw that Unsloth rounded. The download has our own, with the same size and format. With ours and 6 GB, 90.2% of the next tokens are the same on the 16 texts, with the original one in BF16 90.3%, at the same speed. Both runs had an fp16 cache.

### Reading a long question

Seconds for about 1,000 tokens on the same Mac mini:

| Memory for the model | 6 GB | 8 GB |
|---|---|---|
| **pes** | 2.8 | 2.4 |
| oMLX 0.8.9 | 9.0 | 8.3 |
| llama.cpp b13759 | 12.7 | 11.4 |
| Strata 0.2.44 | 97.5 | 60.5 |

Strata reads faster on macOS 26, which was not tested. On macOS 15 it takes only eight tokens at a time.

`pes` read four web texts, the others one to three. Tokens that `pes` reads per second, by the length of the text:

| Memory for the model | 4 GB | 5 GB | 6 GB | 7 GB | 8 GB |
|---|---|---|---|---|---|
| 1,000 tokens | 359 | 313 | 366 | 418 | 429 |
| 8,000 tokens | 624 | 634 | 644 | 649 | 649 |
| 32,000 tokens | 630 | 644 | 642 | 646 | 635 |
| 128,000 tokens | 513 (85,000) | 575 | 603 | 601 | 602 |

The speed also depends on the text. The instructions of a coding agent need more experts than ordinary text. Tokens read per second, for the first 3,386 tokens that OpenCode 2.6.3 sends:

| Memory for the model | 4 GB | 5 GB | 6 GB | 7 GB | 8 GB |
|---|---|---|---|---|---|
| Tokens per second | 461 | 530 | 551 | 615 | 651 |

### Missing experts come from the SSD

macOS can keep files that were read recently in free RAM (the file cache). Then a program would seem to need less memory than it does. `pes` switches this off for the experts, so recently read ones are not kept in RAM outside the limit.

We checked it with 6, 7 and 8 GB and four answers each. macOS counts for every program how many bytes really came from the SSD (`ri_diskio_bytesread`):

| Memory for the model | 6 GB | 7 GB | 8 GB |
|---|---|---|---|
| Read from the SSD, of the data that `pes` asked for | 102.6% | 102.7% | 102.9% |
| Of the expert file in the file cache, before and after every answer | 0 GB | 0 GB | 0 GB |

So all requested data was read from the SSD. It is a little more than 100%, because rows of the PLE table are read, too. The counter does see the cache: when the same 268 MB are read twice with the cache on, the second time costs 0 MB from the SSD. With it off, it costs all 268 MB again.

### Long texts

For every length a new conversation starts with the text, then come the eight questions, with answers of 256 tokens. The speeds are for the default quality, without thinking. The table is on the [page of the model](../Qwen4-35B.md#long-texts).

**Why the answers get slower.** With 6 GB, a token takes 21.6 ms after a short question and 25.8 ms after 128,000 tokens, 4.2 ms more. Timers inside the program show where they come from:

- **Looking back:** 2.2 ms. In 10 of the 40 layers, the model compares every new token with the whole text and then reads the 2,048 positions that fit best.
- **Everything else:** 2.0 ms. The KV cache takes 0.89 GB of the memory, so fewer experts fit, and an answer about a long text needs other experts than the short questions. Both mean more reading from the SSD: 34 instead of 30 MB per token.

MB read from the SSD per token, after a short question → after 128,000 tokens (4 GB: the longest text that fits), with 4, 5, 6, 7 and 8 GB: 28 → 36, 36 → 56, 30 → 34, 26 → 31, 21 → 26.

### The KV cache and quality

All numbers of `pes` are with the defaults, the cache in NVFP4 and the PLE table in 4.5 bpw. The NVFP4 cache costs about half a point: with 6 GB, 89.7% of the next tokens are the same as in the original model, and 90.2% with an fp16 cache (16 web texts of 1,024 tokens, both measured with an earlier version). `--kv fp16` turns it off. Long texts then take 3.6 times as much memory away from the experts. The speed on short texts is the same.

### What 90% means

This is about the [chart with normal quantizations](../Qwen4-35B.md#what-90-means). The normal files were measured on 128 web texts of 1,024 tokens, `pes` on 4 to 16 of them. The Unsloth files were rebuilt from their recipe with the rounding of llama.cpp, and all files got our importance table, so the original files can differ a little. Unsloth's own numbers come from other texts. The PLE table is not counted.

## NemoChonk-Nano

MacBook Pro M5 Max with 48 GB, macOS 26.5, where `pes` was limited to 8, 10, 11 and 17 GB. The numbers at the default `--quality 90`:

| Memory for the model | 8 GB | 10 GB | 11 GB | 17 GB |
|---|---|---|---|---|
| Average tokens per second | **89.5** | **106.5** | **113.2** | **130.4** |
| Average tokens per second, on code only | 95.1 | 108.6 | 125.8 | 146.8 |
| Same next token as the original model | **90.0%** | **90.2%** | **89.9%** | **90.3%** |
| Seconds to read 1,000 tokens | 1.6 | 1.4 | 1.3 | 0.8 |
| GB really used | 7.9 | 9.9 | 10.9 | 16.9 |

The other settings of `--quality` and the long texts are on the [page of the model](../NemoChonk-Nano.md#what-speed-to-expect).

- The SSD of this Mac reads 13 GB/s, several times faster than in most Macs. With a slower SSD, `pes` is slower and more memory helps more. On a Mac with 16 GB it had only short tests (Mac mini M4, 8 GB for the model, answers of 64 to 77 tokens): 18.5 to 20.2 tokens per second, and 90.1% on one text.
- The speeds on short questions are the average of two runs, which differed by up to 9%. Two more runs on the same questions, made together with the long texts, gave 91.9, 107.1, 113.4 and 130.5 tokens per second.
- `pes` guesses tokens ahead with the draft model DFlash2.
- Same next token: eight web texts of 1,024 tokens. The three precisions in the [chart of what 90% means](../NemoChonk-Nano.md#what-90-means): 48 web texts, with every expert at the same precision.
- Long texts: a new conversation for every length, first the text, then the same eight questions. Every case ran at least twice. The writing speeds of these runs differed by up to 12%, the reading speeds by up to 50%. MB read from the SSD per token, after a short question → after 128,000 tokens, with 8, 10, 11 and 17 GB: 77 → 90, 46 → 52, 35 → 41, 12.4 → 12.5.

## The chart and the table in the README

- **Chart:** the thick line follows from the memory the models need. 4, 7, 8, 11 and 17 GB were measured, 15 GB were not. The thin line is calculated: both models were tried with texts of up to 128,000 tokens. On a Mac with 8 GB, it leaves less than 3 GB for everything else.
- **"Tested"** means that we ran it on such a Mac: Qwen4-35B with 16 and 48 GB of RAM, NemoChonk-Nano with 48 GB. **"Yes"** means that the chip and the RAM are enough, but it was not tried there. NemoChonk-Nano had only short tests on a Mac mini M4 with 16 GB: 18 to 20 tokens per second with 8 GB for the model.
- **"Borderline"** means that it fits, but leaves less than 5 GB for macOS and everything else. **"/"** means that this Mac is not sold with this much RAM.

## On your own Mac

```bash
pes bench qwen4 --ram 6GB --texts 16
```

This measures the speed and the agreement with the original model on 16 web texts. The speed on these texts is a little different from the numbers above: about 34, 42 and 51 tokens per second with 6, 7 and 8 GB on the Mac mini. Close other programs while it runs.
