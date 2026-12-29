# Qwen4-35B

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) by the Qwen team has 35 billion weights. With `pes` it runs in 4 to 8 GB of memory. How to install `pes` is in the [README](README.md#install).

**A Mac with 18 GB of RAM or more?** It can also run [NemoChonk-Nano](NemoChonk-Nano.md), a larger model with 95 billion weights.

## What you need

- **Tested:** Mac mini M4 with 16 GB, with 4 to 8 GB for the model
- **Yes:** other Macs with an M2 or newer and at least 16 GB. The chip and the RAM are enough, but it was not tried there.
- **Borderline:** Macs with 8 GB (M2, M3 or MacBook Neo), with 4 or 5 GB for the model. It fits, but leaves less than 5 GB for macOS and everything else, so close other programs first. A MacBook Neo has fewer cores than the Mac mini, so it will be slower.
- **Not supported:** the M1, which lacks an instruction (I8MM), and Intel Macs
- **Free space on the SSD:** 40 GB (80 GB with both PLE tables). The download has 37 GB.

## How much memory to give it

With more memory, the answers get closer to the original model at the same speed, because less has to come from the SSD:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/memory_qwen4_dark.png">
  <img src="docs/memory_qwen4.png" alt="Same next tokens as the original model, by the memory for the model. At 40 tokens per second: 87.2% with 4 GB, 89.5% with 5 GB, 90.7% with 6 GB, 91.7% with 7 GB and 92.0% with 8 GB. At 50 tokens per second: 84.5, 87.4, 88.9, 90.5 and 90.7%. 4 and 5 GB fit on a Mac with 8 GB, 6 and 7 GB on one with 12 GB, and 8 GB on one with 16 GB.">
</picture>

**Recommended:** `--ram 4GB` on a Mac with 8 GB, `7GB` with 12 GB, and `8GB` with 16 GB or more. More than 8 GB was not measured.

The chart is for the Mac mini M4. It is calculated from the measured points [further down](#what-speed-to-expect), as a straight line between two settings.

## Start it

```bash
pes pull qwen4
```

```bash
pes serve qwen4 --ram 6GB
```

The options for all models are in the [README](README.md#run). These are for Qwen4:

| Option | Meaning | Default |
|---|---|---|
| `--quality 90` | from about 80 to 92 | 90, with 4 GB 86 |
| `--think xhigh` | `off`, `low`, `high` or `xhigh` | xhigh |
| `--ple 4.5bpw` | which PLE table to use: `4.5bpw` or `BF16` | 4.5bpw if it is there |
| `--cores 8` | processor cores to use | all but 2 |
| `--no-gpu` | read prompts without the GPU, which frees 0.37 GB for the experts | |

**Optional: the PLE table in BF16.** The PLE table is the n-gram table of the model, which stays on the SSD. The download above has it in 4.5 bits per weight (bpw). If you want the original one, `pes` can read it straight from the first 11 files of the original model (42 GB). Keep the two folders next to each other and start `pes` with `--ple BF16`:

```bash
python3 -m pip install -U huggingface_hub
```

```bash
hf download Qwen/Qwen4-35B-A3B --include "model-0000[1-9]-of-00033.safetensors" "model-0001[01]-of-00033.safetensors" --local-dir models/Qwen4-35B-A3B
```

## What speed to expect

Mac mini M4 with 16 GB, macOS 15.3.1, its own SSD (about 2 GB/s):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/results_dark.png">
  <img src="docs/results.png" alt="Five charts for 4 to 8 GB: tokens per second against the share of next tokens that are the same as in the original model, from about 76% to 92%. At the default setting, pes writes 45.9 tokens per second with 4 GB at 85.8%, and 36.4, 42.0, 47.2 and 50.1 with 5 to 8 GB near 90%. With 6, 7 and 8 GB, Strata 0.2.44 writes 7.9, 10.2 and 11.8, llama.cpp 6.6, 7.5 and 8.5. oMLX writes 8.1, 8.8 and 10.0 at 86.4%.">
</picture>

Further up is faster, further right is closer to the original model. Every point of `pes` is one setting of `--quality`, and the large one is the default: 90%, and about 86% with 4 GB. With 4 and 5 GB, only `pes` was tested.

The dashed lines are the speed on code alone, all others are **mostly text**: six questions about text and two about code. On code, `pes` is mostly 18 to 31% faster than on text. All programs guess tokens ahead (MTP) and ran unchanged on the same Mac.

The chart was measured with the original PLE table and an fp16 cache, except for the points below 85% with 4 and 5 GB. With the defaults (PLE table in 4.5 bpw, cache in NVFP4), `--quality 90` gives 90.0% on average instead of 90.4% on the same texts, at the same speed.

**Missing experts really come from the SSD**, not from the file cache of macOS. We checked it with the counter of macOS, see [Measurements](docs/MEASUREMENTS.md#missing-experts-come-from-the-ssd). The [numbers behind the chart](docs/MEASUREMENTS.md#the-numbers) are there, too.

These are the speeds to expect with each `--quality`, for answers without thinking. Between two measured settings they are calculated as a straight line. With thinking, the thoughts are written first, so you wait longer for the answer:

| Tokens per second | 4 GB | 5 GB | 6 GB | 7 GB | 8 GB |
|---|---|---|---|---|---|
| `--quality 91` | / | / | 31 | 40 | 46 |
| `--quality 90` | 24 | **37** | **42** | **47** | **50** |
| `--quality 89` | 32 | 42 | 46 | 54 | 54 |
| `--quality 88` | 36 | 48 | 51 | 57 | 55 |
| `--quality 86` | **45** | 53 | 55 | 58 | 58 |
| `--quality 80` | 59 | 65 | 63 | 63 | 62 |

Bold is the default. "/" means that this memory does not reach this quality. The lowest setting that was measured is 76 to 81%, depending on the memory.

Below about 88 the answers get worse much faster than the speed grows. The exception is 4 GB, where 86 writes almost twice as fast as 90. That is why it is the default there. Between 4 and 5 GB, the default lies in between.

### Reading speed (prefill)

Before the answer starts, `pes` reads your question and any text that comes with it:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/prefill_qwen4_dark.png">
  <img src="docs/prefill_qwen4.png" alt="Tokens read per second on a Mac mini M4 with 8 GB for the model. pes reads 341 tokens per second in a text of 1,000 tokens, 329 with 8,000, 310 with 32,000 and 277 with 128,000. With 1,000 tokens, oMLX 0.8.9 reads 126, llama.cpp b13759 87 and Strata 0.2.44 17 tokens per second.">
</picture>

This is with 8 GB for the model. With 4 to 7 GB, `pes` is at most 5% slower. A text of 8,000 tokens takes about 25 seconds, one of 128,000 about 8 minutes. The other programs were measured only with 1,000 tokens. Strata reads faster on macOS 26, which was not tested.

**With OpenCode** 2.6.3 and 6 GB, for one small task with a file:

| | First action | Whole answer |
|---|---|---|
| First session, reads 6,470 tokens of instructions | 23.2 s | 27.2 s |
| New session in the same folder | 1.7 s | 4.7 s |
| New session in another folder | 12.8 s | 17.4 s |

### What 90% means

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/quants_dark.png">
  <img src="docs/quants.png" alt="What a share of same next tokens means in normal quantization, against the bits per weight of the whole model. Unsloth Dynamic recipe: 71.5% at 2.10 bpw (IQ1_S), 78.8% at 2.59 (IQ2_XXS), 84.8% at 3.32 (IQ2_M), 89.2% at 4.30 (Q3_K_XL), 91.9% at 5.25 (Q4_K_M), 92.0% at 5.50 (Q4_K_XL). llama-quantize: 62.6% at 2.95 bpw (Q2_K), 72.7% at 3.84 (Q3_K_M), 88.2% at 4.86 (Q4_K_M), 91.1% at 5.69 (Q5_K_M). Lines mark pes with 5 to 8 GB at 90% and with 4 GB at 86%.">
</picture>

At 90%, `pes` is as close to the original as a normal quantization with about 4.6 bits per weight, between Q3_K_XL and Q4_K_M of Unsloth. That needs about 20 GB of memory, `pes` 5 to 8 GB. 86% is like about 3.6 bits per weight (16 GB).

How this was measured is in [Measurements](docs/MEASUREMENTS.md#what-90-means).

## Long texts

The longer the text, the slower `pes` writes:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/long_qwen4_dark.png">
  <img src="docs/long_qwen4.png" alt="Tokens per second of the answer after texts of different lengths, on a Mac mini M4. With 4 GB: 44.5 after a short question, 38.9 after 8,000 tokens, 33.0 after 32,000 and 24.1 after 106,000. With 5 GB: 36.9, 30.9, 28.4 and 19.4 after 128,000. With 6 GB: 42.6, 35.3, 32.9 and 25.8. With 7 GB: 49.4, 40.2, 36.1 and 27.7. With 8 GB: 51.6, 42.5, 39.4 and 29.9.">
</picture>

The KV cache is what the model remembers of the text. It grows with the text and takes its room from the experts, so `pes` stays within `--ram`. Without `--context`, a text can be as long as this memory allows: about 110,000 tokens with 4 GB, 259,000 with 5 GB, 406,000 with 6 GB, 555,000 with 7 GB and 702,000 with 8 GB.

**Why it gets slower:** after a long text, an answer needs more from the SSD. With 6 GB, it is 47 instead of 31 MB per token after 128,000 tokens, which is about two thirds of the extra time. The rest is calculation, because the model searches the whole text for every new token. A new conversation is as fast as before. More in [Measurements](docs/MEASUREMENTS.md#long-texts).

**These speeds are for the default quality: 90%, and about 86% with 4 GB.** A lower `--quality` is faster. With 6 GB and a short question, `pes` writes 51 tokens per second at 88% and 42 at 90%. With long texts, only the default was measured. These are runs of their own on the Mac mini, without thinking, so the first points differ a little from the [chart above](#what-speed-to-expect).

<details>
<summary><b>All numbers:</b> speed, reading speed and size of the KV cache</summary>

| Memory for the model | 4 GB | 5 GB | 6 GB | 7 GB | 8 GB |
|---|---|---|---|---|---|
| Longest text in tokens | 110,592 | 259,072 | 406,528 | 555,008 | 702,464 |
| *Tokens per second, answer after ...* | | | | | |
| a short question | **44.5** | **36.9** | **42.6** | **49.4** | **51.6** |
| 8,000 tokens | **38.9** | **30.9** | **35.3** | **40.2** | **42.5** |
| 32,000 tokens | **33.0** | **28.4** | **32.9** | **36.1** | **39.4** |
| 128,000 tokens | **24.1** (106,000) | **19.4** | **25.8** | **27.7** | **29.9** |
| *Tokens read per second* | | | | | |
| 8,000 tokens | 321 | 322 | 328 | 325 | 329 |
| 32,000 tokens | 307 | 305 | 309 | 306 | 310 |
| 128,000 tokens | 265 (106,000) | 271 | 275 | 273 | 277 |

| Tokens in the text | 8,000 | 32,000 | 128,000 | 1,000,000 |
|---|---|---|---|---|
| `--kv nvfp4` (default) | 0.05 GB | 0.22 GB | 0.87 GB | 6.8 GB |
| `--kv fp16` | 0.20 GB | 0.79 GB | 3.1 GB | 24.6 GB |

</details>

**Follow-up questions:** only the new part is read, because `pes` saves the conversation. With thinking on, this includes the last answer, because the thoughts before it are left out of the conversation.

## Pictures

- The file for pictures, `vision.bin`, has 0.46 GB.
- With 6 GB on the Mac mini, it starts to answer after 1.5 to 2 seconds for a small picture and after 7 to 8 seconds for a photo (about 1,000 tokens). At most 5.9 GB are in use.
- `"detail": "high"` allows up to 1,792 tokens for small print.
- Pictures need the GPU, so they do not work with `--no-gpu`.
- In 12 answers to pictures, 93.4% of the 1,633 tokens are what the original model would have picked too.
