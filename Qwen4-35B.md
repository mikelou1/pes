# Qwen4-35B

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) by the Qwen team has 35 billion weights. With `pes` it runs in 4 to 8 GB of memory. How to install `pes` is in the [README](README.md#install).

**A Mac with 18 GB of RAM or more?** It can also run [NemoChonk-Nano](NemoChonk-Nano.md), a larger model with 95 billion weights.

## What you need

- **Tested:** Mac mini M4 with 16 GB, with 4 to 8 GB for the model
- **Yes:** other Macs with an M2 or newer and at least 16 GB
- **Borderline:** Macs with 8 GB (M2, M3 or MacBook Neo), with 4 or 5 GB for the model. It fits, but leaves less than 5 GB for macOS and everything else, so close other programs first. A MacBook Neo has fewer cores than the Mac mini, so it will be slower.
- **Not supported:** the M1, which lacks an instruction (I8MM), and Intel Macs
- **Free space on the SSD:** 50 GB (90 GB with both PLE tables). The download has 37 GB, and 10 GB stay free.

## How much memory to give it

With more memory, the answers get closer to the original model at the same speed, because less has to come from the SSD:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/memory_qwen4_dark.png">
  <img src="docs/memory_qwen4.png" alt="Same next tokens as the original model, by the memory for the model. At 40 tokens per second: 86.5% with 4 GB, 88.6% with 5 GB, 89.8% with 6 GB, 90.8% or more with 7 GB and 90.4% with 8 GB. At 50 tokens per second: 84.7, 86.9, 89.0, 89.8 and 89.8%. 4 and 5 GB fit on a Mac with 8 GB, 6 and 7 GB on one with 12 GB, and 8 GB on one with 16 GB.">
</picture>

**Recommended:** `--ram 4GB` on a Mac with 8 GB, `7GB` with 12 GB, and `8GB` with 16 GB or more.

The chart is for the Mac mini M4. It is calculated from the measured points [further down](#what-speed-to-expect), as a straight line between two settings. Between 6, 7 and 8 GB, differences below about 0.4 points are within the measuring error. "Or more" means that every measured setting was faster than this.

## Start it

```bash
pes pull qwen4
```

```bash
pes serve qwen4 --ram 6GB
```

To chat with it in the terminal, write `pes chat qwen4` instead. With `pes code qwen4` it can also run commands in this folder, after a yes for each one.

The options for all models are in the [README](README.md#run). These are for Qwen4:

| Option | Meaning | Default |
|---|---|---|
| `--quality 90` | from about 80 to 92 | 90, with 4 GB 86 |
| `--think xhigh` | `off`, `low`, `high` or `xhigh` | xhigh |
| `--ple 4.5bpw` | which PLE table to use: `4.5bpw` or `BF16` | 4.5bpw if it is there |
| `--cores 8` | processor cores to use | about 4 of 5: 9 of 10, 14 of 18 |
| `--no-gpu` | read prompts without the GPU, which frees 0.37 GB for the experts | |

**Optional: the PLE table in BF16.** The PLE table is the n-gram table of the model, which stays on the SSD. The download above has it in 4.5 bits per weight (bpw). If you want the original one, `pes` can read it straight from the first 11 files of the original model (42 GB). The folder with these files must be next to the one that `pes list` shows for `qwen4`. Then start `pes` with `--ple BF16`:

```bash
python3 -m pip install -U huggingface_hub
```

```bash
hf download Qwen/Qwen4-35B-A3B --include "model-0000[1-9]-of-00033.safetensors" "model-0001[01]-of-00033.safetensors" --local-dir ~/.pes/models/Qwen4-35B-A3B
```

## What speed to expect

Mac mini M4 with 16 GB, macOS 15.3.1, its own SSD (about 2 GB/s):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/results_dark.png">
  <img src="docs/results.png" alt="Five charts for 4 to 8 GB: average tokens per second against the share of next tokens that are the same as in the original model, from about 78% to 91%. At the default setting, pes writes 48.6 tokens per second with 4 GB at 85.0%, and 39.4, 46.0, 50.9 and 56.0 with 5 to 8 GB at 88.7 to 89.7%. With 6, 7 and 8 GB, Strata 0.2.44 writes 7.9, 10.2 and 11.8, llama.cpp 6.6, 7.5 and 8.5. oMLX writes 8.1, 8.8 and 10.0 at 86.4%.">
</picture>

**These are average speeds, not peak speeds:** all tokens of the answers to eight questions, divided by the time for writing them. With 6 GB, single answers had 35 to 68 tokens per second.

Further up is faster, further right is closer to the original model. Every point of `pes` is one setting of `--quality`, and the large one is the default. It aims at 90%, with 4 GB at 86%, and reached 88.7 to 89.7%, with 4 GB 85.0%.

The dashed lines are the speed on code alone, all others are **mostly text**: six questions about text and two about code. On code, `pes` is mostly 23 to 33% faster than on text. All programs guess tokens ahead (MTP) and ran unchanged on the same Mac.

**Missing experts really come from the SSD**, not from the file cache of macOS. We checked it with the counter of macOS, see [Measurements](docs/MEASUREMENTS.md#missing-experts-come-from-the-ssd). The [numbers behind the chart](docs/MEASUREMENTS.md#the-numbers) are there, too.

These are the speeds to expect with each `--quality`, for answers without thinking. Between two measured settings they are calculated as a straight line. With thinking, the thoughts are written first, so you wait longer for the answer:

| Average tokens per second | 4 GB | 5 GB | 6 GB | 7 GB | 8 GB |
|---|---|---|---|---|---|
| `--quality 91` | / | / | 32 | 45 | 49 |
| `--quality 90` | 23 | **39** | **46** | **51** | **56** |
| `--quality 89` | 29 | 47 | 51 | 59 | 60 |
| `--quality 88` | 35 | 53 | 56 | 61 | 61 |
| `--quality 86` | **49** | 59 | 61 | 64 | 65 |
| `--quality 80` | 65 | 71 | 69 | 69 | 71 |

Bold is the default. "/" means that this memory does not reach this quality. The lowest setting that was measured is 78 to 80%, depending on the memory.

Below about 88 the answers get worse much faster than the speed grows. The exception is 4 GB, where 86 writes 2.1 times as fast as 90. That is why it is the default there. Between 4 and 5 GB, the default lies in between.

### Reading speed (prefill)

Before the answer starts, `pes` reads your question and any text that comes with it:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/prefill_qwen4_dark.png">
  <img src="docs/prefill_qwen4.png" alt="Tokens read per second on a Mac mini M4, by the length of the text. With 4 GB: 433 with 1,000 tokens, 657 with 8,000, 655 with 32,000 and 531 with 106,000. With 5 GB: 357, 664, 658 and 613 with 128,000. With 6 GB: 407, 672, 663 and 620. With 7 GB: 445, 688, 662 and 621. With 8 GB: 457, 678, 666 and 624. With 1,000 tokens and 6 GB, oMLX 0.8.9 reads 116, llama.cpp b13759 79 and Strata 0.2.44 10 tokens per second. With 8 GB, they read 126, 87 and 17.">
</picture>

This is with 8 GB for the model. A text of 8,000 tokens takes about 12 seconds, one of 128,000 about 3.5 minutes. With 5 to 7 GB it takes about as long. Short texts are read more slowly, because the experts are read from the SSD once for up to 4,096 tokens together, and a short text has fewer tokens to share that. How the other programs were measured is in [Measurements](docs/MEASUREMENTS.md#reading-a-long-question).

**With OpenCode** 2.6.3 and 6 GB, for one small task with a file:

| | First action | Whole answer |
|---|---|---|
| First session, reads 6,480 tokens of instructions | 14.9 s | 19.0 s |
| New session in the same folder | 1.8 s | 4.9 s |
| New session in another folder | 8.8 s | 12.9 s |

### What 90% means

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/quants_dark.png">
  <img src="docs/quants.png" alt="What a share of same next tokens means in normal quantization, against the bits per weight of the whole model. Unsloth Dynamic recipe: 71.5% at 2.10 bpw (IQ1_S), 78.8% at 2.59 (IQ2_XXS), 84.8% at 3.32 (IQ2_M), 89.2% at 4.30 (Q3_K_XL), 91.9% at 5.25 (Q4_K_M), 92.0% at 5.50 (Q4_K_XL). llama-quantize: 62.6% at 2.95 bpw (Q2_K), 72.7% at 3.84 (Q3_K_M), 88.2% at 4.86 (Q4_K_M), 91.1% at 5.69 (Q5_K_M). Lines mark pes with 5 to 8 GB at 89 to 90% and with 4 GB at 85%.">
</picture>

With 5 to 8 GB, `pes` is as close to the original as a normal quantization with 4.2 to 4.5 bits per weight, about like Q3_K_XL of Unsloth. That needs about 18 to 20 GB of memory. With 4 GB, it is like about 3.4 bits per weight (15 GB).

How this was measured is in [Measurements](docs/MEASUREMENTS.md#what-90-means).

## Long texts

The longer the text, the slower `pes` writes:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/long_qwen4_dark.png">
  <img src="docs/long_qwen4.png" alt="Average tokens per second of the answer after texts of different lengths, on a Mac mini M4. With 4 GB: 48.6 after a short question, 48.8 after 8,000 tokens, 42.7 after 32,000 and 33.0 after 106,000. With 5 GB: 39.4, 38.7, 35.8 and 24.7 after 128,000. With 6 GB: 46.0, 42.2, 42.0 and 38.8. With 7 GB: 50.9, 49.1, 48.0 and 42.2. With 8 GB: 56.0, 54.0, 53.8 and 46.4.">
</picture>

The KV cache is what the model remembers of the text. It grows with the text and takes its room from the experts, so `pes` stays within `--ram`. Without `--context`, a text can be as long as this memory allows: from about 88,000 tokens with 4 GB to 680,000 with 8 GB.

**Why it gets slower:** with 6 GB, a token takes 22 ms after a short question and 26 ms after 128,000 tokens. The model looks through the whole text for every new token, which takes about 2.2 ms of the extra time. Most of the rest is reading from the SSD: the text itself (KV cache) takes 0.9 GB of the memory from the experts, so 34 instead of 30 MB per token come from there. A new conversation is as fast as before. More in [Measurements](docs/MEASUREMENTS.md#long-texts).

**These speeds are for the default quality: 89 to 90%, with 4 GB 85%.** A lower `--quality` is faster. With 6 GB and a short question, `pes` writes 56 tokens per second at 88% and 46 at 90%. All speeds are from the Mac mini M4, without thinking.

<details>
<summary><b>All numbers:</b> speed, reading speed and size of the KV cache</summary>

| Memory for the model | 4 GB | 5 GB | 6 GB | 7 GB | 8 GB |
|---|---|---|---|---|---|
| Longest text in tokens | 88,064 | 236,544 | 384,000 | 532,480 | 679,936 |
| *Average tokens per second, answer after ...* | | | | | |
| a short question | **48.6** | **39.4** | **46.0** | **50.9** | **56.0** |
| 8,000 tokens | **48.8** | **38.7** | **42.2** | **49.1** | **54.0** |
| 32,000 tokens | **42.7** | **35.8** | **42.0** | **48.0** | **53.8** |
| 128,000 tokens | **33.0** (106,000) | **24.7** | **38.8** | **42.2** | **46.4** |
| *Tokens read per second* | | | | | |
| 1,000 tokens | 433 | 357 | 407 | 445 | 457 |
| 8,000 tokens | 657 | 664 | 672 | 688 | 678 |
| 32,000 tokens | 655 | 658 | 663 | 662 | 666 |
| 128,000 tokens | 531 (106,000) | 613 | 620 | 621 | 624 |

The speeds were measured before `--ram` counted the server in Python, see [Measurements](docs/MEASUREMENTS.md). A text of 106,000 tokens needs `--ram 4.2GB`.

| Tokens in the text | 8,000 | 32,000 | 128,000 | 1,000,000 |
|---|---|---|---|---|
| `--kv nvfp4` (default) | 0.05 GB | 0.22 GB | 0.87 GB | 6.8 GB |
| `--kv fp16` | 0.20 GB | 0.79 GB | 3.1 GB | 24.6 GB |

</details>

**Follow-up questions:** only the new part is read, because `pes` saves the conversation. With thinking on, this includes the last answer, because the thoughts before it are left out of the conversation.

## Pictures

- The file for pictures, `vision.bin`, has 0.46 GB.
- With 6 GB on the Mac mini, it starts to answer after 1.5 to 2 seconds for a small picture and after 7 to 8 seconds for a photo (about 1,000 tokens). At most 5.9 GB are in use.
- A picture becomes up to 1,024 tokens, with `"detail": "low"` up to 256, and with `"detail": "high"` up to 1,792 for small print.
- Pictures need the GPU, so they do not work with `--no-gpu`.
- In 12 answers to pictures, 93.4% of the 1,633 tokens are what the original model would have picked too.
