# NemoChonk-Nano

[NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) is Mistral 5 Nano. It has 95 billion weights. With `pes` it runs in 8 to 17 GB of memory. How to install `pes` is in the [README](README.md#install).

**A Mac with less than 18 GB of RAM?** [Qwen4-35B](Qwen4-35B.md) is the better choice there. It is smaller and faster.

## What you need

- **Tested:** MacBook Pro M5 Max with 48 GB, with 8 to 17 GB for the model
- **Yes:** other Macs with an Apple chip, also the M1. With 16 or 18 GB, the model gets 8 to 11 GB, with 24 GB or more 8 to 17 GB. The chip and the RAM are enough. With 16 GB, it had only short tests, on a Mac mini M4 with 8 GB for the model: 18 to 20 tokens per second.
- **Not supported:** Macs with 8 GB, because the model needs at least 8 GB for itself, and Intel Macs
- **Free space on the SSD:** 55 GB. The download has 54 GB.
- **License:** the model has a [license](https://huggingface.co/mikelou/NemoChonk-Nano-95B-A7B-Preview-HiRound/blob/main/LICENSE.md) of its own. `pes pull` asks you to accept it first.

## How much memory to give it

With more memory, the answers get closer to the original model at the same speed, because less has to come from the SSD:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/memory_mistral5_dark.png">
  <img src="docs/memory_mistral5.png" alt="Same next tokens as the original model, by the memory for the model. At 100 tokens per second: 89.0% with 8 GB, 90.9% with 10 GB, 91.5% with 11 GB and 92.3% or more with 17 GB. At 120 tokens per second: 85.8% with 8 GB, 87.4% with 10 GB, 88.2% with 11 GB and 91.0% with 17 GB. 8 to 11 GB fit on a Mac with 16 GB, and 17 GB on one with 24 GB.">
</picture>

**Recommended:** `--ram 11GB` on a Mac with 18 GB, `15GB` with 24 GB, and `17GB` with 32 GB or more. 15 GB is not measured, but lies between two measured sizes. It leaves room for long texts on a Mac with 24 GB.

The chart is for the MacBook Pro M5 Max. Other Macs are slower, see the Mac mini above. The chart is calculated from the measured points [further down](#what-speed-to-expect), as a straight line between two settings. With 17 GB, every measured setting was faster than 100 tokens per second.

## Start it

```bash
pes pull mistral5
```

```bash
pes serve mistral5 --ram 11GB
```

The options for all models are in the [README](README.md#run). These are for NemoChonk-Nano:

| Option | Meaning | Default |
|---|---|---|
| `--quality 90` | from about 85 to 93 | 90 |
| `--think max` | `low`, `high` or `max`. It always thinks before it answers | max |
| `--no-draft` | runs it without the draft model, which guesses tokens ahead | |

`--ple`, `--cores` and `--no-gpu` are only for Qwen4, because this model has no PLE table and calculates everything on the GPU.

Tool calls work, but had only a short test: one tool call each for two tasks.

## What speed to expect

MacBook Pro M5 Max with 48 GB, macOS 26.5, where `pes` was limited to that much memory:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/mistral5_dark.png">
  <img src="docs/mistral5.png" alt="Tokens per second against the share of next tokens that are the same as in the original model. With 8, 10, 11 and 17 GB, pes writes 89.5, 106.5, 113.2 and 130.4 tokens per second near 90%.">
</picture>

Further up is faster, further right is closer to the original model. The points of the chart are different settings of `--quality`.

| Memory for the model | 8 GB | 10 GB | 11 GB | 17 GB |
|---|---|---|---|---|
| Tokens per second | **89.5** | **106.5** | **113.2** | **130.4** |
| Same next token as the original model | **90.0%** | **90.2%** | **89.9%** | **90.3%** |
| Seconds to read 1,000 tokens | 1.6 | 1.4 | 1.3 | 0.8 |
| GB really used | 7.9 | 9.9 | 10.9 | 16.9 |

The SSD of this Mac reads 13 GB/s, several times faster than in most Macs. With a slower SSD, `pes` is slower and more memory helps more.

Speed is measured on **mostly text**: six questions about text and two about code. A lower `--quality` is faster: with `--quality 88` and 8 GB, `pes` writes 108.2 tokens per second (88.1% the same). How it was measured is in [Measurements](docs/MEASUREMENTS.md#nemochonk-nano).

### Reading speed (prefill)

Before the answer starts, `pes` reads the question and any text that comes with it:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/prefill_mistral5_dark.png">
  <img src="docs/prefill_mistral5.png" alt="Tokens read per second on a MacBook Pro M5 Max, by the length of the text. With 8 GB: 641 with 1,000 tokens, 2,646 with 8,000, 2,371 with 32,000 and 2,293 with 128,000. With 10 GB: 700, 2,569, 2,269 and 2,286. With 11 GB: 757, 2,599, 2,367 and 2,310. With 17 GB: 1,319, 2,715, 2,398 and 2,383.">
</picture>

With 8 GB, a text of 8,000 tokens takes about 3 seconds, one of 128,000 about 57 seconds. Short texts are read more slowly, because every expert is read from the SSD once for up to 8,192 tokens together, and a short text has fewer tokens to share that.

### What 90% means

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/quants_mistral5_dark.png">
  <img src="docs/quants_mistral5.png" alt="Same next token as the original model, if every expert has the same precision: 81.5% with every expert in 2.25 bpw, 88.2% in 3.25 bpw and 96.4% in 4.25 bpw. A line marks pes with 8 to 17 GB at 90%.">
</picture>

At 90%, `pes` is as close to the original as a model with all experts in about 3.5 bits per weight. Those experts alone would need about 40 GB of memory, `pes` runs in 8 to 17 GB. The three points are the precisions that `pes` stores (HiRound). Files of other tools were not measured for this model.

## Long texts

The longer the text, the slower `pes` writes. After 128,000 tokens, `pes` writes 11 to 19% slower than after a short question.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/long_mistral5_dark.png">
  <img src="docs/long_mistral5.png" alt="Tokens per second of the answer after texts of different lengths, on a MacBook Pro M5 Max. With 8 GB: 91.9 after a short question, 86.7 after 8,000 tokens, 84.2 after 32,000 and 82.0 after 128,000. With 10 GB: 107.1, 101.9, 97.0 and 93.2. With 11 GB: 113.4, 106.0, 105.3 and 94.5. With 17 GB: 130.5, 119.5, 111.8 and 105.6.">
</picture>

The KV cache is what the model remembers of the text. It grows with the text and takes its room from the experts, so `pes` stays within `--ram`. Without `--context`, a text can be as long as this memory allows, up to 1,048,576 tokens.

<details>
<summary>The numbers as a table, and the size of the KV cache</summary>

| Memory for the model | 8 GB | 10 GB | 11 GB | 17 GB |
|---|---|---|---|---|
| *Tokens written per second* | | | | |
| a short question | **91.9** | **107.1** | **113.4** | **130.5** |
| 8,000 tokens | **86.7** | **101.9** | **106.0** | **119.5** |
| 32,000 tokens | **84.2** | **97.0** | **105.3** | **111.8** |
| 128,000 tokens | **82.0** | **93.2** | **94.5** | **105.6** |
| *Tokens read per second* | | | | |
| 1,000 tokens | 641 | 700 | 757 | 1,319 |
| 8,000 tokens | 2,646 | 2,569 | 2,599 | 2,715 |
| 32,000 tokens | 2,371 | 2,269 | 2,367 | 2,398 |
| 128,000 tokens | 2,293 | 2,286 | 2,310 | 2,383 |

These are runs of their own, so the first line differs a little from the results above.

| Tokens in the text | 8,000 | 32,000 | 128,000 | 1,000,000 |
|---|---|---|---|---|
| `--kv nvfp4` (default) | 0.02 GB | 0.09 GB | 0.37 GB | 2.9 GB |
| `--kv fp16` | 0.08 GB | 0.33 GB | 1.3 GB | 10.2 GB |

</details>

With 8 GB, a text can have up to 704,512 tokens, with 10 GB or more 1,048,576.

**Follow-up questions:** only the new part is read, because `pes` saves the conversation. With thinking on, this includes the last answer, because the thoughts before it are left out of the conversation.

## Pictures

- The file for pictures, `vision.bin`, has 1.7 GB.
- A picture becomes up to 1,024 tokens, with `"detail": "low"` up to 256.
