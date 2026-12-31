# NemoChonk-Nano

[NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (Mistral 5 Nano) by Mistral has 95 billion weights. With `pes` it runs in 8 to 17 GB of memory.

**A Mac with less than 18 GB of RAM?** [Qwen4-35B](Qwen4-35B.md) is the better choice there. It is smaller and faster.

## Start it

You need a Mac with an Apple chip and at least 16 GB of RAM, and 65 GB of free space.

```bash
curl -fsSL https://raw.githubusercontent.com/mikelou1/pes/main/install.sh | sh
```

This installs `pes` and asks which model to download. Write `mistral5` (54 GB), and the chat starts when it is there. It first shows its settings with values that fit your Mac, and Enter starts it.

Later, or if you already have `pes`:

```bash
pes chat mistral5
```

Instead of `chat`:

- `pes code mistral5` lets it also run commands in this folder, after a yes for each one.
- `pes serve mistral5` is for OpenCode and other programs. It answers at `http://127.0.0.1:8000/v1`, in the format of the OpenAI API.

More in the [guide](docs/GUIDE.md). If something does not work, see [Troubleshooting](TROUBLESHOOTING.md). To let an AI agent do all this, see [AGENTS.md](AGENTS.md).

## Which Macs can run it

- **Tested:** MacBook Pro M5 Max with 48 GB, with 8 to 17 GB for the model
- **Yes:** other Macs with an Apple chip, also the M1. With 16 or 18 GB, the model gets 8 to 11 GB, with 24 GB or more 8 to 17 GB. In a short test, a Mac mini M4 with 16 GB wrote 18 to 20 tokens per second with 8 GB for the model.
- **Not supported:** Macs with 8 GB, because the model needs at least 8 GB for itself, and Intel Macs
- **Free space on the SSD:** 65 GB. The download has 54 GB, and 10 GB stay free.
- **License:** the model has a [license](https://huggingface.co/mikelou/NemoChonk-Nano-95B-A7B-Preview-HiRound/blob/main/LICENSE.md) of its own. `pes pull` asks you to accept it first.

## How much memory to give it

With more memory, the answers get closer to the original model at the same speed, because less has to come from the SSD:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/memory_mistral5_dark.png">
  <img src="docs/memory_mistral5.png" alt="Same next tokens as the original model, by the memory for the model. At 100 tokens per second: 89.0% with 8 GB, 90.9% with 10 GB, 91.5% with 11 GB and 92.3% or more with 17 GB. At 120 tokens per second: 85.8% with 8 GB, 87.4% with 10 GB, 88.2% with 11 GB and 91.0% with 17 GB. 8 to 11 GB fit on a Mac with 16 GB, and 17 GB on one with 24 GB.">
</picture>

**Recommended:** `--ram 11GB` on a Mac with 18 GB, `15GB` with 24 GB, and `17GB` with 32 GB or more. On a Mac with 24 GB, 15 GB leaves room for long texts.

The chart is for the MacBook Pro M5 Max, other Macs are slower. It is calculated from the measured points [further down](#what-speed-to-expect), as a straight line between two settings. "Or more" means that every measured setting was faster than this.

## Options

The options for all models are in the [guide](docs/GUIDE.md#run). These are for NemoChonk-Nano:

| Option | Meaning | Default |
|---|---|---|
| `--quality 90` | from about 85 to 93 | 90 |
| `--think max` | `low`, `high` or `max`. It always thinks before it answers | max |
| `--no-mtp` | do not guess tokens ahead with the draft model, which is slower | |

## What speed to expect

MacBook Pro M5 Max with 48 GB, macOS 26.5, its own SSD (about 13 GB/s), where `pes` was limited to that much memory:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/mistral5_dark.png">
  <img src="docs/mistral5.png" alt="Average tokens per second against the share of next tokens that are the same as in the original model. With 8, 10, 11 and 17 GB, pes writes 89.5, 106.5, 113.2 and 130.4 tokens per second near 90%.">
</picture>

**These are average speeds, not peak speeds:** all tokens of the answers to eight questions, divided by the time for writing them. With 8 GB, single answers had 55 to 124 tokens per second.

Further up is faster, further right is closer to the original model. Every point of `pes` is one setting of `--quality`, and the large one is the default. It aims at 90%, and reached 89.9 to 90.3%.

The dashed lines are the speed on code alone, all others are **mostly text**: six questions about text and two about code. On code, `pes` is up to 19% faster than on text. It guesses tokens ahead with a draft model (DFlash2).

**The SSD of this Mac is several times faster than in most Macs.** With a slower one, `pes` is slower and more memory helps more. The [numbers behind the chart](docs/MEASUREMENTS.md#nemochonk-nano) are in Measurements.

These are the speeds to expect with each `--quality`. Between two measured settings they are calculated as a straight line. The thoughts are written first, so you wait longer for the answer:

| Average tokens per second | 8 GB | 10 GB | 11 GB | 17 GB |
|---|---|---|---|---|
| `--quality 92` | 75 | 93 | 99 | 119 |
| `--quality 91` | 83 | 100 | 107 | 124 |
| `--quality 90` | **90** | **107** | **113** | **130** |
| `--quality 89` | 99 | 112 | 117 | 129 |
| `--quality 88` | 108 | 117 | 120 | 133 |
| `--quality 86` | 119 | 125 | 129 | 136 |

Bold is the default. The lowest setting that was measured is 85 to 87%, depending on the memory.

A lower quality helps most with little memory: with 8 GB, 88 writes 21% faster than 90, with 17 GB only 2%.

### Reading speed (prefill)

Before the answer starts, `pes` reads your question and any text that comes with it:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/prefill_mistral5_dark.png">
  <img src="docs/prefill_mistral5.png" alt="Tokens read per second on a MacBook Pro M5 Max, by the length of the text. With 8 GB: 641 with 1,000 tokens, 2,646 with 8,000, 2,371 with 32,000 and 2,293 with 128,000. With 10 GB: 700, 2,569, 2,269 and 2,286. With 11 GB: 757, 2,599, 2,367 and 2,310. With 17 GB: 1,319, 2,715, 2,398 and 2,383.">
</picture>

With 8 GB, a text of 8,000 tokens takes about 3 seconds, one of 128,000 about 57 seconds. With 10 to 17 GB it takes about as long. Short texts are read more slowly, because the experts are read from the SSD once for up to 8,192 tokens together, and a short text has fewer tokens to share that.

### What 90% means

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/quants_mistral5_dark.png">
  <img src="docs/quants_mistral5.png" alt="Same next token as the original model, if every expert has the same precision: 81.5% with every expert in 2.25 bpw, 88.2% in 3.25 bpw and 96.4% in 4.25 bpw. A line marks pes with 8 to 17 GB at 90%.">
</picture>

At 90%, `pes` is as close to the original as a model with all experts in about 3.5 bits per weight. Those experts alone would need about 40 GB of memory. The three points are the precisions that `pes` stores (HiRound).

How this was measured is in [Measurements](docs/MEASUREMENTS.md#nemochonk-nano).

## Long texts

The longer the text, the slower `pes` writes:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/long_mistral5_dark.png">
  <img src="docs/long_mistral5.png" alt="Average tokens per second of the answer after texts of different lengths, on a MacBook Pro M5 Max. With 8 GB: 89.5 after a short question, 86.7 after 8,000 tokens, 84.2 after 32,000 and 82.0 after 128,000. With 10 GB: 106.5, 101.9, 97.0 and 93.2. With 11 GB: 113.2, 106.0, 105.3 and 94.5. With 17 GB: 130.4, 119.5, 111.8 and 105.6.">
</picture>

The KV cache is what the model remembers of the text. It grows with the text and takes its room from the experts, so `pes` stays within `--ram`. Without `--context`, a text can be as long as this memory allows: about 652,000 tokens with 8 GB, and 1,048,576 with 10 GB or more.

**Why it gets slower:** with 8 GB, a token takes 11 ms after a short question and 12 ms after 128,000 tokens. The model looks through the whole text for every new token. The text itself (KV cache) also takes 0.4 GB of the memory from the experts, so 90 instead of 77 MB per token come from the SSD. A new conversation is as fast as before. More in [Measurements](docs/MEASUREMENTS.md#nemochonk-nano).

**These speeds are for the default quality, about 90%.** A lower `--quality` is faster. With 8 GB and a short question, `pes` writes 108 tokens per second at 88% and 90 at 90%. All speeds are from the MacBook Pro M5 Max, with `--think low`.

<details>
<summary><b>All numbers:</b> speed, reading speed and size of the KV cache</summary>

| Memory for the model | 8 GB | 10 GB | 11 GB | 17 GB |
|---|---|---|---|---|
| Longest text in tokens | 652,288 | 1,048,576 | 1,048,576 | 1,048,576 |
| *Average tokens per second, answer after ...* | | | | |
| a short question | **89.5** | **106.5** | **113.2** | **130.4** |
| 8,000 tokens | **86.7** | **101.9** | **106.0** | **119.5** |
| 32,000 tokens | **84.2** | **97.0** | **105.3** | **111.8** |
| 128,000 tokens | **82.0** | **93.2** | **94.5** | **105.6** |
| *Tokens read per second* | | | | |
| 1,000 tokens | 641 | 700 | 757 | 1,319 |
| 8,000 tokens | 2,646 | 2,569 | 2,599 | 2,715 |
| 32,000 tokens | 2,371 | 2,269 | 2,367 | 2,398 |
| 128,000 tokens | 2,293 | 2,286 | 2,310 | 2,383 |

| Tokens in the text | 8,000 | 32,000 | 128,000 | 1,000,000 |
|---|---|---|---|---|
| `--kv nvfp4` (default) | 0.02 GB | 0.09 GB | 0.37 GB | 2.9 GB |
| `--kv fp16` | 0.08 GB | 0.33 GB | 1.3 GB | 10.2 GB |

</details>

**Follow-up questions:** only the new part is read, because `pes` saves the conversation. This includes the last answer, because the thoughts before it are left out of the conversation.

## Pictures

- The file for pictures, `vision.bin`, has 1.7 GB.
- A picture becomes up to 1,024 tokens, with `"detail": "low"` up to 256.
