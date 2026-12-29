# NemoChonk-Nano

[NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) is Mistral 5 Nano. It has 95 billion weights. With `pes` it runs in 8 to 17 GB of memory. How to install `pes` is in the [README](README.md#install).

## What you need

- **Tested:** MacBook Pro M5 Max with 48 GB, with 8 to 17 GB for the model
- **Yes:** other Macs with an Apple chip, also the M1. With 16 or 18 GB, the model gets 8 to 11 GB, with 24 GB or more 8 to 17 GB. The chip and the RAM are enough, but it was not tried there. **It has not run on a Mac with 16 GB yet.**
- **Not supported:** Macs with 8 GB, because the model needs at least 8 GB for itself, and Intel Macs
- **Free space on the SSD:** 55 GB. The download has 54 GB.
- **License:** the model has a [license](https://huggingface.co/mikelou/NemoChonk-Nano-95B-A7B-Preview-HiRound/blob/main/LICENSE.md) of its own. `pes pull` asks you to accept it first.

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

Tool calls follow the format of its tokenizer, but were not tried with the running model yet.

## What speed to expect

MacBook Pro M5 Max with 48 GB, macOS 26.5, where `pes` was limited to that much memory:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/mistral5_dark.png">
  <img src="docs/mistral5.png" alt="Tokens per second against the share of next tokens that are the same as in the original model. With 8, 10, 11 and 17 GB, pes writes 82.7, 91.5, 97.8 and 98.6 tokens per second near 90%.">
</picture>

Further up is faster, further right is closer to the original model. The points of the chart are different settings of `--quality`.

| Memory for the model | 8 GB | 10 GB | 11 GB | 17 GB |
|---|---|---|---|---|
| Tokens per second | **82.7** | **91.5** | **97.8** | **98.6** |
| Same next token as the original model | **90.7%** | **90.2%** | **90.0%** | **90.1%** |
| Seconds to read 1,000 tokens | 1.6 | 1.8 | 1.6 | 0.9 |
| GB really used | 7.9 | 9.9 | 10.9 | 16.9 |

The SSD of this Mac reads 13 GB/s, several times faster than in most Macs. With a slower SSD, `pes` is slower and more memory helps more.

Speed is measured on **mostly text**: six questions about text and two about code. A lower `--quality` is faster: with `--quality 88` and 8 GB, `pes` writes 94.1 tokens per second (88.4% the same). How it was measured is in [Measurements](docs/MEASUREMENTS.md#nemochonk-nano).

## Long texts

The KV cache is what the model remembers of the text. It grows with the text and takes its room from the experts, so `pes` stays within `--ram`. Without `--context`, a text can be as long as this memory allows, up to 1,048,576 tokens.

| Tokens in the text | 8,000 | 32,000 | 128,000 | 1,000,000 |
|---|---|---|---|---|
| `--kv nvfp4` (default) | 0.02 GB | 0.09 GB | 0.37 GB | 2.9 GB |
| `--kv fp16` | 0.08 GB | 0.33 GB | 1.3 GB | 10.2 GB |

With 8 GB, a text can have up to 704,512 tokens, with 10 GB or more 1,048,576. The speed with long texts is not measured yet.

**Follow-up questions:** only the new part is read, because `pes` saves the conversation. With thinking on, this includes the last answer, because the thoughts before it are left out of the conversation.

## Pictures

- The file for pictures, `vision.bin`, has 1.7 GB.
- A picture becomes up to 1,024 tokens, with `"detail": "low"` up to 256.
