# pes

Runs models on a Mac that are larger than its memory. It answers at a local address that works like the OpenAI API.

- [Supported models and computers](#supported-models-and-computers)
- [What you need](#what-you-need)
- [Install](#install)
- [Run](#run)
- [OpenCode and other programs](#opencode-and-other-programs)
- [Long texts](#long-texts)
- [Pictures (optional)](#pictures-optional)
- [Measure it yourself](#measure-it-yourself)
- [How it works](#how-it-works)
- [Results for Qwen4](#results-for-qwen4)
- [Results for Mistral 5 Nano](#results-for-mistral-5-nano)
- [License and credits](#license-and-credits)

## Supported models and computers

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/macs_dark.png">
  <img src="docs/macs.png" alt="Which Mac runs which model, by the RAM of the Mac. Qwen4-35B-A3B. M4 or newer: 8 GB not sold, 16 or 18 GB tested with 4 to 8 GB for the model, 24 GB or more yes with 4 to 8 GB for the model. M2 or M3: 8 GB borderline with 4 or 5 GB for the model, 16 or 18 GB yes with 4 to 8 GB for the model, 24 GB or more yes with 4 to 8 GB for the model. MacBook Neo: 8 GB borderline with 4 or 5 GB for the model, 16 or 18 GB not sold, 24 GB or more not sold. M1: 8 GB not supported, 16 or 18 GB not supported, 24 GB or more not supported. Intel: 8 GB not supported, 16 or 18 GB not supported, 24 GB or more not supported. Mistral 5 Nano. M4 or newer: 8 GB not sold, 16 or 18 GB yes with 8 to 11 GB for the model, 24 GB or more tested with 8 to 17 GB for the model. M2 or M3: 8 GB not supported, 16 or 18 GB yes with 8 to 11 GB for the model, 24 GB or more yes with 8 to 17 GB for the model. MacBook Neo: 8 GB not supported, 16 or 18 GB not sold, 24 GB or more not sold. M1: 8 GB not supported, 16 or 18 GB yes with 8 to 11 GB for the model, 24 GB or more yes with 8 to 17 GB for the model. Intel: 8 GB not supported, 16 or 18 GB not supported, 24 GB or more not supported.">
</picture>

The sizes are the memory for the model, which you set with `--ram`. "/" means that this Mac is not sold with this much RAM. "Tested" means that we ran it on such a Mac, see the results for [Qwen4](#results-for-qwen4) and [Mistral](#results-for-mistral-5-nano). "Yes" means that the chip and the RAM are enough, but it was not tried there. "Borderline" means that it fits, but leaves less than 5 GB for macOS and everything else, so close other programs first.

Not supported: Qwen4 needs an instruction that the M1 lacks (I8MM), Intel Macs have no Apple chip, and Mistral needs at least 8 GB for itself, which a Mac with 8 GB does not have free.

DeepSeek-V4.1-Flash on a PC with an NVIDIA card is planned. Its [files and results](https://huggingface.co/mikelou/DeepSeek-V4.1-Flash-1214-HiRound) are on Hugging Face, the program for it is not in this repository yet.

| Model | Weights | Memory for the model | Files |
|---|---|---|---|
| Qwen4-35B-A3B | 35 billion | 4 to 8 GB | [37 GB](https://huggingface.co/mikelou/Qwen4-35B-A3B-HiRound) |
| Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) | 95 billion | 8 to 17 GB | [54 GB](https://huggingface.co/mikelou/NemoChonk-Nano-95B-A7B-Preview-HiRound) |

The models are larger than the memory they get. `pes` keeps the most useful parts of their experts in memory, reads others from the SSD when that is worth the time, and leaves out what hardly matters.

## What you need

- A Mac with an Apple chip, see [Supported models and computers](#supported-models-and-computers). For Qwen4 it must be an M2 or newer, or a MacBook Neo. Tested on a Mac mini M4 with macOS 15.3.1 (Qwen4) and a MacBook Pro M5 Max with macOS 26.5 (Mistral).
- Free space on the SSD: 40 GB for Qwen4 (80 GB with both PLE tables), 55 GB for Mistral
- Python 3.9 or newer and the Command Line Tools of Xcode (`xcode-select --install`)

A quarter of the RAM always stays free for macOS and other programs. That is why a Mac with 8 GB can give a model up to 5 GB, and one with 16 GB up to 11 GB.

A MacBook Neo has fewer cores than the Mac mini, so it will be slower.

## Install

```bash
git clone https://github.com/mikelou1/pes && cd pes && ./install.sh
```

`install.sh` makes `pes` a command by setting a link to this folder. It needs no `sudo`, and `./install.sh --uninstall` removes the link. Without it, write `./pes` instead of `pes`.

Then get a model:

```bash
pes pull qwen4
```

| Command | Model | Download |
|---|---|---|
| `pes pull qwen4` | Qwen4-35B-A3B | 37 GB |
| `pes pull mistral5` | Mistral 5 Nano. It has a [license](https://huggingface.co/mikelou/NemoChonk-Nano-95B-A7B-Preview-HiRound/blob/main/LICENSE.md) of its own, which you accept first | 54 GB |

The same files serve every memory size. After an interruption, the same command continues where it stopped, and at the end it checks every file. `pes pull` alone lists the models. If Hugging Face is blocked where you are, set `HF_ENDPOINT` to a copy of it.

**Optional for Qwen4: the PLE table in BF16.** The PLE table is the n-gram table of the model, which stays on the SSD. The download above has it in 4.5 bits per weight (bpw). If you want the original one, `pes` can read it straight from the first 11 files of the original model (42 GB). Keep the two folders next to each other and start `pes` with `--ple BF16`:

```bash
python3 -m pip install -U huggingface_hub
```

```bash
hf download Qwen/Qwen4-35B-A3B --include "model-0000[1-9]-of-00033.safetensors" "model-0001[01]-of-00033.safetensors" --local-dir models/Qwen4-35B-A3B
```

## Run

```bash
pes serve qwen4 --ram 6GB
```

Without `--ram`, it takes what is free now, minus a reserve. **`pes serve` alone asks for everything**, and Enter takes the suggestion:

```
Model [qwen4]:
Memory for the model, at most 11.5 GB [8GB, what is free now]:
Longest text in tokens [as long as fits: 702,464]:
KV cache, nvfp4 (small) or fp16 [nvfp4]:
Quality, 80 to 92, lower is faster [90]:
Thinking before the answer, off, low, high or xhigh [xhigh]:
Port [8000]:
```

The first start compiles the program, which takes under a minute. Then the model answers at **http://127.0.0.1:8000/v1**. Any program that can use an OpenAI address works with it. No key is needed.

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d '{"messages": [{"role": "user", "content": "Why does it rain?"}]}'
```

Only the same computer can reach the address, unless you change `--host`.

| Option | Meaning | Default |
|---|---|---|
| `--ram 6GB` | memory for everything together | what is free now, minus a reserve |
| `--context 32k` | longest text in tokens, see [Long texts](#long-texts) | as long as `--ram` allows |
| `--kv nvfp4` | numbers of the KV cache: `nvfp4` (4.5 bpw) or `fp16` (3.6 times larger) | nvfp4 |
| `--quality 90` | percent of next tokens that should be the same as in the original, from about 80 to 92; lower is faster | 90, with 4 GB 86 |
| `--think xhigh` | thinking before the answer: `off`, `low`, `high` or `xhigh`. More thinking gives better answers, but you wait longer | xhigh |
| `--port 8000`, `--host 127.0.0.1` | the address | |
| `--ple 4.5bpw` | which PLE table to use: `4.5bpw` or `BF16` | 4.5bpw if it is there |
| `--cores 8` | processor cores to use | all but 2 |
| `--no-gpu` | read prompts without the GPU, which frees 0.37 GB for the experts | |
| `--dry-run` | only show what would go into memory | |

`--ram` and `--quality` do not conflict: `--ram` says how much memory there is, and `--quality` how much of the SSD is used to make up for the rest. If the quality cannot be reached with this memory, `pes` takes the best it can and says so. If you ask for less than was ever measured, for example 3, it takes the lowest one that was measured (76 to 81%).

These are the speeds to expect on a Mac mini M4 with 16 GB, for answers without thinking. Between two measured settings they are calculated as a straight line. With thinking, the thoughts are written first, so you wait longer for the answer:

| Tokens per second | 4 GB | 5 GB | 6 GB | 7 GB | 8 GB |
|---|---|---|---|---|---|
| `--quality 91` | / | / | 31 | 40 | 46 |
| `--quality 90` | 24 | **37** | **42** | **47** | **50** |
| `--quality 89` | 32 | 42 | 46 | 54 | 54 |
| `--quality 88` | 36 | 48 | 51 | 57 | 55 |
| `--quality 86` | **45** | 53 | 55 | 58 | 58 |
| `--quality 80` | 59 | 65 | 63 | 63 | 62 |

Bold is the default. "/" means that this memory does not reach this quality.

Below about 88 the answers get worse much faster than the speed grows. The exception is 4 GB, where 86 writes almost twice as fast as 90. That is why it is the default there. Between 4 and 5 GB, the default lies in between.

A quarter of the memory always stays free. If you ask for more, `pes` refuses. Close large programs first, because a Mac that has to swap becomes slow.

Several requests at once are answered one after the other.

**Mistral 5 Nano** works the same way:

```bash
pes serve mistral5 --ram 11GB
```

It always thinks before it answers. `--think` can be `low`, `high` or `max` (default). `--quality` goes from about 85 to 93. `--no-draft` runs it without the draft model, which guesses tokens ahead. `--ple`, `--cores` and `--no-gpu` are only for Qwen4, because Mistral has no PLE table and calculates everything on the GPU.

## OpenCode and other programs

Start `pes serve`, then OpenCode. The model is in its list without any setting, because `pes` also answers at the address where OpenCode looks for LM Studio (port 1234, if it is free). It learns from there how long a text can be, and that tools and pictures work.

For every other program that can use an OpenAI address, enter `http://127.0.0.1:8000/v1` and any key. Tool calls work in the format of the OpenAI API.

**Conversations are saved while `pes` runs.** It stores their state on the SSD, at the end of the instructions and after the last questions, so it reads only what is new. This also holds when you go back to an earlier conversation, or when the program asks something short in between, such as a title. It needs no memory, takes at most 8 GB on the SSD (or a tenth of the free space, if that is less), and everything is gone when `pes` stops. `PES_KEEP_GB=2` sets another limit, and 0 turns it off.

Measured with OpenCode 2.6.3 and Qwen4 with 6 GB on the Mac mini, for one small task with a file:

| | First action | Whole answer |
|---|---|---|
| First session, reads 6,470 tokens of instructions | 23.2 s | 27.2 s |
| New session in the same folder | 1.7 s | 4.7 s |
| New session in another folder | 12.8 s | 17.4 s |

Tool calls of Mistral 5 Nano follow the format of its tokenizer, but were not tried with the running model yet.

## Long texts

The KV cache is what the model remembers of the text. It grows with the text and takes its room from the experts, so `pes` stays within `--ram`. Without `--context`, a text can be as long as this memory allows, up to 1,048,576 tokens.

| Tokens in the text | 8,000 | 32,000 | 128,000 | 1,000,000 |
|---|---|---|---|---|
| Qwen4, `--kv nvfp4` (default) | 0.05 GB | 0.22 GB | 0.87 GB | 6.8 GB |
| Qwen4, `--kv fp16` | 0.20 GB | 0.79 GB | 3.1 GB | 24.6 GB |
| Mistral 5 Nano, `--kv nvfp4` (default) | 0.02 GB | 0.09 GB | 0.37 GB | 2.9 GB |
| Mistral 5 Nano, `--kv fp16` | 0.08 GB | 0.33 GB | 1.3 GB | 10.2 GB |

Qwen4 on the Mac mini:

| Memory for the model | 4 GB | 5 GB | 6 GB | 7 GB | 8 GB |
|---|---|---|---|---|---|
| Longest text in tokens | 110,592 | 259,072 | 406,528 | 555,008 | 702,464 |
| *Tokens per second, answer after ...* | | | | | |
| a short question | **44.5** | **36.9** | **42.6** | **49.4** | **51.6** |
| 8,000 tokens | **38.9** | **30.9** | **35.3** | **40.2** | **42.5** |
| 32,000 tokens | **33.0** | **28.4** | **32.9** | **36.1** | **39.4** |
| 128,000 tokens | / | **19.4** | **25.8** | **27.7** | **29.9** |
| *Tokens read per second* | | | | | |
| 8,000 tokens | 321 | 322 | 328 | 325 | 329 |
| 32,000 tokens | 307 | 305 | 309 | 306 | 310 |
| 128,000 tokens | / | 271 | 275 | 273 | 277 |

**These speeds are for the default quality: 90%, and about 86% with 4 GB.** A lower `--quality` is faster. With 6 GB and a short question, `pes` writes 51 tokens per second at 88% and 42 at 90%. With long texts, only the default was measured.

Measured on the Mac mini M4 at the default quality, without thinking. For every length a new conversation starts with the text, then come the eight questions, with answers of 256 tokens. These are runs of their own, so the first line differs a little from the results. Reading 8,000 tokens takes about 25 seconds, 128,000 about 8 minutes. 128,000 tokens do not fit into 4 GB. With 106,000 it writes 24.1 tokens per second. The 4.5 bpw PLE table in these runs was rounded by Unsloth, not by us. It has the same size and format.

The speed with long texts is not measured yet for Mistral. With 8 GB, a text can have up to 704,512 tokens, with 10 GB or more 1,048,576.

**Follow-up questions:** only the new part is read, see [OpenCode and other programs](#opencode-and-other-programs). With thinking on, this includes the last answer, because the thoughts before it are left out of the conversation.

**Quality:** with the cache in NVFP4 and the PLE table in 4.5 bpw (both are the default), `--quality 90` and 4 to 8 GB, 89.1 to 90.6% of the next tokens are the same as in the original model, 90.0% on average (four web texts of 1,024 tokens). The [results for Qwen4](#results-for-qwen4) had an fp16 cache and the original PLE table. With those it is 90.4% on the same texts. At the default of 4 GB it is 85.8% with both. The speed on short texts is the same: 41.6 tokens per second with NVFP4 and 41.8 with fp16 (6 GB).

## Pictures (optional)

Pictures need one more file, `vision.bin` (0.46 GB for Qwen4, 1.7 GB for Mistral), in the model folder. It is part of the download. Without it everything else works the same, so you can delete it if you only want text.

Send a picture the way the OpenAI API does, as base64 data in the message:

```bash
echo '{"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,'$(base64 -i picture.png)'"}}, {"type": "text", "text": "What does this show?"}]}]}' | curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d @-
```

- PNG, JPEG, WebP, HEIC and GIF (first image) work. Addresses on the web are refused, so `pes` never loads anything from there.
- A picture becomes up to 1,024 tokens. Add `"detail": "low"` next to `"url"` for up to 256 (faster) or `"detail": "high"` for up to 1,792 (small print, only Qwen4). They count towards `--context`.
- The file is read only when a message has a new picture, layer by layer, and does not stay in memory. Text is read and written exactly as without it.
- Pictures need the GPU, so they do not work with `--no-gpu`.
- On the Mac mini M4 with 6 GB, Qwen4 starts to answer after 1.5 to 2 seconds for a small picture and after 7 to 8 seconds for a photo (about 1,000 tokens). At most 5.9 GB are in use.
- In 12 answers of Qwen4 to pictures, 93.4% of the 1,633 tokens are what the original model would have picked too.

## Measure it yourself

```bash
pes bench qwen4 --ram 6GB --texts 16
```

This measures the speed and the agreement with the original model on 16 web texts. The speed on these texts is a little different from the [results](#results-for-qwen4): about 29, 37 and 45 tokens per second with 6, 7 and 8 GB on the Mac mini. Close other programs while it runs.

## How it works

This is for Qwen4. What is different for Mistral is in [docs/MISTRAL5.md](docs/MISTRAL5.md).

1. **Cut.** HiRound (hierarchical rounding) stores every expert in four parts, and each part splits the sizes of the one before into finer ones. The first alone is rough (2.125 bits per weight), and each further part makes it more exact, up to 5.125.
2. **Keep.** The memory holds the parts that avoid the most error per megabyte.
3. **First look.** A token uses what is in memory and never waits for the SSD.
4. **Second look.** If the missing parts matter for this token, they are read and the token is corrected before it is sent.

More in [docs/DESIGN.md](docs/DESIGN.md), also how to add another model, processor or graphics card.

## Results for Qwen4

Mac mini M4 with 16 GB, macOS 15.3.1, its own SSD (about 2 GB/s):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/results_dark.png">
  <img src="docs/results.png" alt="Five charts for 4 to 8 GB: tokens per second against the share of next tokens that are the same as in the original model, from about 76% to 92%. At the default setting, pes writes 45.9 tokens per second with 4 GB at 85.8%, and 36.4, 42.0, 47.2 and 50.1 with 5 to 8 GB near 90%. With 6, 7 and 8 GB, Strata 0.2.44 writes 7.9, 10.2 and 11.8, llama.cpp 6.6, 7.5 and 8.5. oMLX writes 8.1, 8.8 and 10.0 at 86.4%.">
</picture>

Further up is faster, further right is closer to the original model. Every point of `pes` is one setting of `--quality`, and the large one is the default: 90%, and about 86% with 4 GB (see [What 90% means](#what-90-means)). With 4 and 5 GB, only `pes` was tested.

**Missing experts really come from the SSD.** `pes` switches off the macOS file cache for them, so recently read experts are not kept in RAM outside the limit. We checked it with the counter of macOS, with 6, 7 and 8 GB: all requested data was read from the SSD, and none of the expert file was in the cache.

Speed is measured on **mostly text**: six questions about text and two about code, with answers of 256 tokens. The dashed lines are the two code questions alone. There `pes` is mostly 18 to 31% faster than on text.

All programs guess tokens ahead (MTP) and ran unchanged on the same Mac. Same next token: four web texts of 1,024 tokens in the chart. Strata and llama.cpp used the GSQ-RCO file Q3_K_XL, oMLX its own file oQ3e-mtp.

PLE table (the n-gram table on the SSD): `pes` was measured with the original one in BF16, the others with a smaller one. The download comes with the 4.5 bpw one for `pes`. With it and 6 GB, 90.2% of the next tokens are the same on the 16 texts (BF16: 90.3%), and the speed stays the same. The points below 85% with 4 and 5 GB were measured with the 4.5 bpw table and the KV cache in NVFP4.

<details>
<summary>The numbers as a table</summary>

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

With 6 to 8 GB, the agreement of `pes` and Strata is from 16 texts, all other values are from four. "–" was not tested. macOS kept another 4 to 5.5 GB of oMLX's files in free RAM, which is not counted.

</details>

### What 90% means

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/quants_dark.png">
  <img src="docs/quants.png" alt="What a share of same next tokens means in normal quantization, against the bits per weight of the whole model. Unsloth Dynamic recipe: 71.5% at 2.10 bpw (IQ1_S), 78.8% at 2.59 (IQ2_XXS), 84.8% at 3.32 (IQ2_M), 89.2% at 4.30 (Q3_K_XL), 91.9% at 5.25 (Q4_K_M), 92.0% at 5.50 (Q4_K_XL). llama-quantize: 62.6% at 2.95 bpw (Q2_K), 72.7% at 3.84 (Q3_K_M), 88.2% at 4.86 (Q4_K_M), 91.1% at 5.69 (Q5_K_M). Lines mark pes with 5 to 8 GB at 90% and with 4 GB at 86%.">
</picture>

At 90%, `pes` is as close to the original as a normal quantization with about 4.6 bits per weight, between Q3_K_XL and Q4_K_M of Unsloth. That needs about 20 GB of memory, `pes` 5 to 8 GB. 86% is like about 3.6 bits per weight (16 GB).

The normal files were measured on 128 web texts of 1,024 tokens, `pes` on 4 to 16 of them. The Unsloth files were rebuilt from their recipe with the rounding of llama.cpp, and all files got our importance table, so the original files can differ a little. Unsloth's own numbers come from other texts. The PLE table is not counted.

### Reading a long question

Seconds for about 1,000 tokens on the same Mac mini:

| Memory for the model | 6 GB | 8 GB |
|---|---|---|
| **pes** | 3.5 | 2.9 |
| oMLX 0.8.9 | 9.0 | 8.3 |
| llama.cpp b13759 | 12.7 | 11.4 |
| Strata 0.2.44 | 97.5 | 60.5 |

Strata reads faster on macOS 26, which was not tested. On macOS 15 it takes only eight tokens at a time.

## Results for Mistral 5 Nano

MacBook Pro M5 Max with 48 GB, macOS 26.5, where `pes` was limited to that much memory:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/mistral5_dark.png">
  <img src="docs/mistral5.png" alt="Tokens per second against the share of next tokens that are the same as in the original model. With 8, 10, 11 and 17 GB, pes writes 82.7, 91.5, 97.8 and 98.6 tokens per second near 90%.">
</picture>

| Memory for the model | 8 GB | 10 GB | 11 GB | 17 GB |
|---|---|---|---|---|
| Tokens per second | **82.7** | **91.5** | **97.8** | **98.6** |
| Same next token as the original model | **90.7%** | **90.2%** | **90.0%** | **90.1%** |
| Seconds to read 1,000 tokens | 1.6 | 1.8 | 1.6 | 0.9 |
| GB really used | 7.9 | 9.9 | 10.9 | 16.9 |

### How it was measured

The SSD of this Mac reads 13 GB/s, several times faster than in most Macs. With a slower SSD, `pes` is slower and more memory helps more. **It has not run on a Mac with 16 GB yet.**

The speeds are the average of two runs, which differed by up to 9%.

Speed is measured on **mostly text**: six questions about text and two about code, with answers of 256 tokens. `pes` guesses tokens ahead with the draft model DFlash2. Same next token: eight web texts of 1,024 tokens. The points of the chart are different settings of `--quality`. With `--quality 88` and 8 GB, `pes` writes 94.1 tokens per second (88.4% the same).

## License and credits

The program is under the MIT license, see [LICENSE](LICENSE).

- The model is [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) by the Qwen team (Apache 2.0).
- [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) by Mistral and its draft model [DFlash2](https://huggingface.co/tlwu/NemoChonk-Nano-95B-A7B-DFlash2) by tlwu are under the Mistral 5 Ecosystem Open-Weight License.
- HiRound builds on [SignRound](https://arxiv.org/abs/2309.05516), which learns how to round every weight.
- The test texts come from [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) (ODC-BY).
