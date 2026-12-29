# pes

Runs models on a Mac that are larger than its memory. It answers at a local address that works like the OpenAI API.

| Model | Weights | Memory for the model | Files |
|---|---|---|---|
| Qwen4-35B-A3B | 35 billion | 4 to 8 GB | [37 GB](https://huggingface.co/mikelou/Qwen4-35B-A3B-HiRound) |
| Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) | 95 billion | 8 to 17 GB | [54 GB](https://huggingface.co/mikelou/NemoChonk-Nano-95B-A7B-Preview-HiRound) |

The models do not fit into that memory. `pes` keeps the most useful parts of its experts in memory, reads others from the SSD when that is worth the time, and leaves out what hardly matters.

## Results for Qwen4

Mac mini M4 with 16 GB, macOS 15.3.1, its own SSD (about 2 GB/s):

![Five charts for 4 to 8 GB: tokens per second against the share of next tokens that are the same as in the original model. Near 90%, pes writes 24.2, 36.4, 42.0, 47.2 and 50.1 tokens per second. With 6, 7 and 8 GB, Strata 0.2.44 writes 7.9, 10.2 and 11.8, llama.cpp 6.6, 7.5 and 8.5. oMLX writes 8.1, 8.8 and 10.0 at 86.4%.](docs/results.png)

Further up is faster, further right is closer to the original model. Every point of `pes` is one setting. With 4 and 5 GB, only `pes` was tested.

Speed is measured on **mostly text**: six questions about text and two about code, with answers of 256 tokens. The dashed lines are the two code questions alone. There `pes` is 18 to 29% faster than on text.

All programs guess tokens ahead (MTP) and ran unchanged on the same Mac. Same next token: four web texts of 1,024 tokens in the chart. Strata and llama.cpp used the GSQ-RCO file Q3_K_XL, oMLX its own file oQ3e-mtp.

PLE table (the n-gram table on the SSD): `pes` was measured with the original one in BF16, the others with a smaller one. The download comes with the 4.5 bpw one for `pes`. With it and 6 GB, 90.2% of the next tokens are the same on the 16 texts (BF16: 90.3%), and the speed stays the same.

<details>
<summary>The numbers as a table</summary>

| Memory for the model | 4 GB | 5 GB | 6 GB | 7 GB | 8 GB |
|---|---|---|---|---|---|
| *Tokens per second* | | | | | |
| **pes** | **24.2** | **36.4** | **42.0** | **47.2** | **50.1** |
| **pes**, on code only | 28.8 | 42.2 | 48.4 | 55.0 | 59.0 |
| [Strata](https://github.com/Niko1221/Strata) 0.2.44 | – | – | 7.9 | 10.2 | 11.8 |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) b13759 | – | – | 6.6 | 7.5 | 8.5 |
| [oMLX](https://github.com/jundot/omlx) 0.8.9 | – | – | 8.1 | 8.8 | 10.0 |
| *Same next token as the original model* | | | | | |
| **pes** | **89.9%** | **90.2%** | **90.3%** | **90.4%** | **90.4%** |
| Strata 0.2.44 | – | – | 89.8% | 89.8% | 89.8% |
| llama.cpp b13759 (4 texts) | – | – | 89.6% | 89.6% | 89.6% |
| oMLX 0.8.9 (4 texts) | – | – | 86.4% | 86.4% | 86.4% |
| *GB really used* | | | | | |
| **pes** | 3.7 | 4.7 | 5.7 | 6.7 | 7.7 |
| Strata 0.2.44 | – | – | 6.0 | 7.0 | 8.1 |
| llama.cpp b13759 | – | – | 6.4 | 7.1 | 8.8 |
| oMLX 0.8.9 | – | – | 6.1 | 7.1 | 8.1 |

With 6 to 8 GB, the agreement of `pes` and Strata is from 16 texts, all other values are from four. "–" was not tested. macOS kept another 4 to 5.5 GB of oMLX's files in free RAM, which is not counted.

</details>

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

MacBook Pro M5 Max with 48 GB, macOS 26.5, where `pes` was limited to that much memory.

### High Power

![High Power: tokens per second against the share of next tokens that are the same as in the original model. With 8, 10, 11 and 17 GB, pes writes 82.7, 91.5, 97.8 and 98.6 tokens per second near 90%.](docs/mistral5.png)

| Memory for the model | 8 GB | 10 GB | 11 GB | 17 GB |
|---|---|---|---|---|
| Tokens per second | **82.7** | **91.5** | **97.8** | **98.6** |
| Same next token as the original model | **90.7%** | **90.2%** | **90.0%** | **90.1%** |
| Seconds to read 1,000 tokens | 1.6 | 1.8 | 1.6 | 0.9 |
| GB really used | 7.9 | 9.9 | 10.9 | 16.9 |

### Low Power Mode

**This chart is for Low Power Mode.** It shows what you still get when you save battery:

![Low Power Mode: tokens per second against the share of next tokens that are the same as in the original model. With 8, 10, 11 and 17 GB, pes writes 46.7, 49.2, 51.7 and 55.6 tokens per second near 90%.](docs/mistral5_low_power.png)

| Memory for the model | 8 GB | 10 GB | 11 GB | 17 GB |
|---|---|---|---|---|
| Tokens per second | **46.7** | **49.2** | **51.7** | **55.6** |
| Same next token as the original model | **90.2%** | **90.3%** | **90.0%** | **90.3%** |
| Seconds to read 1,000 tokens | 2.6 | 2.6 | 2.5 | 2.3 |
| GB really used | 7.9 | 9.9 | 10.9 | 16.9 |

Low Power Mode was measured a few hours earlier, while other programs used about two processor cores, so it may be slightly faster than shown.

### How it was measured

The SSD of this Mac reads 13 GB/s, several times faster than in most Macs. With a slower SSD, `pes` is slower and more memory helps more. **It has not run on a Mac with 16 GB yet.**

The speeds for High Power are the average of two runs, which differed by up to 9%. Low Power Mode was measured once.

Speed is measured on **mostly text**: six questions about text and two about code, with answers of 256 tokens. `pes` guesses tokens ahead with the draft model DFlash2. Same next token: eight web texts of 1,024 tokens. The points of the charts are different settings of `--quality`. With `--quality 88` and 8 GB, High Power writes 94.1 tokens per second (88.4% the same).

## What you need

- A Mac with an M2 or newer, or a MacBook Neo. Tested on an M4 Mac mini with 16 GB (Qwen4) and an M5 Max MacBook Pro (Mistral).
- Free space on the SSD: 40 GB for Qwen4 (80 GB with both PLE tables), 55 GB for Mistral
- Python 3.9 or newer and the Command Line Tools of Xcode (`xcode-select --install`)

For Qwen4:

| Mac | 8 GB of RAM | 16 or 18 GB | 24 GB or more |
|---|---|---|---|
| **M4 or newer** (MacBook Air, MacBook Pro, iMac, Mac mini, Mac Studio) | / | **Yes:** 6/7/8&nbsp;GB | **Yes:** 6/7/8&nbsp;GB |
| **M2 or M3** (the same Macs and the Mac Pro) | **Yes:** 4/5&nbsp;GB | **Yes:** 6/7/8&nbsp;GB | **Yes:** 6/7/8&nbsp;GB |
| **MacBook Neo** (A18 Pro) | **Yes:** 4/5&nbsp;GB | / | / |
| **M1** (all versions) | No | No | No |
| **Intel** | No | No | No |

"/" means that this Mac is not sold with this much RAM. 4 to 8 GB is the memory for the model, which you set with `--ram`. A quarter of the RAM always stays free for macOS and other programs.

All sizes were measured on the Mac mini M4 with 16 GB, where `pes` was limited to that much memory. The other entries follow from the chip and the RAM. A MacBook Neo has fewer cores than the Mac mini, so it will be slower. The M1 and Intel Macs lack an instruction (I8MM) that `pes` needs.

## Install

```bash
git clone https://github.com/mikelou1/pes && cd pes
```

```bash
python3 -m pip install -U huggingface_hub
```

The model in the format of `pes` (37 GB). The same files serve every memory size:

```bash
hf download mikelou/Qwen4-35B-A3B-HiRound --local-dir models/Qwen4-35B-A3B-HiRound
```

Or Mistral 5 Nano (54 GB). Read its [license](https://huggingface.co/mikelou/NemoChonk-Nano-95B-A7B-Preview-HiRound/blob/main/LICENSE.md) first, it is not a standard one:

```bash
hf download mikelou/NemoChonk-Nano-95B-A7B-Preview-HiRound --local-dir models/NemoChonk-Nano-95B-A7B-Preview-HiRound
```

**Optional for Qwen4: the PLE table in BF16.** The model above already has a PLE table in 4.5 bpw. If you want the original one, `pes` can read it straight from the first 11 files of the original model (42 GB). Keep the two folders next to each other and start `pes` with `--ple BF16`:

```bash
hf download Qwen/Qwen4-35B-A3B --include "model-0000[1-9]-of-00033.safetensors" "model-0001[01]-of-00033.safetensors" --local-dir models/Qwen4-35B-A3B
```

To get only the BF16 one, add `--exclude "ple-4.5bpw.*"` to the first download. Then `pes` uses it without the option.

## Run

```bash
./pes serve models/Qwen4-35B-A3B-HiRound --ram 6GB
```

The first start compiles the program, which takes under a minute. Then the model answers at **http://127.0.0.1:8000/v1**. Any program that can use an OpenAI address works with it. No key is needed.

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d '{"messages": [{"role": "user", "content": "Why does it rain?"}]}'
```

Only the same computer can reach the address, unless you change `--host`.

| Option | Meaning | Default |
|---|---|---|
| `--ram 6GB` | memory for everything together | what is free now, minus a reserve |
| `--context 8k` | longest text in tokens | 8k |
| `--quality 90` | percent of next tokens that should be the same as in the original, from about 80 to 92; lower is faster | 90 |
| `--think off` | thinking before the answer: `off`, `low`, `high` or `xhigh` | off |
| `--port 8000`, `--host 127.0.0.1` | the address | |
| `--ple 4.5bpw` | which PLE table to use: `4.5bpw` or `BF16` | 4.5bpw if it is there |
| `--cores 8` | processor cores to use | all but 2 |
| `--no-gpu` | read prompts without the GPU, which frees 0.37 GB for the experts | |
| `--dry-run` | only show what would go into memory | |

`--quality` can be any number. These are the speeds to expect on the Mac mini. Between two measured settings they are calculated as a straight line:

| Tokens per second | 6 GB | 7 GB | 8 GB |
|---|---|---|---|
| `--quality 91` | 31 | 40 | 46 |
| `--quality 90` | **42** | **47** | **50** |
| `--quality 89` | 46 | 54 | 54 |
| `--quality 88` | 51 | 57 | 55 |
| `--quality 85` | 56 | 59 | 58 |
| `--quality 80` | 63 | 63 | 62 |

Below about 88 the answers get worse much faster than the speed grows.

A quarter of the memory always stays free. If you ask for more, `pes` refuses. Close large programs first, because a Mac that has to swap becomes slow.

**Not supported yet:** tools, several answers at once.

**Mistral 5 Nano** works the same way:

```bash
./pes serve models/NemoChonk-Nano-95B-A7B-Preview-HiRound --ram 11GB
```

It always thinks before it answers. `--think` can be `low` (default), `high` or `max`. `--quality` goes from about 85 to 93. `--no-draft` runs it without the draft model. `--ple`, `--cores` and `--no-gpu` are only for Qwen4, because Mistral has no PLE table and calculates everything on the GPU.

## Pictures (optional)

Pictures need one more file, `vision.bin` (0.46 GB for Qwen4, 1.7 GB for Mistral), in the model folder. It is part of the download. Without it everything else works the same. If you only want text, add `--exclude vision.bin` to the first download.

Send a picture the way the OpenAI API does, as base64 data in the message:

```bash
echo '{"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,'$(base64 -i picture.png)'"}}, {"type": "text", "text": "What does this show?"}]}]}' | curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d @-
```

- PNG, JPEG, WebP, HEIC and GIF (first image) work. Addresses on the web are refused, so `pes` never loads anything from there.
- A picture becomes up to 1,024 tokens. Add `"detail": "low"` next to `"url"` for up to 256 (faster) or `"detail": "high"` for up to 1,792 (small print, only Qwen4). They count towards `--context`.
- The file is read only when a message has a new picture, layer by layer, and does not stay in memory. Text is read and written exactly as without it.
- Pictures need the GPU, so they do not work with `--no-gpu`.
- On the Mac mini M4 with 6 GB, Qwen4 starts to answer after 1.5 to 2 seconds for a small picture and after 7 to 8 seconds for a photo (about 1,000 tokens). At most 5.8 GB are in use.
- In 12 answers of Qwen4 to pictures, 93.4% of the 1,633 tokens are what the original model would have picked too.

## Measure it yourself

```bash
./pes bench models/Qwen4-35B-A3B-HiRound --ram 6GB --texts 16
```

This measures the speed and the agreement with the original model on 16 web texts. The speed on these texts is a little different from the table: about 29, 37 and 45 tokens per second with 6, 7 and 8 GB on the Mac mini. Close other programs while it runs.

## How it works

This is for Qwen4. What is different for Mistral is in [docs/MISTRAL5.md](docs/MISTRAL5.md).

1. **Cut.** HiRound (hierarchical rounding) stores every expert in four parts, and each part splits the sizes of the one before into finer ones. The first alone is rough (2.125 bits per weight), and each further part makes it more exact, up to 5.125.
2. **Keep.** The memory holds the parts that avoid the most error per megabyte.
3. **First look.** A token uses what is in memory and never waits for the SSD.
4. **Second look.** If the missing parts matter for this token, they are read and the token is corrected before it is sent.

More in [docs/DESIGN.md](docs/DESIGN.md), also how to add another model, processor or graphics card.

## License and credits

The program is under the MIT license, see [LICENSE](LICENSE).

- The model is [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) by the Qwen team (Apache 2.0).
- [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) by Mistral and its draft model [DFlash2](https://huggingface.co/tlwu/NemoChonk-Nano-95B-A7B-DFlash2) by tlwu are under the Mistral 5 Ecosystem Open-Weight License.
- HiRound builds on [SignRound](https://arxiv.org/abs/2309.05516), which learns how to round every weight.
- The test texts come from [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) (ODC-BY).
