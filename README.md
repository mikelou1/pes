# pes

An MoE inference engine for Macs. It runs models that are larger than the memory. It answers at a local address that works like the OpenAI API.

**Installing with an AI agent?** Give it this line. The steps are in [AGENTS.md](AGENTS.md).

```
Install pes on this Mac. Follow AGENTS.md in https://github.com/mikelou1/pes
```

**Supported models:** [Qwen4-35B](Qwen4-35B.md) in 4 to 8 GB of memory, and [NemoChonk-Nano](NemoChonk-Nano.md) (Mistral 5 Nano) in 8 to 17 GB

How much memory to give a model with `--ram`:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/ram_dark.png">
  <img src="docs/ram.png" alt="Which model to use, and how much memory to give it, by the RAM of the Mac. Qwen4-35B with 4 GB on a Mac with 8 GB, 7 GB on 12 GB and 8 GB on 16 GB. NemoChonk-Nano with 11 GB on a Mac with 18 GB, 15 GB on 24 GB, and 17 GB on 32 GB or more. With 256k context: 5.7, 8.5, 9.8, 11.8, 15.8 and 17.8 GB.">
</picture>

The thick line is enough for most uses. For long texts of up to 256k tokens, take the thin line. It is calculated: both models were tried with up to 128,000 tokens. On a Mac with 8 GB, the thin line leaves less than 3 GB for everything else, so close other programs first.

- [Supported models and computers](#supported-models-and-computers)
- [What you need](#what-you-need)
- [Install](#install)
- [Run](#run)
- [OpenCode and other programs](#opencode-and-other-programs)
- [Pictures (optional)](#pictures-optional)
- [Measure it yourself](#measure-it-yourself)
- [Technical details](#technical-details)
- [License and credits](#license-and-credits)

## Supported models and computers

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/macs_dark.png">
  <img src="docs/macs.png" alt="Which Mac runs which model, by the RAM of the Mac. Qwen4-35B-A3B. M4 or newer: 8 GB not sold, 16 or 18 GB tested with 4 to 8 GB for the model, 24 GB or more tested with 4 to 8 GB for the model. M2 or M3: 8 GB borderline with 4 or 5 GB for the model, 16 or 18 GB yes with 4 to 8 GB for the model, 24 GB or more yes with 4 to 8 GB for the model. MacBook Neo: 8 GB borderline with 4 or 5 GB for the model, 16 or 18 GB not sold, 24 GB or more not sold. M1: 8 GB not supported, 16 or 18 GB not supported, 24 GB or more not supported. Intel: 8 GB not supported, 16 or 18 GB not supported, 24 GB or more not supported. Mistral 5 Nano. M4 or newer: 8 GB not sold, 16 or 18 GB yes with 8 to 11 GB for the model, 24 GB or more tested with 8 to 17 GB for the model. M2 or M3: 8 GB not supported, 16 or 18 GB yes with 8 to 11 GB for the model, 24 GB or more yes with 8 to 17 GB for the model. MacBook Neo: 8 GB not supported, 16 or 18 GB not sold, 24 GB or more not sold. M1: 8 GB not supported, 16 or 18 GB yes with 8 to 11 GB for the model, 24 GB or more yes with 8 to 17 GB for the model. Intel: 8 GB not supported, 16 or 18 GB not supported, 24 GB or more not supported.">
</picture>

The sizes are the memory for the model, which you set with `--ram`. "/" means that this Mac is not sold with this much RAM. "Tested" means that we ran it on such a Mac, see the speeds of [Qwen4](Qwen4-35B.md#what-speed-to-expect) and [Mistral](NemoChonk-Nano.md#what-speed-to-expect). "Yes" means that the chip and the RAM are enough, but it was not tried there. "Borderline" means that it fits, but leaves less than 5 GB for macOS and everything else, so close other programs first.

Not supported: Qwen4 needs an instruction that the M1 lacks (I8MM), Intel Macs have no Apple chip, and Mistral needs at least 8 GB for itself, which a Mac with 8 GB does not have free.

Qwen4 was tried on Macs with 16 and 48 GB and NemoChonk-Nano on one with 48 GB, the other sizes follow from the memory they need. The 15 GB for a Mac with 24 GB are not measured, but 11 and 17 GB are. NemoChonk-Nano also fits on a Mac with 16 GB, with 8 to 11 GB for the model. It had only short tests there, on a Mac mini M4 with 8 GB for the model: 18 to 20 tokens per second.

| Model | Name for `pes` | Weights | Memory for the model | Download | Average tokens per second at the default |
|---|---|---|---|---|---|
| [Qwen4-35B-A3B](Qwen4-35B.md) | `qwen4` | 35 billion | 4 to 8 GB | [37 GB](https://huggingface.co/mikelou/Qwen4-35B-A3B-HiRound) | 39.6 to 55.6 (Mac mini M4), 96.9 to 174.4 (MacBook Pro M5 Max) |
| [NemoChonk-Nano-95B-A7B-Preview](NemoChonk-Nano.md) (Mistral 5 Nano) | `mistral5` | 95 billion | 8 to 17 GB | [54 GB](https://huggingface.co/mikelou/NemoChonk-Nano-95B-A7B-Preview-HiRound) | 89.5 to 130.4 (MacBook Pro M5 Max) |

**The speeds are averages over whole answers, not peak speeds.**

The models are larger than the memory they get. `pes` keeps the most useful parts of their experts in memory, reads others from the SSD when that is worth the time, and leaves out what hardly matters. At the default setting, about 90% of the next tokens are the same as in the original model (Qwen4 with 4 GB: 85%).

### What 90% means

This is how close normal quantization gets to the original model, where every weight stays in memory:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/quants_both_dark.png">
  <img src="docs/quants_both.png" alt="Same next token as the original model, against the bits per weight. Qwen4-35B, whole model: Unsloth Dynamic recipe: 71.5% at 2.10 bpw (IQ1_S), 78.8% at 2.59 (IQ2_XXS), 84.8% at 3.32 (IQ2_M), 89.2% at 4.30 (Q3_K_XL), 91.9% at 5.25 (Q4_K_M), 92.0% at 5.50 (Q4_K_XL). llama-quantize: 62.6% at 2.95 bpw (Q2_K), 72.7% at 3.84 (Q3_K_M), 88.2% at 4.86 (Q4_K_M), 91.1% at 5.69 (Q5_K_M). Lines mark pes with 5 to 8 GB at 89 to 90% and with 4 GB at 85%. NemoChonk-Nano, experts: 81.5% with every expert in 2.25 bpw, 88.2% in 3.25 bpw and 96.4% in 4.25 bpw. A line marks pes at 90%.">
</picture>

So 90% is about as close as a Q3 or Q4 file. For Qwen4 such a file needs about 20 GB of memory, `pes` 5 to 8 GB. A lower `--quality` is faster. The charts of the speed are on the pages of [Qwen4](Qwen4-35B.md#what-speed-to-expect) and [NemoChonk-Nano](NemoChonk-Nano.md#what-speed-to-expect).

DeepSeek-V4.1-Flash on a PC with an NVIDIA card is planned. Its [files and results](https://huggingface.co/mikelou/DeepSeek-V4.1-Flash-1214-HiRound) are on Hugging Face, the program for it is not in this repository yet.

## What you need

- A Mac with an Apple chip. For Qwen4 it must be an M2 or newer, or a MacBook Neo.
- Free space on the SSD: 50 GB for Qwen4, 65 GB for Mistral (10 GB of it stay free after the download)
- Python 3.9 or newer and Apple's Command Line Tools. If they are missing, `install.sh` opens Apple's window that installs them.

A quarter of the RAM always stays free for macOS and other programs, and macOS lets the GPU use about two thirds of it. That is why a Mac with 8 GB can give a model up to 5.7 GB, and one with 16 GB up to 11.4 GB. If you ask for more, `pes` refuses.

## Install

```bash
git clone https://github.com/mikelou1/pes && cd pes && ./install.sh
```

`install.sh` makes `pes` a command by setting a link to this folder. It needs no `sudo`, and `./install.sh --uninstall` removes the link. Without it, write `./pes` instead of `pes`.

**Updates:** When a newer version is out, `pes serve` says so and shows the command that updates your copy. For this it asks GitHub for the newest version number, at most once a day. The request says nothing about you, your Mac or the model, and `PES_UPDATE_CHECK=0` turns it off. A copy without the file `app/version.txt` is too old to tell you, so run `git pull` in its folder once.

Then get a model:

```bash
pes pull qwen4
```

The same files serve every memory size. After an interruption, the same command continues where it stopped, and at the end it checks every file. `pes pull` alone shows what can be downloaded. Mistral has a [license](https://huggingface.co/mikelou/NemoChonk-Nano-95B-A7B-Preview-HiRound/blob/main/LICENSE.md) of its own, which you accept first. If Hugging Face is blocked where you are, set `HF_ENDPOINT` to a copy of it.

**Where the models are:** in `~/.pes/models`, wherever the program is. For another drive, set `PES_MODELS` to a folder there, for the download and for every start. `pes list` shows what is on your Mac:

```
qwen4     ready     36.7GB  /Users/you/.pes/models/Qwen4-35B-A3B-HiRound
mistral5  missing        -  -
```

`partly` means that a download is not complete, and `running` that `pes serve` uses the model right now. Models that an older version saved in the `models` folder of the program are still used. After an update of `pes`, run `pes pull` for your model again: it checks the files and downloads only those that have changed.

## Run

**To chat right here in the terminal, or to let the model work in a folder:**

```bash
pes chat
pes code
```

`pes chat` cannot run anything on your Mac. `pes code` can run commands in the folder where you start it, and asks before each one. Tab switches between the two. Ctrl+A selects what you have typed (Terminal keeps Cmd+A for itself). Both use the model that is running. If none is, they show the settings below, load one, and end it together with the chat.

Drop an image on the window to send it, or press Ctrl+V for one in the clipboard. It shows as `[Image #1]` in your message. Of any other file you drop, `pes code` gets the path. It can also open image files itself.

A command is stopped after 1 minute. To allow more, start with `pes code --timeout 5m`, or change it in the menu (Ctrl+P). The model can also ask for up to 10 minutes for one command, or run a server or a long job in the background: it goes on with its work, and you see what is still running. When the job ends, the model gets the result and goes on. Closing the chat ends everything it still runs.

When a chat gets too long for the context, the model writes a summary of it and goes on with that. The menu (Ctrl+P) opens earlier chats again.

**For other programs:**

```bash
pes serve qwen4
```

**This first shows all settings** and what they mean for the memory:

```
  pes 8.7   Apple M4, 16 GB
> Model       < Qwen4-35B-A3B >      ready
  Memory      < 6 GB >               0.8x as fast as 8 GB, at most 11.4 GB
  Pictures    < on >                 no extra memory
  Context     < 128k tokens >        0.9 GB, 0.44 GB per 64k more
  KV cache    < nvfp4 >              fp16 needs 3.6 times as much
  Quality     < 90% >                86%: about 1.35x as fast, 91%: 0.7x
  Effort      < starts at xhigh >    changing it rereads the chat (slow)
  LM Studio   < yes >                OpenCode can find it by itself
  Port        < 8000 >               http://127.0.0.1:8000/v1

  [||||||||||||||||||||||||||              :         ] 6.0 / 11.4 GB   : now
  Core and program 2.5   Experts 2.6   KV cache 0.9   (context full)

  up/down row   left/right change   or type a value   Enter start   Esc quit
```

Enter starts it. The arrow keys stop where a setting is not possible, and it says why. The `:` marks how much memory can be used right now. A red note is a disadvantage of what you chose, for example a port that another program uses.

The Memory row compares the speed with that of more memory, and the Quality row with the default quality for this memory: green is faster, yellow is slower. If a high quality is slow because the memory is small, a red note says so. The numbers come from measured speeds after short questions: Qwen4 on a Mac mini M4, NemoChonk-Nano on a MacBook Pro M5 Max. Other Macs differ. For settings that were not measured, it says "more than", "less than" or "up to".

With an option it starts at once, for example `pes serve qwen4 --ram 6GB`. After the settings, `pes` prints this line with your values for the next time.

**While it runs, the last lines show what goes on**, and a line for every answer stays above them. Here with NemoChonk-Nano on a MacBook Pro M5 Max:

```
  NemoChonk-Nano-95B-A7B-Preview   http://127.0.0.1:8000/v1   reading
  Memory    [#############||||||||||||||||||||||||=] 12.9 / 13.0 GB (peak 12.9)
            # Core and program 4.3   | Experts 8.5   = KV cache 0.1
  Context   [=                                     ] 28,431 / 1,048,576 tokens
  Writing   99 tokens/s (peak 100)        Reading   2,218 tokens/s (peak 2,218)
  Drafting  63% accepted, 1.9 per step    8,192 / 19,036 tokens (43%, 5 s left)
  From SSD  28 MB per token (normal 35)   Load      CPU 11%, GPU 95%
  Cache     25% of the prompt tokens were known (last 33%)
  Saved     1 of 16 chats, 0.07 of 8.0 GB on the SSD
```

The speeds are those of the last seconds of reading and writing, so pauses do not count. The peak is the highest one since the start. Below the reading speed you see how much of the new text is read. "Drafting" (with Qwen4 "MTP") is the part that guesses the next tokens, and "Cache" is how much of your questions `pes` still knew from before, so it did not read it again. "Load" is how much of all processor cores and of the GPU `pes` itself uses. Qwen4 leaves some cores free for other programs, so its CPU load does not reach 100%. `/stats` has the same numbers for other programs.

The first start compiles the program, which takes under a minute. While the model loads, a bar shows how much of it is in memory and how long it still takes. Then the model answers at **http://127.0.0.1:8000/v1**. Any program that can use an OpenAI address works with it. No key is needed.

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d '{"messages": [{"role": "user", "content": "Why does it rain?"}]}'
```

Only the same computer can reach the address, unless you change `--host`. Several requests at once are answered one after the other.

These options work for every model. For the values of `--quality` and `--think` and a few more options, see [Qwen4-35B](Qwen4-35B.md#start-it) or [NemoChonk-Nano](NemoChonk-Nano.md#start-it).

| Option | Meaning | Default |
|---|---|---|
| `--ram 6GB` | memory for everything together, `pes` itself included | what is free now, minus a reserve |
| `--context 32k` | longest text in tokens | as long as `--ram` allows |
| `--kv nvfp4` | numbers of the KV cache: `nvfp4` (4.5 bpw) or `fp16` (3.6 times larger) | nvfp4 |
| `--quality 90` | percent of next tokens that should be the same as in the original; lower is faster | 90, for Qwen4 with 4 GB 86 |
| `--think high` | how long it thinks before the answer, if an app does not say it. More thinking gives better answers, but you wait longer | the longest |
| `--think-fixed` | apps cannot change `--think` | they can |
| `--port 8000`, `--host 127.0.0.1` | the address | |
| `--no-pictures` | read only text | it reads pictures, too |
| `--no-lmstudio` | do not also answer at port 1234, where OpenCode and other programs look for LM Studio | it answers there, too |
| `--dry-run` | only show what would go into memory | |

`--ram` and `--quality` do not conflict: `--ram` says how much memory there is, and `--quality` how much of the SSD is used to make up for the rest. If the quality cannot be reached with this memory, `pes` takes the best it can and says so. If you ask for less than was ever measured, for example 3, it takes the lowest one that was measured.

Close large programs first, because a Mac that has to swap becomes slow.

In a terminal the output has a few colors. `NO_COLOR=1` turns them off.

**Stop it** with Ctrl+C, or from any other terminal. This frees the memory:

```bash
pes stop
```

If several are running, it asks which one, or takes the one you name with `--port 8000`. It only stops what `pes` started.

## OpenCode and other programs

Start `pes serve`, then OpenCode. The model is in its list without any setting, because `pes` also answers at the address where OpenCode looks for LM Studio (port 1234, if it is free). It learns from there how long a text can be, and that tools and pictures work.

**If `pes` is not in the list:** it has to be running. Some settings of OpenCode have a list `enabled_providers`, and then only the names on it are shown. This adds the running model under the name `pes`, also to that list (OpenCode 2):

```bash
pes connect
```

It shows the file and the lines first, and writes only after your yes. The old file is kept next to it, and `pes connect --remove` takes the lines out again. If the model is still missing, restart OpenCode.

`pes connect` also lets you choose in OpenCode how long the model thinks. After a change in the middle of a chat, the chat is read again once. If you added the model with an older version, run `pes connect` again.

For every other program that can use an OpenAI address, enter `http://127.0.0.1:8000/v1` and any key. Tool calls work in the format of the OpenAI API.

**Conversations are saved while `pes` runs.** It stores their state on the SSD, at the end of the instructions and after the last questions, so it reads only what is new. This also holds when you go back to an earlier conversation, or when the program asks something short in between, such as a title. It needs no memory, takes at most 8 GB on the SSD (or a tenth of the free space, if that is less), and everything is gone when `pes` stops. `PES_KEEP_GB=2` sets another limit, and 0 turns it off.

## Pictures (optional)

The models read pictures without any setting. The file for them, `vision.bin`, is part of the download. `pes serve` says at the start whether it reads pictures, and `--no-pictures` turns them off. Send a picture the way the OpenAI API does, as base64 data in the message:

```bash
echo '{"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,'$(base64 -i picture.png)'"}}, {"type": "text", "text": "What does this show?"}]}]}' | curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d @-
```

PNG, JPEG, WebP, HEIC and GIF (first image) work. Addresses on the web are refused, so `pes` never loads anything from there. A picture becomes up to 1,024 tokens, which count towards `--context`. Add `"detail": "low"` next to `"url"` for up to 256 (faster). The file is read only when a message has a new picture, layer by layer, and does not stay in memory. Text is read and written exactly as without it.

## Measure it yourself

`pes bench qwen4 --ram 6GB` measures the speed and the agreement with the original model on your Mac. Close other programs while it runs.

## Technical details

- [docs/MEASUREMENTS.md](docs/MEASUREMENTS.md): how everything was measured, all numbers, and the comparison with Strata, llama.cpp and oMLX
- [docs/DESIGN.md](docs/DESIGN.md): how it works, and how to add another model, processor or graphics card
- [docs/MISTRAL5.md](docs/MISTRAL5.md): what is different for Mistral

## License and credits

The program is under the MIT license, see [LICENSE](LICENSE).

- The model is [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) by the Qwen team (Apache 2.0).
- [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) by Mistral and its draft model [DFlash2](https://huggingface.co/tlwu/NemoChonk-Nano-95B-A7B-DFlash2) by tlwu are under the Mistral 5 Ecosystem Open-Weight License.
- HiRound builds on [SignRound](https://arxiv.org/abs/2309.05516), which learns how to round every weight.
- The test texts come from [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) (ODC-BY).
