# How `pes` works inside

This is for Qwen4. What is different for Mistral is in [MISTRAL5.md](MISTRAL5.md). How it was measured is in [MEASUREMENTS.md](MEASUREMENTS.md).

1. **Cut.** HiRound (hierarchical rounding) stores every expert in four parts, and each part splits the sizes of the one before into finer ones. The first alone is rough (2.125 bits per weight), and each further part makes it more exact, up to 5.125.
2. **Keep.** The memory holds the parts that avoid the most error per megabyte.
3. **First look.** A token uses what is in memory and never waits for the SSD.
4. **Second look.** If the missing parts matter for this token, they are read and the token is corrected before it is sent.

## Every expert in four parts

| Parts used | bpw | Size of one expert | Top-1 if every expert had this precision |
|---|---|---|---|
| 1 | 2.125 | 0.84 MB | 79.5% |
| 1 and 2 | 3.125 | 1.23 MB | 86.6% |
| 1 to 3 | 4.125 | 1.62 MB | 90.3% |
| 1 to 4 | 5.125 | 2.02 MB | 91.9% |

The parts fit together: part 2 makes part 1 more exact, and so on. Nothing is stored twice.

Top-1 is the share of positions where the most likely next token is the same as in the original model.

One number, the price, settles everything: how much damage to the answer is worth one millisecond. It decides which parts stay in memory, which are read from the SSD, whether a token waits for them, and whether it is looked at again. `--quality` sets the price through a table in `pes.json`. The price grows with the speed of the SSD, which is measured at the start. On other computers the real top-1 can differ. `pes bench` measures it.

The model's own MTP head guesses the next tokens, up to 8. The model checks several guesses in one pass. Only tokens that the model itself would pick are sent.

## How a prompt is read

A prompt is known from the start, so it needs no guesses and no second look. Only its last token is written like the tokens of an answer, but at a fiftieth of the price, because it decides the first word. The rest is read in one sweep, layer by layer:

1. The layer calculates its core for all tokens of the prompt and finds out which experts they need.
2. For every expert the damage of leaving it out is added up over all these tokens. If that is worth the reading time, the expert is loaded, once for all tokens.
3. While the layer calculates, the SSD already reads what the next layers will most likely need. From 2,048 tokens on, up to 250 MB are free for this, with fewer tokens up to 160 MB. This memory comes from the least useful experts.
4. The experts that are most useful stay in memory for the answer.

The GPU and the processor share the work. The GPU part takes 0.37 GB, which counts towards `--ram`. It needs this memory only while it reads. While an answer is written, experts lie there: before the next prompt, the least useful ones make room, and the others that lie there move to another place. With 4 GB that is a quarter more memory for experts. On an M4 or newer, sharing the work needs about 0.09 GB more. That part is not in the plan, but the highest measured memory use with it stays below `--ram` at every size. At the start `serve` times both ways and prints from how many tokens on the GPU helps.

- **The core:** the GPU calculates it in steps of 256 tokens. Only the attention needs its tokens in order. What comes before and after it belongs to one token alone, so on an M4 or newer the processor calculates part of that for the next steps, with its matrix unit (SME2). Who does what is decided while it runs, so that both sides always have work.
- **The experts:** the GPU takes the ones that many tokens need, the processor the others.
- **On an M2 or M3**, which have no such unit, the GPU does the whole core.

**Answers on the GPU.** At the start `serve` lets both calculate the same small pass and prints which one writes the answers. The GPU gets the work only if it is at least 10% faster (M5 Max: 9 against 14 ms). A plain M4 does not try it: its processor alone reads the memory at 114 GB/s, its GPU at 91, so the experts keep the memory that the GPU would need. Writing on the GPU needs macOS 15. On an older one, with `--no-gpu` or after an error of the GPU, the processor writes the answers, also in the middle of a text.

- The processor still decides which experts to use, load, skip or look at again, with the same code. Only the calculation moves.
- The GPU gets all layers of a pass at once. At the router of each layer it waits in a short loop for the list of experts, because starting new work for every layer takes too long.
- A pass has only a few tokens, too few to give every GPU core a token of its own. So several groups of threads share one token: four in the gates, up to eight in the attention over earlier tokens.
- The linear attention adds its last updates to its state while the experts are calculated, so the next step need not wait for that.
- The exact rows of the output layer come from the SSD. The last 8,192 of them stay in memory (32 MB), because the same words come again and again: about four of five need not be read.
- All numbers lie in shared memory where the processor has them too. So either of them can calculate any pass, and if the processor is too late with a list, it repeats the pass itself.

## The KV cache

10 of the 40 layers and the MTP head remember earlier tokens in a KV cache. The other layers keep a state of fixed size.

- **Numbers:** NVFP4 (4.5 bpw). A number has 16 possible values: 0, 0.5, 1, 1.5, 2, 3, 4 and 6 with both signs. 16 numbers share one scale of 8 bits. That is 6,759 bytes per token, and 24,576 with `--kv fp16`. On a text of 32,000 tokens, the original weights with this cache pick the same next token as without rounding in 93.0% of the places, and with a cache in 8.5 bpw in 94.5%. Two runs without any rounding agree in 94.2 to 94.9%.
- **Place:** the cache lies in the memory of the experts and grows with the text. When it needs more room, the experts that help least are given up. When a new text starts, they get the room back.
- **Length:** without `--context`, a text can grow until the experts have only their least room left (0.86 GB), or up to 1,048,576 tokens, the limit of the model.
- **Price:** with less room for the experts, the same `--quality` has another price. `pes` works out nine prices at the start and changes between them while the text grows.
- **Reading it:** up to 2,048 tokens, every token looks at the whole cache. In longer texts, the model first ranks groups of four tokens with a small index and looks only at the best 512 groups. So a longer text costs only a little more time per token. The GPU does this for prompts, for many tokens in one matrix product, and the processor for answers.

## How a picture is read

Only when a message has a new picture:

1. macOS opens it. It is made smaller, so that both sides are a multiple of 32 pixels and it fits into the most tokens allowed. One token stands for 32 x 32 pixels.
2. The 27 layers of the picture part come from `vision.bin` one after another. While the GPU calculates one, the SSD reads the next. The memory for this is the one that the GPU part for prompts already has, which has nothing to do at that moment.
3. The results take the place of the picture tokens in the prompt, and the prompt is read as always. Picture tokens have a position with three parts (time, row, column). The words after the picture go on from the larger side of it.

A follow-up question does not read the picture again. The code for pictures is a library of its own (`libpes_picture.dylib`), which is loaded with the first picture.

The original allows up to 16,384 tokens for one picture. `pes` allows 1,792, because more does not fit into the memory of the prompt part.

## How much memory it takes

- **Always left free:** a quarter of the memory, at least 2 GiB and at most 16 GiB. That is 4 of 16 and 12 of 48. Asking for more with `--ram` is refused.
- **`--ram` counts everything:** the engine, the server in Python (less than 0.1 GB) and a little room for moments when the engine needs more, such as the change from reading to writing. For the server and this room, the plan sets 0.15 GB aside. With Qwen4 and `--ram 6GB`, the whole program used at most 5.93 GB, with texts of up to 33,000 tokens, saved chats and pictures.
- **A longer text needs a larger KV cache.** Expert parts make room for it first, and the engine waits until the system has their memory back before it takes the new memory.
- **The peak in the live view** is the highest memory use of the engine plus the highest of the server, as macOS counts it. Both need not have been at the same moment, so the true peak can be a little lower.
- **The server stays small,** because another process reads the list of words and hands over only the result. Reading it needs up to 0.5 GB for a moment.
- **Without `--ram`** it takes what is free now, minus a reserve and 1 GB more, because what is free changes all the time. The settings of `pes serve` start with the same amount. The experts get at most as much as Metal allows in one buffer (8.6 GB on a Mac with 16 GB), because the GPU reads them where they lie. `--no-gpu` lifts this limit.
- **Never more than Metal allows the GPU.**
- The experts are read past the file cache of the system, so nothing is in memory twice.
- It does not give memory back while it runs.

1 GB is 1,000,000,000 bytes everywhere.

## The model folder

| File | What is in it | Size |
|---|---|---|
| `pes.json` | sizes and bpw of the parts, table for `--quality` | 2 KB |
| `experts.bin` | all experts, one after another | 20.6 GB |
| `core.bin`, `luts.bin`, `mtp*.bin` | what every token needs, and the MTP head | 1.7 GB |
| `rows.bin` | the exact rows of the output layer. After a rough look at all words, only the rows that can still win are read, at most 64 | 1.0 GB |
| `embed.bin` | the word table | 1.0 GB |
| `index.bin` | norms for the long-text rule of the model | 10 KB |
| `start.bin` | which experts 16 ordinary texts used; decides what is loaded first | 4 MB |
| `tokenizer.json` | unchanged | 13 MB |
| `ple-4.5bpw.bin`, `.idx` | the PLE table: 160 million rows of 128 weights, picked by a hash of the last two or three tokens. 32 weights share one scale (fp16) and have 16 possible values | 11.5 GB |
| `ngram.idx` | where the same table lies in BF16, in the files of the original model. Used with `--ple BF16` | 10 KB, and 42 GB there |
| `vision.bin` | optional: the picture part, 27 layers, weights in 8.125 bpw (128 of them share one scale in fp16), norms and biases in fp16 | 0.46 GB |
| `bench/` | the 16 test texts, the picks of the original model, recorded guesses | 0.4 GB |

`experts.bin` has no index. The place of a part follows from the sizes in `pes.json`:

```
start of an expert = (layer * 256 + expert) * 2,015,232 bytes

part 1: 835,584 bytes    part 2: 393,216    part 3: 393,216    part 4: 393,216
        51 pages                 24 pages           24 pages           24 pages
```

The parts of an expert lie next to each other, so any run of parts is a single read. Every part is a whole number of 16 KB pages. The SSD writes it straight into its place in memory, and the GPU can use it there without a copy.

## The program

`app/` is the same for all models. Everything that only one model needs is in `engine/<name>/`, where `<name>` is the name in `pes pull`. Files with the same job have the same name there.

| Place | What is there | Depends on |
|---|---|---|
| `app/pes.py` | the commands: finds the model and starts its engine | nothing |
| `app/computer.py` | processor, memory, graphics card, SSD speed and Low Power Mode of this computer | the system |
| `app/memory.py` | how much memory may be used, and which quality it gives | nothing |
| `app/models.py`, `options.py` | names, sizes, defaults and folders of all models, the options of the commands | nothing |
| `app/pull.py`, `install.sh` | download, the command `pes` | nothing |
| `app/web.py` | the OpenAI-compatible addresses and tool calls | nothing |
| `app/live.py` | the last lines of `pes serve` and `/stats`: how much of the model is loaded, then speed, reading progress, memory, cache hit rate and saved conversations right now | nothing |
| `app/load.py` | how much of the processor and of the GPU `pes` itself uses | the system |
| `app/update.py`, `version.txt` | the notice about a newer version, and the number of this one | nothing |
| `app/running.py` | `pes stop`, and the notes about what is running | the system |
| `app/section.py` | lines at the bottom of the terminal that are written again, and the keys | nothing |
| `app/setup.py` | the settings that `pes serve`, `pes chat` and `pes code` show without a model | nothing |
| `app/connect.py` | `pes connect`: the settings of OpenCode | nothing |
| `app/chat.py` | `pes chat` and `pes code`: the chat in the terminal, its commands, its summaries and the saved chats. It talks to `pes serve` like any other program | nothing |
| `app/images.py` | images for `app/chat.py`: dropped files, the clipboard, and files the model opens. macOS's `sips` makes large ones smaller | nothing |
| `app/color.py` | the five colors, only in a terminal | nothing |
| `engine/shared/keep.h` | saves conversations on the SSD, so only what is new is read | nothing |
| `engine/shared/load.h` | tells how much of the model is loaded, for the bar in the terminal | nothing |
| `app/qwen4.json`, `mistral5.json` | sizes, bpw and quality table of each model, the same as `pes.json` in its folder. The program needs them before a model is here | the model |

Both models have these files in `engine/qwen4/` and `engine/mistral5/`:

| File | What is there |
|---|---|
| `start.py` | `pes serve` and `pes bench`: compiles the engine and starts it |
| `plan.py` | what goes where in memory, and the settings that follow from it |
| `tokens.py` | tokenizer and chat format |
| `pes.cpp` or `pes.mm`, `policy.h` | loading and the decisions about the experts |
| `answer.h` | writing an answer |
| `pictures.h` | puts pictures into a prompt |

Only Qwen4 calculates on the processor, so `engine/qwen4/` has more:

| Place | What is there | Depends on |
|---|---|---|
| `prompt.h`, `prompt_gpu.h` | reading a prompt on the processor and with the GPU | the network |
| `prompt_share.h` | the part of the core that the processor calculates while the GPU reads a prompt | the network, the processor |
| `networks/qwen4.h` | the network of Qwen4-35B-A3B | the network |
| `kernels/matrix.h` | threads, formats of core and experts, lists of work | nothing |
| `kernels/matrix_arm.h`, `neon.h` | the loops for ARM processors (Apple M2 and newer) | the processor |
| `kernels/matrix_sme.h` | the loops for the matrix unit of the M4 and newer, only for prompts | the processor |
| `kernels/matrix_plain.h` | the plain loops for ARM that the paper measured, for `--no-tuned-kernels` | the processor |
| `kernels/matrix_x86.h`, `avx512.h` | the loops for processors with AVX-512 | the processor |
| `gpu/gpu.h`, `steps.h` | what a graphics card has to offer, and its steps | nothing |
| `gpu/metal.mm` | the part for Apple GPUs | the graphics card |
| `pass_gpu.h`, `gpu/answer.metal`, `gpu/answer.mm` | writing answers on an Apple GPU: the order of the steps, the steps, the connection to Metal | the network |
| `gpu/picture.mm`, `picture.h`, `tower.h` | opens a picture and runs the picture part on Apple GPUs | the graphics card, the network |

`engine/mistral5/` has `steps.metal` and `pictures.metal` with everything the GPU calculates, `matrix.metal` for the matrix units of the M5 and newer, and `draft.h` for the draft model. See [MISTRAL5.md](MISTRAL5.md).

### Adding a model

1. Round it into parts, write its sizes into `app/<short name>.json`, put the same file into the folder of the model as `pes.json`, and add one entry to `app/models.py`. Its name, size, settings and measured speeds come from there everywhere.
2. If only its network is different from Qwen4, add `engine/qwen4/networks/<network>.h` and set `"network": "<network>"` in `pes.json`. Without that entry, `qwen4` is used. `answer.h` and the prompt files there still contain steps of the Qwen4 network, so a model with other steps needs its own version of them.
3. If it needs an engine of its own, make a folder `engine/<name>/` with the files that both models have, and set `"engine": "<name>"` in `pes.json`. `pes` calls `main` in its `start.py`.

### Adding a processor

In `engine/qwen4/`, write `kernels/matrix_<name>.h` with the same functions as `matrix_arm.h` and include it in `matrix.h`. A processor may keep the weights in RAM in its own order. ARM does: the core is put into another order while it is loaded, in the same space. `tests/test_kernels.cpp` compares every loop with a slow version, `tests/test_unit.cpp` those for the matrix unit.

A new system needs its own function in `app/computer.py` that returns the same fields as `mac()`.

### Adding a graphics card

In `engine/qwen4/`, fill the functions in `gpu/gpu.h` as `metal.mm` does. The steps in `gpu/steps.h` are shared.

## Tests

- `tests/test_api.py`: 18 checks of a running server
- `tests/test_picture.py`: 13 checks with pictures that it draws itself
- `tests/test_many.py`: many short conversations, for a server with a small `--ram`
- `tests/test_prompt.py`: long prompts, follow-up questions, hanging up. With `long`, one text of about 14,500 tokens with 12 facts, for a server with `--no-gpu`
- `tests/test_web.py`, `test_tools.py`: the addresses and tool calls, without a model in memory
- `tests/test_keep.cpp`, `test_keep.py`: saved conversations, with a toy model and with a running server
- `tests/test_pull.py`, `test_install.sh`, `test_update.py`: download, installation and the notice about a newer version, nothing outside a temporary folder changes
- `tests/test_installed.py`: every command as the one line installs it, without a git clone, with no model, one, half of one and both
- `tests/test_stop.py`: `pes stop` with real processes and a stand-in for the engine
- `tests/test_setup.py`: the settings of `pes serve` in a made-up terminal (`tests/screen.py`), and random changes on random computers
- `tests/test_live.py`: the live view and `/stats` while `pes serve` runs, in many widths and with a clock of its own
- `tests/test_loading.py`: the bar while the model loads, also when the start is stopped or fails
- `tests/test_chat.py`: `pes chat` with the real server and a stand-in for the engine, in many windows and with every kind of end
- `tests/test_code.py`: `pes code`, summaries of long chats and saved chats, with a stand-in for the server: commands with a yes and a no, Esc, time limits, commands in the background, contexts that are too small, and errors in the middle of a summary, and images: dropped, pasted, and opened by the model
- `tests/test_connect.py`: the settings of OpenCode, with thousands of made-up files
- `tests/test_color.py`: the same text with and without color
- `tests/test_pes.py`: the memory plan on 20,000 made-up computers
- `tests/test_kernels.cpp`: every matrix loop against a slow version
- `tests/test_unit.cpp`: the loops for the matrix unit of the M4 and newer against the normal ones
- `tests/test_cache.cpp`: the KV cache in both formats, processor against GPU, up to 40,000 tokens
