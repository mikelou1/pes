# How `pes` works inside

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

A prompt is known from the start, so it needs no guesses and no second look. It is read in one sweep, layer by layer:

1. The layer calculates its core for all tokens of the prompt and finds out which experts they need.
2. For every expert the damage of leaving it out is added up over all these tokens. If that is worth the reading time, the expert is loaded, once for all tokens.
3. While the layer calculates, the SSD already reads what the next layers will most likely need.
4. The experts that are most useful stay in memory for the answer.

The GPU and the processor share the work. The GPU part takes 0.37 GB, which counts towards `--ram`. At the start `serve` times both ways and prints from how many tokens on the GPU helps.

## How much memory it takes

- **Always left free:** a quarter of the memory, at least 2 GiB and at most 16 GiB. That is 4 of 16 and 12 of 48. Asking for more with `--ram` is refused.
- **Without `--ram`** it takes only what is free now, minus a reserve.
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
| `rows.bin` | the exact rows of the output layer, read for the 64 best candidates | 1.0 GB |
| `embed.bin` | the word table | 1.0 GB |
| `index.bin` | norms for the long-text rule of the model | 10 KB |
| `start.bin` | which experts 16 ordinary texts used; decides what is loaded first | 4 MB |
| `tokenizer.json` | unchanged | 13 MB |
| `ple-4.5bpw.bin`, `.idx` | the PLE table: 160 million rows of 128 weights, picked by a hash of the last two or three tokens. 32 weights share one scale (fp16) and have 16 possible values | 11.5 GB |
| `ngram.idx` | where the same table lies in BF16, in the files of the original model. Used with `--ple BF16` | 10 KB, and 42 GB there |
| `bench/` | the 16 test texts, the picks of the original model, recorded guesses | 0.4 GB |

`experts.bin` has no index. The place of a part follows from the sizes in `pes.json`:

```
start of an expert = (layer * 256 + expert) * 2,015,232 bytes

part 1: 835,584 bytes    part 2: 393,216    part 3: 393,216    part 4: 393,216
        51 pages                 24 pages           24 pages           24 pages
```

The parts of an expert lie next to each other, so any run of parts is a single read. Every part is a whole number of 16 KB pages. The SSD writes it straight into its place in memory, and the GPU can use it there without a copy.

## The program

| Place | What is there | Depends on |
|---|---|---|
| `app/pes.py` | the two commands: builds and starts the engine | nothing |
| `app/computer.py` | processor, memory, graphics card and SSD speed of this computer | the system |
| `app/plan.py` | how much memory may be used and what goes where | nothing |
| `app/server.py`, `tokens.py` | the OpenAI-compatible addresses, tokenizer and chat format | nothing, the tokenizer |
| `engine/pes.cpp`, `policy.h` | loading and the decisions about the experts | nothing |
| `engine/answer.h`, `prompt.h`, `prompt_gpu.h` | writing an answer, reading a prompt on the processor and with the GPU | the network |
| `engine/networks/qwen4.h` | the network of Qwen4-35B-A3B | the network |
| `engine/kernels/matrix.h` | threads, formats of core and experts, lists of work | nothing |
| `engine/kernels/matrix_arm.h`, `neon.h` | the loops for ARM processors (Apple M2 and newer) | the processor |
| `engine/kernels/matrix_x86.h`, `avx512.h` | the loops for processors with AVX-512 | the processor |
| `engine/gpu/gpu.h`, `steps.h` | what a graphics card has to offer, and its steps | nothing |
| `engine/gpu/metal.mm` | the part for Apple GPUs | the graphics card |
| `models/<name>/pes.json` | sizes, bpw and quality table of a model | the model |

### Adding a processor

Write `kernels/matrix_<name>.h` with the same functions as `matrix_arm.h` and include it in `matrix.h`. A processor may keep the weights in RAM in its own order. ARM does: the core is put into another order while it is loaded, in the same space. `tests/test_kernels.cpp` compares every loop with a slow version.

### Adding a graphics card

Fill the functions in `gpu/gpu.h` as `metal.mm` does. The steps in `gpu/steps.h` are shared.

### Adding a model

1. Round it into parts and write `models/<name>/pes.json`.
2. If its network is different, add `networks/<network>.h` and set `"network": "<network>"` in `pes.json`. Without that entry, `qwen4` is used.
3. `answer.h` and the prompt files still contain steps of the Qwen4 network. A model with other steps needs its own version of them.

A new system needs its own function in `app/computer.py` that returns the same fields as `mac()`.

## Tests

- `tests/test_api.py`: 18 checks of a running server
- `tests/test_prompt.py`: long prompts, follow-up questions, hanging up
- `tests/test_pes.py`: the memory plan on 20,000 made-up computers
- `tests/test_kernels.cpp`: every matrix loop against a slow version
