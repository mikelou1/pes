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
| `ngram.idx` | where the n-gram table lies. It is read straight from the files of the original model | 10 KB, and 42 GB there |
| `bench/` | the 16 test texts, the picks of the original model, recorded guesses | 0.4 GB |

`experts.bin` has no index. The place of a part follows from the sizes in `pes.json`:

```
start of an expert = (layer * 256 + expert) * 2,015,232 bytes

part 1: 835,584 bytes    part 2: 393,216    part 3: 393,216    part 4: 393,216
        51 pages                 24 pages           24 pages           24 pages
```

The parts of an expert lie next to each other, so any run of parts is a single read. Every part is a whole number of 16 KB pages. The SSD writes it straight into its place in memory, and the GPU can use it there without a copy.

## The program

| File | What it does |
|---|---|
| `pes.py` | the two commands: looks at the computer, plans the memory, starts the engine |
| `server.py` | the OpenAI-compatible addresses |
| `tokens.py` | tokenizer and chat format |
| `engine/pes.cpp`, `net.h`, `serve.h` | the model and the decisions about the experts |
| `engine/sweep.h`, `gsweep.h` | reading a prompt on the processor and with the GPU |
| `engine/kern.h`, `kern_arm.h`, `arm.h` | the loops that multiply matrices |
| `engine/gpu_metal.mm`, `gpu_kernels.h` | the part for the GPU |

## Tests

- `tests/test_api.py`: 18 checks of a running server
- `tests/test_prompt.py`: long prompts, follow-up questions, hanging up
- `tests/test_pes.py`: the memory plan on 20,000 made-up computers
- `engine/test_kern.cpp`: every matrix loop against a slow version
