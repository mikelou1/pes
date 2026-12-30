# Mistral 5 Nano in `pes`

NemoChonk-Nano-95B-A7B-Preview has 95 billion weights. It needs other calculations than Qwen4, so it has its own engine in `engine/mistral5/`. The commands are the same: `pes` reads in `pes.json` which engine a model needs.

## Every expert in three parts

| Parts used | bpw | Size of one expert | Top-1 if every expert had this precision |
|---|---|---|---|
| 1 | 2.25 | 1.79 MB | 81.5% |
| 1 and 2 | 3.25 | 2.57 MB | 88.2% |
| 1 to 3 | 4.25 | 3.36 MB | 96.4% |

There are 28 layers with 512 experts each, and every token uses 10 of them per layer. All three parts together are exactly the experts that Mistral released.

## What is different from Qwen4

- **The GPU calculates everything.** The processor only decides which parts of the experts are kept, read or left out. Both use the same memory, so nothing is copied.
- **There is no second look.** One price decides for each expert and token whether the missing parts are worth the reading time. If so, the calculation waits for them.
- **Prompts** are read in parts of up to 8,192 tokens. The experts of a layer are chosen and read once for the whole part, so all its tokens share what comes from the SSD. The GPU calculates 512 tokens at a time. The memory for a part is taken from the experts and given back when the prompt is read. While a prompt is read, the price is six times higher.
- **Matrix units.** Since the M5, the GPU has units for matrix products. `pes` uses them when more than 8 tokens are calculated together, which is mostly while it reads a prompt. This needs macOS 26.2 or newer. On older chips, the kernels in `steps.metal` do the same work.
- **Reading ahead.** The state of the model already tells most of what the next layer will want, so its experts are read while the GPU still works on the current one.
- **The draft model** (DFlash2) guesses up to 7 tokens, and the model checks them in one step.

## The KV cache

8 of the layers remember earlier tokens in a KV cache. In NVFP4 (4.5 bpw) it takes 2,880 bytes per token, with `--kv fp16` 10,240. It grows with the text and takes its room from the experts, as for Qwen4. In texts of more than 2,048 tokens, every token looks at the 2,048 best places.

## The kernels

`steps.metal` is compiled when the program starts. The weights stay packed in memory and are unpacked while they are used. Since the M5, `matrix.metal` is added to it. These kernels share the work of the experts:

| Tokens for one expert at the same time | Kernel | How |
|---|---|---|
| 1 to 3, one or two parts | `expertfew` | 32 weights of one bit plane lie in one number and are turned into sizes with bit operations |
| 1 to 3, all three parts | `expert` | the same bits, turned into whole numbers from -12 to 12 |
| up to 16 | `expertsome` | the 8 x 8 matrix instructions of the GPU. Every thread unpacks only the weights that it multiplies |
| more than 8, M5 and newer | `many16`, `many32`, `many64` | the matrix units of the GPU, for up to 64 tokens at once |

## How a picture is read

The picture part has 30 layers and 1.67 billion weights, rounded to 8.25 bpw (`vision.bin`, 1.7 GB).

1. macOS opens the picture. It is made smaller until its longest side has at most 1,540 pixels and it fits into 1,024 tokens. One token stands for 28 x 28 pixels, and every row of tokens ends with a mark.
2. The layers are read from the SSD one after another. While the GPU calculates one half of a layer, the SSD reads the next. The working memory for this (about 0.2 GB) is given back afterwards, and part of it is borrowed from the text engine.
3. The results take the place of the picture tokens in the prompt.

The results are kept until the next request, so a follow-up question does not calculate the same picture again.

A few patches of ordinary pictures lead to numbers above 65,504 inside the picture part, which is more than a 16-bit number can hold. The kernels scale that step down by 32 and undo it afterwards.
