# pes

**Making open source truly open**

An MoE inference engine for Macs with an Apple chip. It runs models that are larger than the memory: the most useful parts stay in memory, and others are read from the SSD while it writes.

**This is a preview, so expect bugs.** If something does not work, see [Troubleshooting](TROUBLESHOOTING.md) or open an [issue](https://github.com/mikelou1/pes/issues).

```bash
curl -fsSL https://raw.githubusercontent.com/mikelou1/pes/main/install.sh | sh
```

This installs `pes`, downloads the model you choose and starts a chat. Later, `pes chat` is enough.

**[Click here to run Qwen4-35B](Qwen4-35B.md)**: needs 4 to 8 GB of memory. On average 40 to 56 tokens per second on a Mac mini M4.

**[Click here to run NemoChonk-Nano](NemoChonk-Nano.md)** (Mistral 5 Nano): needs 8 to 17 GB of memory. On average 90 to 130 tokens per second on a MacBook Pro M5 Max.

**[Click here to install it with an AI agent](AGENTS.md)**, or give your agent this line:

```
Install pes on this Mac. Follow AGENTS.md in https://github.com/mikelou1/pes
```

## Which model for your Mac?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/ram_dark.png">
  <img src="docs/ram.png" alt="Which model to use, and how much memory to give it, by the RAM of the Mac. Qwen4-35B with 4 GB on a Mac with 8 GB, 7 GB on 12 GB and 8 GB on 16 GB. NemoChonk-Nano with 11 GB on a Mac with 18 GB, 15 GB on 24 GB, and 17 GB on 32 GB or more. With 256k context: 5.7, 8.5, 9.8, 11.8, 15.8 and 17.8 GB.">
</picture>

The thick line is enough for most uses. The thin line is for texts of up to 256k tokens.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/macs_dark.png">
  <img src="docs/macs.png" alt="Which Mac runs which model, by the RAM of the Mac. Qwen4-35B. M4 or newer: 8 GB not sold, 16 or 18 GB tested, 24 GB or more tested. M2 or M3: 8 GB borderline, 16 or 18 GB yes, 24 GB or more yes. MacBook Neo: 8 GB borderline, 16 or 18 GB not sold, 24 GB or more not sold. M1: 8 GB not supported, 16 or 18 GB not supported, 24 GB or more not supported. NemoChonk-Nano. M4 or newer: 8 GB not sold, 16 or 18 GB yes, 24 GB or more tested. M2 or M3: 8 GB not supported, 16 or 18 GB yes, 24 GB or more yes. MacBook Neo: 8 GB not supported, 16 or 18 GB not sold, 24 GB or more not sold. M1: 8 GB not supported, 16 or 18 GB yes, 24 GB or more yes.">
</picture>

## More

- [Guide](docs/GUIDE.md): chat, coding, all options, OpenCode and other programs
- [Troubleshooting](TROUBLESHOOTING.md): commands to check, and what to do when something does not work
- [Measurements](docs/MEASUREMENTS.md): all speeds, and the comparison with other programs
- [How it works](docs/DESIGN.md)
- [DeepSeek-V4.1-Flash on a PC](https://huggingface.co/mikelou/DeepSeek-V4.1-Flash-1214-HiRound): files and results, the program is not here yet

[MIT license](LICENSE), [credits](docs/GUIDE.md#license-and-credits)
