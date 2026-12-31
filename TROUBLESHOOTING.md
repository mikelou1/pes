# Troubleshooting

- [Commands to check](#commands-to-check)
- [It does not install](#it-does-not-install)
- [The download fails](#the-download-fails)
- [It does not start](#it-does-not-start)
- [It is slow](#it-is-slow)
- [The whole Mac gets slow](#the-whole-mac-gets-slow)
- [The chat stops or answers strangely](#the-chat-stops-or-answers-strangely)
- [OpenCode or another program does not find it](#opencode-or-another-program-does-not-find-it)
- [It does not read pictures](#it-does-not-read-pictures)
- [It does not stop](#it-does-not-stop)
- [Update or start over](#update-or-start-over)
- [Report a problem](#report-a-problem)

## Commands to check

None of them changes anything. For NemoChonk-Nano, write `mistral5` instead of `qwen4`.

| What you want to know | Command |
|---|---|
| Which version is it? | `pes --version` |
| Are the models complete? | `pes list` |
| Does it fit, how much memory is free, how fast is the SSD? | `pes serve qwen4 --dry-run` |
| Is it running and ready? | `curl http://127.0.0.1:8000/health` |
| What is it doing right now? | `curl http://127.0.0.1:8000/stats` |
| Which program uses the port? | `lsof -nP -iTCP:8000 -sTCP:LISTEN` |
| Does the Mac swap? | `sysctl vm.swapusage` |

## It does not install

Check:

```bash
which pes; python3 --version; xcode-select -p
```

| What you see | What to do |
|---|---|
| "command not found: pes" | Open a new Terminal window. If that does not help, run the [install line](#update-or-start-over) again: it says what is missing. Until then, write `~/.pes/pes` |
| "The Command Line Tools are missing" | Confirm Apple's window, or run `xcode-select --install`, then the [install line](#update-or-start-over) again |
| "there is no python3 that pes can use" | Run `xcode-select --install` |
| "this Python was made for Macs with an Intel chip" | Install Python for Apple chips from [python.org](https://www.python.org/downloads) |
| "there is another program called pes" | Start this one with `~/.pes/pes`, or remove the other one |

## The download fails

Check:

```bash
pes list
```

`ready` is complete, `partly` is not. `pes pull qwen4` continues where it stopped, checks every file and downloads damaged ones again.

| What you see | What to do |
|---|---|
| "the connection failed" | Run the same command again |
| "cannot be reached" | If Hugging Face is blocked where you are, set `HF_ENDPOINT` to a copy of it that you trust |
| "have to stay free" | Make room. The message says how much is missing. Or set `PES_MODELS` to a folder on another drive |
| "is it connected?" | `PES_MODELS` names a drive that is not there |
| "is being downloaded by another pes right now" | Wait for the other one |

## It does not start

Check:

```bash
pes serve qwen4 --dry-run
```

| What you see | What to do |
|---|---|
| "is too much for this computer" | Use a smaller `--ram`. The message says how much is possible |
| "Close other programs" | Not enough memory is free right now. Close some programs, or use a smaller `--ram` or `--context` |
| "needs an M2 or newer" | Use `mistral5`, which needs a Mac with 16 GB |
| "is not here yet" | Get the model with `pes pull` |
| "cannot be used: another program uses it" | Add `--port 8001`, or run `pes stop` if it is an older `pes` |
| "Perhaps a file of the model is damaged" | Run `pes pull` for this model: it checks every file |
| "the settings stopped because of a mistake in pes" | Start it with options, for example `pes serve qwen4 --ram 6GB`, and [report it](#report-a-problem) |
| "this version of pes cannot run" | [Update](#update-or-start-over) `pes` |

## It is slow

Check:

```bash
pes serve qwen4 --dry-run
```

The line `SSD` shows how fast yours is, and next to it the speed of the one that the published speeds were measured with. While `pes serve` runs, its last lines show what it is doing.

| What you see | What to do |
|---|---|
| Much less speed than published | Turn off Low Power Mode, and wait for backups and large copies to end: they use the SSD, too |
| Your SSD is slower | Give it more memory (`--ram`) or a lower `--quality`. Keep the model on the built-in SSD, not on an external drive |
| Little memory and a high quality | Use `--quality 86`, or 1 GB more. With 5 GB, 90% is slow |
| It takes long until the answer begins | It thinks first. Use `--think low` |
| The first question in OpenCode takes long | It reads long instructions once. The next questions are faster |
| It reads the whole chat again | The effort was changed in the middle of the chat |

## The whole Mac gets slow

Check:

```bash
sysctl vm.swapusage
```

If `used` grows while `pes` runs, the memory is too full. Close large programs, or start `pes` with a smaller `--ram`.

## The chat stops or answers strangely

| What you see | What to do |
|---|---|
| "The answer needs more room than the context has" | Ask for a shorter answer, or start `pes` with a larger `--context` |
| "The chat is too long for the context" | Begin a new chat, or start `pes` with a larger `--context` |
| "the program has stopped" | Start `pes` again. If it happens again, use a smaller `--ram` and [report it](#report-a-problem) |
| A command in `pes code` ends after 1 minute | Start it with `pes code --timeout 5m` |
| Answers with mistakes | Use a higher `--quality` and a longer `--think`. A low quality is faster, but further from the original model |

## OpenCode or another program does not find it

Check:

```bash
curl http://127.0.0.1:8000/v1/models
```

| What you see | What to do |
|---|---|
| "Failed to connect" | `pes serve` is not running, or it uses another port. It shows its address at the start |
| It answers, but OpenCode does not show the model | Run `pes connect` while `pes serve` runs, then restart OpenCode |
| "cannot be read safely" | The settings file of OpenCode has a mistake. The message names it |
| Another program asks for an address and a key | The address is `http://127.0.0.1:8000/v1`, and any key works |
| Another computer cannot reach it | That is on purpose. `--host 0.0.0.0` opens it to your network, without a password |

## It does not read pictures

If it says "Reads only text", it was started with `--no-pictures`, or the file for pictures is missing. This gets the file:

```bash
pes pull qwen4
```

Only pictures in the message itself work, not addresses on the web.

## It does not stop

```bash
pes stop
```

| What you see | What to do |
|---|---|
| "several are running" | Add the port of the one you mean: `pes stop --port 8000` |
| "an older version of pes runs" | Press Ctrl+C in its window |

## Update or start over

When a newer version is out, `pes serve` shows the command for your copy. Otherwise, the install line also updates `pes`. Then check the model:

```bash
curl -fsSL https://raw.githubusercontent.com/mikelou1/pes/main/install.sh | sh
```

```bash
pes pull qwen4
```

To remove it:

```bash
~/.pes/install.sh --uninstall
```

This removes the command and says where the program and the models are. Delete these folders yourself if you want the space back.

If you cloned the repo instead, use `git pull && ./install.sh` and `./install.sh --uninstall` in its folder.

## Report a problem

Open an [issue on GitHub](https://github.com/mikelou1/pes/issues) with the exact message, what you did before, and what this prints:

```bash
pes serve qwen4 --dry-run
```

It shows the version, the chip, the memory and the speed of the SSD, but no names or folders.
