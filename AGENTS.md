# Install pes on a Mac

Steps for an AI agent that installs `pes` for someone. `pes` is an MoE inference engine for Macs. It runs models that are larger than the memory and answers at a local address in the format of the OpenAI API. Every command here works without questions in between.

**Ask the user first:**
- which model, before you download 37 or 54 GB
- whether they accept the license of Mistral
- before you change `~/.zprofile` or the settings of OpenCode, or close their programs

**Never** use `sudo`, raise the memory limit of the GPU (`iogpu.wired_limit_mb`), or work around a refusal of `pes`. It refuses sizes that can freeze the Mac.

## 1. Check the Mac

```bash
sysctl -n machdep.cpu.brand_string hw.memsize hw.optional.arm64 hw.optional.arm.FEAT_I8MM; df -h ~; python3 --version; xcode-select -p
```

- `hw.optional.arm64` must be 1. Intel Macs are not supported.
- `FEAT_I8MM` is 0 on an M1. It cannot run Qwen4, only Mistral.
- Python must be 3.9 or newer. If `xcode-select -p` fails, run `xcode-select --install`. It opens a window that the user has to confirm.

## 2. Choose the model and its memory

| RAM of the Mac | Model | `--ram` | Free space needed |
|---|---|---|---|
| 8 GB | `qwen4` | `4GB` | 50 GB |
| 12 GB | `qwen4` | `7GB` | 50 GB |
| 16 GB | `qwen4` | `8GB` | 50 GB |
| 18 GB | `mistral5` | `11GB` | 65 GB |
| 24 GB | `mistral5` | `15GB` | 65 GB |
| 32 GB or more | `mistral5` | `17GB` | 65 GB |

- `qwen4` with `8GB` also runs on larger Macs. It is the smaller model and needs less space. On a Mac mini M4 with 16 GB, it was more than twice as fast as `mistral5`.
- An M1 with 16 GB: `mistral5` with `8GB`. An M1 with 8 GB cannot run either model.
- On a Mac with 8 GB, other programs should be closed.

More: [Qwen4-35B](Qwen4-35B.md), [NemoChonk-Nano](NemoChonk-Nano.md) (Mistral 5 Nano)

## 3. Install

The program goes to `~/.pes`, the models to `~/.pes/models`:

```bash
curl -fsSL https://raw.githubusercontent.com/mikelou1/pes/main/install.sh | sh
```

If it says that the shell does not look into `~/.local/bin`, ask before you add the line it shows, or write `~/.pes/pes` instead of `pes`.

If the disk of the home folder has too little space, ask the user for a folder on another drive. Then set `PES_MODELS` to it for every command below.

## 4. Get the model

This takes long, so run it in the background. After an interruption, the same command continues. It checks every file and ends with "is complete".

```bash
pes pull qwen4
```

For Mistral, show the user the [license](https://huggingface.co/mikelou/NemoChonk-Nano-95B-A7B-Preview-HiRound/blob/main/LICENSE.md). Only after their yes:

```bash
pes pull mistral5 --accept-license
```

`pes list` shows one line per model: its name, `running`, `ready`, `partly` or `missing`, its size on the SSD, and its folder.

## 5. Start it

Always give the model and `--ram`, because without an option `pes serve` shows its settings in a terminal and waits for keys. First look at the plan:

```bash
pes serve qwen4 --ram 8GB --dry-run
```

Then start it in the background. It runs until it is stopped. The first start compiles the program, which takes under a minute.

```bash
pes serve qwen4 --ram 8GB
```

It is ready when this answers with `"status": "ok"`:

```bash
curl -s http://127.0.0.1:8000/health
```

What it does right now, as JSON: speeds in tokens per second, how much of a prompt is read, memory and its peak, accepted guesses, known prompt tokens, saved conversations, reads from the SSD, and how much of all processor cores and of the GPU `pes` uses, in percent. That load is `null` at first: without the live view, it covers the work between two questions to `/stats`.

```bash
curl -s http://127.0.0.1:8000/stats
```

`pes chat` and `pes code` are for people: they need a terminal and wait for keys. Use the address instead.

This ends the server and frees its memory. If several are running, add `--port 8000`:

```bash
pes stop
```

## 6. Test it

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d '{"messages": [{"role": "user", "content": "Why does it rain? One sentence."}], "reasoning_effort": "low"}'
```

Without `"reasoning_effort"`, the model thinks for a long time before it answers. The levels are in `/v1/models` under `reasoning`. If a chat goes on with another level, it is read again once. With `--think-fixed`, requests cannot change the level.

## 7. Connect a program

- Address: `http://127.0.0.1:8000/v1`, with any key. The name of the model is in `/v1/models`.
- OpenCode finds it by itself through port 1234. If `pes` is not in its list: it has to be running, port 1234 can be taken, or the settings have a list `enabled_providers` without it. `pes connect` adds the running model, also to that list. Then restart OpenCode. Without a terminal it only shows the file and the lines, so ask the user to run it: it writes only after a yes. It is also needed to choose in OpenCode how long the model thinks. `pes connect --remove` undoes it.

Tell the user the address, how to start `pes` again, and which model and `--ram` you chose.

## If it stops with "Not possible"

Other problems, such as low speed, are in [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

| Message | What to do |
|---|---|
| "is too much for this computer" | use a smaller `--ram`. The message says how much is possible |
| "Close other programs" | ask the user to close some, or use a smaller `--ram` |
| "needs an M2 or newer" | use `mistral5` |
| "the download needs ... are missing" | ask the user to make room. 10 GB of the disk always stay free |
| "only for Macs" or "an Intel chip" | `pes` cannot run on this computer |
| "this Python was made for Macs with an Intel chip" | put `/usr/bin` first in `PATH`, or install a Python for Apple chips |
| "cannot be reached" | Hugging Face is blocked: set `HF_ENDPOINT` to a copy of it that the user trusts |
| "is it connected" | `PES_MODELS` names a drive that is not there: ask the user to connect it |
| "there is another program called pes" | ask the user, and do not replace it |
| "several are running" | add the `--port` of the one you mean, it is in the list below the message |
| "reads only text" | it was started with `--no-pictures`, or `vision.bin` is missing: run `pes pull` for the model again |
| "cannot be read safely" | the settings of OpenCode have a mistake in the line it names: tell the user, and do not repair it without asking |
| "port 8000 cannot be used" | add `--port 8001`, and use it in the addresses above |

## Update or remove

`pes --version` prints the version. Name it when you report a problem. `pes serve` says "This version of pes is outdated" when a newer one is out, and shows the command for this copy. Tell the user, and ask before you stop `pes` with `pes stop` and update it. A copy without the file `app/version.txt` is too old for this notice. `PES_UPDATE_CHECK=0` turns off the question to GitHub, which is asked at most once a day.

```bash
curl -fsSL https://raw.githubusercontent.com/mikelou1/pes/main/install.sh | sh
```

```bash
~/.pes/install.sh --uninstall
```

After an update, run `pes pull` for the model again. It checks the files and downloads only those that have changed.

`--uninstall` removes only the command and shows where the program and the models are. The program stays in `~/.pes`, the models in `~/.pes/models`. Older versions saved models in the folder `models` of their git clone, so look at `pes list` before you delete a folder, and delete one only if the user asks for it.

## If you change the code

How it works is in [docs/DESIGN.md](docs/DESIGN.md). These tests need no model: `tests/test_pes.py`, `tests/test_setup.py`, `tests/test_live.py`, `tests/test_loading.py`, `tests/test_chat.py`, `tests/test_code.py`, `tests/test_pull.py`, `tests/test_update.py`, `tests/test_stop.py`, `tests/test_color.py`, `tests/test_connect.py`, `tests/test_installed.py` and `tests/test_install.sh`.

When the program changes (`app/`, `engine/`, `pes` or `install.sh`), raise the number in `app/version.txt` in the same push: from 8.1 to 8.2 for a small change, to 9 for a large one. 8.10 is newer than 8.9. Everyone with a lower number then sees the notice, so do not raise it for pages, charts or tests. Copies up to version 8 only understand whole numbers.
