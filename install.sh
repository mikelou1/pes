#!/bin/sh
# Makes `pes` a command. In a copy of the repository it only sets a link to it. On its own (curl ... | sh) it first gets the program into ~/.pes. Without a model, it asks for one, downloads it and starts a chat.
# Run it again to update. --uninstall removes the link. It never needs sudo, and it never touches the models.
# pes needs only the Command Line Tools from Apple, which bring python3 and clang++. If they are missing, Apple's own window installs them.

stop() { echo "Not possible: $1" >&2; exit 1; }

terminal() { [ -t 1 ] && (: < /dev/tty) 2> /dev/null; }

yes() { printf '%s [y/N] ' "$1" > /dev/tty; read -r a < /dev/tty || a=; case $a in y | Y | yes | Yes | YES) return 0 ;; esac; return 1; }

ours() { [ -L "$1" ] && t=$(readlink "$1") && [ "${t##*/}" = pes ] && { [ -f "${t%/*}/app/pes.py" ] || [ "$t" = "$home/pes" ]; }; }      # a link to a copy of this program

check() {
    [ "$(uname -s)" = Darwin ] || stop "this version of pes is for Macs."
    [ "$(sysctl -n hw.optional.arm64 2> /dev/null)" = 1 ] || stop "pes needs a Mac with an Apple chip."
    IFS=:; for d in $PATH; do if [ -e "$d/pes" ] || [ -L "$d/pes" ]; then ours "$d/pes" || stop "there is another program called pes: $d/pes"; fi; done; unset IFS
    [ -n "$here" ] || [ ! -e "$home" ] || [ -f "$home/app/pes.py" ] || case $(ls "$home") in '' | models) true ;; *) false ;; esac || stop "$home is there already, but it is not pes."
}

tools() {                                       # looks for them; a full Xcode has them, too. Nothing is tried: without them, python3, clang++ and git only open Apple's window
    dev=$(xcode-select -p 2> /dev/null) || dev=
    [ -n "$dev" ] && { [ -x "$dev/usr/bin/clang++" ] || [ -x "$dev/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang++" ]; }
}

lost() {
    stop "macOS looks for the Command Line Tools in a folder without them:
  $dev
This sets it right and asks for your password. Then $again:
  sudo xcode-select --reset"
}

bring() {                                       # Apple's window installs the tools. What it asks, above all about the license, is for the person to answer
    case $dev in *.app/*) lost ;; esac          # an Xcode that was deleted or moved. New tools would not change where macOS looks
    terminal && [ -z "${SSH_CONNECTION:-}${SSH_TTY:-}" ] || stop "the Command Line Tools of Xcode are missing.
Run this in a Terminal on the Mac itself, then install pes again:
  xcode-select --install"
    echo "The Command Line Tools are missing. Apple's own window asks to install them."
    said=$(xcode-select --install 2>&1) || said="error: $said"      # where no window can open, it says "error" but ends with 0
    case $said in
        *"already installed"*) [ -d "$dev" ] || lost; stop "the Command Line Tools are damaged. Install them again from
  https://developer.apple.com/download/all
Then $again." ;;
        *error:*) stop "Apple's window cannot be opened. Get the Command Line Tools from
  https://developer.apple.com/download/all
Then $again. This is what xcode-select says:
  ${said#error: }" ;;
    esac
    trap 'printf "\nStopped. If Apple'\''s window is still at work, let it finish.\nThen $again.\n"; exit 130' INT
    n=0; gone=0; most=30; own=                  # a minute for the window to open, a few seconds after it was closed
    until tools && fit; do                      # python3, too, because the files do not arrive all at once
        if pgrep -f "MacOS/Install Command Line Developer Tools" > /dev/null; then gone=0; most=3; else gone=$((gone + 1)); fi
        if [ $gone -ge $most ]; then
            tools && break; echo; [ -z "$dev" ] || [ -d "$dev" ] || lost; stop "Apple's window is closed, but the tools are not there.
To go on, $again. The tools are also at
  https://developer.apple.com/download/all"
        fi
        [ $((n % 30)) != 0 ] || printf '\rWaiting until they are installed, %s min so far. Ctrl+C stops this. ' $((n / 30)); n=$((n + 1)); sleep 2
    done
    trap - INT; printf '\r%-72s\n' "The Command Line Tools are there."
}

py() { if [ "$own" ]; then python3 "$@"; else /usr/bin/arch -arm64 "$dev/usr/bin/python3" "$@"; fi; }      # own: the first one in the PATH. Otherwise the one of the tools

fit() { py -S -c 'import os, sys; sys.exit(sys.version_info < (3, 9) or os.uname()[4] != "arm64")' > /dev/null 2>&1 < /dev/null; }      # can pes use it? The script pes asks the same

need() {
    tools || bring
    own=1; fit || { own=; fit && echo "Your python3 cannot be used, so pes takes the one of the Command Line Tools."; } || stop "pes needs python3 for Apple chips, 3.9 or newer.
Update the Command Line Tools with Software Update in System Settings, or get
Python from https://www.python.org/downloads. Then $again."
    said=$(clang++ --version 2>&1 < /dev/null) || stop "clang++ does not start. This is what it says:
$said
When that is solved, $again."
}

get() {                                         # the program from GitHub into $home. Everything else in there stays, above all models/
    tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
    echo "Getting pes ..."
    curl -fsSL "$archive" | tar -xz -C "$tmp" --strip-components 1 || stop "the download failed. If GitHub cannot be reached, try again later."
    [ -f "$tmp/app/pes.py" ] && [ -f "$tmp/pes" ] || stop "the download is not complete."
    mkdir -p "$home"
    for f in "$tmp"/* "$tmp"/.gitignore; do n=${f##*/}; [ -e "$f" ] && [ "$n" != models ] || continue; rm -rf "${home:?}/$n"; mv "$f" "$home/$n"; done
    rm -rf "$tmp"; trap - EXIT
}

models() {                                      # for the question: first the names that this Mac can download, then the table. Nothing if a model is complete
    py -c 'import sys; sys.path[0] = sys.argv[1]
import os, shutil, computer, memory, models, pull
GB, can, full, L, most = computer.GB, [], [], [], memory.ram_budget(computer.mac(), None)[1]
def free(d): return shutil.disk_usage(d).free if os.path.exists(d) else free(os.path.dirname(d))
for k, M in models.MODELS.items():
    if models.state(k) == "ready": sys.exit()
    d = models.goal(k); more = M["gb"] * GB - models.size(d) + pull.SPARE - free(d); no = models.chip(k) or "needs a Mac with more memory" * (most < M["least"])
    if not no: (full if more > 0 else can).append(k); no = f"needs {more / GB:.1f} GB more free space" if more > 0 else ""
    L.append("  {:11}{:17}{:>2} GB      ".format(k, M["name"], M["gb"]) + (no or "{} to {} GB".format(*M["ram"]) + ", partly here" * (models.state(k) == "part")))
print(*can); print(f"{free(models.PLACES[0]) / GB:.0f} GB are free on this disk, and {pull.SPARE // GB} GB have to stay free.", "", "  {:11}{:17}{:11}Memory".format("Name", "Model", "Download"), *L, sep="\n")
if not can: print(f"\nMake room for a model, then get it with: pes pull {full[0]}" if full else "\nThis Mac cannot run any of these models.")' "$home/app" 2> /dev/null
}

offer() {                                       # a model, if there is none yet, and then a chat with it. pes pull itself asks about the license and looks at the space once more
    terminal && list=$(models) && [ -n "$list" ] || return 0
    can=$(echo "$list" | head -n 1); echo; echo "$list" | tail -n +2
    [ -n "$can" ] || return 1                   # the last line of the list says why
    echo; a=
    case $can in
        *' '*) while :; do
            printf 'Download a model now? Write its name, or press Enter for no: ' > /dev/tty; read -r a < /dev/tty || a=
            case $a in '' | n | N | no | No | NO) return 0 ;; esac
            case " $can " in *" $a "*) break ;; esac; echo "These can be downloaded: $can"
        done ;;
        *) yes "Download $can now?" || return 0; a=$can ;;
    esac
    "$home/pes" pull "$a" < /dev/tty || exit $?
    exec "$home/pes" chat "$a" < /dev/tty
}

main() {
    set -eu
    archive=${PES_ARCHIVE:-https://github.com/mikelou1/pes/archive/refs/heads/main.tar.gz}; home=${PES_HOME:-$HOME/.pes}; here=
    case $0 in *install.sh) here=$(cd "$(dirname "$0")" && pwd -P); [ -f "$here/app/pes.py" ] && home=$here || here= ;; esac

    if [ "${1:-}" = --uninstall ]; then
        n=0; IFS=:; for d in $PATH:$HOME/.local/bin; do if ours "$d/pes" && [ "$(readlink "$d/pes")" = "$home/pes" ]; then rm "$d/pes"; echo "Removed $d/pes"; n=1; fi; done; unset IFS
        [ $n = 1 ] || echo "There is no link to remove."
        echo "The program is still in $home"; seen=:
        for d in "${PES_MODELS:-}" "$HOME/.pes/models" "$home/models"; do
            case $seen in *":$d:"*) continue ;; esac; seen=$seen$d:
            [ -z "$d" ] || [ -z "$(find "$d/" -size +1000k 2> /dev/null | head -n 1)" ] || echo "Models are still in $d"
        done
        echo "Delete these folders to remove them, too."; return
    fi
    [ $# = 0 ] || stop "the only option is --uninstall."
    if [ -n "$here" ]; then again="run install.sh again"; else again="run the same line again"; fi
    check; need
    [ -n "$here" ] || get

    dir=; found=; IFS=:
    for d in $PATH; do if [ -z "$found" ] && ours "$d/pes"; then found=$d; fi; done                            # the one from last time
    for d in /opt/homebrew/bin /usr/local/bin "$HOME/.local/bin" "$HOME/bin"; do case ":$PATH:" in *":$d:"*) if [ -z "$dir" ] && [ -d "$d" ] && [ -w "$d" ]; then dir=$d; fi ;; esac; done; unset IFS
    dir=${found:-${dir:-$HOME/.local/bin}}
    [ ! -e "$dir/pes" ] && [ ! -L "$dir/pes" ] || ours "$dir/pes" || stop "there is another program called pes: $dir/pes"
    mkdir -p "$dir"; ln -sfn "$home/pes" "$dir/pes" 2> /dev/null || stop "$dir/pes cannot be changed."
    echo "pes is ready: $dir/pes"

    case ":$PATH:" in *":$dir:"*) ;; *)
        line="export PATH=\"\$HOME/.local/bin:\$PATH\""
        if grep -qsF "$line" "$HOME/.zprofile"; then echo "Open a new Terminal window to use it."
        elif terminal && case ${SHELL:-} in */zsh) true ;; *) false ;; esac && echo "Your shell does not look into $dir yet." && yes "Add this line to ~/.zprofile?   $line"; then printf '\n%s\n' "$line" >> "$HOME/.zprofile"; echo "Added. Open a new Terminal window to use it."
        else echo "Your shell does not look into $dir yet. Add this line to ~/.zprofile, then open a new Terminal window:"; echo "  $line"; fi ;;
    esac
    offer || return 0
    if [ "$(sysctl -n hw.optional.arm.FEAT_I8MM 2> /dev/null)" = 1 ]; then echo "Next: pes chat qwen4"
    else echo "Next: pes chat mistral5 (Qwen4 needs an M2 or newer)"; fi
}

main "$@"
