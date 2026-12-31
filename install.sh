#!/bin/sh
# Makes `pes` a command. In a copy of the repository it only sets a link to it. On its own (curl ... | sh) it first gets the program into ~/.pes. The models come later, with `pes pull`.
# Run it again to update. --uninstall removes the link. It never needs sudo, and it never touches the models.
# pes needs only the Command Line Tools from Apple, which bring python3 and clang++. If they are missing, Apple's own window installs them.

stop() { echo "Not possible: $1" >&2; exit 1; }

terminal() { [ -t 1 ] && (: < /dev/tty) 2> /dev/null; }

yes() { printf '%s [Y/n] ' "$1" > /dev/tty; read -r a < /dev/tty || a=n; case $a in '' | y | Y | yes | Yes | YES) return 0 ;; esac; return 1; }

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

    pes=pes; now="Now get a model and start it:"
    case ":$PATH:" in *":$dir:"*) ;; *)
        line="export PATH=\"\$HOME/.local/bin:\$PATH\""; new="Open a new Terminal window, then get a model and start it:"
        if grep -qsF "$line" "$HOME/.zprofile"; then now=$new
        else
            printf '\nYour shell does not look into that folder yet, so it does not find pes.\nThis line in ~/.zprofile changes that:\n  %s\n' "$line"
            if terminal && case ${SHELL:-} in */zsh) true ;; *) false ;; esac && yes "Add it now? Without it, you have to type the whole path."; then printf '\n%s\n' "$line" >> "$HOME/.zprofile"; now=$new
            else pes="~/.local/bin/pes"; fi
        fi ;;
    esac
    [ -z "$found" ] || return 0                 # only an update
    if [ "$(sysctl -n hw.optional.arm.FEAT_I8MM 2> /dev/null)" = 1 ]; then m=qwen4; else m=mistral5; fi      # Qwen4 needs an M2 or newer
    printf '\n%s\n  %s pull %s\n  %s chat\n' "$now" "$pes" $m "$pes"
}

main "$@"
