#!/bin/sh
# Makes `pes` a command. In a copy of the repository it only sets a link to it. On its own (curl ... | sh) it first gets the program into ~/.pes.
# Run it again to update. --uninstall removes the link. It never needs sudo, and it never touches the models.

stop() { echo "Not possible: $1" >&2; exit 1; }

terminal() { [ -t 1 ] && (: < /dev/tty) 2> /dev/null; }

yes() { printf '%s [y/N] ' "$1" > /dev/tty; read -r a < /dev/tty || a=; case $a in y | Y | yes | Yes | YES) return 0 ;; esac; return 1; }

ours() { [ -L "$1" ] && t=$(readlink "$1") && [ "${t##*/}" = pes ] && { [ -f "${t%/*}/app/pes.py" ] || [ "$t" = "$home/pes" ]; }; }      # a link to a copy of this program

check() {
    [ "$(uname -s)" = Darwin ] || stop "this version of pes is for Macs."
    [ "$(sysctl -n hw.optional.arm64 2> /dev/null)" = 1 ] || stop "pes needs a Mac with an Apple chip."
    xcode-select -p > /dev/null 2>&1 || stop "the Command Line Tools of Xcode are missing. Get them with: xcode-select --install"
    command -v python3 > /dev/null || stop "python3 is missing. It comes with the Command Line Tools: xcode-select --install"
    python3 -c 'import sys; sys.exit(sys.version_info < (3, 9))' || stop "python3 is older than 3.9."
}

get() {                                         # the program from GitHub into $home. Everything else in there stays, above all models/
    [ ! -e "$home" ] || [ -f "$home/app/pes.py" ] || case $(ls "$home") in '' | models) true ;; *) false ;; esac || stop "$home is there already, but it is not pes."
    tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
    echo "Getting pes ..."
    curl -fsSL "$archive" | tar -xz -C "$tmp" --strip-components 1 || stop "the download failed. If GitHub cannot be reached, try again later."
    [ -f "$tmp/app/pes.py" ] && [ -f "$tmp/pes" ] || stop "the download is not complete."
    mkdir -p "$home"
    for f in "$tmp"/* "$tmp"/.gitignore; do n=${f##*/}; [ -e "$f" ] && [ "$n" != models ] || continue; rm -rf "${home:?}/$n"; mv "$f" "$home/$n"; done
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
    check
    IFS=:; for d in $PATH; do if [ -e "$d/pes" ] || [ -L "$d/pes" ]; then ours "$d/pes" || stop "there is another program called pes: $d/pes"; fi; done; unset IFS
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
    if [ "$(sysctl -n hw.optional.arm.FEAT_I8MM 2> /dev/null)" = 1 ]; then echo "Next: pes pull qwen4, then pes serve qwen4"
    else echo "Next: pes pull mistral5, then pes serve mistral5 (Qwen4 needs an M2 or newer)"; fi
}

main "$@"
