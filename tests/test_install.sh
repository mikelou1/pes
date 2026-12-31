#!/bin/zsh
# install.sh with a home folder and a PATH of its own: nothing outside a temporary folder changes.   zsh tests/test_install.sh
# From "Apple's tools" on, xcode-select, python3 and clang++ are stand-ins, and the real ones are not in the PATH. So Apple's window never opens.
[ -n "$ZSH_VERSION" ] || exec zsh "$0" "$@"
R=${0:A:h:h}; T=$(mktemp -d); T=${T:A}; trap 'kill $W 2> /dev/null; rm -rf $T' EXIT; bad=0; n=0; S=/usr/bin:/bin:/usr/sbin
ok() { n=$((n + 1)); if eval "$2"; then echo "ok    $1"; else echo "WRONG $1"; echo "$o" | sed 's/^/        /'; bad=$((bad + 1)); fi }
copy() { mkdir -p "$1"; (cd $R; COPYFILE_DISABLE=1 tar -cf - --exclude models --exclude .git --exclude __pycache__ --exclude pes-engine .) | tar -xf - -C "$1"; }
go() { h=$1 p=$2; shift 2; o=$(env -i HOME=$h PATH=$p SHELL=/bin/zsh $X "$@" 2>&1 < /dev/null); c=$?; }

copy "$T/a copy/pes"; I="$T/a copy/pes/install.sh"; mkdir -p $T/h1/bin $T/h2 $T/h3/bin $T/h4 $T/h5/bin $T/other
for s in /bin/sh /bin/dash; do
    rm -f $T/h1/bin/pes; go $T/h1 $T/h1/bin:$S $s $I; ok "$s: link in a folder of the PATH" '[[ $c = 0 && $(readlink $T/h1/bin/pes) = "$T/a copy/pes/pes" ]]'; done
go $T/h1 $T/h1/bin:$S pes pull; ok "the command runs from there" '[[ $c = 0 && $o = *qwen4*mistral5* ]]'
go $T/h1 $T/h1/bin:$S /bin/sh $I; ok "a second time changes nothing" '[[ $c = 0 && $(ls $T/h1/bin) = pes ]]'
go $T/h2 $S /bin/sh $I; ok "no folder in the PATH: ~/.local/bin, and only shows the line" '[[ $c = 0 && -L $T/h2/.local/bin/pes && ! -e $T/h2/.zprofile && $o = *"export PATH="* ]]'
go $T/h2 $S /bin/sh $I --uninstall; ok "--uninstall removes that link" '[[ $c = 0 && ! -L $T/h2/.local/bin/pes && -f "$T/a copy/pes/app/pes.py" ]]'
print '#!/bin/sh' > $T/h3/bin/pes; chmod +x $T/h3/bin/pes; go $T/h3 $T/h3/bin:$S /bin/sh $I; ok "another program called pes: stops and leaves it" '[[ $c = 1 && ! -L $T/h3/bin/pes && $o = *"another program"* ]]'
go $T/h3 $T/h3/bin:$S /bin/sh $I --uninstall; ok "--uninstall leaves it, too" '[[ -f $T/h3/bin/pes ]]'

mkdir -p $T/web/pes-main; copy $T/web/pes-main; (cd $T/web; tar -czf main.tar.gz pes-main; cp $R/install.sh .); N=$(python3 -c "import socket; s = socket.socket(); s.bind(('127.0.0.1', 0)); print(s.getsockname()[1])"); python3 -m http.server $N --bind 127.0.0.1 -d $T/web > /dev/null 2>&1 & W=$!; sleep 1
X="PES_ARCHIVE=http://127.0.0.1:$N/main.tar.gz"; C="curl -fsSL http://127.0.0.1:$N/install.sh | sh"
go $T/h4 $S /bin/sh -c $C; ok "through curl: the program is in ~/.pes" '[[ $c = 0 && -f $T/h4/.pes/app/pes.py && $(readlink $T/h4/.local/bin/pes) = $T/h4/.pes/pes ]]'
mkdir -p $T/h4/.pes/models/x; echo 1 > $T/h4/.pes/models/x/f; echo old > $T/h4/.pes/app/pes.py; echo old > $T/h4/.pes/app/gone.py; go $T/h4 $T/h4/.local/bin:$S /bin/sh -c $C
ok "again: new program, no old files, models stay" '[[ $c = 0 && $(cat $T/h4/.pes/models/x/f) = 1 && ! -e $T/h4/.pes/app/gone.py ]] && cmp -s $R/app/pes.py $T/h4/.pes/app/pes.py'
go $T/h4 $T/h4/.local/bin:$S pes pull; ok "and it runs" '[[ $c = 0 && $o = *qwen4* ]]'
mkdir -p $T/h5/.pes; echo mine > $T/h5/.pes/notes; go $T/h5 $T/h5/bin:$S /bin/sh -c $C; ok "a folder ~/.pes that is something else: stops" '[[ $c = 1 && $(ls $T/h5/.pes) = notes ]]'
mkdir -p $T/h5/.pes/models; go $T/h5 $T/h5/bin:$S /bin/sh -c $C; ok "also if it has a folder models" '[[ $c = 1 && $(ls $T/h5/.pes | tr "\n" " ") = "models notes " ]]'
H="$T/a home"; M="$H/.pes/models/Qwen4-35B-A3B-HiRound"; mkdir -p $M $H/bin; head -c 3000000 /dev/zero > $M/experts.bin; echo '{"needs": ["experts.bin"]}' > $M/pes.json; sums() { (cd $H/.pes/models; find . -type f -exec stat -f "%N %z %m %i" {} + | sort); }; was=$(sums)
go $H $H/bin:$S /bin/sh $I; ok "a clone, next to models in ~/.pes: only the link" '[[ $c = 0 && $(ls $H/.pes) = models && $(readlink $H/bin/pes) = "$T/a copy/pes/pes" ]]'
go $H $H/bin:$S /bin/sh $I --uninstall; ok "--uninstall of the clone: says where both are" '[[ $c = 0 && $o = *"program is still in $T/a copy/pes"*"Models are still in $H/.pes/models"* && $(sums) = $was ]]'
go $H $H/bin:$S /bin/sh -c $C; ok "through curl into a ~/.pes with only models: installs, models untouched" '[[ $c = 0 && -f $H/.pes/app/pes.py && $(sums) = $was ]]'
go $H $H/bin:$S pes list; ok "pes list shows that folder" '[[ $c = 0 && $o = *"qwen4 "*"$M"* ]]'
go $H $H/bin:$S /bin/sh $H/.pes/install.sh --uninstall; ok "--uninstall there: the models once, untouched" '[[ $c = 0 && $(echo $o | grep -c "Models are still in") = 1 && $(sums) = $was && ! -L $H/bin/pes ]]'
X="PES_ARCHIVE=http://127.0.0.1:$N/none.tar.gz"; go $T/h1 $T/h1/bin:$S /bin/sh -c $C; ok "no download: stops, nothing half done" '[[ $c = 1 && ! -e $T/h1/.pes ]]'

# Apple's tools. What the stand-ins know is in $Z/s: dev = what `xcode-select -p` prints, says and code = the answer to --install, tools and close = after how many looks the tools come and the window closes, log = what was called
REAL=$(python3 -c 'import sys; print(sys.executable)'); mkdir $T/sys $T/site; for f in /usr/bin/*; do case ${f:t} in python3* | pip3* | clang* | xcode-select | xcodebuild | xcrun | pgrep | git* | cc | c++ | gcc | g++ | make) ;; *) ln -s $f $T/sys ;; esac; done
print -r "import os, shutil
if os.environ.get('FREE'): shutil.disk_usage = lambda d: shutil._ntuple_diskusage(10 ** 12, 0, int(os.environ['FREE']) * 10 ** 9)" > $T/site/sitecustomize.py
Z=$T/z; P=$Z/bin:$T/sys:/bin; copy "$T/b copy/pes"; B="$T/b copy/pes"; print 'import sys; print("STARTED", *sys.argv[1:], sys.stdin.isatty(), sys.stdout.isatty())' > $B/app/pes.py
file() { local k=$T/f/${$(print -r -- $2 | cksum)/ /-}; mkdir -p ${1:h} $T/f; [[ -e $k ]] || { print -r -- "#!/bin/sh"$'\n'$2 > $k; chmod +x $k; }; ln -sfn $k $1; }      # a link to a script. Every script is written once, because macOS looks at new ones for a moment before they start
python() {      # a python3 of some kind. Old and Intel ones only answer the question that pes asks first
    case $2 in
        good) file $1 "case \$1 in -*) ;; *) echo \"$3 python3\" >> $Z/s/log ;; esac; exec $REAL \"\$@\"" ;;
        old) file $1 "[ \"\$1\" = -S ] || exit 9; exec $REAL -S -c \"import sys; sys.version_info = (3, 8, 2); \$3\"" ;;
        Intel) file $1 "[ \"\$1\" = -S ] || exit 9; exec $REAL -S -c \"import os; os.uname = lambda: ['x86_64'] * 5; \$3\"" ;;
        broken) file $1 "echo 'dyld: Library not loaded' >&2; kill -ABRT \$\$" ;;
        half) print '#!/nowhere/python3' > $1; chmod +x $1 ;;
        no) rm -f $1 ;;
    esac; }
scene() {       # new stand-ins. The tools: good, old (with an old python3) or no; then the python3 in the PATH
    rm -rf $T/z; mkdir -p $Z/s $Z/bin $Z/home/bin; : > $Z/s/log; echo 0 > $Z/s/n; echo "xcode-select: note: install requested for command line developer tools" > $Z/s/says; echo 0 > $Z/s/code; echo 1 > $Z/s/i8mm; echo 17179869184 > $Z/s/memsize
    file $Z/bin/xcode-select "case \$1 in -p) cat $Z/s/dev 2> /dev/null || exit 2 ;; --install) echo window >> $Z/s/log; cat $Z/s/says >&2; [ -e $Z/s/hidden ] || : > $Z/s/open; exit \$(cat $Z/s/code) ;; *) echo \"wrong \$*\" >> $Z/s/log ;; esac"
    file $Z/bin/pgrep "[ \"\$2\" = 'MacOS/Install Command Line Developer Tools' ] && [ -e $Z/s/open ]"
    file $Z/bin/sleep "read -r n < $Z/s/n; n=\$((n + 1)); echo \$n > $Z/s/n; [ \"\$n\" != \"\$(cat $Z/s/tools 2> /dev/null)\" ] || { mv $Z/later $Z/dev; echo $Z/dev > $Z/s/dev; }; [ \"\$n\" != \"\$(cat $Z/s/close 2> /dev/null)\" ] || rm $Z/s/open; exec /bin/sleep .02"
    file $Z/bin/sysctl "case \$2 in hw.optional.arm.FEAT_I8MM) cat $Z/s/i8mm ;; hw.memsize) cat $Z/s/memsize ;; *) exec /usr/sbin/sysctl \"\$@\" ;; esac"
    file $Z/bin/sudo "echo sudo >> $Z/s/log"; file $Z/bin/clang++ "exec \"\$(xcode-select -p)/usr/bin/clang++\" \"\$@\""
    local d=$Z/dev k=$1; if [[ $1 = no ]]; then d=$Z/later k=good; else echo $d > $Z/s/dev; fi; python $d/usr/bin/python3 $k tools; file $d/usr/bin/clang++ 'echo clang'; python $Z/bin/python3 $2 own; }
cat > $T/press.py <<'END'
"""press.py TESTS [text keys]... -- command: runs it in a made-up terminal and presses the keys when that text is there"""
import signal, sys, time; signal.signal(signal.SIGINT, signal.default_int_handler); sys.path.insert(0, sys.argv[1]); from screen import Terminal
a = sys.argv[2:]; i = a.index('--'); t = Terminal(a[i + 1:], 200, 60, first=''); end = time.time() + 20
for text, keys in zip(a[:i:2], a[1:i:2]):
    t.read(until=text, most=10)
    if t.code is None: t.type(*keys.split())
while t.code is None and time.time() < end: t.read(.2)
print(t.screen.text().strip('\n')); c = 99 if t.code is None else t.code; t.close(); sys.exit(c if c >= 0 else 128 - c)
END
tty() { local K=(); while [[ $1 != -- ]]; do K+=($1); shift; done; shift; o=$($REAL $T/press.py $R/tests $K -- /usr/bin/env -i HOME=$Z/home PATH=$Z/home/bin:$P SHELL=/bin/zsh TERM=xterm FREE=${FREE:-200} PYTHONPATH=$T/site $X "$@" 2>&1); c=$?; all+=$'\n'$o; }
gone() { go $Z/home $Z/home/bin:$P "$@"; all+=$'\n'$o; }      # the same without a terminal
log() { echo ${(j:, :)${(f)"$(<$Z/s/log)"}}; }
Q='Write its name, or press Enter for no:'; WAIT='Waiting until they are installed, 0 min so far. Ctrl+C stops this.'; MISS="The Command Line Tools are missing. Apple's own window asks to install them."; CLOSED="Not possible: Apple's window is closed, but the tools are not there."; all=; X=; NL=$'\n'

for s in /bin/sh /bin/dash; do
    scene good good; gone $s $B/install.sh; ok "$s: the tools are there: says nothing about them" '[[ $c = 0 && $o = "pes is ready: $Z/home/bin/pes${NL}Next: pes chat qwen4" && -z $(log) ]]'
    scene no good; echo 6 > $Z/s/tools; tty $Q enter -- $s $B/install.sh; ok "$s: no tools: opens Apple's window, waits, goes on by itself" '[[ $c = 0 && $o = "$MISS${NL}The Command Line Tools are there."*"${NL}pes is ready: $Z/home/bin/pes"*Next:* && $(log) = window && $(<$Z/s/n) = 6 ]]'
    scene no good; tty $WAIT stop -- $s $B/install.sh; ok "$s: Ctrl+C while it waits" '[[ $c = 130 && $o = "$MISS$NL$WAIT"*"${NL}Stopped. If "*"${NL}Then run install.sh again." && ! -L $Z/home/bin/pes ]]'
    scene no good; echo 3 > $Z/s/close; tty -- $s $B/install.sh; ok "$s: the window is closed" '[[ $c = 1 && $o = *"$NL$CLOSED${NL}To go on, run install.sh again."* && $(<$Z/s/n) = 5 && ! -L $Z/home/bin/pes ]]'
    scene no good; : > $Z/s/hidden; tty -- $s $B/install.sh; ok "$s: no window comes up: ends after a minute" '[[ $c = 1 && $o = *"$CLOSED"* && $(<$Z/s/n) = 29 ]]'
    scene no good; gone $s $B/install.sh; ok "$s: no tools and no terminal: only the command" '[[ $c = 1 && $o = "Not possible: the Command Line Tools of Xcode are missing."*"$NL  xcode-select --install" && -z $(log) ]]'
    X="SSH_CONNECTION=10.0.0.2 50000 10.0.0.1 22"; tty -- $s $B/install.sh; X=; ok "$s: the same over ssh" '[[ $c = 1 && $o = "Not possible: the Command Line Tools of Xcode are missing."*"$NL  xcode-select --install" && -z $(log) ]]'
done
scene no good; echo 'xcode-select: error: no install could be requested (perhaps no UI is present)' > $Z/s/says; tty -- /bin/sh $B/install.sh; ok "xcode-select cannot open the window and ends with 0" '[[ $c = 1 && $o = *"window cannot be opened"*"no UI is present"* && $(<$Z/s/n) = 0 ]]'
scene no good; echo 'xcode-select: not today' > $Z/s/says; echo 1 > $Z/s/code; tty -- /bin/sh $B/install.sh; ok "xcode-select fails with other words" '[[ $c = 1 && $o = *"window cannot be opened"*"$NL  xcode-select: not today" ]]'
scene no good; echo 'xcode-select: note: Command line tools are already installed. Use "Software Update"' > $Z/s/says; echo 1 > $Z/s/code; echo $Z/gone > $Z/s/dev; tty -- /bin/sh $B/install.sh; ok "the tools are there, but macOS looks in a folder that is gone" '[[ $c = 1 && $o = *"in a folder without them:$NL  $Z/gone$NL"*"sudo xcode-select --reset" && $(log) = window ]]'
mkdir $Z/gone; tty -- /bin/sh $B/install.sh; ok "the tools are there, but not complete" '[[ $c = 1 && $o = *"are damaged"* ]]'
scene no good; echo "$T/Old Xcode.app/Contents/Developer" > $Z/s/dev; for t in gone tty\ --; do ${=t} /bin/sh $B/install.sh; ok "a deleted Xcode (${t% --}): says how to set it right, opens nothing" '[[ $c = 1 && $o = *"Old Xcode.app"*"sudo xcode-select --reset" && -z $(log) ]]'; done
scene no good; echo $Z/dev > $Z/s/dev; echo 4 > $Z/s/tools; tty $Q enter -- /bin/sh $B/install.sh; ok "tools that an update of macOS deleted: the window brings them back" '[[ $c = 0 && $o = *"tools are there."*"pes is ready"* || $c = 0 && $o = *"Tools are there."*"pes is ready"* && $(log) = window ]]'
scene no no; echo 6 > $Z/s/tools; rm $Z/later/usr/bin/python3; echo 9 > $Z/s/close; tty -- /bin/sh $B/install.sh; ok "clang++ comes, but no python3: waits for the end of the window, then says so" '[[ $c = 1 && $o = *"pes needs python3 for Apple chips, 3.9 or newer."* && $(<$Z/s/n) = 11 ]]'
scene good good; mkdir -p $Z/x.app/Toolchains/XcodeDefault.xctoolchain/usr/bin; mv $Z/dev/usr/bin/clang++ $Z/x.app/Toolchains/XcodeDefault.xctoolchain/usr/bin; echo $Z/x.app > $Z/s/dev; file $Z/bin/clang++ "echo clang"; gone /bin/sh $B/install.sh; ok "a full Xcode counts" '[[ $c = 0 && $o = "pes is ready"* ]]'
file $Z/bin/clang++ "echo 'You have not agreed to the Xcode license agreements.' >&2; exit 69"; gone /bin/sh $B/install.sh; ok "an Xcode whose license nobody has accepted: passes on what clang++ says" '[[ $c = 1 && $o = *"clang++ does not start"*"${NL}You have not agreed"* ]]'

# python3 in the PATH and the one of the tools, for install.sh and for pes itself ($I is in a copy with the real program)
OLD="Not possible: pes needs python3 for Apple chips, 3.9 or newer.$NL"
for k in good old Intel broken half no; do
    own=; [[ $k != good ]] || own=1
    scene good $k; for s in /bin/sh /bin/dash; do gone $s $I; ok "$s: python3: $k, tools: good" '[[ $c = 0 && $o = ${${own:+"pes is ready"}:-"Your python3 cannot be used, so pes takes the one of the Command Line Tools."}* ]]'; done
    gone pes list; ok "pes, the same" '[[ $c = 0 && $o = "qwen4 "* && $(log) = "${${own:+own}:-tools} python3" ]]'
    scene old $k; gone /bin/sh $I; ok "python3: $k, tools: old" 'if [[ $own ]]; then [[ $c = 0 && $o = "pes is ready"* ]]; else [[ $c = 1 && $o = "$OLD"* && ! -L $Z/home/bin/pes ]]; fi'
    gone ${I:h}/pes list; ok "pes, the same" 'if [[ $own ]]; then [[ $c = 0 && $(log) = "own python3" ]]; else [[ $c = 1 && $o = "$OLD"* ]]; fi'
    scene no $k; gone ${I:h}/pes list; ok "pes, python3: $k, tools: none" 'if [[ $own ]]; then [[ $c = 0 ]]; else [[ $c = 1 && $o = *"no python3 that pes can use"*"xcode-select --install" && -z $(log) ]]; fi'
done

# the question about a model
scene good good; tty $Q enter -- /bin/sh $B/install.sh; ok "a model: Enter means no" '[[ $c = 0 && $o = *"200 GB are free on this disk"*"  qwen4      Qwen4-35B-A3B    37 GB      4 to 8 GB$NL  mistral5   Mistral 5 Nano   54 GB "*"$NL${NL}Download a model now? $Q${NL}Next: pes chat qwen4" && $o != *STARTED* ]]'
mkdir $T/cwd; echo 'print("wrong file"); raise SystemExit' | tee $T/cwd/json.py > $T/cwd/shutil.py; cd $T/cwd; tty $Q "y enter" 'can be downloaded:' "mistral5 enter" -- /bin/dash $B/install.sh; cd $R; ok "y asks again, a name starts pes pull in the terminal, then the chat" '[[ $c = 0 && $o = *"These can be downloaded: qwen4 mistral5"*"${NL}STARTED pull mistral5 True True${NL}STARTED chat mistral5 True True" ]]'
X=HF_ENDPOINT=http://127.0.0.1:9; tty $Q "qwen4 enter" -- /bin/sh $I; X=; ok "the real pes pull, without a network" '[[ $c = 1 && $o = *"$Q qwen4${NL}Not possible: http://127.0.0.1:9 cannot be reached"* && $o != *Memory*Quality* ]]'
echo 0 > $Z/s/i8mm; tty '[y/N]' enter -- /bin/sh $B/install.sh; ok "an M1: only the other model, and no by default" '[[ $c = 0 && $o = *"qwen4      Qwen4-35B-A3B    37 GB      needs an M2 or newer"*"Download mistral5 now? [y/N]"*"Next: pes chat mistral5"* && $o != *STARTED* ]]'
tty '[y/N]' "y enter" -- /bin/sh $B/install.sh; ok "and yes" '[[ $c = 0 && $o = *"STARTED pull mistral5 True True${NL}STARTED chat mistral5 True True" ]]'
echo 6442450944 > $Z/s/memsize; tty -- /bin/sh $B/install.sh; ok "an M1 with too little memory: no question" '[[ $c = 0 && $o = *"needs a Mac with more memory"*"${NL}This Mac cannot run any of these models." ]]'
echo 1 > $Z/s/i8mm; FREE=50 tty '[y/N]' enter -- /bin/sh $B/install.sh; ok "50 GB free and little memory: qwen4" '[[ $c = 0 && $o = *"Download qwen4 now? [y/N]"* ]]'
echo 17179869184 > $Z/s/memsize; FREE=20 tty -- /bin/sh $B/install.sh; ok "too little disk: says how much is missing, no question" '[[ $c = 0 && $o = *"needs 27.0 GB more free space"*"needs 44.0 GB more free space"*"${NL}Make room for a model, then get it with: pes pull qwen4" ]]'
gone /bin/sh $B/install.sh; ok "no terminal: no question" '[[ $c = 0 && $o = "pes is ready: $Z/home/bin/pes${NL}Next: "* && $o != *$NL*$NL* ]]'
M=$Z/home/.pes/models/Qwen4-35B-A3B-HiRound; mkdir -p $M/.pull; tty $Q enter -- /bin/sh $B/install.sh; ok "a download that was interrupted: asks" '[[ $c = 0 && $o = *"4 to 8 GB, partly here"*"$Q"* ]]'
rmdir $M/.pull; echo '{"needs": ["experts.bin"]}' > $M/pes.json; echo 1 > $M/experts.bin; tty -- /bin/sh $B/install.sh; ok "a complete model: no question" '[[ $c = 0 && $o = "pes is ready: $Z/home/bin/pes${NL}Next: pes chat qwen4" ]]'

# the one line, with everything missing, and again as an update
X="PES_ARCHIVE=http://127.0.0.1:$N/main.tar.gz"; scene no old; echo 40 > $Z/s/tools; tty $Q "n enter" -- /bin/dash -c "curl -fsSL http://127.0.0.1:$N/install.sh | dash"; ok "the one line: tools, program, question" '[[ $c = 0 && $o = "$MISS${NL}The Command Line Tools are there."*"${NL}Your python3 cannot be used, so pes takes the one of the Command Line Tools.${NL}Getting pes ...${NL}pes is ready: $Z/home/bin/pes"*"Next: "* && $(log) = window && -f $Z/home/.pes/app/pes.py ]]'
M=$Z/home/.pes/models/Qwen4-35B-A3B-HiRound; mkdir -p $M; echo '{"needs": ["experts.bin"]}' > $M/pes.json; echo 1 > $M/experts.bin; echo old > $Z/home/.pes/app/pes.py; tty -- /bin/sh -c $C; ok "the one line again: updates, asks nothing" '[[ $c = 0 && $o != *$Q* && $(<$M/experts.bin) = 1 ]] && cmp -s $R/app/pes.py $Z/home/.pes/app/pes.py'
scene no good; tty $WAIT stop -- /bin/sh -c $C; ok "the one line, stopped while it waits" '[[ $c = 130 && $o = *"Then run the same line again." && ! -e $Z/home/.pes ]]'
scene no good; mkdir $Z/home/.pes; echo mine > $Z/home/.pes/notes; tty -- /bin/sh -c $C; ok "another folder ~/.pes: stops before it asks for the tools" '[[ $c = 1 && $o = "Not possible: "*"it is not pes." && -z $(log) ]]'
o=$(print -r -- $all | grep -vF -e $T -e HF_ENDPOINT | awk 'length > 79' | sort -u); ok "no line is longer than 79 signs" '[[ -z $o ]]'
echo "$((n - bad)) of $n right"; exit $((bad > 0))
