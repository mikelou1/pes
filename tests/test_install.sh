#!/bin/zsh
# install.sh with a home folder and a PATH of its own: nothing outside a temporary folder changes.   zsh tests/test_install.sh
[ -n "$ZSH_VERSION" ] || exec zsh "$0" "$@"
R=${0:A:h:h}; T=$(mktemp -d); T=${T:A}; trap 'kill $W 2> /dev/null; rm -rf $T' EXIT; bad=0; n=0; S=/usr/bin:/bin:/usr/sbin
ok() { n=$((n + 1)); if eval "$2"; then echo "ok    $1"; else echo "WRONG $1"; echo "$o" | sed 's/^/        /'; bad=$((bad + 1)); fi }
copy() { mkdir -p "$1"; (cd $R; COPYFILE_DISABLE=1 tar -cf - --exclude models --exclude .git --exclude __pycache__ --exclude pes-engine .) | tar -xf - -C "$1"; }
go() { h=$1 p=$2; shift 2; o=$(env -i HOME=$h PATH=$p SHELL=/bin/zsh ${X:-A=1} "$@" 2>&1 < /dev/null); c=$?; }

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
X="PES_ARCHIVE=http://127.0.0.1:$N/none.tar.gz"; go $T/h1 $T/h1/bin:$S /bin/sh -c $C; ok "no download: stops, nothing half done" '[[ $c = 1 && ! -e $T/h1/.pes ]]'
echo "$((n - bad)) of $n right"; exit $((bad > 0))
