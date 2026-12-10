#!/bin/bash
# Copyright (c) 2026 Ulrich Steinwandel
# Author: Ulrich Steinwandel (uli@mpa-garching.mpg.de)
# Install the stellar evolution tables of stella-tables (github.com/Ulli1991/stella-tables) into PREFIX. By default the
# commit pinned below; --latest (or STELLA_TABLES_REF=<branch or commit>) takes another one. stella_tables.stamp in PREFIX
# records the commit, where the files came from and the content hash of every file; GIZMO prints that commit and checks the
# files against those hashes at startup. Run it where you build, before any run: GIZMO itself never builds or fetches tables.
#   get_stella_tables.sh [--latest] [--update] [PREFIX]
#   (no option)          install the pinned commit into an empty PREFIX; a PREFIX holding another commit is only reported
#   --latest             the newest commit of STELLA_TABLES_BRANCH (default main) instead of the pin
#   --update             replace an install of another commit (the old one is kept as PREFIX.prev, and put back if the
#                        new one cannot take its place); a run keeps the tables it started with, so update only while no run
#                        reads PREFIX
#   PREFIX               install directory (default: $STELLA_TABLES_PREFIX, else ~/.stella-tables/<commit or branch>)
#   STELLA_TABLES_REF    a branch or full 40-character commit to install instead of the pin
#   STELLA_TABLES_REPO   git URL or local path (default: the public GitHub repository)
#   source of the files: the prebuilt release tables-<commit> if there is one (STELLA_TABLES_RELEASES), else a build from
#                        source in STELLA_TABLES_DIR (default PREFIX.src, locked while in use; build/ is rebuilt from scratch;
#                        needs the build environment stella-tables checks)
#   STELLA_TABLES_FROM   copy already-built tables from this directory instead (an install, or a stella-tables build/);
#                        the commit is taken from its stella_tables.stamp or its stella-tables clone, else "unknown"; with a
#                        stamp, the copies must have the hashes it records
#   PYTHON               python with numpy and h5py, for the hashes (default: python3)
# Parameter file: StellarTablesFile PREFIX/stellar_tables_unified.hdf5 (the wind table is read from the same directory).
set -euo pipefail
PIN=2df35a88922d23d14eb988cc16b4d1a2cd5e1dfd   # stella-tables commit installed by default
GIZMO="$(cd "$(dirname "$0")/.." && pwd)"
UPDATE=0; LATEST=0
usage() { echo "usage: get_stella_tables.sh [--latest] [--update] [PREFIX]" >&2; exit 2; }
while [ $# -gt 0 ]; do case "$1" in
    --update) UPDATE=1;;
    --latest) LATEST=1;;
    -*) usage;;
    *) break;; esac; shift; done
[ $# -le 1 ] || usage
BRANCH="${STELLA_TABLES_BRANCH:-main}"
REF="${STELLA_TABLES_REF:-}"; [ "$LATEST" = 1 ] && REF="${REF:-$BRANCH}"; REF="${REF:-$PIN}"
REPO="${STELLA_TABLES_REPO:-https://github.com/Ulli1991/stella-tables.git}"
RELEASES="${STELLA_TABLES_RELEASES:-https://github.com/Ulli1991/stella-tables/releases/download}"
is_sha() { [[ "$1" =~ ^[0-9a-f]{40}$ ]]; }
if [[ "$REF" =~ ^[0-9a-f]{7,39}$ ]]; then
    echo "get_stella_tables: $REF looks like a short commit; give the full 40-character commit (or a branch name)" >&2; exit 2
fi
if is_sha "$REF"; then LABEL="${REF:0:7}"; else LABEL="$REF"; fi
PREFIX="${1:-${STELLA_TABLES_PREFIX:-$HOME/.stella-tables/$LABEL}}"
if [ -n "${PYTHON:-}" ]; then PY="$PYTHON"; else
    PY=python3
    if ! python3 -I -c "import h5py, numpy" 2>/dev/null; then   # same isolation as the hash check (-I hides user site-packages)
        [ -f /etc/profile.d/modules.sh ] && source /etc/profile.d/modules.sh
        if type module >/dev/null 2>&1 && module load python-waterboa >/dev/null 2>&1; then PY="$(command -v python3)"; fi
    fi
fi
FILES=(stellar_tables_unified.hdf5 stellar_wind_cumulative.hdf5)
die() { echo "get_stella_tables: $*" >&2; exit 1; }
stamp() { [ -f "$1/stella_tables.stamp" ] || return 0; sed -n "s/^$2: //p" "$1/stella_tables.stamp" | head -1; }
complete() { local f; for f in "${FILES[@]}"; do [ -s "$1/$f" ] || return 1; done; [ -f "$1/stella_tables.stamp" ]; }
# a command limit where one exists (GNU timeout, Homebrew gtimeout), otherwise none
if command -v timeout >/dev/null 2>&1; then TMO=(timeout 60); elif command -v gtimeout >/dev/null 2>&1; then TMO=(gtimeout 60); else TMO=(); fi

mkdir -p "$(dirname "$PREFIX")"; PREFIX="$(cd "$(dirname "$PREFIX")" && pwd)/$(basename "$PREFIX")"
NEW="$PREFIX.new.$$"; HOST="$(hostname)"; ME="$HOST $$"; LOCKS=(); STALE=(); MOVED=0
# Locks are directories (mkdir is atomic on every file system, flock is not across nodes); LOCK/owner holds "host pid",
# written atomically (rename). A lock is taken over only if its owner is on this host and no longer runs, or if it has
# no owner file and is over 10 min old (mtimes come from other nodes' clocks); the takeover renames the lock away (one renamer wins) and checks it moved the lock it
# judged. A lock on another host is waited for, never taken over: pids of other hosts cannot be checked from here.
lock_take() {   # lock_take DIR: wait up to 600 s
    local L="$1" i O OH OP S
    for i in $(seq 1 600); do
        if mkdir "$L" 2>/dev/null; then
            if echo "$ME" > "$L/owner.$$" && mv "$L/owner.$$" "$L/owner"; then LOCKS+=("$L"); return 0; fi
            rm -rf "$L"; die "cannot write $L/owner (disk full or quota?)"
        fi
        O="$(cat "$L/owner" 2>/dev/null || true)"; OH="${O% *}"; OP="${O##* }"; S=""
        if [ -n "$O" ]; then
            if [ "$OH" = "$HOST" ] && [[ "$(LC_ALL=C kill -0 "$OP" 2>&1 || true)" == *"No such process"* ]]; then S=1; fi   # another user's process answers "not permitted": it runs
        elif [ -n "$(find "$L" -maxdepth 0 -mmin +10 2>/dev/null)" ]; then S=1; fi
        if [ -n "$S" ] && mv "$L" "$L.stale.$$" 2>/dev/null; then
            if [ "$(cat "$L.stale.$$/owner" 2>/dev/null || true)" = "$O" ]; then
                echo "get_stella_tables: took over the lock $L left by ${O:-an installer that wrote no owner}"; rm -rf "$L.stale.$$"
            elif [ ! -e "$L" ] && mv "$L.stale.$$" "$L" 2>/dev/null; then :   # it changed hands meanwhile: given back
            else STALE+=("$L.stale.$$"); echo "get_stella_tables: WARNING: moved a lock that had changed hands to $L.stale.$$; its owner may still be installing" >&2; fi
            continue
        fi
        [ "$i" = 1 ] && echo "get_stella_tables: waiting for the installer holding $L (${O:-owner not yet written})"
        sleep 1
    done
    die "$L is held by ${O:-an installer that wrote no owner}; it was not taken over (another host, or still running)"
}
cleanup() {   # only locks still ours
    local L; trap '' INT TERM HUP   # a second signal must not cut this short
    if [ "$MOVED" = 1 ] && [ ! -e "$PREFIX" ] && [ -e "$PREFIX.prev" ]; then   # the old install was moved aside and the new one did not take its place
        if mv "$PREFIX.prev" "$PREFIX"; then echo "get_stella_tables: the previous install is back in $PREFIX" >&2
        else echo "get_stella_tables: the previous install is in $PREFIX.prev" >&2; fi
    elif [ ! -e "$PREFIX" ] && [ -e "$PREFIX.prev" ]; then echo "get_stella_tables: there is no $PREFIX, but an earlier install in $PREFIX.prev; move it back to use it" >&2; fi
    rm -rf "$NEW"
    for L in ${LOCKS[@]+"${LOCKS[@]}"}; do [ "$(cat "$L/owner" 2>/dev/null || true)" = "$ME" ] && rm -rf "$L"; done
    for L in ${STALE[@]+"${STALE[@]}"}; do [ -e "$L" ] && echo "get_stella_tables: left $L (a lock that changed hands; remove it once its owner $(cat "$L/owner" 2>/dev/null || echo '?') has finished)" >&2; done
    return 0
}
trap cleanup EXIT
trap 'exit 1' INT TERM HUP
lock_take "$PREFIX.lock.d"   # one installer at a time per PREFIX

HAVE=""; complete "$PREFIX" && HAVE="$(stamp "$PREFIX" stella-tables)"
if [ -n "${STELLA_TABLES_FROM:-}" ]; then TARGET=""
elif is_sha "$REF"; then TARGET="$REF"
else
    LS=""; if ! LS="$(GIT_TERMINAL_PROMPT=0 ${TMO[@]+"${TMO[@]}"} git ls-remote "$REPO" "refs/heads/$REF" 2>/dev/null)"; then LS=""; fi
    TARGET="$(printf '%s\n' "$LS" | awk -v r="refs/heads/$REF" '$2 == r {print $1}')"
    if [ -z "$TARGET" ] && [ -z "$HAVE" ]; then
        die "cannot ask $REPO for the newest commit of $REF (no network? set STELLA_TABLES_REPO to a local clone, or STELLA_TABLES_FROM)"
    fi
fi
INSTALL=1
if [ -n "$HAVE" ] && [ -n "${STELLA_TABLES_FROM:-}" ] && [ "$UPDATE" = 0 ]; then
    echo "get_stella_tables: $PREFIX holds stella-tables ${HAVE:0:7} ($(stamp "$PREFIX" date)): kept; rerun with --update to replace it with the copy of $STELLA_TABLES_FROM"
    INSTALL=0
elif [ -n "$HAVE" ] && [ -z "$TARGET" ] && [ -z "${STELLA_TABLES_FROM:-}" ]; then
    echo "get_stella_tables: $PREFIX holds stella-tables ${HAVE:0:7} ($(stamp "$PREFIX" date)); $REPO could not be asked for the newest commit of $REF, so it is kept"
    INSTALL=0
elif [ -n "$HAVE" ] && [ -n "$TARGET" ]; then
    if [ "$HAVE" = "$TARGET" ]; then S="as requested"; INSTALL=0
    elif [ "$UPDATE" = 0 ]; then S="NOT the requested ${TARGET:0:7} ($REF): kept; rerun with --update to replace it, or use another PREFIX"; INSTALL=0
    else S="replacing it with ${TARGET:0:7} ($REF)"; fi
    echo "get_stella_tables: $PREFIX holds stella-tables ${HAVE:0:7} ($(stamp "$PREFIX" date)), $S"
elif [ -z "$HAVE" ] && [ -e "$PREFIX" ] && [ -z "${STELLA_TABLES_FROM:-}" ]; then
    echo "get_stella_tables: $PREFIX exists without a complete stamped install; replacing it (the old one is kept as $(basename "$PREFIX").prev)"
fi
if [ "$INSTALL" = 1 ]; then
    rm -rf "$NEW"; mkdir -p "$NEW"
    if [ -n "${STELLA_TABLES_FROM:-}" ]; then
        SRC="$(cd "$STELLA_TABLES_FROM" && pwd)"; ORIGIN="copy of $SRC"
        COMMIT="$(stamp "$SRC" stella-tables)"
        TOP="$(git -C "$SRC" rev-parse --show-toplevel 2>/dev/null || echo "")"   # only a stella-tables clone or its build/
        if [ -z "$COMMIT" ] && [ -n "$TOP" ] && { [ "$TOP" = "$SRC" ] || [ "$TOP/build" = "$SRC" ]; } && [ -x "$TOP/build.sh" ]; then COMMIT="$(git -C "$TOP" rev-parse HEAD)"; fi
        if [ -n "$COMMIT" ] && [ -n "$(git -C "$SRC" status --porcelain -uno 2>/dev/null || echo "")" ]; then COMMIT="$COMMIT-dirty"; fi
        COMMIT="${COMMIT:-unknown}"
    else
        COMMIT="$TARGET"; TAG="tables-${COMMIT:0:7}"; SRC="$NEW/.download"; mkdir -p "$SRC"
        if curl -fsSL -o "$SRC/${FILES[0]}" "$RELEASES/$TAG/${FILES[0]}" 2>/dev/null; then
            echo "get_stella_tables: downloading release $TAG"; ORIGIN="$RELEASES/$TAG"
            for f in "${FILES[@]:1}"; do curl -fsSL -o "$SRC/$f" "$RELEASES/$TAG/$f" || die "download of $TAG/$f failed; nothing installed"; done
        else
            DIR="${STELLA_TABLES_DIR:-$PREFIX.src}"
            mkdir -p "$(dirname "$DIR")"; DIR="$(cd "$(dirname "$DIR")" && pwd)/$(basename "$DIR")"
            lock_take "$DIR.lock.d"   # the clone may be shared by installers of other PREFIXes
            [ -d "$DIR/.git" ] || git clone -q "$REPO" "$DIR" || die "cannot clone $REPO into $DIR"
            git -C "$DIR" fetch -q origin "$BRANCH" || die "cannot fetch $BRANCH into $DIR"
            git -C "$DIR" checkout -q --detach "$COMMIT" 2>/dev/null || { git -C "$DIR" fetch -q origin "$COMMIT" && git -C "$DIR" checkout -q --detach "$COMMIT"; } \
                || die "cannot check out $COMMIT in $DIR"
            echo "get_stella_tables: no release $TAG; building stella-tables ${COMMIT:0:7} from source in $DIR"
            rm -rf "$DIR/build"   # nothing from an earlier build may be taken for this commit's
            (cd "$DIR" && ./build.sh) || die "stella-tables build or tests FAILED; nothing installed"
            [ "$(git -C "$DIR" rev-parse HEAD)" = "$COMMIT" ] && [ -z "$(git -C "$DIR" status --porcelain -uno)" ] \
                || die "$DIR is no longer at a clean $COMMIT after the build; nothing installed"
            SRC="$DIR/build"; ORIGIN="built from $REPO in $DIR"
        fi
    fi
    for f in "${FILES[@]}"; do [ -s "$SRC/$f" ] || die "$SRC has no $f; nothing installed"; cp "$SRC/$f" "$NEW/"; done
    rm -rf "$NEW/.download"
    H=""; for f in "${FILES[@]}"; do
        h="$("$PY" -I "$GIZMO/scripts/stella_tables_hash.py" "$NEW/$f")" || die "hashing $f failed (python with numpy and h5py: set PYTHON); nothing installed"
        # copies from a stamped install are checked against its hashes; a build/ has no stamp, and there a truncated file
        # is only caught if it fails to open as HDF5 (usually, not certainly)
        if [ -n "${STELLA_TABLES_FROM:-}" ] && [ -f "$SRC/stella_tables.stamp" ]; then
            want="$(sed -n "s/^hash: \([0-9a-f]*\)  $f\$/\1/p" "$SRC/stella_tables.stamp" | head -1)"
            [ -n "$want" ] && [ "${h%% *}" = "$want" ] || die "$f copied from $SRC has hash ${h%% *}, its stamp records ${want:-none}; nothing installed"
        fi
        H="${H}hash: $h"$'\n'
    done
    { echo "stella-tables: $COMMIT"; echo "requested: $REF"; echo "repository: $REPO"; echo "source: $ORIGIN"; echo "date: $(date +%Y-%m-%dT%H:%M:%S)"; printf '%s' "$H"; } > "$NEW/stella_tables.stamp"
    complete "$NEW" || die "incomplete install in $NEW; nothing installed"
    # the new tree is complete before it takes PREFIX's name, so an interrupted install never leaves a partial PREFIX
    if [ -e "$PREFIX" ]; then rm -rf "$PREFIX.prev"; MOVED=1; mv "$PREFIX" "$PREFIX.prev"; fi
    mv "$NEW" "$PREFIX" || die "cannot move $NEW to $PREFIX; nothing installed"
    echo "get_stella_tables: $PREFIX: stella-tables ${COMMIT:0:7} installed${HAVE:+ (was ${HAVE:0:7}, kept as $(basename "$PREFIX").prev)}"
fi
echo "parameter file: StellarTablesFile $PREFIX/stellar_tables_unified.hdf5"
