#!/bin/bash
# Copyright (c) 2026 Ulrich Steinwandel
# Author: Ulrich Steinwandel (uli@mpa-garching.mpg.de)
# Install the stellar evolution tables of stella-tables (github.com/Ulli1991/stella-tables) into PREFIX. By default the
# commit pinned below; --latest (or STELLA_TABLES_REF=<branch or commit>) takes another one. stella_tables.stamp in PREFIX
# records the commit, where the files came from and the content hash of every file; GIZMO prints that commit and checks the
# files against those hashes at startup. Run it where you build, before any run: GIZMO itself never builds or fetches tables.
#   get_stella_tables.sh [--latest] [--update] [PREFIX]
#   (no option)          install the pinned commit unless PREFIX already holds it
#   --latest             the newest commit of STELLA_TABLES_BRANCH (default main) instead of the pin; an install of an older
#                        commit is only reported, not replaced, unless --update is given too
#   --update             with --latest: replace an older install (the old one is kept as PREFIX.prev); a run keeps the tables
#                        it started with, so update only while no run reads PREFIX
#   PREFIX               install directory (default: $STELLA_TABLES_PREFIX, else ~/.stella-tables/<commit or branch>)
#   STELLA_TABLES_REF    a branch or commit to install instead of the pin
#   STELLA_TABLES_REPO   git URL or local path (default: the public GitHub repository)
#   source of the files: the prebuilt release tables-<commit> if there is one (STELLA_TABLES_RELEASES), else a build from
#                        source in STELLA_TABLES_DIR (default PREFIX.src; needs the build environment stella-tables checks)
#   STELLA_TABLES_FROM   copy already-built tables from this directory instead (an install, or a stella-tables build/);
#                        the commit is taken from its stella_tables.stamp or its stella-tables clone, else "unknown"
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
NEW="$PREFIX.new.$$"; LOCK="$PREFIX.lock.d"; HAVE_LOCK=0
cleanup() { rm -rf "$NEW"; if [ "$HAVE_LOCK" = 1 ]; then rm -rf "$LOCK"; fi; }
trap cleanup EXIT
trap 'exit 1' INT TERM HUP
# one installer at a time per PREFIX: mkdir is atomic everywhere (no flock on macOS); a lock whose owner is gone is taken over
for i in $(seq 1 600); do
    if mkdir "$LOCK" 2>/dev/null; then HAVE_LOCK=1; echo $$ > "$LOCK/pid"; break; fi
    OWNER="$(cat "$LOCK/pid" 2>/dev/null || true)"
    if [ -n "$OWNER" ] && ! kill -0 "$OWNER" 2>/dev/null; then rm -rf "$LOCK"; continue; fi
    [ "$i" = 1 ] && echo "get_stella_tables: waiting for the installer holding $LOCK"
    sleep 1
done
[ "$HAVE_LOCK" = 1 ] || die "$LOCK is held by another installer (pid ${OWNER:-?}); remove it if no installer runs"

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
if [ -n "$HAVE" ] && [ -z "$TARGET" ] && [ -z "${STELLA_TABLES_FROM:-}" ]; then
    echo "get_stella_tables: $PREFIX holds stella-tables ${HAVE:0:7} ($(stamp "$PREFIX" date)); $REPO could not be asked for the newest commit of $REF, so it is kept"
    INSTALL=0
elif [ -n "$HAVE" ] && [ -n "$TARGET" ]; then
    if [ "$HAVE" = "$TARGET" ]; then S="as requested"; INSTALL=0
    elif ! is_sha "$REF" && [ "$UPDATE" = 0 ]; then S="$REF is now at ${TARGET:0:7}: rerun with --update to install it"; INSTALL=0
    else S="installing ${TARGET:0:7}"; fi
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
            [ -d "$DIR/.git" ] || git clone -q "$REPO" "$DIR" || die "cannot clone $REPO into $DIR"
            git -C "$DIR" fetch -q origin "$BRANCH" || die "cannot fetch $BRANCH into $DIR"
            git -C "$DIR" checkout -q --detach "$COMMIT" 2>/dev/null || { git -C "$DIR" fetch -q origin "$COMMIT" && git -C "$DIR" checkout -q --detach "$COMMIT"; } \
                || die "cannot check out $COMMIT in $DIR"
            echo "get_stella_tables: no release $TAG; building stella-tables ${COMMIT:0:7} from source in $DIR"
            (cd "$DIR" && ./build.sh) || die "stella-tables build or tests FAILED; nothing installed"
            SRC="$DIR/build"; ORIGIN="built from $REPO in $DIR"
        fi
    fi
    for f in "${FILES[@]}"; do [ -s "$SRC/$f" ] || die "$SRC has no $f; nothing installed"; cp "$SRC/$f" "$NEW/"; done
    rm -rf "$NEW/.download"
    H=""; for f in "${FILES[@]}"; do
        h="$("$PY" -I "$GIZMO/scripts/stella_tables_hash.py" "$NEW/$f")" || die "hashing $f failed (python with numpy and h5py: set PYTHON); nothing installed"
        H="${H}hash: $h"$'\n'
    done
    { echo "stella-tables: $COMMIT"; echo "requested: $REF"; echo "repository: $REPO"; echo "source: $ORIGIN"; echo "date: $(date +%Y-%m-%dT%H:%M:%S)"; printf '%s' "$H"; } > "$NEW/stella_tables.stamp"
    complete "$NEW" || die "incomplete install in $NEW; nothing installed"
    # the new tree is complete before it takes PREFIX's name, so an interrupted install never leaves a partial PREFIX
    if [ -e "$PREFIX" ]; then rm -rf "$PREFIX.prev"; mv "$PREFIX" "$PREFIX.prev"; fi
    mv "$NEW" "$PREFIX"
    echo "get_stella_tables: $PREFIX: stella-tables ${COMMIT:0:7} installed${HAVE:+ (was ${HAVE:0:7}, kept as $(basename "$PREFIX").prev)}"
fi
echo "parameter file: StellarTablesFile $PREFIX/stellar_tables_unified.hdf5"
