#!/bin/bash
# Copyright (c) 2026 Ulrich Steinwandel
# Author: Ulrich Steinwandel (uli@mpa-garching.mpg.de)
# Install the Stella stellar + SGCHEM tables into PREFIX from the LATEST commit of the stella-tables branch (main; there is
# no pinned commit), as for KETJU (scripts/get_stella_deps.sh). stella_tables.stamp in PREFIX records the commit, where
# the files came from and the content hash of every file; GIZMO prints that commit and checks the files against those
# hashes at startup. Run it where you build, before any run: GIZMO itself never builds or fetches tables.
#   get_stella_tables.sh [--update] [--into-tree GIZMO_DIR] [PREFIX]
#   (no option)          install if there is none; otherwise report which commit is installed and whether main has moved on
#   --update             install the newest commit unless PREFIX already holds it (the old install is kept as PREFIX.prev)
#                        Rule (Uli 2026-11-30): a run keeps its tables for its whole life (restarts included); new runs use main.
#                        So --update only between campaigns, never while runs or test campaigns read PREFIX; a run that must
#                        outlive an update points at its own copy (StellarTablesFile/SGCHEMTablesDir) and its log names the commit.
#   PREFIX               install directory (default: $STELLA_TABLES_PREFIX, else ~/.stella-tables/<branch>)
#   STELLA_TABLES_BRANCH branch (default main);  STELLA_TABLES_REPO git URL or local path (default: the public GitHub repo)
#   source of the files: the prebuilt release tables-<commit> if there is one (STELLA_TABLES_RELEASES), else a build from
#                        source in STELLA_TABLES_DIR (default PREFIX.src; needs the build environment stella-tables checks)
#   STELLA_TABLES_FROM   copy already-built tables from this directory instead (an install, or a stella-tables build/);
#                        the commit is taken from its stella_tables.stamp or its stella-tables clone, else "unknown"
#   PYTHON               python with numpy and h5py, for the hashes (default: python3)
#   --into-tree DIR      also link the tables into DIR's in-tree default locations (galaxy_sf/stellar_tables/, cooling/sgchem/),
#                        for parameter files with the default paths and for the SGCHEM_FORTRAN backend (hard-wired path)
# Parameter file: StellarTablesFile PREFIX/stellar_tables_unified.hdf5, SGCHEMTablesDir PREFIX (a path without a commit).
set -euo pipefail
GIZMO="$(cd "$(dirname "$0")/.." && pwd)"
UPDATE=0; TREE=""
while [ $# -gt 0 ]; do case "$1" in
    --update) UPDATE=1;;
    --into-tree) [ $# -ge 2 ] || { echo "usage: get_stella_tables.sh [--update] [--into-tree GIZMO_DIR] [PREFIX]" >&2; exit 2; }; TREE="$(cd "$2" && pwd)"; shift;;
    -*) echo "usage: get_stella_tables.sh [--update] [--into-tree GIZMO_DIR] [PREFIX]" >&2; exit 2;;
    *) break;; esac; shift; done
BRANCH="${STELLA_TABLES_BRANCH:-main}"
PREFIX="${1:-${STELLA_TABLES_PREFIX:-$HOME/.stella-tables/$BRANCH}}"
REPO="${STELLA_TABLES_REPO:-https://github.com/Ulli1991/stella-tables.git}"
RELEASES="${STELLA_TABLES_RELEASES:-https://github.com/Ulli1991/stella-tables/releases/download}"
if [ -n "${PYTHON:-}" ]; then PY="$PYTHON"; else
    PY=python3
    if ! python3 -I -c "import h5py, numpy" 2>/dev/null; then   # same isolation as the hash check (-I hides user site-packages)
        [ -f /etc/profile.d/modules.sh ] && source /etc/profile.d/modules.sh
        if type module >/dev/null 2>&1 && module load python-waterboa >/dev/null 2>&1; then PY="$(command -v python3)"; fi
    fi
fi
FILES=(stellar_tables_unified.hdf5 stellar_wind_cumulative.hdf5 energy-table-x.txt eh2-table.txt H2-cooling-ratios.dat wss_z_collis.txt)
OPTIONAL=(sgchem_net18_tables.bin)   # installed when the source provides it (SGChem network 18 only)
die() { echo "get_stella_tables: $*" >&2; exit 1; }
stamp() { [ -f "$1/stella_tables.stamp" ] || return 0; sed -n "s/^$2: //p" "$1/stella_tables.stamp" | head -1; }
complete() { local f; for f in "${FILES[@]}"; do [ -e "$1/$f" ] || return 1; done; }

mkdir -p "$(dirname "$PREFIX")"; PREFIX="$(cd "$(dirname "$PREFIX")" && pwd)/$(basename "$PREFIX")"
exec 9> "$PREFIX.lock"; flock 9   # one installer at a time per PREFIX
HAVE=""; complete "$PREFIX" 2> /dev/null && HAVE="$(stamp "$PREFIX" stella-tables)"
if [ -n "${STELLA_TABLES_FROM:-}" ]; then HEAD_NOW=""; else
    HEAD_NOW="$(GIT_TERMINAL_PROMPT=0 timeout 30 git ls-remote "$REPO" "refs/heads/$BRANCH" 2> /dev/null | awk -v r="refs/heads/$BRANCH" '$2 == r {print $1}' || true)"   # empty if it cannot be asked
fi
INSTALL=1
if [ -z "$HAVE" ] && [ -z "${STELLA_TABLES_FROM:-}" ] && complete "$PREFIX" 2> /dev/null; then   # an install without stamp
    echo "get_stella_tables: $PREFIX holds tables without stella_tables.stamp (commit unknown)"
    { [ "$UPDATE" = 1 ] && [ -n "$HEAD_NOW" ]; } || INSTALL=0
fi
if [ -n "$HAVE" ] && [ -z "${STELLA_TABLES_FROM:-}" ]; then
    if [ -z "$HEAD_NOW" ]; then S="$BRANCH could not be asked for its newest commit"; INSTALL=0
    elif [ "$HEAD_NOW" = "$HAVE" ]; then S="this is the newest commit of $BRANCH"; INSTALL=0
    elif [ "$UPDATE" = 0 ]; then S="$BRANCH is now at ${HEAD_NOW:0:7}: rerun with --update to install it"; INSTALL=0
    else S="installing ${HEAD_NOW:0:7}"; fi
    echo "get_stella_tables: $PREFIX holds stella-tables ${HAVE:0:7} ($(stamp "$PREFIX" date)), $S"
fi
if [ "$INSTALL" = 1 ]; then
    NEW="$PREFIX.new"; rm -rf "$NEW"; mkdir -p "$NEW"
    if [ -n "${STELLA_TABLES_FROM:-}" ]; then
        SRC="$(cd "$STELLA_TABLES_FROM" && pwd)"; ORIGIN="copy of $SRC"
        COMMIT="$(stamp "$SRC" stella-tables)"
        TOP="$(git -C "$SRC" rev-parse --show-toplevel 2> /dev/null || true)"   # only a stella-tables clone or its build/
        if [ -z "$COMMIT" ] && [ -n "$TOP" ] && { [ "$TOP" = "$SRC" ] || [ "$TOP/build" = "$SRC" ]; } && [ -x "$TOP/build.sh" ]; then COMMIT="$(git -C "$TOP" rev-parse HEAD)"; fi
        if [ -n "$COMMIT" ] && [ -n "$(git -C "$SRC" status --porcelain -uno 2> /dev/null || true)" ]; then COMMIT="$COMMIT-dirty"; fi
        COMMIT="${COMMIT:-unknown}"
    else
        [ -n "$HEAD_NOW" ] || die "cannot ask $REPO for the newest commit of $BRANCH (no network? set STELLA_TABLES_REPO to a local clone, or STELLA_TABLES_FROM)"
        COMMIT="$HEAD_NOW"; TAG="tables-${COMMIT:0:7}"; SRC="$NEW/.download"; mkdir -p "$SRC"
        if curl -fsSL -o "$SRC/${FILES[0]}" "$RELEASES/$TAG/${FILES[0]}" 2> /dev/null; then
            echo "get_stella_tables: downloading release $TAG"; ORIGIN="$RELEASES/$TAG"
            for f in "${FILES[@]:1}"; do curl -fsSL -o "$SRC/$f" "$RELEASES/$TAG/$f" || die "download of $TAG/$f failed"; done
            for f in "${OPTIONAL[@]}"; do curl -fsSL -o "$SRC/$f" "$RELEASES/$TAG/$f" 2> /dev/null || rm -f "$SRC/$f"; done
        else
            DIR="${STELLA_TABLES_DIR:-$PREFIX.src}"
            [ -d "$DIR/.git" ] || git clone -q "$REPO" "$DIR"
            git -C "$DIR" fetch -q origin "$BRANCH" || die "cannot fetch $BRANCH into $DIR"
            git -C "$DIR" checkout -q --detach "$COMMIT" || die "cannot check out $COMMIT in $DIR"
            echo "get_stella_tables: no release $TAG; building stella-tables ${COMMIT:0:7} from source in $DIR"
            (cd "$DIR" && ./build.sh) || die "stella-tables build or tests FAILED; nothing installed"
            SRC="$DIR/build"; ORIGIN="built from $REPO in $DIR"
        fi
    fi
    for f in "${FILES[@]}" "${OPTIONAL[@]}"; do
        if [ -e "$SRC/$f" ]; then cp "$SRC/$f" "$NEW/"; elif [ -e "$SRC/chemistry/$f" ]; then cp "$SRC/chemistry/$f" "$NEW/"; fi
    done
    rm -rf "$NEW/.download"
    complete "$NEW" || die "$SRC lacks some of ${FILES[*]}; nothing installed"
    H=""; for f in "${FILES[@]}" "${OPTIONAL[@]}"; do
        if [ -e "$NEW/$f" ]; then h="$("$PY" -I "$GIZMO/scripts/stella_tables_hash.py" "$NEW/$f")" || die "hashing $f failed (python with numpy and h5py: set PYTHON)"; H="${H}hash: $h"$'\n'; fi
    done
    { echo "stella-tables: $COMMIT"; echo "branch: $BRANCH"; echo "repository: $REPO"; echo "source: $ORIGIN"; echo "date: $(date +%Y-%m-%dT%H:%M:%S)"; printf '%s' "$H"; } > "$NEW/stella_tables.stamp"
    if [ -e "$PREFIX" ]; then rm -rf "$PREFIX.prev"; mv "$PREFIX" "$PREFIX.prev"; fi
    mv "$NEW" "$PREFIX"
    echo "get_stella_tables: $PREFIX: stella-tables ${COMMIT:0:7} installed${HAVE:+ (was ${HAVE:0:7}, kept as $(basename "$PREFIX").prev)}"
fi
if [ -n "$TREE" ]; then
    mkdir -p "$TREE/galaxy_sf/stellar_tables" "$TREE/cooling/sgchem"
    for f in stellar_tables_unified.hdf5 stellar_wind_cumulative.hdf5; do ln -sfn "$PREFIX/$f" "$TREE/galaxy_sf/stellar_tables/$f"; done
    for f in energy-table-x.txt eh2-table.txt H2-cooling-ratios.dat wss_z_collis.txt; do ln -sfn "$PREFIX/$f" "$TREE/cooling/sgchem/$f"; done
    if [ -e "$PREFIX/sgchem_net18_tables.bin" ]; then ln -sfn "$PREFIX/sgchem_net18_tables.bin" "$TREE/cooling/sgchem/sgchem_net18_tables.bin"; fi
    echo "get_stella_tables: linked into $TREE"
fi
echo "parameter file: StellarTablesFile $PREFIX/stellar_tables_unified.hdf5   SGCHEMTablesDir $PREFIX"
