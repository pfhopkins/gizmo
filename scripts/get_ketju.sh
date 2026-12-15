#!/bin/bash
# Copyright (c) 2026 Ulrich Steinwandel
# Author: Ulrich Steinwandel (uli@mpa-garching.mpg.de)
# Install MSTAR, the regularised few-body integrator behind KETJU_REGULARIZATION (ketju-integrator, C++/Kokkos, GPLv3), where
# make looks for it. It builds the newest commit of KETJU_BRANCH (default main) of KETJU_REPO with the compiler and against the
# Kokkos of your SYSTYPE, and writes the commit into ketju.stamp, which the run log prints at start-up. Run it where you build,
# with the same modules; needs git and cmake. GIZMO itself never fetches or builds it.
#   get_ketju.sh [--update]
#   (no option)    install if there is nothing yet; an existing install is only reported, with whether the branch has moved on
#   --update       replace an older install by the newest commit (the old one is kept as KETJU_PATH.prev)
#   environment    KETJU_PREFIX (directory of the installs, default ~/.ketju), KETJU_REPO (e.g. a local clone for nodes without
#                  network), KETJU_BRANCH; if KETJU_PREFIX or KETJU_BRANCH is set here, set it for make too
set -euo pipefail
GIZMO="$(cd "$(dirname "$0")/.." && pwd)"
die() { echo "get_ketju: $*" >&2; exit 1; }
UPDATE=0
case "$*" in "") ;; --update) UPDATE=1;; *) echo "usage: get_ketju.sh [--update]" >&2; exit 2;; esac
ask() { make -s --no-print-directory -C "$GIZMO/src" CONFIGVARS=KETJU_REGULARIZATION ketju-path 2> /dev/null | grep "^KETJU_[A-Z_]*='"; }
eval "$(ask)" || true
[ -n "${KETJU_KOKKOS:-}" ] && [ -d "$KETJU_KOKKOS/include" ] || die "no Kokkos install at '${KETJU_KOKKOS:-}' (KOKKOS_PATH of your SYSTYPE)"
stamp() { [ -f "$KETJU_PATH/ketju.stamp" ] || return 0; sed -n "s/^$1: //p" "$KETJU_PATH/ketju.stamp" | head -1; }
HAVE="$(stamp commit)"
NEWEST="$(GIT_TERMINAL_PROMPT=0 git ls-remote "$KETJU_REPO" "refs/heads/$KETJU_BRANCH" 2> /dev/null | cut -f1 || true)"
if [ "$KETJU_OK" = 1 ]; then
    [ -n "$HAVE" ] || die "$KETJU_PATH holds an install without ketju.stamp, which this script does not touch"
    if [ -z "$NEWEST" ]; then echo "get_ketju: $KETJU_PATH holds MSTAR $HAVE; $KETJU_REPO could not be asked for its newest commit"; exit 0; fi
    if [ "$NEWEST" = "$HAVE" ]; then echo "get_ketju: $KETJU_PATH holds MSTAR $HAVE, the newest commit of $KETJU_BRANCH"; exit 0; fi
    if [ $UPDATE = 0 ]; then echo "get_ketju: $KETJU_PATH holds MSTAR $HAVE; $KETJU_BRANCH is now at $NEWEST: rerun with --update to install it"; exit 0; fi
fi
[ -n "$NEWEST" ] || die "cannot ask $KETJU_REPO for the newest commit of $KETJU_BRANCH (no network? set KETJU_REPO to a local clone)"
NEW="$KETJU_PATH.new"; SRC="$KETJU_PATH.src"
mkdir -p "$(dirname "$KETJU_PATH")"; rm -rf "$NEW" "$SRC"; mkdir -p "$SRC"
git clone -q --depth 1 --branch "$KETJU_BRANCH" "$KETJU_REPO" "$SRC/src" > "$SRC/clone.log" 2>&1 || die "cannot clone $KETJU_REPO, see $SRC/clone.log"
COMMIT="$(git -C "$SRC/src" rev-parse HEAD)"
echo "get_ketju: building MSTAR $COMMIT with $KETJU_CXX against Kokkos $KETJU_KOKKOS"
{ cmake -S "$SRC/src" -B "$SRC/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$KETJU_CXX" -DKokkos_ROOT="$KETJU_KOKKOS" \
      -DMSTAR_ENABLE_MPI=ON -DMSTAR_TESTS=OFF -DCMAKE_INSTALL_PREFIX="$NEW" -DCMAKE_INSTALL_LIBDIR=lib \
  && cmake --build "$SRC/build" -j 8 && cmake --install "$SRC/build"; } > "$SRC/build.log" 2>&1 || die "MSTAR build failed, see $SRC/build.log"
{ echo "commit: $COMMIT"; echo "branch: $KETJU_BRANCH"; echo "repository: $KETJU_REPO"; echo "kokkos: $KETJU_KOKKOS"; echo "compiler: $KETJU_CXX"; } > "$NEW/ketju.stamp"
# the new install is complete before it takes the name, so an interrupted run never leaves a partial one there
if [ -e "$KETJU_PATH" ]; then rm -rf "$KETJU_PATH.prev"; mv "$KETJU_PATH" "$KETJU_PATH.prev"; fi
mv "$NEW" "$KETJU_PATH"; rm -rf "$SRC"
eval "$(ask)"; [ "$KETJU_OK" = 1 ] || die "make does not find the install at $KETJU_PATH"
echo "get_ketju: $KETJU_PATH: MSTAR $COMMIT installed"
