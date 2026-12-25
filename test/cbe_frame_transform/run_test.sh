#!/bin/sh
# Build + run the CBE frame-transform unit test for 1D/2D/3D. Standalone: uses
# only the dependency-free header src/sidm/cbe_moment_algebra.h. Pass/fail is the
# exit code (nonzero if any dimension's checks fail).
set -u
cd "$(dirname "$0")"
CXX="${CXX:-c++}"
# binaries go to BUILD_DIR (pytest passes its tmp_path), else to a private temporary directory, so concurrent runs do not collide
if [ -z "${BUILD_DIR:-}" ]; then BUILD_DIR="$(mktemp -d)" || exit 1; trap 'rm -rf "$BUILD_DIR"' EXIT; fi
rc=0

# NUMDIMS -> CBE_INTEGRATOR_NMOMENTS with SECONDMOMENT + HEATFLUX:
#   1 + D + D(D+1)/2 + D   ->  1D:4  2D:8  3D:13
# Optional 3rd arg = extra -D flags (used to exercise the Gaussian flux arm).
run_dim() {
    D="$1"; NM="$2"; XFLAGS="${3:-}"
    bin="$BUILD_DIR/_ft_test_${D}d"
    "$CXX" -std=c++17 -O2 -Wall -Wextra \
        -DNUMDIMS="$D" -DCBE_INTEGRATOR_NMOMENTS="$NM" $XFLAGS \
        cbe_frame_transform_test.cc -o "$bin" || { echo "BUILD FAIL ${D}D $XFLAGS"; rc=1; return; }
    "$bin" || rc=1
    rm -f "$bin"
}

run_dim 1 4
run_dim 2 8
run_dim 3 13
# Gaussian flux arm (the shape-algebra checks pick the arm by the flag; the
# frame transforms are arm-independent, so one 1D build suffices).
run_dim 1 4 -DCBE_INTEGRATOR_RP_GAUSSIAN

if [ "$rc" -eq 0 ]; then echo "ALL DIMENSIONS PASS"; else echo "SOME DIMENSIONS FAILED"; fi
exit "$rc"
