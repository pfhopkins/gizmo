"""Kernel functions standalone unit test.

Compiles test_kernel.cc against src/mesh/kernel.h once for every KERNEL_FUNCTION
(1-9) and NUMDIMS (1, 2, 3), and verifies for the hydro kernel (kernel_main):
  - normalisation (integral of W over the kernel volume is 1)
  - dW/du returned by the kernel is the derivative of W
  - continuity at the joints of the piecewise kernels, W = 0 at the edge,
    compact support, W >= 0 and non-increasing
and for the softened-gravity kernel (kernel_gravity):
  - force = (1/u) dphi/du, tidal = -(1/u) d(force)/du, dphi/dh = -(phi + u dphi/du)
  - Poisson's equation with the 3D kernel as the density
  - Newtonian values outside the softening length, continuity at u = 1 and at
    the joints, and the signs every softened potential must have
Every tolerance is a bound of the rounding error (see the header of
test_kernel.cc), not a fixed number.

No GIZMO build or simulation is required: this tests the kernel module in
isolation.
"""

import subprocess
import sys
from os.path import dirname, abspath, join

import pytest

KNOWN_FAILURES = {
    (8, 1): "KERNEL_NORM of KERNEL_FUNCTION=8 in 1D is 3/(2+KERNEL_U0); the kernel integrates to 1 with 3/(2(1+KERNEL_U0))",
}

CASES = [pytest.param(k, d, id=f"KERNEL_FUNCTION={k},NUMDIMS={d}",
                      marks=[pytest.mark.xfail(reason=KNOWN_FAILURES[(k, d)], strict=True)] if (k, d) in KNOWN_FAILURES else [])
         for k in range(1, 10) for d in (1, 2, 3)]


@pytest.mark.parametrize("kernel_function, numdims", CASES)
def test_kernel_unit(kernel_function, numdims, tmp_path):
    test_dir = dirname(abspath(__file__))
    src = join(test_dir, "test_kernel.cc")
    exe = str(tmp_path / "test_kernel")

    # Compile (-ffp-contract=off: the round-off bounds are for one rounding per operation)
    result = subprocess.run(
        [
            "mpicxx", "-std=c++17", "-O2", "-ffp-contract=off", "-Wall",
            f"-DKERNEL_FUNCTION={kernel_function}", f"-DNUMDIMS={numdims}",
            src, "-o", exe, "-lm",
        ],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, f"Compilation failed:\n{result.stderr}"

    # Run
    result = subprocess.run([exe], capture_output=True, text=True)
    print(result.stdout)
    if result.stderr:
        print(result.stderr, file=sys.stderr)

    assert result.returncode == 0, f"Unit test failed:\n{result.stdout}\n{result.stderr}"
    assert "FAILED" not in result.stdout, f"Some checks failed:\n{result.stdout}"
