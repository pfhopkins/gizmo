"""Grain drag law standalone unit test.

Compiles test_grain_drag.cc against src/solids/grain_helper_functions.h, without
and with GRAIN_EPSTEIN_STOKES, and checks grain_stopping_rate and
grain_epstein_supersonic_decay_ratio against the drag law they implement:
  - the closed-form decay of the drift over a timestep against the analytic
    solution of dw/dt = -w sqrt(1 + x^2) / t_s and against a Runge-Kutta
    integration of it
  - its limits: exponential decay for a slow grain, the quadratic law for a
    hypersonic one, dt -> 0 and dt -> infinity, no overshoot, two steps = one
  - the Epstein stopping rate and its scalings with gas density, sound speed,
    grain size and density, independence of the unit system
  - (GRAIN_EPSTEIN_STOKES) the Stokes rate above (9/4) mean free paths and the
    continuous crossover
Every tolerance is derived (a rounding-error bound, or the analytic size of the
neglected terms); see the header of test_grain_drag.cc.

No GIZMO build or simulation is required: this tests the module in isolation.
"""

import os
import subprocess
import sys
from os.path import dirname, abspath, join

import pytest

CASES = [
    pytest.param([], id="epstein"),
    pytest.param(["-DGRAIN_EPSTEIN_STOKES=1"], id="GRAIN_EPSTEIN_STOKES=1"),
    pytest.param(["-DGRAIN_EPSTEIN_STOKES=3"], id="GRAIN_EPSTEIN_STOKES=3"),
]


@pytest.mark.parametrize("flags", CASES)
def test_grain_drag_unit(flags, tmp_path):
    test_dir = dirname(abspath(__file__))
    src = join(test_dir, "test_grain_drag.cc")
    exe = str(tmp_path / "test_grain_drag")

    # Compile (-ffp-contract=off: the round-off bounds are for one rounding per operation)
    result = subprocess.run(
        [os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-ffp-contract=off", "-Wall", "-Werror", *flags, src, "-o", exe, "-lm"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, f"Compilation failed:\n{result.stderr}"

    # Run
    result = subprocess.run([exe], capture_output=True, text=True, timeout=120)
    print(result.stdout)
    if result.stderr:
        print(result.stderr, file=sys.stderr)

    assert result.returncode == 0, f"Unit test failed:\n{result.stdout}\n{result.stderr}"
    assert "FAILED" not in result.stdout, f"Some checks failed:\n{result.stdout}"
