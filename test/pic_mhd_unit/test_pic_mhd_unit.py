"""PIC_MHD particle pusher standalone unit test.

Compiles test_pic_mhd.cc against src/solids/pic_mhd_functions.h and checks the
relativistic Boris step (pic_mhd_boris_step) and the gyro-timestep limiter
(pic_mhd_gyro_courant_dt) against the equations of motion of a charged particle
in the field of the gas, B and E = -v_gas x B / c:
  - gyration in a uniform field: energy constant, exact turning angle
    2 atan(W dt / 2 gamma) per step, orbit radius and guiding centre, closure
  - phase error against the continuous solution and second-order convergence
  - E x B drift in a moving gas (classical limit and the relativistic defect of
    the scheme), both charge signs
  - the discrete equation of motion and the momentum handed to the gas
  - the gyro timestep, speeds below the reduced speed of light for any step,
    scaling with the reduced speed of light, independence of the unit system
Every tolerance is derived (a rounding-error bound, or the analytic truncation
error); see the header of test_pic_mhd.cc.

No GIZMO build or simulation is required: this tests the module in isolation.
"""

import os
import subprocess
import sys
from os.path import dirname, abspath, join


def test_pic_mhd_unit(tmp_path):
    test_dir = dirname(abspath(__file__))
    src = join(test_dir, "test_pic_mhd.cc")
    exe = str(tmp_path / "test_pic_mhd")

    # Compile (-ffp-contract=off: the round-off bounds are for one rounding per operation)
    result = subprocess.run(
        [os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-ffp-contract=off", "-Wall", "-Werror", src, "-o", exe, "-lm"],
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
