"""CBE frame-transform standalone unit test.

Runs run_test.sh, which compiles cbe_frame_transform_test.cc once per dimension
(1D, 2D, 3D, and 1D with the Gaussian flux arm) against the dependency-free header
src/sidm/cbe_moment_algebra.h and checks the relative<->absolute moment transforms
and the moment<->primitive conversion against a brute-force particle-sample oracle.

No GIZMO build or simulation is required: this tests the CBE moment algebra in
isolation.
"""

import os
import subprocess
from os.path import dirname, abspath, join


def test_cbe_frame_transform(tmp_path):
    test_dir = dirname(abspath(__file__))
    env = dict(os.environ, CXX=os.environ.get("CXX", "mpicxx"), BUILD_DIR=str(tmp_path))
    result = subprocess.run(
        ["sh", join(test_dir, "run_test.sh")],
        capture_output=True, text=True, env=env,
    )
    print(result.stdout)
    assert result.returncode == 0, f"Unit test failed:\n{result.stdout}\n{result.stderr}"
    assert "ALL DIMENSIONS PASS" in result.stdout, f"Some checks failed:\n{result.stdout}"
