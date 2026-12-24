"""SGCHEM network 5 in single cells at constant density: H2, H+, CO and the temperature over time (src/cooling/sgchem/chem_solve.h).

- reference: 18 cells of n_H 1, 100 and 1e4 cm^-3, from 50, 8000 and 1e6 K, at 0.1 and 1 solar metallicity in the local radiation field, and 4 in the dark agree with
  reference_one_zone.txt, from the original SGChem Fortran (its integrator DVODE with tolerance 1e-8; above 5e5 K both take the same explicit steps), to 1 per cent;
  the test is built with a relative tolerance of 1e-6. The code's default is 1e-4, as in the Fortran: at 1e-4 both miss 1 per cent (by up to 15 per
  cent) in cells that cool fast, because each time of the table is reached in one call, the last one 30 Myr long;
- conservation: in all of them and at all times hydrogen (2 H2 + H+) and carbon and oxygen (CO) stay within what the gas holds, and the electrons
  balance the charge of H+, C+ and Si+; the energy lost equals the time integral of the reported cooling;
- CO in starlight without H2 decays exponentially at its photodissociation rate;
- a dense dark cloud becomes molecular, with all carbon in CO;
- input that is not finite or not positive is refused with a code.

Nothing of this needs the Fortran or a run of GIZMO. The three data files are written here: monatomic energies, transparent H2 lines and no metal
lines of hot gas, so that only the network, its cooling and the integrator are tested."""
import subprocess
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
SGCHEM = HERE.parents[1] / "src" / "cooling" / "sgchem"
TIMES = [1e10, 1e11, 1e12, 1e13, 1e14, 1e15]   # [s], 300 yr to 30 Myr
COLUMNS = "cell t T energy h2 hp co cooling c o e co_rate code substeps".split()


def reference_cells():
    lit = [(n, T, Z, 1.7) for n in (1, 1e2, 1e4) for T in (50, 8e3, 1e6) for Z in (0.1, 1)]
    dark = [(n, T, 1, 1e-4) for n in (1e2, 1e4) for T in (50, 8e3)]
    return [[n, T, Z, Z, G0, 2e-16, 0.0 if T > 1e5 else 1e-6, 1.0 if T > 1e5 else 1e-3, 0.0, len(TIMES), *TIMES] for n, T, Z, G0 in lit + dark]


def cell_lines(cells):
    return "".join(" ".join(repr(float(v)) if i != 9 else str(v) for i, v in enumerate(cell)) + "\n" for cell in cells)


def write_cells(path, cells):
    path.write_text(cell_lines(cells))


def write_data_files(directory):
    directory.mkdir()
    block = "".join(f"{i} {2 * i / 3:.10g} {5 / 3:.10g}\n" for i in range(1, 50001))
    (directory / "energy-table-x.txt").write_text(block * 21)
    (directory / "H2-cooling-ratios.dat").write_text("".join(f"{1.5 + 0.03 * i:.2f} {17 + 0.1 * j:.1f} 0.0\n" for i in range(101) for j in range(101)))
    (directory / "wss_z_collis.txt").write_text("".join(f"{10 ** (2 + 6.98185 * i / 351):.8g}" + " 1e-40" * 24 + "\n" for i in range(352)))


@pytest.fixture(scope="module")
def evolve(tmp_path_factory):
    top = tmp_path_factory.mktemp("one_zone")
    write_data_files(top / "data")
    build = subprocess.run(["c++", "-std=c++17", "-O2", "-Wall", "-Werror", "-DCHEMISTRYNETWORK=5", "-DSGCHEM", "-DCHEM_RTOL=1e-6", str(HERE / "one_zone.cc"), str(SGCHEM / "chem_tables_build.cc"),
                            str(SGCHEM / "rates_gen.cc"), "-o", str(top / "one_zone")], capture_output=True, text=True)
    assert build.returncode == 0, build.stderr[-3000:]

    def run(cells):
        out = subprocess.run([str(top / "one_zone"), str(top / "data")], input=cell_lines(cells), capture_output=True, text=True, timeout=600)
        assert out.returncode == 0, out.stderr
        table = np.array([[float(v) for v in line.split()] for line in out.stdout.splitlines()])
        assert len(table) == sum(cell[9] for cell in cells)
        return {name: table[:, k] for k, name in enumerate(COLUMNS)}
    return run


@pytest.fixture(scope="module")
def zones(evolve):
    return evolve(reference_cells())


def test_reference(zones):
    want = np.loadtxt(HERE / "reference_one_zone.txt")   # cell t energy h2 hp co
    assert np.array_equal(want[:, 0], zones["cell"]) and np.allclose(want[:, 1], zones["t"], rtol=1e-12)
    floor = {"energy": 0, "h2": 1e-6, "hp": 1e-9, "co": 1e-9}   # far below what matters for the cooling, above the absolute tolerances of the solver
    worst = {}
    for k, name in enumerate(floor):
        error = np.abs(zones[name] - want[:, 2 + k]) / (np.abs(want[:, 2 + k]) + 100 * floor[name])
        worst[name] = (error.max(), int(np.argmax(error)))
    print("RESULT largest differences from the reference:", {name: f"{e:.1e} (row {i})" for name, (e, i) in worst.items()})
    assert np.ptp(want[:, 3]) > 0.1 and np.ptp(want[:, 4]) > 0.9, "the reference cells do not cover molecular and ionized gas"
    assert all(e < 0.01 for e, _ in worst.values()), f"differs from the reference: {worst}"


def test_conservation(zones, evolve):
    z = zones
    assert np.all(z["code"] == 0), "a cell failed"
    for name in ("h2", "hp", "co"):
        assert np.all(z[name] >= 0), name
    assert np.all(2 * z["h2"] + z["hp"] <= 1 + 1e-12), "hydrogen"
    assert np.all(z["co"] <= np.minimum(z["c"], z["o"]) * (1 + 1e-12)), "carbon"
    charge = z["hp"] + (z["c"] - z["co"]) + z["c"] * 1.5e-5 / 1.4e-4
    assert np.allclose(z["e"], charge, rtol=1e-12), "charge"
    # warm ionized gas that cools and recombines, in 2000 intervals: the energy lost against the integral of the reported cooling
    n = 2000
    cell = [10.0, 8e3, 1.0, 1.0, 1.7, 2e-16, 1e-6, 0.5, 0.0, n + 1, *(1e8 + 2e13 * np.arange(n + 1) / n)]
    r = evolve([cell])
    lost, cooled = r["energy"][0] - r["energy"][-1], np.sum(0.5 * (r["cooling"][1:] + r["cooling"][:-1]) * np.diff(r["t"]))
    print(f"RESULT energy lost {lost:.6e}, integral of the cooling {cooled:.6e} erg cm^-3, share of the initial energy {lost / r['energy'][0]:.2f}")
    assert lost > 0.3 * r["energy"][0], "the cell does not cool: nothing is tested"
    assert abs(lost / cooled - 1) < 5e-3, "energy"


def test_co_in_starlight(evolve):
    times = [3e9, 1e10, 3e10]
    r = evolve([[1e-3, 8e3, 1.0, 0.0, 1.7, 0.0, 0.0, 1e-3, 1e-6, len(times), *times]])   # no dust and no H2: no CO forms; too thin to shield CO
    rate = r["co_rate"][0]
    expected = 1e-6 * np.exp(-rate * r["t"])
    print(f"RESULT CO in starlight: rate {rate:.3e} s^-1, remaining {r['co'] / 1e-6}, expected {expected / 1e-6}")
    assert rate * times[-1] > 1, "CO hardly decays: nothing is tested"
    assert np.all(r["h2"] == 0) and np.allclose(r["co"], expected, rtol=1e-2)


def test_dark_cloud_becomes_molecular(evolve):
    r = evolve([[1e4, 20.0, 1.0, 1.0, 0.0, 1e-17, 1e-6, 1e-4, 0.0, 1, 1e16]])
    print(f"RESULT dark cloud: 2 x(H2) {2 * r['h2'][0]:.4f}, CO {r['co'][0] / r['c'][0]:.4f} of the carbon, x(H+) {r['hp'][0]:.1e}, T {r['T'][0]:.1f} K")
    assert r["code"][0] == 0 and 2 * r["h2"][0] > 0.99 and r["co"][0] > 0.99 * r["c"][0] and r["hp"][0] < 1e-4 and 2.7 < r["T"][0] < 30


def test_bad_input_is_refused(evolve):
    good = [1.0, 8e3, 1.0, 1.0, 1.7, 2e-16, 1e-6, 0.5, 0.0, 1, 1e10]
    cells = [good] + [good[:k] + [v] + good[k + 1:] for k, v in ((0, float("nan")), (0, -1.0), (1, float("inf")), (7, float("nan")), (10, -1e10))]
    assert evolve(cells)["code"].tolist() == [0, 101, 101, 101, 101, 101]
