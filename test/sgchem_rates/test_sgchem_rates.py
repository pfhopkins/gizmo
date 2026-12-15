"""SGCHEM rate coefficients against the Fortran they were generated from.

Always: the generated files are unedited (hashes), every coefficient agrees to 1e-12 with reference_rates.txt, values that
the Fortran at the pinned version, compiled with gfortran, gives at 21 of its table temperatures from 1 to 1e8 K; the rates that were changed after the
Fortran was received agree with the published fits, where those could be had.

With SGCHEM_FORTRAN_DIR set to the pinned Fortran source (src/cooling/sgchem/rates_from_fortran/README.md), also: the Fortran is
compiled for networks 5 and 17 and both helium abundances and compared at all 10000 table temperatures and at the temperatures
where a fit switches branches, 1e-9 and 1e-12 to either side; and the generator reproduces its files byte for byte. The
comparison never uses the generator's output as its own reference. No GIZMO build or run.

`python3 test_sgchem_rates.py --write-reference FORTRAN_DIR` rewrites reference_rates.txt.
"""

import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
SGCHEM = HERE.parent.parent / "src" / "cooling" / "sgchem"
GENERATOR = SGCHEM / "rates_from_fortran" / "extract_rates.py"
REFERENCE = HERE / "reference_rates.txt"
TOLERANCE = 1e-12
# below 1e-290 a double has too few digits left for a relative comparison (1e-12 of 1e-290 is close to the smallest normal number)
TINY, TINY_DIFFERENCE = 1e-290, 1e-302
NROWS, NCHTAB, NCLTAB = 10000, 173, 76
# helium nuclei per hydrogen nucleus. The Fortran writes 0.1 and 0.079 without a d exponent, so it uses the single-precision values,
# 1.5e-8 and 4.6e-8 relative away; both sides are evaluated with these
HELIUM = {"evolved": float(np.float32(0.1)), "primordial": float(np.float32(0.079))}
FORTRAN_DIR = os.environ.get("SGCHEM_FORTRAN_DIR")
needs_fortran = pytest.mark.skipif(not FORTRAN_DIR, reason="SGCHEM_FORTRAN_DIR is not set")
TEMPERATURE_LINE = r"(?m)^( +)temptab\(itemp\) *=.*$"


def run(cmd, **kw):
    out = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **kw)
    assert out.returncode == 0, f"{' '.join(str(c) for c in cmd)} failed:\n{out.stdout[-2000:]}\n{out.stderr[-2000:]}"
    return out.stdout


def build_generated(tmp):
    exe = Path(tmp) / "rates_eval"
    run(["c++", "-std=c++17", "-O2", "-ffp-contract=off", "-Wall", "-Werror", HERE / "rates_eval.cc", SGCHEM / "rates_gen.cc", "-o", exe])
    return exe


def generated_rates(exe, temperature, helium, tmp):
    """Returns {name: (table, number, grid_only, values at the temperatures)}."""
    tfile, ofile = Path(tmp) / "t.bin", Path(tmp) / "rates.bin"
    np.asarray(temperature, dtype=np.float64).tofile(tfile)
    lines = run([exe, tfile, ofile, repr(helium)]).split("\n")[:-1]
    values = np.fromfile(ofile).reshape(len(temperature), len(lines))
    rates = {}
    for i, line in enumerate(lines):
        name, table, number, grid_only = line.split()
        assert name == table + number and name not in rates, f"registry: entry {line}"
        rates[name] = (table, int(number), grid_only == "1", values[:, i])
    return rates


def check_source(source):
    for line in (GENERATOR.parent / "fortran_sources.sha256").read_text().splitlines():
        want, name = line.split()
        assert hashlib.sha256((Path(source) / name).read_bytes()).hexdigest() == want, f"{name} is not the pinned source"


def fortran_tables(source, network, helium, tmp, temperature=None):
    """Compiles and runs the Fortran. Returns its temperatures and {table: array}."""
    check_source(source)
    top = Path(tempfile.mkdtemp(dir=tmp))
    build = top / "cooling" / "sgchem"   # the Fortran includes ../../GIZMO_config.h and ../../declarations/treecol_config.h
    shutil.copytree(source, build)
    (top / "declarations").mkdir()
    (top / "declarations" / "treecol_config.h").write_text("")
    flags = ["SGCHEM", f"CHEMISTRYNETWORK {network}", "WSS_CIE_COOL"] + (["SGCHEM_PRIMORDIAL_HELIUM"] if helium == "primordial" else [])
    (top / "GIZMO_config.h").write_text("".join(f"#define {f}\n" for f in flags))
    args = [top / "tables.bin"]
    if temperature is not None:
        text = (build / "coolinmo.F").read_text()
        text, replaced = re.subn(TEMPERATURE_LINE, r"\1call test_temperature(itemp, temptab(itemp))", text)
        assert replaced == 1
        (build / "coolinmo.F").write_text(text)
        np.asarray(temperature, dtype=np.float64).tofile(top / "t.bin")
        args.append(top / "t.bin")
    objects = []
    for name in ("coolinmo", "cheminmo", "const_rates", "spline"):
        run(["gfortran", "-O2", "-ffp-contract=off", "-c", name + ".F", "-o", top / (name + ".o")], cwd=build)
        objects.append(top / (name + ".o"))
    run(["c++", "-std=c++17", "-O2", HERE / "fortran_tables.cc", *objects, "-lgfortran", "-lm", "-o", top / "fortran_tables"])
    run([top / "fortran_tables", *args])
    data = np.fromfile(top / "tables.bin")
    sizes = [NROWS, NROWS * NCHTAB, NROWS * NCLTAB, 13, 12, 91, 1]
    assert data.size == sum(sizes)
    t, ch, cl, cr, crphot, cst, he = np.split(data, np.cumsum(sizes)[:-1])
    assert he[0] == HELIUM[helium], f"the Fortran used {he[0]} helium nuclei per hydrogen nucleus"
    return t, {"ch": ch.reshape(NROWS, NCHTAB), "cl": cl.reshape(NROWS, NCLTAB), "cr": cr, "crphot": crphot, "cst": cst}


def column(tables, table, number):
    """The Fortran's values of one coefficient: one per temperature for ch and cl, one in all for the constants."""
    return tables[table][:, number - 1] if table in ("ch", "cl") else tables[table][number - 1]


def differences(want, got):
    """Relative difference; where the reference is (nearly) zero, inf unless the absolute difference is negligible too."""
    want, got = np.broadcast_arrays(np.asarray(want, dtype=float), np.asarray(got, dtype=float))
    tiny = np.abs(want) < TINY
    d = np.abs(got - want) / np.where(tiny, 1.0, np.abs(want))
    d = np.where(tiny, np.where(np.abs(got - want) <= TINY_DIFFERENCE, 0.0, np.inf), d)
    d = np.where(np.isfinite(want) & np.isfinite(got), d, np.inf)
    return np.where((want == 0) & (got != 0), np.inf, d)


def compare(label, rates, reference, temperature):
    """reference: function (name, table, number) -> values, or None to leave the coefficient out."""
    worst, where, bad, count = 0.0, "", [], 0
    for name, (table, number, _, got) in rates.items():
        want = reference(name, table, number)
        if want is None:
            continue
        count += 1
        d = differences(want, got)
        i = int(np.argmax(d))
        if d[i] >= worst:
            worst, where = d[i], f"{name} at T={temperature[i]:.6g}"
        if not d[i] <= TOLERANCE:
            bad.append(f"{name} at T={temperature[i]:.10g}: {got[i]:.16e}, relative difference {d[i]:.3e}")
    print(f"RESULT {label}: {count} coefficients, {len(temperature)} temperatures, largest relative difference {worst:.2e} ({where})")
    assert not bad, f"rates: {len(bad)} of {count} coefficients differ from the Fortran ({label}): " + "; ".join(bad[:5])
    return count


def read_reference():
    temperature, values = None, {}
    for line in REFERENCE.read_text().splitlines():
        if line.startswith("#"):
            continue
        key, *numbers = line.split()
        if key == "T":
            temperature = np.array(numbers, dtype=float)
        else:
            values[key] = np.array(numbers, dtype=float)
    return temperature, values


def write_reference(source):
    rows = np.unique(np.linspace(0, NROWS - 1, 21).round().astype(int))
    with tempfile.TemporaryDirectory() as tmp:
        exe = build_generated(tmp)
        tables = {}
        for helium in HELIUM:
            t, tables[helium] = fortran_tables(source, 5, helium, tmp)
            other = fortran_tables(source, 17, helium, tmp)[1]
            assert all(np.array_equal(tables[helium][k], other[k]) for k in other), "networks 5 and 17 need separate references"
        names = generated_rates(exe, t[:1], HELIUM["evolved"], tmp)   # names, tables and numbers only; every value below is the Fortran's
        lines = ["# SGChem rate coefficients that networks 5 and 17 read, from the Fortran at the pinned version, which is not the copy first received:",
                 "# src/cooling/sgchem/rates_from_fortran/README.md lists the changes. Compiled with " + run(["gfortran", "--version"]).split("\n")[0] + " -O2. Equal for networks 5 and 17. First line: temperatures [K].",
                 "# name@primordial: value for 0.079 instead of 0.1 helium nuclei per hydrogen nucleus (both in single precision), where it differs.",
                 "T " + " ".join("%.17g" % v for v in t[rows])]
        for name, (table, number, *_) in names.items():
            per_helium = {h: np.atleast_1d(column(tables[h], table, number)) for h in HELIUM}
            pick = rows if table in ("ch", "cl") else [0]
            lines.append(name + " " + " ".join("%.16g" % v for v in per_helium["evolved"][pick]))
            if not np.array_equal(*per_helium.values()):
                lines.append(name + "@primordial " + " ".join("%.16g" % v for v in per_helium["primordial"][pick]))
    REFERENCE.write_text("\n".join(lines) + "\n")


def test_generated_files_unedited():
    for line in (GENERATOR.parent / "generated_files.sha256").read_text().splitlines():
        want, name = line.split()
        assert hashlib.sha256((SGCHEM / name).read_bytes()).hexdigest() == want, f"{name} was edited by hand: change the generator"


@pytest.mark.parametrize("helium", HELIUM)
def test_reference_values(helium, tmp_path):
    temperature, values = read_reference()
    assert len(temperature) == 21 and temperature[0] == 1 and abs(temperature[-1] / 1e8 - 1) < 1e-12
    rates = generated_rates(build_generated(tmp_path), temperature, HELIUM[helium], tmp_path)
    assert {k.split("@")[0] for k in values} == set(rates), "rates: the reference and the registry list different coefficients"
    assert [k for k, r in rates.items() if r[2]] == ["cl10"], "registry: only cl10 is tied to the rows of the table"
    special = {k: v for k, v in values.items() if "@" in k}
    assert special, "rates: no coefficient depends on helium in the reference"
    compare("reference values, " + helium, rates,
            lambda name, *_: values.get(name + "@primordial", values[name]) if helium == "primordial" else values[name], temperature)


def martin96(T, high, low, critical):
    """Martin, Schwarz & Mandy 1996: log10 of the high- and low-density limits without and with 1/T, and the critical density."""
    x = np.log10(T)
    a = high[0] + high[1] * x + high[2] * x**2 + high[3] * x**3 + high[4] * np.log10(1 + high[5] / T)
    b = low[0] + low[1] * x + low[2] * x**2 + low[3] * np.log10(1 + low[4] / T)
    return a, high[6] / T, b, low[5] / T, 10 ** (critical[0] + critical[1] * x + critical[2] * x**2 + critical[3] / T)


DISSOCIATION = ((-178.4239, -68.42243, 43.20243, -4.633167, 69.70086, 40870.38, -23705.70),
                (128.8953, -53.91334, 5.315517, -19.73427, 16780.95, -25786.11), (14.82123, -4.890915, 0.4749030, -133.8283))
TUNNELLING = ((-142.7664, 42.70741, -2.027365, -0.2582097, 21.36094, 27535.31, -21467.79),
              (60.34928, -27.43096, 2.676150, -11.28215, 14254.55, -23125.20), (9.305564, -2.464009, 0.1985955, 743.0600))


def polynomial(x, *c):
    return sum(ck * x**k for k, ck in enumerate(c))


# fits typed from the publications, not from the Fortran or the generator: {name: (reference, temperature range [K], function)}
PUBLISHED = {
    # ch1: the Fortran rounds 23705.70 to single precision there (not in ch162), which is 4e-6 in the rate at 450 K
    "ch1": ("Martin, Schwarz & Mandy 1996", (450, 4.5e4), lambda T: 10 ** (martin96(T, *DISSOCIATION)[0] - float(np.float32(23705.70)) / T)),
    "ch22": ("Kreckel et al. 2010", (1, 3e4), lambda T: 1.35e-9 * (T**9.8493e-2 + 3.2852e-1 * T**5.5610e-1 + 2.7710e-7 * T**2.1826)
             / (1 + 6.1910e-3 * T**1.0461 + 8.9712e-11 * T**3.0424 + 3.2576e-14 * T**3.7741)),
    "ch23": ("Latif et al. 2015", (30, 3.2e4), lambda T: 10 ** polynomial(np.log10(T), -18.20, -3.194, 1.786, -0.2072)),
    "ch24": ("Savin et al. 2004", (100, 3e4), lambda T: np.exp(-21237.15 / T) * polynomial(
        np.log(T), -3.3232183e-7, 3.3735382e-7, -1.4491368e-7, 3.4172805e-8, -4.7813720e-9, 3.9731542e-10, -1.8171411e-11, 3.5311932e-13)),
    "ch28": ("Croft, Dickinson & Gadea 1999", (1, 1e8), lambda T: 2.4e-6 * (1 + T / 2e4) / np.sqrt(T)),
    "ch108": ("Glover 2007", (1, 1e8), lambda T: 7.7e-31 * T**-0.464),
    "cl17": ("Bakes & Tielens 1994", (1, 1e4), lambda T: 3.7e-2 * (T / 1e4) ** 0.7),
    "cl65": ("Glover 2015", (10, 1e4), lambda T: 10 ** polynomial(
        np.log10(T / 1e3), -22.089523, 1.5714711, 0.015391166, -0.23619985, -0.51002221, 0.32168730)),
    "cl66": ("Glover 2015", (100, 1e4), lambda T: 10 ** np.where(T < 500, polynomial(
        np.log10(T / 1e3), -21.928796, 16.815730, 96.743155, 343.19180, 734.71651, 983.67576, 801.81247, 364.14446, 70.609154), polynomial(
        np.log10(T / 1e3), -22.921189, 1.6802758, 0.93310622, 4.0406627, -4.7274036, -8.8077017, 8.9167183, 6.4380698, -6.3701156))),
    "cl75": ("Bakes & Tielens 1994", (1, 1e4), lambda T: 0.74 / T**0.068),
}
PUBLISHED.update({f"ch{161 + i}": ("Martin, Schwarz & Mandy 1996", (450, 4.5e4), lambda T, i=i: martin96(T, *DISSOCIATION)[i]) for i in range(5)})
PUBLISHED.update({f"ch{167 + i}": ("Martin, Schwarz & Mandy 1996", (450, 4.5e4), lambda T, i=i: martin96(T, *TUNNELLING)[i]) for i in range(5)})


def test_published_fits(tmp_path):
    """The rates whose fits were changed after the Fortran was received, against the published formulas. 1e-6: the Fortran rounds some
    of the numbers to single precision."""
    temperature = 10 ** np.linspace(0, 8, 4001)
    rates = generated_rates(build_generated(tmp_path), temperature, HELIUM["evolved"], tmp_path)
    worst, bad = 0.0, []
    for name, (reference, (low, high), fit) in PUBLISHED.items():
        T = temperature[(temperature >= low) & (temperature <= high)]
        got = rates[name][3][(temperature >= low) & (temperature <= high)]
        d = np.abs(got / fit(T) - 1)
        worst = max(worst, d.max())
        if not d.max() <= 1e-6:
            bad.append(f"{name} ({reference}) by {d.max():.2e} at T={T[np.argmax(d)]:.4g}")
    print(f"RESULT published fits: {len(PUBLISHED)} coefficients, largest relative difference {worst:.2e}")
    assert not bad, "published fit differs: " + "; ".join(bad)


@needs_fortran
@pytest.mark.parametrize("helium", HELIUM)
@pytest.mark.parametrize("network", [5, 17])
def test_all_table_temperatures(network, helium, tmp_path):
    t, tables = fortran_tables(FORTRAN_DIR, network, helium, tmp_path)
    assert t[0] == 1 and abs(t[-1] / 1e8 - 1) < 1e-12
    rates = generated_rates(build_generated(tmp_path), t, HELIUM[helium], tmp_path)
    compare(f"network {network}, {helium}, all table temperatures", rates, lambda name, table, number: column(tables, table, number), t)


@needs_fortran
@pytest.mark.parametrize("network", [5, 17])
def test_branch_temperatures(network, tmp_path):
    guards = tmp_path / "guards.txt"
    run([sys.executable, "-I", GENERATOR, FORTRAN_DIR, "--out", tmp_path, "--guards", guards])
    g = np.loadtxt(guards)
    points = np.unique([v for b in g for v in b * np.array([1 - 1e-9, 1 - 1e-12, 1, 1 + 1e-12, 1 + 1e-9]) if 1 <= v <= 1e8])
    n = NROWS - len(points)
    t = np.unique(np.concatenate([points, 10 ** (8 * (np.arange(n) + 0.3) / n)]))   # the rest: at neither table nor branch temperatures
    assert len(t) == NROWS and len(g) >= 10
    tables = fortran_tables(FORTRAN_DIR, network, "evolved", tmp_path, temperature=t)[1]
    rates = generated_rates(build_generated(tmp_path), t, HELIUM["evolved"], tmp_path)
    count = compare(f"network {network}, {len(points)} points at {len(g)} branch temperatures and between the rows", rates,
                    lambda name, table, number: None if rates[name][2] else column(tables, table, number), t)
    assert count == sum(not r[2] for r in rates.values()) > 100


@needs_fortran
def test_regenerates_byte_for_byte():
    print("RESULT", run([sys.executable, "-I", GENERATOR, FORTRAN_DIR, "--check"]).strip().replace("\n", " | "))


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--write-reference":
        sys.exit(__doc__)
    write_reference(Path(sys.argv[2]))
