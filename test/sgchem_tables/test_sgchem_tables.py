"""The tables that SGCHEM networks 5 and 17 read, against the SGChem Fortran.

Always, with synthetic data files: the generated numbers are unedited (hash); the tables fill their block without gap or overlap and are
equal for both networks; the interpolated tables agree to 1e-12 with reference_tables.txt, values that the compiled Fortran gives; the rate
columns agree with the reference of test/sgchem_rates; the slopes belong to the values; the numbers of the data files land where they belong;
and a file that is missing, short, long, out of order or not numeric is refused with its name and row.

With SGCHEM_FORTRAN_DIR set to the pinned Fortran source (src/cooling/sgchem/rates_from_fortran/README.md), also: the Fortran is compiled
and every entry of every table compared, for both networks and both helium abundances, and the generator reproduces its file byte for
byte. With SGCHEM_TABLES_DIR set to a directory with the real data files (and eh2-table.txt, which only the Fortran reads), the
comparison is repeated with them. No GIZMO build or run.

`python3 test_sgchem_tables.py --write-reference FORTRAN_DIR` rewrites reference_tables.txt.
"""

import hashlib
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "sgchem_rates"))
import test_sgchem_rates as rates  # noqa: E402  the registry, the comparison rules and the pinned source

SGCHEM = rates.SGCHEM
GENERATOR = SGCHEM / "rates_from_fortran" / "extract_tables.py"
REFERENCE = HERE / "reference_tables.txt"
TOLERANCE = 1e-12
FORTRAN_DIR, TABLES_DIR = os.environ.get("SGCHEM_FORTRAN_DIR"), os.environ.get("SGCHEM_TABLES_DIR")
needs_fortran = pytest.mark.skipif(not FORTRAN_DIR, reason="SGCHEM_FORTRAN_DIR is not set")
ENERGY, OPACITY, METALS = "energy-table-x.txt", "H2-cooling-ratios.dat", "wss_z_collis.txt"
# slopes: {table: (values, columns, divided by the temperature step)}
SLOPES = {"dtchtab": ("chtab", 173, True), "dtcltab": ("cltab", 76, True), "dco_L0": ("co_L0", 1, False), "dco_lte": ("co_lte", 46, False),
          "dco_n05": ("co_n05", 46, False), "dco_alpha": ("co_alpha", 46, False), "dco_vib_lte": ("co_vib_lte", 61, False)}
# copied from the headers of the Fortran and from the files: equal, not only close
COPIED = ("chi", "h2_heat", "vis_co", "vis_h2", "vis_factor", "he0", "he1", "phtab", "energy_temp", "energy_gamma", "h2_opac_temp", "h2_opac_column", "h2_opac")
INTERPOLATED = ("co_column", "co_L0", "co_lte", "co_n05", "co_alpha", "co_vib_column", "co_vib_lte")
IN_REFERENCE = INTERPOLATED + ("phtab", "he0", "he1", "chi", "h2_heat", "vis_co", "vis_h2", "vis_factor")
PHOTO_READ = (1, 4, 5, 8, 9, 10, 35) + tuple(range(38, 46))   # the photochemical rates that the networks read


def synthetic_files(directory):
    """Data files on the grids the code expects, with numbers that name their place. Returns the numbers."""
    directory.mkdir()
    row = np.arange(50000 * 21)
    temp, gamma = np.round(0.66 * (row % 50000 + 1) * (1 + 1e-3 * (row // 50000)), 4), np.round(1.2 + 4e-7 * row, 7)
    (directory / ENERGY).write_text("".join(f"{i + 1}  {t}  {g}\n" for i, t, g in zip((row % 50000).tolist(), temp.tolist(), gamma.tolist())))
    i, j = np.divmod(np.arange(101 * 101), 101)
    opacity = np.round(-1e-3 * i - 0.02 * j - 1e-5 * i * j, 6)
    (directory / OPACITY).write_text("".join(f"{1.5 + 0.03 * a:.2f} {17 + 0.1 * b:.2f} {v}\n" for a, b, v in zip(i.tolist(), j.tolist(), opacity.tolist())))
    metal_temp = np.round(10 ** (2 + np.arange(352) * 6.98185 / 351), 2)
    metals = np.array([[float(f"{(-1) ** k * 1e-23 * (k + 1) * (1 + 1e-3 * r):.5e}") for k in range(24)] for r in range(352)])
    (directory / METALS).write_text("".join(f"{t} " + " ".join(repr(v) for v in m) + "\n" for t, m in zip(metal_temp.tolist(), metals.tolist())))
    (directory / "eh2-table.txt").write_text("".join(f"{k} {1.5 * k}\n" for k in range(1, 50001)))   # opened by the Fortran only
    return {"temp": temp, "gamma": gamma, "opacity": opacity.reshape(101, 101), "metal_temp": metal_temp, "metals": metals[:, 15:]}


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    directory = tmp_path_factory.mktemp("synthetic") / "files"
    return directory, synthetic_files(directory)


def build(network, tmp):
    exe = Path(tmp) / f"tables_eval_{network}"
    rates.run(["c++", "-std=c++17", "-O2", "-ffp-contract=off", "-Wall", "-Werror", f"-DCHEMISTRYNETWORK={network}", "-DSGCHEM", HERE / "tables_eval.cc",
               SGCHEM / "chem_tables_build.cc", SGCHEM / "rates_gen.cc", "-o", exe])
    return exe


@pytest.fixture(scope="module")
def executables(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("build")
    return {network: build(network, tmp) for network in (5, 17)}


def split(listing, path):
    """{name: values} from lines `name ... count` and the file of doubles."""
    names, counts = zip(*((line.split()[0], int(line.split()[-1])) for line in listing))
    data = np.fromfile(path)
    assert data.size == sum(counts)
    return dict(zip(names, np.split(data, np.cumsum(counts)[:-1])))


def code_tables(exe, directory, helium, tmp):
    out = Path(tmp) / "code.bin"
    lines = rates.run([exe, directory, out, repr(rates.HELIUM[helium])]).split("\n")[:-1]
    return split(lines[1:], out), lines


def header_wrapper():
    """A subroutine of our own around the Fortran's data headers, which are local to the routines that read them."""
    tables = (("chi", "chi_tab_mathis", 200), ("heat", "h2_rv_heat", 1914), ("co", "vis_co_columns", 47), ("h2", "vis_h2_columns", 42), ("factor", "vis_co_factors", 1974))
    lines = ["#define REAL real*8"] + [" " * 6 + s for s in ("subroutine header_tables(chi, heat, co, h2, factor)",)]
    lines += [" " * 6 + f"real*8 {a}({n})" for a, _, n in tables] + [f'#include "{h}.h"' for h in ("isrf", "h2heat", "shield_data_visser")]
    return "\n".join(lines + [" " * 6 + f"{a} = {b}" for a, b, _ in tables] + [" " * 6 + "end", ""])


def fortran_program(driver, source, network, helium, directory, tmp, sources_needed=(), macros=()):
    """Compiles the table set-up of the Fortran, and more of its files, with a driver. Returns the program, to be run in its directory."""
    rates.check_source(source)
    top = Path(tempfile.mkdtemp(dir=tmp))
    sources = top / "cooling" / "sgchem"   # the Fortran includes ../../GIZMO_config.h and ../../declarations/treecol_config.h
    shutil.copytree(source, sources)
    (top / "declarations").mkdir()
    (top / "declarations" / "treecol_config.h").write_text("")
    flags = ["SGCHEM", f"CHEMISTRYNETWORK {network}", "WSS_CIE_COOL", *macros] + (["SGCHEM_PRIMORDIAL_HELIUM"] if helium == "primordial" else [])
    (top / "GIZMO_config.h").write_text("".join(f"#define {f}\n" for f in flags))
    (sources / "header_tables.F").write_text(header_wrapper())
    objects = []   # not vectorized: the vector version of 10**x is less accurate, which shifts the temperatures by one unit in the last place
    for name in ("coolinmo", "cheminmo", "const_rates", "spline", "photoinit_ism", "wss_z_collis", "cool_util", "calc_temp", "header_tables", *sources_needed):
        rates.run(["gfortran", "-O2", "-ffp-contract=off", "-fno-tree-vectorize", "-c", name + ".F", "-o", top / (name + ".o")], cwd=sources)
        objects.append(top / (name + ".o"))
    program = top / "program"
    rates.run(["c++", "-std=c++17", "-O2", f"-DCHEMISTRYNETWORK={network}", driver, *objects, "-lgfortran", "-lm", "-o", program])
    files = top / "gizmo" / "cooling" / "sgchem"
    files.mkdir(parents=True)
    for name in (ENERGY, OPACITY, METALS, "eh2-table.txt"):
        (files / name).symlink_to(Path(directory).resolve() / name)
    return program


def fortran_tables(source, network, helium, directory, tmp):
    program = fortran_program(HERE / "fortran_tables.cc", source, network, helium, directory, tmp)
    out = program.parent / "fortran.bin"
    tables = split(rates.run([program, out], cwd=program.parent).split("\n")[:-1], out)
    assert tables.pop("helium")[0] == rates.HELIUM[helium]
    return tables


def registry():
    """{table: the columns that the code fills}; cl1, cl2 and cl3 are splines, not generated functions."""
    columns = {"ch": [], "cl": [0, 1, 2], "cr": [], "cst": []}
    for line in (SGCHEM / "rates_registry.inc").read_text().splitlines():
        if line.strip().startswith("{"):
            _, table, number = [x.strip(' {"') for x in line.split(",")[:3]]
            columns[table].append(int(number) - 1)
    return columns


def compare_all(code, fortran, label):
    """Every entry that the code fills. Slopes are differences of close numbers: there the larger neighbouring value sets the scale."""
    columns, results = registry(), {}
    used = {"chtab": columns["ch"], "dtchtab": columns["ch"], "cltab": columns["cl"], "dtcltab": columns["cl"],
            "crtab": columns["cr"], "cst": columns["cst"], "phtab": [k - 1 for k in PHOTO_READ]}
    width = {"chtab": 173, "dtchtab": 173, "cltab": 76, "dtcltab": 76}
    assert set(code) - {"crphot"} == set(fortran)
    for name, want in fortran.items():
        got = code[name]
        assert got.size == want.size, name
        if name in SLOPES:
            values, ncol, per_kelvin = SLOPES[name]
            v = np.abs(fortran[values]).reshape(-1, ncol)
            scale = np.maximum(v[1:], v[:-1])
            if per_kelvin:
                scale = scale / np.diff(fortran["temptab"])[:, None]
            scale = np.concatenate([scale, scale[-1:]])
            difference = np.abs(got - want).reshape(-1, ncol)
            d = np.where(difference == 0, 0.0, difference / np.maximum(scale, rates.TINY))
        else:
            d = rates.differences(want, got).reshape(-1, width.get(name, want.size))
        if name in used:
            d = d[:, used[name]]
        results[name] = np.where(np.isfinite(d), d, np.inf).max()
    worst = max(results, key=results.get)
    print(f"RESULT {label}: {len(results)} tables, largest difference {results[worst]:.2e} ({worst}); " + ", ".join(f"{k} {v:.1e}" for k, v in results.items() if v > 0))
    bad = [f"{k} by {v:.3e}" for k, v in results.items() if not v <= (0 if k in COPIED else TOLERANCE)]
    assert not bad, f"tables differ from the Fortran ({label}): " + ", ".join(bad)


def test_generated_file_unedited():
    want, name = (GENERATOR.parent / "generated_tables.sha256").read_text().split()
    assert hashlib.sha256((SGCHEM / name).read_bytes()).hexdigest() == want, f"{name} was edited by hand: change the generator"


def test_layout_and_networks(executables, synthetic, tmp_path):
    code, lines = {}, {}
    for network, exe in executables.items():
        code[network], lines[network] = code_tables(exe, synthetic[0], "evolved", tmp_path)
    assert lines[5] == lines[17]
    places = sorted((int(line.split()[1]), int(line.split()[2]), line.split()[0]) for line in lines[5][1:])
    end = 0
    for start, count, name in places:
        assert start == end, f"layout: {name} starts at {start}, the table before it ends at {end}"
        end = start + count
    assert end == int(lines[5][0].split()[1]), "layout: the tables do not fill the block"
    for name in code[5]:
        assert np.array_equal(code[5][name], code[17][name]), f"networks 5 and 17 differ: {name}"
    print(f"RESULT layout: {len(places)} tables, {end} doubles")


@pytest.mark.parametrize("helium", rates.HELIUM)
def test_reference_values(executables, synthetic, helium, tmp_path):
    code, _ = code_tables(executables[5], synthetic[0], helium, tmp_path)
    bad, worst, count, seen = [], 0.0, 0, set()
    for line in REFERENCE.read_text().splitlines():
        if line.startswith("#"):
            continue
        name, *entries = line.split()
        index, want = np.array([e.split(":") for e in entries]).T
        table = code["cltab"].reshape(-1, 76)[:, int(name[2:]) - 1] if name in ("cl1", "cl2", "cl3") else code[name]
        d = rates.differences(want.astype(float), table[index.astype(int)])
        worst, count = max(worst, d.max()), count + len(d)
        seen.add(name)
        if not d.max() <= TOLERANCE:
            bad.append(f"{name}[{index[np.argmax(d)]}] by {d.max():.3e}")
    assert seen == set(IN_REFERENCE) | {"cl1", "cl2", "cl3"}
    temperature, values = rates.read_reference()
    rows = np.unique(np.linspace(0, 9999, 21).round().astype(int))
    assert np.abs(code["temptab"][rows] / temperature - 1).max() < TOLERANCE
    for name, want in values.items():
        if "@" in name:
            continue
        if helium == "primordial":
            want = values.get(name + "@primordial", want)
        table, number = name.rstrip("0123456789"), int(name.lstrip("chlrst")) - 1
        got = code[{"ch": "chtab", "cl": "cltab", "cr": "crtab", "cst": "cst"}[table]]
        got = got.reshape(10000, -1)[rows, number] if table in ("ch", "cl") else got[number]
        d = rates.differences(want, got)
        worst, count = max(worst, d.max()), count + len(d)
        if not d.max() <= TOLERANCE:
            bad.append(f"{name} by {d.max():.3e}")
    print(f"RESULT reference values, {helium}: {count} values, largest relative difference {worst:.2e}")
    assert not bad, "reference values: " + ", ".join(bad)


def test_slopes(executables, synthetic, tmp_path):
    code, _ = code_tables(executables[17], synthetic[0], "evolved", tmp_path)
    for name, (values, ncol, per_kelvin) in SLOPES.items():
        want = np.diff(code[values].reshape(-1, ncol), axis=0)
        if per_kelvin:
            want = want * (1 / np.diff(code["temptab"]))[:, None]
        assert np.array_equal(code[name].reshape(-1, ncol), np.concatenate([want, want[-1:]])), f"slopes: {name} does not belong to {values}"


def test_files_are_read_into_place(executables, synthetic, tmp_path):
    directory, want = synthetic
    code, _ = code_tables(executables[5], directory, "evolved", tmp_path)
    assert np.array_equal(code["energy_temp"], want["temp"]) and np.array_equal(code["energy_gamma"], want["gamma"])
    assert np.array_equal(code["h2_opac"].reshape(101, 101), want["opacity"].T)
    assert np.allclose(code["h2_opac_temp"], 1.5 + 0.03 * np.arange(101), rtol=1e-12) and np.allclose(code["h2_opac_column"], 17 + 0.1 * np.arange(101), rtol=1e-12)
    factor = np.maximum(np.exp(-(1e4 / want["metal_temp"]) ** 2), float(np.float32(1e-20)))
    assert np.allclose(code["metal_cool"].reshape(9, 352), np.log10(np.abs(want["metals"] * factor[:, None])).T, rtol=1e-12, atol=0)


def swap(lines):
    lines[300], lines[301] = lines[301], lines[300]


DAMAGE = {"missing": (None, "cannot open"), "empty": (lambda lines: lines.clear(), "row 1 of .*: no number"), "short": (lambda lines: lines.pop(), "no number"),
          "long": (lambda lines: lines.append(lines[-1]), "more than the expected rows"), "row_missing": (lambda lines: lines.pop(300), "row 301 of .*: not the expected grid"),
          "reordered": (swap, "row 301 of .*: not the expected grid"), "word": (lambda lines: lines.__setitem__(300, "x " + lines[300]), "row 301 of .*: no number")}


@pytest.mark.parametrize("damage", DAMAGE)
@pytest.mark.parametrize("name", (ENERGY, OPACITY, METALS))
def test_damaged_file_is_refused(executables, synthetic, name, damage, tmp_path):
    change, message = DAMAGE[damage]
    for other in (ENERGY, OPACITY, METALS):
        if other != name:
            (tmp_path / other).symlink_to(synthetic[0] / other)
    if change:
        lines = (synthetic[0] / name).read_text().splitlines()
        change(lines)
        (tmp_path / name).write_text("".join(line + "\n" for line in lines))
    out = rates.subprocess.run([str(executables[5]), str(tmp_path), str(tmp_path / "out.bin"), "0.1"], capture_output=True, text=True)
    assert out.returncode == 3 and name in out.stdout and rates.re.search(message, out.stdout), f"{damage} {name}: not refused: {out.returncode} {out.stdout[:200]}"


@needs_fortran
@pytest.mark.parametrize("helium", rates.HELIUM)
@pytest.mark.parametrize("network", [5, 17])
def test_every_entry(executables, synthetic, network, helium, tmp_path):
    code, _ = code_tables(executables[network], synthetic[0], helium, tmp_path)
    compare_all(code, fortran_tables(FORTRAN_DIR, network, helium, synthetic[0], tmp_path), f"network {network}, {helium}")


@needs_fortran
@pytest.mark.skipif(not TABLES_DIR, reason="SGCHEM_TABLES_DIR is not set")
def test_real_files(executables, tmp_path):
    for name in (ENERGY, OPACITY, METALS):
        print("RESULT", name, hashlib.sha256((Path(TABLES_DIR) / name).read_bytes()).hexdigest())
    code, _ = code_tables(executables[5], TABLES_DIR, "evolved", tmp_path)
    compare_all(code, fortran_tables(FORTRAN_DIR, 5, "evolved", TABLES_DIR, tmp_path), "network 5, real files")


@needs_fortran
def test_regenerates_byte_for_byte():
    print("RESULT", rates.run([sys.executable, "-I", GENERATOR, FORTRAN_DIR, "--check"]).strip())


def write_reference(source):
    with tempfile.TemporaryDirectory() as tmp:
        files = Path(tmp) / "files"
        synthetic_files(files)
        t5 = fortran_tables(source, 5, "evolved", files, tmp)
        t17 = fortran_tables(source, 17, "evolved", files, tmp)
        assert all(np.array_equal(t5[k], t17[k]) for k in t5), "networks 5 and 17 need separate references"
    tables = {f"cl{k + 1}": t5["cltab"].reshape(-1, 76)[:, k] for k in range(3)}
    tables.update({name: t5[name] for name in IN_REFERENCE})
    lines = ["# SGCHEM tables, values of the Fortran at the pinned version (src/cooling/sgchem/rates_from_fortran/README.md), compiled with " +
             rates.run(["gfortran", "--version"]).split("\n")[0] + " -O2.", "# Equal for networks 5 and 17. table index:value ..., the index counts from 0 as the table lies in memory."]
    for name, table in tables.items():
        index = [k - 1 for k in PHOTO_READ] if name == "phtab" else np.unique(np.linspace(0, table.size - 1, 100 if table.size > 10000 else 40).round().astype(int))
        lines.append(name + " " + " ".join("%d:%.17g" % (i, table[i]) for i in index))
    REFERENCE.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--write-reference":
        sys.exit(__doc__)
    write_reference(Path(sys.argv[2]))
