"""Temperature, photochemical rates, radiative cooling and dust temperature of SGCHEM networks 5 and 17, against the SGChem Fortran.

Always: at the 20 states per network of reference_cooling.txt every output agrees with values that the compiled Fortran gave, to 1e-12; the
dust temperature agrees to 1e-10 with the root of the Fortran's energy balance, from three starting values; unphysical states are refused.
NaN energy gives NaN temperature and infinite temperature is refused, without a table read; just below the end of the H2 opacity table
the value of its last row; the states of the file without any field (no Fortran values: finite, no photochemical rate, the rest unchanged).
Coefficients that the tables do not fill are NaN here, so that a read of one shows.

With SGCHEM_FORTRAN_DIR set to the pinned Fortran source (src/cooling/sgchem/rates_from_fortran/README.md), also: 20000 random states per
network and helium abundance, with SGCHEM_TABLES_DIR also with the real data files. No GIZMO build or run.

`python3 test_sgchem_cooling.py --write-reference FORTRAN_DIR` rewrites reference_cooling.txt.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "sgchem_tables"))
import test_sgchem_tables as tables  # noqa: E402  the synthetic data files and the build of the Fortran

rates = tables.rates
REFERENCE = HERE / "reference_cooling.txt"
INPUTS = ("temp yn dl divv redshift abundc abundo abundsi abundD G0 G0_LW G0_dust AV_ext dgr cr tdust h2 o co cp sip e hp h hd he hep hepp "
          "C N O Ne Mg Si S Ca Fe energy").split()
OUTPUTS = (["temperature", "gamma", "h2_heat_share"] + [f"photo{k}" for k in range(1, 55)] + ["G_dust", "chi", "fshield_CO"] + [f"rate{k}" for k in range(1, 29)] +
           ["total", "tdust_dense"] + [f"cmb_rate{k}" for k in range(1, 29)] + ["cmb_total", "tdust", "Rdust", "RH2", "tdust_again", "tdust_from_1500", "tdust_from_0", "refused"])
I, O = {n: i for i, n in enumerate(INPUTS)}, {n: i for i, n in enumerate(OUTPUTS)}
PHOTO = {5: (1, 10, 38, 42), 17: tables.PHOTO_READ}            # the photochemical rates that a network reads and the Fortran sets
COOLING = (1, 2, 3, 7, 8, 9, 11, 12, 13, 16, 17, 18, 20, 21, 22, 24, 25, 26, 27, 28)   # the cooling rates of both networks; 17 adds 19, HD
SOLAR = np.array([2.07e-3, 8.36e-4, 5.49e-3, 1.41e-3, 5.91e-4, 6.83e-4, 4.09e-4, 6.44e-5, 1.10e-3])
NREFERENCE, NRANDOM = 20, 20000


def random_states(n, network, seed):
    """States over more than the range that gas takes. Six digits, so that a list of them can be read."""
    r = np.random.default_rng(seed)

    def power(low, high, zero=0.0):
        return np.where(r.random(n) < zero, 0.0, 10 ** r.uniform(low, high, n))

    s = {"temp": power(0, 8.3), "yn": power(-4, 15), "dl": power(15, 22), "divv": power(-18, -9, 0.05) * r.choice([-1, 1], n), "redshift": r.choice([0, 1], n) * r.uniform(0, 30, n),
         "abundc": power(-7, -3), "abundo": power(-7, -3), "abundsi": power(-8, -4), "abundD": np.full(n, 2.6e-5), "G0": power(-3, 5, 0.05), "G0_LW": power(-3, 5, 0.05),
         "G0_dust": power(-3, 5, 0.05), "AV_ext": power(-3, 2.5, 0.5), "dgr": power(-9, 0.5, 0.05), "cr": power(-19, -13, 0.1), "tdust": power(0.4, 3.1), "energy": power(-0.5, 5)}
    s["h2"] = np.where(r.random(n) < 0.3, r.uniform(0, 0.5, n), power(-12, -0.31, 0.05))
    s["hp"] = np.where(r.random(n) < 0.2, r.uniform(0, 1, n), power(-9, 0)) * (1 - 2 * s["h2"])
    s["h"] = (1 - 2 * s["h2"]) - s["hp"]
    s["co"] = np.minimum(s["abundc"], s["abundo"]) * np.where(r.random(n) < 0.3, r.uniform(0, 1, n), power(-7, 0, 0.1))
    s["cp"], s["o"], s["sip"] = s["abundc"] - s["co"], (s["abundo"] - s["co"]) * (1 - s["hp"]), s["abundsi"]
    total = 0.1
    s["hep"] = total * power(-9, 0, 0.1)
    s["hepp"] = (total - s["hep"]) * power(-9, 0, 0.1)
    s["he"] = total - s["hep"] - s["hepp"]
    s["hd"] = 2.6e-5 * power(-9, 0, 0.1)
    s["e"] = s["hp"] + s["cp"] + s["sip"] + s["hep"] + 2 * s["hepp"]
    if network == 5:
        s.update({k: np.zeros(n) for k in ("he", "hep", "hepp", "hd")}, e=s["hp"] + s["cp"] + s["sip"])
    for name, solar in zip(INPUTS[28:37], SOLAR):
        s[name] = solar * power(-4, 1, 0.1)
    return np.array([[float(f"{v:.6g}") for v in s[name]] for name in INPUTS]).T


def build(network, tmp, source="cooling_eval.cc", flags=()):
    exe = Path(tmp) / f"{Path(source).stem}_{network}{'_checked' if flags else ''}"
    rates.run(["c++", "-std=c++17", "-O2", "-ffp-contract=off", "-Wall", "-Werror", *flags, f"-DCHEMISTRYNETWORK={network}", "-DSGCHEM", HERE / source,
               rates.SGCHEM / "chem_tables_build.cc", rates.SGCHEM / "rates_gen.cc", "-o", exe])
    return exe


@pytest.fixture(scope="module")
def executables(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("build")
    return {network: build(network, tmp) for network in (5, 17)}


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    directory = tmp_path_factory.mktemp("synthetic") / "files"
    tables.synthetic_files(directory)
    return directory


def evaluate(command, states, tmp, **kw):
    """Runs a program on the states; command: arguments with None in place of the input and output files."""
    infile, outfile = Path(tmp) / "states.bin", Path(tmp) / "out.bin"
    states.astype(float).tofile(infile)
    text = rates.run([*command[:-1], infile, outfile] if command[-1] is None else [*command[:-2], infile, outfile, command[-1]], **kw)
    return np.fromfile(outfile).reshape(len(states), len(OUTPUTS)), text.strip()


def code_values(exe, directory, helium, states, tmp):
    return evaluate([exe, directory, None, repr(rates.HELIUM[helium])], states, tmp)


def fortran_values(source, network, helium, directory, states, tmp):
    program = tables.fortran_program(HERE / "fortran_cooling.cc", source, network, helium, directory, tmp, sources_needed=("cool_func", "calc_photo"), macros=("CO_SHIELDING",))
    return evaluate([program, None], states, tmp, cwd=program.parent)[0]


def larger_terms(s, G_dust, at_cmb):
    """{rate: size of the larger of two terms whose difference it is}, from the inputs. Lines: absorption of the CMB by atoms in the ground state."""
    k, cmb = 1.38066e-16, 2.726 * (1 + s[:, I["redshift"]])

    def absorbed(species, *lines):
        return sum(g * A * E * k / np.expm1(E / cmb) * (E / cmb < 5) for g, A, E in lines) * s[:, I[species]] * s[:, I["yn"]]

    scale = {13: absorbed("o", (0.6, 8.865e-5, 227.71), (0.2, 1.275e-10, 326.57), (1 / 3, 1.772e-5, 98.86)), 16: absorbed("cp", (2, 2.291e-6, 91.25)), 17: absorbed("sip", (2, 2.17e-4, 412.24))}
    if not at_cmb:
        T = s[:, I["temp"]]
        with np.errstate(divide="ignore", invalid="ignore"):
            q = np.nan_to_num(G_dust * np.sqrt(np.minimum(T, 1e4)) / 0.5 / (s[:, I["e"]] * s[:, I["yn"]]), posinf=0)
        scale[12] = 1.3e-24 * (4.9e-2 / (1 + 4e-3 * q**0.73) + 3.7e-2 * (np.minimum(T, 1e4) / 1e4) ** 0.7 / (1 + 2e-4 * q)) * G_dust * s[:, I["yn"]] * s[:, I["dgr"]]
    return scale


def compare(label, network, states, want, got, text=""):
    results, lit = {}, states[:, I["G0"]] > 0

    def check(name, tolerance, scale=None, rows=slice(None)):
        w, g = want[rows, O[name]], got[rows, O[name]]
        d = rates.differences(w, g)
        if scale is not None:
            d = np.where(np.isfinite(g) & (np.abs(g - w) <= tolerance * scale[rows]), 0, d)
        i = int(np.argmax(d))
        results[name] = (d[i] / tolerance, d[i], np.arange(len(states))[rows][i])

    for name in ("temperature", "gamma", "h2_heat_share", "G_dust", "fshield_CO", "tdust_dense"):
        check(name, 1e-12)
    for k in PHOTO[network]:
        check(f"photo{k}", 1e-12)
    for prefix in ("", "cmb_"):
        terms = larger_terms(states, want[:, O["G_dust"]], prefix != "")
        sizes = np.zeros(len(states))
        for k in range(1, 29):
            check(f"{prefix}rate{k}", 1e-12, terms.get(k))
            sizes += np.maximum(np.abs(want[:, O[f"{prefix}rate{k}"]]), terms.get(k, 0))
        check(prefix + "total", 1e-12, sizes)
    check("chi", 1e-12, rows=lit)
    for name, tolerance in {"tdust": 1e-10, "tdust_from_1500": 1e-10, "tdust_from_0": 1e-10, "Rdust": 1e-9, "RH2": 1e-9}.items():
        check(name, tolerance, rows=lit)
    if network == 5:   # not set by the Fortran, whose coefficients 41 and 45 are 0
        for k in (41, 45):
            assert np.allclose(got[:, O[f"photo{k}"]], k * 1e-12 * states[:, I["G0"]], rtol=1e-14, atol=0)
    worst = sorted(results, key=lambda n: -results[n][0])
    print(f"RESULT {label}: {len(states)} states, {len(results)} outputs; largest differences " + ", ".join(f"{n} {results[n][1]:.1e}" for n in worst[:4]) + f"; {text}")
    bad = [f"{n} by {results[n][1]:.3e} at state {results[n][2]}" for n in worst if not results[n][0] <= 1]
    assert not bad, f"cooling differs from the Fortran ({label}): {len(bad)} outputs: " + ", ".join(bad[:8])


@pytest.mark.parametrize("network", [5, 17])
def test_reference(executables, files, network, tmp_path):
    rows = [line.split()[1:] for line in REFERENCE.read_text().splitlines() if line.startswith(f"{network} ")]
    names = next(line.split()[2:] for line in REFERENCE.read_text().splitlines() if line.startswith(f"# outputs{network} "))
    data = np.array(rows, dtype=float)
    assert len(data) == NREFERENCE
    states, want = data[:, :len(INPUTS)], np.zeros((len(data), len(OUTPUTS)))
    want[:, [O[n] for n in names]] = data[:, len(INPUTS):]
    got, text = code_values(executables[network], files, "evolved", states, tmp_path)
    compare(f"network {network}, reference", network, states, want, got, text)


def test_unphysical_states_are_refused(executables, files, tmp_path):
    states = np.repeat(random_states(1, 17, 1), 5, axis=0)
    states[:, I["temp"]] = 100, -1, np.nan, 100, 100
    states[:, I["h2"]] = 0.5, 0.1, 0.1, 0.51, -1e-3
    got, text = code_values(executables[17], files, "evolved", states, tmp_path)
    assert got[:, O["refused"]].tolist() == [0, 1, 1, 2, 2] and text.startswith("refused 4 "), f"refusal: {got[:, O['refused']]}"


@pytest.fixture(scope="module")
def checked(tmp_path_factory):
    """Evaluator that stops where NaN or infinity is converted to an integer, if the compiler has that check."""
    tmp = tmp_path_factory.mktemp("checked")
    try:
        exe = build(17, tmp, flags=("-fsanitize=float-cast-overflow", "-fno-sanitize-recover=all"))
        assert subprocess.run([str(exe)]).returncode == 2   # starts, and stops for its missing arguments
        return exe, "conversions checked"
    except (AssertionError, OSError):
        return build(17, tmp), "conversions not checked by this compiler"


@pytest.mark.parametrize("what", ["nan_energy", "infinite_temperature"])
def test_not_finite(checked, files, what, tmp_path):
    """NaN energy: NaN temperature, no table row read. Infinite temperature: refused as an unphysical temperature, like NaN."""
    exe, how = checked
    states = np.repeat(random_states(1, 17, 1), 2, axis=0)
    states[:, I["temp"]], states[:, I["h2"]], states[:, I["energy"]] = 100, 0.1, 300
    states[1, I["energy" if what == "nan_energy" else "temp"]] = np.nan if what == "nan_energy" else np.inf
    try:
        got, text = code_values(exe, files, "evolved", states, tmp_path)
    except AssertionError as e:
        raise AssertionError(f"not finite, {what}: the evaluation stopped: {str(e).strip().splitlines()[-1][:200]}") from None
    print(f"RESULT not finite, {what}: {how}; temperature {got[1, O['temperature']]}, refused {got[1, O['refused']]:.0f}")
    assert got[0, O["refused"]] == 0 and np.isfinite(got[0, O["temperature"]]), f"not finite, {what}: the valid state: {got[0, [O['temperature'], O['refused']]]}"
    if what == "nan_energy":
        assert np.isnan(got[1, O["temperature"]]) and got[1, O["gamma"]] == 5.0 / 3.0, f"not finite, {what}: temperature {got[1, O['temperature']]}, index {got[1, O['gamma']]}"
    else:
        assert got[1, O["refused"]] == 1 and text.startswith("refused 1 "), f"not finite, {what}: refused {got[1, O['refused']]}, {text}"


def test_h2_escape_below_table_end(files, tmp_path):
    """Just below the last temperature of the H2 opacity table the single-precision step gives the last row: its value, nothing read after the grid."""
    exe = build(5, tmp_path, "h2_escape_eval.cc")
    temperatures, columns = (31622.8, 31622.774, 31622.775, 31622.776), (3e17, 1e20, 5e26)   # the table ends at 10^4.5 K = 31622.7766 K
    text = rates.run([exe, files, *[repr(v) for n in columns for t in temperatures for v in (t, n)]])
    values = np.array(text.split(), dtype=float).reshape(len(columns), len(temperatures))
    print(f"RESULT H2 escape below the table end: {values.tolist()}")
    assert np.isfinite(values).all() and (values > 0).all(), f"H2 escape below the table end is not finite: {values.tolist()}"
    assert (np.abs(values[:, 1:] - values[:, :1]) <= 1e-12 * values[:, :1]).all(), f"H2 escape below the table end differs from the end: {values.tolist()}"


@pytest.mark.parametrize("network", [5, 17])
def test_dark_states(executables, files, network, tmp_path):
    """Without any field. The file holds no values of the Fortran for G0 = 0, so the states of the file are made dark and compared with themselves lit."""
    lit = np.array([line.split()[1:1 + len(INPUTS)] for line in REFERENCE.read_text().splitlines() if line.startswith(f"{network} ")], dtype=float)
    dark = lit.copy()
    dark[:, [I["G0"], I["G0_LW"], I["G0_dust"]]] = 0
    a, _ = code_values(executables[network], files, "evolved", lit, tmp_path)
    b, text = code_values(executables[network], files, "evolved", dark, tmp_path)
    assert len(dark) == NREFERENCE and np.isfinite(b).all() and not b[:, O["refused"]].any(), f"dark states (network {network}): not finite or refused; {text}"
    zero = [f"photo{k}" for k in range(1, 55)] + ["G_dust", "rate12"]
    assert not b[:, [O[n] for n in zero]].any(), f"dark states (network {network}): a photochemical rate or the photoelectric heating is not 0"
    same = ["temperature", "gamma", "h2_heat_share", "chi", "tdust_dense", "cmb_total"] + [f"{p}rate{k}" for p in ("", "cmb_") for k in range(1, 29) if (p, k) != ("", 12)]
    differ = [n for n in same if not np.array_equal(a[:, O[n]], b[:, O[n]])]
    assert not differ, f"dark states (network {network}): depend on the field: {differ[:8]}"
    td = b[:, [O["tdust"], O["tdust_from_1500"], O["tdust_from_0"]]]
    colder = int((td[:, 0] < a[:, O["tdust"]]).sum())
    print(f"RESULT network {network}, dark: {len(dark)} states; dust colder than lit in {colder}, as cold in {len(dark) - colder}; {text}")
    assert (td > 0).all() and (td <= 1500).all() and (np.abs(td - td[:, :1]) <= 2e-10 * td[:, :1]).all(), f"dark states (network {network}): dust temperature {td.tolist()}"
    assert (td[:, 0] <= a[:, O["tdust"]] * (1 + 2e-10)).all(), f"dark states (network {network}): dust warmer than lit"


@tables.needs_fortran
@pytest.mark.parametrize("network,helium,real", [(5, "evolved", 0), (5, "primordial", 0), (17, "evolved", 0), (17, "primordial", 0), (5, "evolved", 1), (17, "evolved", 1)])
def test_random_states(executables, files, network, helium, real, tmp_path):
    if real and not tables.TABLES_DIR:
        pytest.skip("SGCHEM_TABLES_DIR is not set")
    directory = tables.TABLES_DIR if real else files
    states = random_states(NRANDOM, network, 100 * network + real)
    got, text = code_values(executables[network], directory, helium, states, tmp_path)
    want = fortran_values(tables.FORTRAN_DIR, network, helium, directory, states, tmp_path)
    compare(f"network {network}, {helium}, {'real' if real else 'synthetic'} files", network, states, want, got, text)


def write_reference(source):
    lines = ["# SGCHEM cooling: states and values of the Fortran at the pinned version (src/cooling/sgchem/rates_from_fortran/README.md), compiled with " +
             rates.run(["gfortran", "--version"]).split("\n")[0] + " -O2.", "# network, then the inputs, then the outputs.", "# inputs " + " ".join(INPUTS)]
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp) / "files"
        tables.synthetic_files(directory)
        for network in (5, 17):
            needed = [f"rate{k}" for k in COOLING + ((19,) if network == 17 else ())]
            names = (["temperature", "gamma", "h2_heat_share"] + [f"photo{k}" for k in PHOTO[network]] + ["G_dust", "chi", "fshield_CO"] + needed + ["total", "tdust_dense"] +
                     ["cmb_" + n for n in needed if n not in ("rate1", "rate11", "rate12")] + ["cmb_total", "tdust", "Rdust", "RH2", "tdust_from_1500", "tdust_from_0"])
            states = random_states(NRANDOM, network, network)
            values = fortran_values(source, network, "evolved", directory, states, tmp)
            lit, acts = states[:, I["G0"]] > 0, values[:, [O[n] for n in needed]] != 0
            chosen, missing = [], np.full(len(needed), 2)
            while missing.any():   # few states in which every rate acts twice
                gain = (acts & (missing > 0)).sum(axis=1) * lit
                gain[chosen] = 0
                assert gain.max() > 0, "no list of states reaches every rate"
                chosen.append(int(np.argmax(gain)))
                missing = np.maximum(missing - acts[chosen[-1]], 0)
            rest = [i for i in np.flatnonzero(lit) if i not in chosen]
            chosen = sorted(chosen + [int(i) for i in rest[:NREFERENCE - len(chosen)]])
            assert len(chosen) == NREFERENCE
            states, values = states[chosen], values[chosen]
            absent = [n for n in OUTPUTS if n.startswith("rate") and n not in needed]
            assert not values[:, [O[n] for n in absent]].any(), "the Fortran has more rates than expected"
            lines.append(f"# outputs{network} " + " ".join(names))
            lines += [f"{network} " + " ".join("%.6g" % v for v in s) + " " + " ".join("%.15g" % v for v in row) for s, row in zip(states, values[:, [O[n] for n in names]])]
    REFERENCE.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--write-reference":
        sys.exit(__doc__)
    write_reference(Path(sys.argv[2]))
