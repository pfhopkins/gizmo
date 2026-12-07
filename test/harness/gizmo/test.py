"""General routines to build gizmo for a test and obtain ICs and params files"""

import platform
import shlex
import subprocess
import sys
from os import system, environ, path, chdir, cpu_count, remove, makedirs
from urllib.error import HTTPError, URLError
from urllib.request import urlretrieve
from shutil import move, rmtree, copyfile
from glob import glob
import pytest
import numpy as np
import h5py


def flush_colorbar(mappable, ax=None, label=None, **kwargs):
    """Add a colorbar that is flush with the axes and lines up with its edges."""
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    if ax is None:
        ax = mappable.axes
    fig = ax.get_figure()
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    return fig.colorbar(mappable, cax=cax, label=label, **kwargs)


def variant_suffix(extra_config_flags=(), *, config_file="Config.sh"):
    """Return a filename-safe suffix encoding the Config file and extra_config_flags (empty for the
    test's own Config.sh with no flags). A test's alternative Config is named Config_<tag>.sh and
    contributes <tag> (e.g. Config_mfv.sh -> "_mfv")."""
    parts = []
    if path.basename(config_file) != "Config.sh":
        stem = path.splitext(path.basename(config_file))[0]
        parts.append(stem[len("Config_"):] if stem.startswith("Config_") else stem)
    parts += extra_config_flags
    if not parts:
        return ""
    sanitized = ["".join(c if c.isalnum() else "_" for c in f) for f in parts]
    return "_" + "__".join(sanitized)


def variant_output_dir(test_name: str, extra_config_flags=(), *, config_file="Config.sh") -> str:
    """Return the output directory used for a given (test, Config, flag combination)."""
    return f"test/{test_name}/output{variant_suffix(extra_config_flags, config_file=config_file)}"


def clean_test_outputs(test_name: str, extra_config_flags=(), *, config_file="Config.sh"):
    """Remove this variant's output directory and log files from a previous test run.
    Other variants' outputs and logs (including the baseline plain "output") are left untouched.
    No-op when GIZMO_TEST_SKIP_BUILD_RUN is set (we're validating externally produced snapshots)."""
    if environ.get("GIZMO_TEST_SKIP_BUILD_RUN"):
        return
    test_dir = f"test/{test_name}"
    output_dir = variant_output_dir(test_name, extra_config_flags, config_file=config_file)
    if path.isdir(output_dir):
        rmtree(output_dir)
    suffix = variant_suffix(extra_config_flags, config_file=config_file)
    for f in (f"test_{test_name}{suffix}.out", f"test_{test_name}{suffix}.err"):
        if path.isfile(path.join(test_dir, f)):
            remove(path.join(test_dir, f))


def physical_cores():
    """Number of physical cores, which is what core binding allocates -- not cpu_count(),
    which counts hardware threads and so doubles the answer wherever SMT is on."""
    if platform.system() == "Darwin":
        try:
            return int(subprocess.run(["sysctl", "-n", "hw.physicalcpu"],
                                      capture_output=True, text=True, check=True).stdout)
        except (OSError, ValueError, subprocess.CalledProcessError):
            pass
    else:
        try:
            cores, pkg, core = set(), None, None
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if ":" not in line:
                        if core is not None:
                            cores.add((pkg, core))
                        pkg = core = None
                        continue
                    key, val = (t.strip() for t in line.split(":", 1))
                    if key == "physical id":
                        pkg = val
                    elif key == "core id":
                        core = val
            if core is not None:
                cores.add((pkg, core))
            if cores:
                return len(cores)
        except OSError:
            pass
    return cpu_count() or 1


def default_omp_threads():
    """Return the default number of OpenMP threads for tests."""
    return 2


DEFAULT_MPI_RANKS = 2


def default_mpi_ranks(max_ranks=None):
    """Return the number of MPI ranks to use. Optionally cap at max_ranks.

    Fixed rather than derived from the CPU count. A rank count that varies by machine
    makes every rank-sensitive tolerance in the suite machine-dependent: the same test
    then passes on one host and fails on another with more cores, which is a property of
    the harness rather than of the code under test. Two ranks is also the minimum that
    exercises the ghost exchange at all, so it is what the correctness bars need, and it
    leaves the rest of the machine free for other work."""
    n = DEFAULT_MPI_RANKS
    if max_ranks is not None:
        n = min(n, max_ranks)
    return max(n, 1)


_KOKKOS_SYSTYPES = ("MacBookCellar_Kokkos", "MacBookConda_Kokkos", "Vista")


def _current_systype():
    """Read active SYSTYPE from environment or Makefile.systype (first uncommented SYSTYPE=... line)."""
    if environ.get("SYSTYPE"):
        return environ["SYSTYPE"].strip().strip('"').strip("'")
    try:
        with open("src/Makefile.systype") as f:
            for line in f:
                line = line.strip()
                if line.startswith("SYSTYPE=") and not line.startswith("#"):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    except FileNotFoundError:
        pass
    return ""


def build_gizmo_for_test(test_name: str, num_openmp_threads: int = 0, extra_config_flags: tuple = (), *, config_file: str = "Config.sh"):
    """Sets environment variables and runs a script for building gizmo for a given test.
    config_file names the Config in the test's directory to build from (default Config.sh); use an
    alternative file where a variant must replace a flag rather than add one (e.g. another hydro method).
    If num_openmp_threads > 0, appends OPENMP=<num_openmp_threads> to Config.sh before building.
    extra_config_flags is a tuple of strings to append to Config.sh (e.g. ("TRANSPORT_SUBCYCLE=10",)).
    No-op when GIZMO_TEST_SKIP_BUILD_RUN is set (we're validating externally produced snapshots)."""
    if environ.get("GIZMO_TEST_SKIP_BUILD_RUN"):
        return
    system("rm -f src/GIZMO test/*/GIZMO")
    copyfile(f"test/{test_name}/{config_file}", "src/Config.sh")  # raises if the Config is missing, rather than building a stale one
    if num_openmp_threads > 0:
        with open("src/Config.sh", "a") as f:
            f.write(f"\nOPENMP={num_openmp_threads}\n")
    if extra_config_flags:
        with open("src/Config.sh", "a") as f:
            for flag in extra_config_flags:
                f.write(f"\n{flag}\n")
    system("make clean && make -j8")
    if not path.isfile("src/GIZMO"):
        raise FileNotFoundError("Did not successfully build GIZMO")
    move("src/GIZMO", f"test/{test_name}/GIZMO")
    system(f"chmod +x test/{test_name}/GIZMO")


def download_test_files(test_name: str, params_name: str = None):
    """Downloads the ICs and parameter files for a test of a given name"""

    website_path = "http://www.tapir.caltech.edu/~phopkins/sims/"
    website_path2 = f"https://users.flatironinstitute.org/~mgrudic/gizmo_tests/{test_name}/"

    # The IC to fetch is whatever the parameter file asks for, which is not always
    # <test_name>_ics.hdf5: some tests use a different name (shocktube and aneos_shocktube
    # both want shocktube_ics_emass) and some borrow another test's (gravtree uses
    # ../evrard/evrard_ics). Keying the download off the test name alone silently skipped
    # those, and the test then failed for want of a file that was available all along.
    # Fall back to the convention when there is no params file or no InitCondFile in it.
    icfile = f"{test_name}_ics.hdf5"
    try:
        ic_param = parse_params(f"{params_name or test_name}.params").get("InitCondFile")
        if ic_param:
            icfile = ic_param if path.splitext(ic_param)[1] else ic_param + ".hdf5"
    except OSError:
        pass

    exactfile = f"{test_name}_exact.txt"  # exact solution (might not exist!)
    exactfile2 = f"{test_name}_exact.hdf5"  # exact solution (might not exist!)

    for f in icfile, exactfile, exactfile2:
        if path.isfile(f):
            continue
        # Both stores are flat, so request the basename even when the local destination
        # sits in another test's directory.
        remote = path.basename(f)
        dest_dir = path.dirname(f)
        if dest_dir:
            makedirs(dest_dir, exist_ok=True)
        try:
            urlretrieve(website_path + remote, f)
        except (HTTPError, URLError):
            try:
                urlretrieve(website_path2 + remote, f)
            except (HTTPError, URLError):
                print(f"Could not find {remote} at {website_path} or {website_path2}")

    if not path.isfile(icfile):
        raise (FileNotFoundError(f"Could not find ICs and params for test {test_name}"))


DEFAULT_TEST_TIMEOUT = None  # opt-in: no timeout by default

# Dropped in a run's output directory when the run did not reach TimeMax. finalize_variant_output
# moves that directory as-is, so without a marker a killed run is indistinguishable on disk from a
# complete one, and any cross-variant comparison silently compares different end times.
TRUNCATED_MARKER = "RUN_TRUNCATED"

# GIZMO prints this on the one path that exits the main loop having reached TimeMax (core/run.cc).
_GIZMO_FINISHED = "Final time="


def _resolve_test_timeout(timeout):
    """Effective subprocess timeout: explicit argument, else GIZMO_TEST_TIMEOUT, else the default."""
    if timeout is not None:
        return timeout
    env = environ.get("GIZMO_TEST_TIMEOUT")
    if env:
        try:
            val = float(env)
        except ValueError:
            return DEFAULT_TEST_TIMEOUT
        return val if val > 0 else None
    return DEFAULT_TEST_TIMEOUT


def _run_output_dir(test_name: str, paramsfile: str) -> str:
    """A run's OutputDir, relative to the test directory (i.e. to run_test's working directory)."""
    try:
        return parse_params(paramsfile).get("OutputDir", "output")
    except OSError:
        return "output"


def mark_run_truncated(test_name: str, reason: str, paramsfile: str = None):
    """Record in the run's output directory that it did not reach TimeMax."""
    d = _run_output_dir(test_name, paramsfile or f"{test_name}.params")
    try:
        makedirs(d, exist_ok=True)
        with open(path.join(d, TRUNCATED_MARKER), "w") as f:
            f.write(reason + "\n")
    except OSError:
        pass  # best-effort: never mask the real failure with a bookkeeping error


def run_truncated_reason(test_name: str, extra_config_flags=(), *, config_file="Config.sh"):
    """Why this variant's run did not finish, or None if it did. Call from the repo root."""
    marker = path.join(variant_output_dir(test_name, extra_config_flags, config_file=config_file), TRUNCATED_MARKER)
    if not path.isfile(marker):
        return None
    with open(marker) as f:
        return f.read().strip() or "run did not reach TimeMax"


def _log_tail(logfile: str, nbytes: int = 4000) -> str:
    try:
        with open(logfile, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - nbytes))
            return f.read().decode(errors="replace")
    except OSError:
        return ""


def _log_reached_timemax(logfile: str, nbytes: int = 262144) -> bool:
    """GIZMO announces reaching TimeMax near the end of stdout; scanning the tail is enough
    and keeps this cheap on the multi-GB logs that deep timestep hierarchies produce."""
    return _GIZMO_FINISHED in _log_tail(logfile, nbytes)


def _check_gizmo_exit(test_name: str, returncode: int, outfile: str, errfile: str, paramsfile: str):
    """Fail loudly if GIZMO did not run to completion.

    Exit status alone is not enough: GIZMO also returns 0 when it leaves the main loop early on
    a 'stop' file or its CPU-time limit, and when it gives up in domain decomposition. In those
    cases the only symptom is a short final snapshot, which a test that does not happen to call
    assert_final_time will report as a pass."""
    if returncode != 0:
        mark_run_truncated(test_name, f"GIZMO exited with status {returncode}", paramsfile)
        raise RuntimeError(
            f"GIZMO exited with status {returncode} for test '{test_name}'.\n"
            f"--- tail of {errfile} ---\n{_log_tail(errfile)}\n"
            f"--- tail of {outfile} ---\n{_log_tail(outfile)}"
        )
    if not _log_reached_timemax(outfile):
        mark_run_truncated(test_name, "GIZMO exited 0 without reaching TimeMax", paramsfile)
        raise RuntimeError(
            f"GIZMO exited 0 for test '{test_name}' but never reported reaching TimeMax, so it "
            "left the main loop early -- a 'stop' file in the output directory or the "
            "TimeLimitCPU cutoff both do this and both exit 0.\n"
            f"--- tail of {outfile} ---\n{_log_tail(outfile)}"
        )


_MPIRUN_IS_OPEN_MPI = None


def mpirun_is_open_mpi() -> bool:
    """Whether the mpirun on PATH is Open MPI, whose placement flags (--use-hwthread-cpus, --bind-to,
    --map-by) other MPI libraries (Intel MPI, MPICH) reject. Asked once per pytest process."""
    global _MPIRUN_IS_OPEN_MPI
    if _MPIRUN_IS_OPEN_MPI is None:
        try:
            version = subprocess.run(["mpirun", "--version"], capture_output=True, text=True, timeout=30)
            _MPIRUN_IS_OPEN_MPI = "open mpi" in (version.stdout + version.stderr).lower()
        except (OSError, subprocess.TimeoutExpired):
            _MPIRUN_IS_OPEN_MPI = False
    return _MPIRUN_IS_OPEN_MPI


def mpi_launch_command(num_mpi_ranks: int, num_openmp_threads: int = 0) -> list:
    """The launcher part of the command that runs GIZMO (everything before ./GIZMO), as an argument list.
    Every test that starts GIZMO launches it with this, so one setting covers the whole suite.

    GIZMO_TEST_MPI_LAUNCHER, if set, is used as written: for systems that require their own launcher,
    e.g. "srun --ntasks={ranks} --cpus-per-task={threads}" or "ibrun -n {ranks}". {ranks} and {threads} are replaced
    by the run's rank and thread counts. Otherwise Open MPI's mpirun is given its placement flags, and any
    other mpirun (Intel MPI, MPICH) only -np. Also sets the OpenMP placement variables to match."""
    threads = num_openmp_threads if num_openmp_threads > 0 else 1
    launcher = environ.get("GIZMO_TEST_MPI_LAUNCHER")
    bind_cores = (launcher is None and num_openmp_threads > 0 and environ.get("GIZMO_TEST_BIND_CORES")
                  and mpirun_is_open_mpi() and num_mpi_ranks * num_openmp_threads <= physical_cores())
    if bind_cores:
        # Opt-in: give each rank its own set of cores and keep that rank's threads inside it.
        # Measured worth 34% on a 48x2 Genoa node, but it is off by default because this
        # machine routinely runs several independent tests at once from sibling checkouts,
        # and pinned ranks from one of them contend with every other. PE=n also needs
        # ranks*threads <= physical cores or the job fails to launch rather than merely
        # running slowly, and it cannot be combined with --use-hwthread-cpus.
        environ["OMP_PROC_BIND"] = "close"
        environ["OMP_PLACES"] = "cores"
        return ["mpirun", "-np", str(num_mpi_ranks), "--map-by", f"slot:PE={num_openmp_threads}", "--bind-to", "core"]
    # Assigned, not setdefault: the bind branch above sets these for its own run, and
    # a later unbound run in the same pytest process would otherwise inherit them.
    # `false` is the documented unit-testing value, and leaving placement to the OS is
    # what lets concurrent runs share the machine.
    environ["OMP_PROC_BIND"] = "false"
    environ["OMP_PLACES"] = "threads"
    if launcher is not None:
        try:
            words = shlex.split(launcher)
        except ValueError as err:
            raise RuntimeError(f"GIZMO_TEST_MPI_LAUNCHER={launcher!r} cannot be parsed ({err}); "
                               "check its quoting") from None
        if not words:
            raise RuntimeError("GIZMO_TEST_MPI_LAUNCHER is set but empty; unset it, or give the launcher command")
        return [word.replace("{ranks}", str(num_mpi_ranks)).replace("{threads}", str(threads)) for word in words]
    if mpirun_is_open_mpi():
        return ["mpirun", "-np", str(num_mpi_ranks), "--use-hwthread-cpus", "--bind-to", "none"]
    return ["mpirun", "-np", str(num_mpi_ranks)]


def run_test(test_name: str, num_mpi_ranks: int = 1, num_openmp_threads: int = 0,
             timeout: float = None, param_overrides: dict = None,
             allow_nonzero_exit: bool = False, params_name: str = None, *, log_suffix: str = ""):
    """Runs the test. If num_openmp_threads > 0, sets OMP_NUM_THREADS for the run.
    The run's stdout/stderr go to test_<name><log_suffix>.out/.err (build_and_run_test passes the variant suffix,
    so each Config variant keeps its own logs).
    If the GIZMO subprocess exceeds the timeout, it is killed and the test is skipped via
    pytest.skip; the timeout defaults to GIZMO_TEST_TIMEOUT, or to no timeout at all.
    param_overrides replaces parameter values for this run only, via a sibling params file.
    Raises if GIZMO exits nonzero or stops before TimeMax, unless allow_nonzero_exit is set --
    for the rare test whose subject IS a failed run, where the exit check would otherwise fire
    before the test's own assertions can run.
    No-op when GIZMO_TEST_SKIP_BUILD_RUN is set (we're validating externally produced snapshots)."""
    if environ.get("GIZMO_TEST_SKIP_BUILD_RUN"):
        return
    # Always set it. Left unset, the OpenMP runtime gives every rank the whole node: main.cc's
    # omp_get_num_threads() then reports all cores, so an 8-rank run on a 96-core node asks for
    # 8 x 96 threads, while pinning.cc reads the same unset variable and lays out cpusets
    # assuming one thread per rank. "No OpenMP requested" has to mean one thread, not all of them.
    environ["OMP_NUM_THREADS"] = str(num_openmp_threads if num_openmp_threads > 0 else 1)
    # Pin BLAS to single-threaded so transitive uses (e.g. via Hypre's BoomerAMG
    # in MHD_MODIFIED_GRADIENT) don't introduce nondeterministic/non-reproducible
    # results that get amplified by the divergence-cleaning feedback loop.
    environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    environ.setdefault("MKL_NUM_THREADS", "1")
    paramsfile = f"{params_name or test_name}.params"
    if param_overrides:
        paramsfile = write_params_with_overrides(paramsfile, param_overrides)

    cmd = mpi_launch_command(num_mpi_ranks, num_openmp_threads) + ["./GIZMO", paramsfile, "0"]

    effective_timeout = _resolve_test_timeout(timeout)
    outfile, errfile = f"test_{test_name}{log_suffix}.out", f"test_{test_name}{log_suffix}.err"
    with open(outfile, "w") as out, open(errfile, "w") as err:
        # Record how the run was actually launched. Rank and thread counts and the binding
        # policy are decided here, so without this the only evidence of the geometry a given
        # result came from is gone the moment the process exits.
        out.write("# launch: " + " ".join(cmd) + "\n")
        out.flush()
        try:
            proc = subprocess.run(cmd, stdout=out, stderr=err, timeout=effective_timeout, check=False)
        except subprocess.TimeoutExpired:
            reason = f"{test_name} exceeded {effective_timeout}s timeout; GIZMO subprocess killed"
            mark_run_truncated(test_name, reason, paramsfile)
            pytest.skip(reason)
    if not allow_nonzero_exit:
        _check_gizmo_exit(test_name, proc.returncode, outfile, errfile, paramsfile)


def _find_repo_root():
    """The GIZMO checkout the tests run in. The harness runs from the repository root (the builds and the
    tests use paths relative to it), so that is the directory pytest was started in, taken here at import,
    before any test changes directory. This file's own location is only the fallback: after `pip install .`
    it is site-packages, and an editable install shared by several checkouts points at only one of them."""
    cwd = path.abspath(".")
    if path.isfile(path.join(cwd, "src", "Makefile")) and path.isdir(path.join(cwd, "test", "harness")):
        return cwd
    return path.dirname(path.dirname(path.dirname(path.dirname(path.abspath(__file__)))))


REPO_ROOT = _find_repo_root()


def get_cooling_tables(test_directory="."):
    """Downloads spcool_tables.tar.gz and copies TREECOOL to test directory.
    Idempotent: skips steps whose targets already exist (supports symlinks as well as
    real files/dirs), so tests that share cooling data with sibling tests via symlinks
    don't trigger unnecessary downloads."""

    spcool_dir = f"{test_directory}/spcool_tables"
    if not (path.isdir(spcool_dir) or path.islink(spcool_dir)):
        url = "https://users.flatironinstitute.org/~mgrudic/gizmo_tests/spcool_tables.tgz"
        tarball = f"{test_directory}/spcool_tables.tgz"
        urlretrieve(url, tarball)
        # Remove the tarball by its full path, not a bare name relative to whatever the
        # caller's working directory happens to be, and only once tar has succeeded: a
        # truncated download would otherwise leave a partial spcool_tables/ that the
        # directory check above then accepts as complete on every later run.
        system(f"tar -xf {tarball} -C {test_directory}/ && rm -f {tarball}")
    treecool_dst = f"{test_directory}/TREECOOL"
    if not (path.isfile(treecool_dst) or path.islink(treecool_dst)):
        # Resolve the TREECOOL source against the repo root, not the cwd: callers
        # that chdir into the test dir before calling (e.g. isodisk) would otherwise
        # look for data/cooling/TREECOOL under the test dir.
        treecool_src = path.join(REPO_ROOT, "data", "cooling", "TREECOOL")
        system(f"cp {treecool_src} {test_directory}")


def get_stellar_evolution_tables() -> dict:
    """Install the stella-tables tables once with scripts/get_stella_deps.sh (scripts/get_stella_tables.sh: the newest commit
    of stella-tables main, no pinned commit, into the default install GIZMO reads when no path is set) and return the
    parameter values pointing at them. With GIZMO_STELLA_TABLES_DIR set, scripts/get_stella_tables.sh installs into that
    directory instead. An install is reused as it is (get_stella_tables.sh --update moves it to the newest commit); GIZMO
    checks the files against the hashes their install recorded. The scripts run with this interpreter as PYTHON (it has
    numpy and h5py, which the harness needs anyway); set PYTHON to override."""
    repo_root = path.dirname(path.dirname(path.dirname(path.dirname(path.abspath(__file__)))))
    own = environ.get("GIZMO_STELLA_TABLES_DIR")
    cmd = ["bash", path.join(repo_root, "scripts", "get_stella_tables.sh"), own] if own else ["bash", path.join(repo_root, "scripts", "get_stella_deps.sh"), "--tables"]
    out = subprocess.run(cmd, capture_output=True, text=True, env={**environ, "PYTHON": environ.get("PYTHON", sys.executable)})
    if out.returncode != 0:
        raise RuntimeError(f"{path.basename(cmd[1])} failed:\n{out.stdout}\n{out.stderr}")
    prefix = [l.split()[3][:-len("/stellar_tables_unified.hdf5")] if l.startswith("parameter file: ") else l.split()[2]
              for l in out.stdout.splitlines() if l.startswith("parameter file: StellarTablesFile ") or l.startswith("get_stella_deps: tables ")][-1]
    return {"StellarTablesFile": path.join(prefix, "stellar_tables_unified.hdf5")}


def write_params_with_overrides(paramsfile: str, overrides: dict) -> str:
    """Write a sibling parameter file with overrides applied, and return its name.

    Lets one variant of a test run with e.g. a shorter TimeMax without a duplicate params
    file drifting out of sync with the original."""
    out = paramsfile.replace(".params", "_override.params")
    remaining = dict(overrides)
    lines = []
    with open(paramsfile) as f:
        for line in f:
            key = line.split("%")[0].split()
            if key and key[0] in remaining:
                lines.append(f"{key[0]}    {remaining.pop(key[0])}\n")
            else:
                lines.append(line)
    lines += [f"{k}    {v}\n" for k, v in remaining.items()]
    with open(out, "w") as f:
        f.write(f"% generated from {paramsfile}; overrides: {overrides}\n")
        f.writelines(lines)
    return out


_BASELINE_STASH = "__output_baseline_stash__"


def _test_dir(test_name: str, caller: str):
    """Absolute path to test/<name>, resolved against the repo root rather than the caller's
    working directory.

    The stash and variant moves below must not depend on the working directory: ~25 tests
    chdir into their own directory and call finalize_variant_output() from a finally block,
    and any raise inside the body skips the chdir back. run_test() raises exactly that way
    when GIZMO exceeds its timeout, so a timed-out variant reaches the finally from the test
    directory, where every relative path misses -- turning a clean skip into a RuntimeError
    and leaving the baseline stashed with the variant's output standing in for it.

    The repo root is REPO_ROOT (same as get_cooling_tables)."""
    d = path.join(REPO_ROOT, "test", test_name)
    if not path.isdir(d):
        raise RuntimeError(f"{caller}('{test_name}'): no such test directory {d}")
    return d


def problem_output_dir(test_name: str, params_name: str = None, extra_config_flags=(), *, config_file="Config.sh"):
    """Where a problem's run ends up. Several problems share a directory when they are
    variants of one family, so the directory is keyed on the problem (its parameter file)
    rather than on the family, and the flag suffix distinguishes Config variants of it."""
    tdir = _test_dir(test_name, "problem_output_dir")
    stem = "output" if not params_name or params_name == test_name else f"output_{params_name}"
    return path.join(tdir, stem + variant_suffix(extra_config_flags, config_file=config_file))


def stash_baseline_output(test_name: str, extra_config_flags=(), *, config_file="Config.sh"):
    """If running a non-baseline variant, move an existing output/ aside so the variant
    run doesn't clobber it. Returns True if a stash was made."""
    if not variant_suffix(extra_config_flags, config_file=config_file):
        return False
    tdir = _test_dir(test_name, "stash_baseline_output")
    plain = path.join(tdir, "output")
    stash = path.join(tdir, _BASELINE_STASH)
    if path.isdir(plain):
        if path.isdir(stash):
            rmtree(stash)
        move(plain, stash)
        return True
    return False


def finalize_variant_output(test_name: str, extra_config_flags=(), *, config_file="Config.sh"):
    """After a non-baseline run, rename output/ → variant dir, then restore the
    baseline stash (if any). Idempotent and safe to call in a finally block."""
    if not variant_suffix(extra_config_flags, config_file=config_file):
        return
    tdir = _test_dir(test_name, "finalize_variant_output")
    plain = path.join(tdir, "output")
    stash = path.join(tdir, _BASELINE_STASH)
    dst = path.join(tdir, "output" + variant_suffix(extra_config_flags, config_file=config_file))
    if path.isdir(plain):
        if path.isdir(dst):
            rmtree(dst)
        move(plain, dst)
    if path.isdir(stash):
        if path.isdir(plain):
            rmtree(plain)
        move(stash, plain)


def build_and_run_test(test_name: str, num_mpi_ranks: int = 1, num_openmp_threads: int = 0, extra_config_flags: tuple = (),
                       timeout: float = None, param_overrides: dict = None,
                       allow_nonzero_exit: bool = False, params_name: str = None, *, config_file: str = "Config.sh"):
    """Top-level routine that does all necessary building, downloading, and running of the test.
    When extra_config_flags is non-empty or config_file is not the test's Config.sh, the resulting
    output/ directory is renamed to a variant-specific name so that several variants can coexist on disk. The baseline
    output/ (if any) is temporarily stashed aside so it isn't overwritten by the variant run.

    Set env var GIZMO_TEST_SKIP_BUILD_RUN=1 to reuse snapshots already present in
    test/<name>/output/ — useful for validating a remote (e.g. Vista GPU) run against
    the pytest assertions + plots without rebuilding/rerunning locally."""
    if environ.get("GIZMO_TEST_SKIP_BUILD_RUN"):
        return
    clean_test_outputs(test_name, extra_config_flags, config_file=config_file)
    build_gizmo_for_test(test_name, num_openmp_threads, extra_config_flags, config_file=config_file)
    stash_baseline_output(test_name, extra_config_flags, config_file=config_file)
    try:
        chdir(f"test/{test_name}/")
        download_test_files(test_name, params_name)
        run_test(test_name, num_mpi_ranks, num_openmp_threads, timeout=timeout,
                 param_overrides=param_overrides, allow_nonzero_exit=allow_nonzero_exit,
                 params_name=params_name, log_suffix=variant_suffix(extra_config_flags, config_file=config_file))
        chdir("../../")
    finally:
        if params_name and params_name != test_name:
            # GIZMO always writes OutputDir "output"; move it under this problem's own name
            # so family members sharing the directory do not overwrite one another.
            dst = problem_output_dir(test_name, params_name, extra_config_flags, config_file=config_file)
            src = path.join(_test_dir(test_name, "build_and_run_test"), "output")
            if path.isdir(src):
                if path.isdir(dst):
                    rmtree(dst)
                move(src, dst)
            # A Config variant stashed the family's baseline output/ before the run; put it back.
            stash = path.join(_test_dir(test_name, "build_and_run_test"), _BASELINE_STASH)
            if path.isdir(stash) and not path.isdir(src):
                move(stash, src)
        else:
            finalize_variant_output(test_name, extra_config_flags, config_file=config_file)


def parse_params(params_file: str) -> dict:
    """Parse a GIZMO parameter file and return a dict of key-value pairs."""
    params = {}
    with open(params_file) as f:
        for line in f:
            line = line.split("%")[0].strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 2:
                params[parts[0]] = parts[1]
    return params


def get_final_snapshot(test_name: str, extra_config_flags=(), *, config_file="Config.sh") -> str:
    """Return the path to the last snapshot produced by a test (variant-aware)."""
    output_dir = variant_output_dir(test_name, extra_config_flags, config_file=config_file)
    snaps = sorted(glob(f"{output_dir}/snapshot_*.hdf5"))
    if not snaps:
        raise RuntimeError(f"No snapshots found for test {test_name} in {output_dir}")
    return snaps[-1]


def gas_conserved_totals(snapshot_file: str) -> dict:
    """Total mass, momentum vector and energy sum m (u + v^2/2) of the gas in a snapshot. Without
    gravity or external forces these are the hydro-conserved quantities (non-cosmological runs).
    Note that under MFV the snapshot Masses are the masses predicted between kicks, not the
    conserved ledger, so their sum is not exactly constant even when the scheme conserves mass."""
    with h5py.File(snapshot_file, "r") as F:
        gas = F["PartType0"]
        m = gas["Masses"][:].astype(np.float64)
        v = gas["Velocities"][:].astype(np.float64)
        u = gas["InternalEnergy"][:].astype(np.float64)
    return {"mass": m.sum(), "momentum": (m[:, None] * v).sum(axis=0),
            "energy": (m * (u + 0.5 * (v * v).sum(axis=1))).sum()}


def gas_conservation_errors(first_snapshot: str, last_snapshot: str) -> dict:
    """Relative change of total gas mass and energy between two snapshots, and the change of total
    momentum in units of sqrt(2 M E) at the first (the net momentum itself is often zero)."""
    a, b = gas_conserved_totals(first_snapshot), gas_conserved_totals(last_snapshot)
    return {"mass": abs(b["mass"] - a["mass"]) / a["mass"],
            "energy": abs(b["energy"] - a["energy"]) / abs(a["energy"]),
            "momentum": np.linalg.norm(b["momentum"] - a["momentum"]) / np.sqrt(2. * a["mass"] * abs(a["energy"]))}


def assert_final_time(snapshot_file: str, test_name: str, rtol: float = 1e-6, time_max: float = None):
    """Assert that the snapshot time matches TimeMax from the test's parameter file, or the
    given time_max when the run overrode it (see run_test's param_overrides)."""
    if time_max is None:
        params_file = f"test/{test_name}/{test_name}.params"
        params = parse_params(params_file)
        time_max = float(params["TimeMax"])
    with h5py.File(snapshot_file, "r") as F:
        time = float(F["Header"].attrs["Time"])
    assert abs(time - time_max) < rtol * abs(
        time_max
    ), f"Snapshot time {time} does not match TimeMax {time_max} (rtol={rtol})"


def assert_snapshots_are_close(
    snapshot1: str,
    snapshot2: str,
    fields_to_compare: tuple = ("Density", "Velocities", "InternalEnergy"),
    rtol: float = 1e-2,
    atol: float = 0,
):
    """Test-assert that the specified gas data fields in two snapshots are within specified tolerance"""
    fields_to_read = ("ParticleIDs",) + fields_to_compare

    datafields = {snapshot1: {}, snapshot2: {}}
    for s in snapshot1, snapshot2:
        with h5py.File(s, "r") as F:  # read
            for f in fields_to_read:
                datafields[s][f] = F["PartType0/" + f][:]

        id_order = datafields[s]["ParticleIDs"].argsort()
        for f in fields_to_read:  # sort by ID
            datafields[s][f] = datafields[s][f][id_order]

    for f in fields_to_compare:
        np.testing.assert_allclose(
            datafields[snapshot1][f], datafields[snapshot2][f], rtol=rtol, atol=atol,
            err_msg=f"Field {f} differs between {snapshot1} and {snapshot2}",
        )


def plot_1D_snapshot_comparison(
    snapshot1: str,
    snapshot2: str,
    fields_to_plot: tuple = ("Density", "Velocities", "InternalEnergy"),
    output_dir: str = ".",
):
    """Plot 1D comparison of gas data fields between two snapshots, sorted by particle ID."""
    fields_to_read = ("ParticleIDs", "Coordinates") + fields_to_plot

    datafields = {snapshot1: {}, snapshot2: {}}
    for s in snapshot1, snapshot2:
        with h5py.File(s, "r") as F:
            for f in fields_to_read:
                datafields[s][f] = F["PartType0/" + f][:]

        id_order = datafields[s]["ParticleIDs"].argsort()
        for f in fields_to_read:
            datafields[s][f] = datafields[s][f][id_order]

    from matplotlib import pyplot as plt
    for f in fields_to_plot:
        plt.plot(datafields[snapshot1]["Coordinates"][:, 0], datafields[snapshot1][f], ".", label="Initial")
        plt.plot(datafields[snapshot2]["Coordinates"][:, 0], datafields[snapshot2][f], ".", label="Final")
        plt.legend()
        plt.ylabel(f)
        plt.xlabel("x")
        plt.savefig(path.join(output_dir, f"{f}.png"))
        plt.close()
