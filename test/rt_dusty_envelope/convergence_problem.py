"""rt_dusty_envelope as a problem for test/rt_convergence.py: a star in a dusty envelope in radiative equilibrium, with
RT_OPEN_BOX_BOUNDARY. Error measures (rt_envelope_exact.summary; means of |ratio - 1| over shells from 2 cells out):
  flux         flux conservation, 4 pi r^2 sum_b F_r (c/c_r) / L
  force_rule   applied force / (kappa_IR F_IR / c_r)
  force_exact  applied force / (kappa_IR L / (4 pi r^2 c))
  diffusion    (E - E_out) / integral of 3 kappa rho F / c_r, where kappa rho dx > 1
  lte          T_dust / T_rad where kappa rho dx > 1
  gas_dust     T_gas / T_dust
  outflow      energy deleted at the faces per time / ((c_r/c) L) - 1 (signed)"""

from pathlib import Path

HERE = Path(__file__).resolve().parent
PARAMS = HERE / "rt_dusty_envelope.params"
BASE_OVERRIDES = {"TimeMax": "8", "TimeBetSnapshot": "0.5"}
FLAGS = ["RT_OPEN_BOX_BOUNDARY"]
HYDRO = False  # FREEZE_HYDRO in Config.sh
ERROR_KEYS = ("flux", "force_rule", "force_exact", "diffusion", "lte", "gas_dust", "outflow")
N_H = 4e6


def configure(regime, extra_flags):
    pass


def make_ic(directory, n):
    from make_rt_dusty_envelope_ics import make_rt_dusty_envelope_ics
    directory.mkdir(parents=True, exist_ok=True)
    fn = directory / f"envelope_{n}.hdf5"
    if not fn.exists():
        make_rt_dusty_envelope_ics(str(fn), n_side=n, n_h=N_H)
    return fn


def metrics(run_dir, c_ratio):
    import rt_envelope_exact as X
    s = X.summary(run_dir / "output", c_ratio * X.C_KMS)
    s.pop("rows")
    return s
