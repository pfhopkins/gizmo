"""Initial conditions of test/stella_ic_star_read: a 12^3 lattice of 1 Msun gas cells at n_H = 10 (the Sedov SN test's gas,
u = 0.97494188 (km/s)^2, about 100 K, at rest, periodic) with single stars in PartType4. Units kpc, 1e10 Msun, km/s; ages in
the code's year (3.155e7 s).

Stars (each a dict for make_ics):
  sn_star:   12 Msun, Z 0.014, all record fields, aged to the table death age less 1.5e-6 code: dies at t = 1.5e-6
  other:     a Type 4 particle that is not a single star (SingleStarDrawnMass 0), IC formation time -1e-4
  wd:        a white dwarf: drawn 3 Msun, Z 0.014, event bits 2 (AGB done), mass = the table remnant, 0.5 Gyr old
  wind_star: 40 Msun, Z 0.014, half way through its main-sequence life, without the wind-state datasets
Variants drop or alter one dataset to check the stops of INPUT_READ_STELLA_STARS."""
import h5py
import numpy as np

UNIT_M = 1e10                                      # Msun per code mass
YR_PER_CODE = 3.085678e21 / 1e5 / 3.155e7          # yr per code time
DX = 0.022640179148666114 / 16                     # kpc: lattice spacing of 1 Msun cells at n_H = 10 (X = 0.7)
NG = 12
BOX = NG * DX
U_GAS = 0.97494188
Z0 = 0.014
T_DEATH_CODE = 1.5e-6                              # the 12 Msun star dies this long after the start [code]


def table_star(tables_file, M, Z=Z0):
    """t_PMS, lifetime [yr], remnant type and mass of a grid star"""
    with h5py.File(tables_file, "r") as f:
        iz = int(np.argmin(abs(f["Z"][:] - Z))); im = int(np.argmin(abs(f["M_init"][:] - M)))
        assert abs(f["Z"][iz] - Z) < 1e-12 and abs(f["M_init"][im] - M) < 1e-9, "not a grid star"
        return float(f["t_PMS"][iz, im]), float(f["lifetime_yr"][iz, im]), int(f["remnant_type"][iz, im]), float(f["remnant_mass"][iz, im])


def stars(tables_file, t_death=T_DEATH_CODE):
    """the four stars of the test, ages as code formation times; the 12 Msun star dies at t_death [code]"""
    t_pms, life, _, _ = table_star(tables_file, 12.0)
    sn = dict(M=12.0, mass=12.0, Z=Z0, bits=0, birth_mass=12.0, last_wind=0.0, x=(0.5 * BOX + 0.37 * DX,) * 3,
              tform=-(t_pms + life - t_death * YR_PER_CODE) / YR_PER_CODE)
    other = dict(M=0.0, mass=1.0, Z=0.0, bits=0, birth_mass=0.0, last_wind=0.0, x=(0.25 * BOX + 0.37 * DX,) * 3, tform=-1e-4)
    _, _, rtype, mrem = table_star(tables_file, 3.0)
    assert rtype == 0, "3 Msun should leave a white dwarf"
    wd = dict(M=3.0, mass=mrem, Z=Z0, bits=2, birth_mass=3.0, last_wind=0.0, x=(0.75 * BOX + 0.37 * DX, 0.25 * BOX + 0.37 * DX, 0.5 * BOX + 0.37 * DX),
              tform=-0.5e9 / YR_PER_CODE)
    t_pms, life, _, _ = table_star(tables_file, 40.0)
    wind = dict(M=40.0, mass=40.0, Z=Z0, bits=0, x=(0.5 * BOX + 0.37 * DX,) * 3, tform=-(t_pms + 0.5 * life) / YR_PER_CODE)
    return {"sn_star": sn, "other": other, "wd": wd, "wind_star": wind}


def make_ics(path, star_list, drop=(), alter=None, star_metallicity=None):
    """IC file at path: the gas lattice + the given stars (none: gas only). drop: PartType4 datasets left out; alter: {dataset:
    values} replacing them; star_metallicity: a PartType4 Metallicity dataset (rows) to write. Returns the star IDs."""
    g1 = (np.arange(NG) + 0.5) * DX
    pos = np.stack(np.meshgrid(g1, g1, g1, indexing="ij"), -1).reshape(-1, 3); N = len(pos)
    ids = np.arange(N + 1, N + 1 + len(star_list), dtype=np.uint32)
    s4 = {} if not star_list else {"Coordinates": np.array([s["x"] for s in star_list]), "Velocities": np.zeros((len(star_list), 3)), "ParticleIDs": ids,
          "Masses": np.array([s["mass"] for s in star_list]) / UNIT_M, "StellarFormationTime": np.array([s["tform"] for s in star_list]),
          "SingleStarDrawnMass": np.array([s["M"] for s in star_list]), "SingleStarBirthMetallicity": np.array([s["Z"] for s in star_list]),
          "SingleStarEventBits": np.array([float(s["bits"]) for s in star_list])}
    if star_list and all("birth_mass" in s for s in star_list):
        s4["SingleStarBirthMass"] = np.array([s["birth_mass"] for s in star_list])
        s4["SingleStarLastWindLogAge"] = np.array([s["last_wind"] for s in star_list])
    if star_metallicity is not None:
        s4["Metallicity"] = np.asarray(star_metallicity)
    for k in drop:
        s4.pop(k)
    for k, v in (alter or {}).items():
        s4[k] = np.asarray(v)
    with h5py.File(path, "w") as F:
        h = F.create_group("Header"); npart = np.array([N, 0, 0, 0, len(star_list), 0])
        h.attrs.update(NumPart_ThisFile=npart, NumPart_Total=npart, NumPart_Total_HighWord=np.zeros(6, dtype=np.uint32), MassTable=np.zeros(6),
                       Time=0.0, Redshift=0.0, BoxSize=BOX, NumFilesPerSnapshot=1, Omega0=0.0, OmegaLambda=0.0, HubbleParam=1.0,
                       Flag_Sfr=1, Flag_Cooling=0, Flag_StellarAge=1, Flag_Metals=0, Flag_Feedback=1, Flag_DoublePrecision=1)
        p = F.create_group("PartType0")
        p["Coordinates"] = pos; p["Velocities"] = np.zeros((N, 3)); p["ParticleIDs"] = np.arange(1, N + 1, dtype=np.uint32)
        p["Masses"] = np.full(N, 1.0 / UNIT_M); p["InternalEnergy"] = np.full(N, U_GAS)
        if star_list:
            q = F.create_group("PartType4")
            for k, v in s4.items():
                q[k] = v
    return [int(i) for i in ids]


def make_two_file_ics(path, stars0, stars1, drop1=()):
    """the same as two IC files <path without .hdf5>.0.hdf5 (the gas + stars0) and .1.hdf5 (stars1, without the datasets in drop1)
    (NumFilesPerSnapshot 2). Returns the star IDs."""
    base = path[:-len(".hdf5")]
    ids0 = make_ics(base + ".0.hdf5", stars0)
    ids1 = make_ics(base + ".1.hdf5", stars1, drop=drop1)
    n_gas = NG ** 3
    ids1 = [i + len(stars0) for i in ids1]
    total = np.array([n_gas, 0, 0, 0, len(stars0) + len(stars1), 0])
    with h5py.File(base + ".1.hdf5", "a") as F:
        del F["PartType0"]
        F["PartType4/ParticleIDs"][...] = np.array(ids1, dtype=np.uint32)
        F["Header"].attrs["NumPart_ThisFile"] = np.array([0, 0, 0, 0, len(stars1), 0])
    for k in (0, 1):
        with h5py.File(f"{base}.{k}.hdf5", "a") as F:
            F["Header"].attrs["NumPart_Total"] = total
            F["Header"].attrs["NumFilesPerSnapshot"] = 2
    return ids0 + ids1
