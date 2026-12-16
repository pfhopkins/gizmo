#!/usr/bin/env python3
"""Per-code supernova check for one Stella run (Uli's ruling, 2026-12-04).

NOT a cross-code gate. Each run is judged against its OWN tables and its OWN book:
  A  rule     every SNinfo row's E_SN against the code's energy rule for the table remnant type
               (1e51 erg for ECSN/CCSN/PPISN/PISN/Ia, 0 for failed SN and direct collapse;
               gku single_star_feedback.cc:31, stella_dev resolvedism_sn_energy.h -- identical,
               and RESOLVED_ISM_VARIABLE_SN_ENERGY is absent on both tips)
  B  table    remnant type and lifetime per star against stellar_tables_unified.hdf5
  C  ledger   sum of the deposited E_SN against b_fb_sn in the energy_step_trace
  D  balance  criterion 7, |int_res - b_info_mhd_num|/E_scale, final and worst sync

The SNinfo.txt row layout is byte-identical on the two branches (gku
single_star_event_logs.cc:30, stella_dev resolvedism_fb.cc:74), so one parser serves both.

Exit: 0 all checks pass, 1 a check failed, 2 the window held no supernova (NO DATA -- a run
without SNe must never read as a pass; that is what made the 2026-12-04 cloud pair uninformative).
"""
import argparse, bisect, math, os, re, sys

# SNinfo.txt, 0-based (header line names them 1-based)
C_T, C_ID, C_MSTAR, C_REMNANT, C_MEJ = 0, 6, 7, 8, 9
# SNinfo columns 27, 28, 29 (0-indexed 26, 27, 28), added on Uli's approval 2026-12-07 after
# this checker could only BRACKET the mass at death: (27) M_at_SN_trigger, the M_death the death
# ejecta are actually computed from; (28) the particle birth mass, slot 4, the wind closure
# reference; (29) BirthMetallicity. Written %.9e. Columns 1-26 unchanged, so older logs simply
# have fewer fields and fall back to the snapshot join.
C_MTRIG, C_MBIRTH, C_ZB = 26, 27, 28
C_AGE, C_LIFE, C_E, C_STATUS = 15, 16, 18, 19

E_SN_STANDARD = 1.0e51
EXPLODES = {1: 'ECSN', 2: 'CCSN', 4: 'PPISN', 5: 'PISN', 7: 'TypeIa'}
NO_ENERGY = {3: 'FSN', 6: 'DBH'}
ST_DEPOSITED, ST_FAILED, ST_NOGAS = 0, 1, 2
NUM = re.compile(r'(\S+?)=(-?[\dEe.+-]+)')
ERG_PER_CODE_UNIT = 1.989e53


def expected_energy_erg(remnant_type):
    """The code's rule. None when the table type is one the code never books."""
    if remnant_type in EXPLODES:
        return E_SN_STANDARD
    if remnant_type in NO_ENERGY:
        return 0.0
    return None


def logged_death_values(r):
    """(M_at_SN_trigger, particle birth mass, Z_birth) from SNinfo 27-29, or Nones if absent.

    WHY THIS MATTERS MORE THAN ITS SIZE: with M_at_SN_trigger logged, the ejecta check stops
    being an inference. It had to reconstruct M_death as (particle birth mass - interpolated
    wind), which needed a snapshot join for slot 4, a physical bracket to absorb the unlogged
    wind-flush residual, and an UNVERIFIED verdict for any row whose star formed and died
    between two snapshots -- 3 of 27 on WLM and rising as SNe outrun the snapshot cadence.
    Read from column 27 it is exact per row, and a miss is then a REAL FAILURE rather than
    something the bracket has to forgive.

    -1 IS A SENTINEL, NOT A VALUE: columns 27 and 28 are -1 for Type Ia rows, whose trigger
    mass is the progenitor's, and 29 is -1 without stellar tables.

    Z = 0.0 IS A VALID MEASUREMENT AND IT IS FALSY, so this tests `>= 0` and never truthiness.
    That exact trap already dropped every zero-metallicity star out of the snapshot join once
    (Orion's finding (a)), and a Z = 0 birth is the case the spawn fix exists for, so it is the
    row least able to afford being silently skipped.
    """
    if len(r) <= C_ZB:
        return None, None, None
    m_trig, m_birth, z_b = float(r[C_MTRIG]), float(r[C_MBIRTH]), float(r[C_ZB])
    return (m_trig if m_trig > 0 else None,        # a mass of 0 or -1 is absence, not a value
            m_birth if m_birth > 0 else None,
            z_b if z_b >= 0 else None)             # 0.0 kept, -1 rejected


def read_sn_rows(path):
    rows = []
    with open(path) as fh:
        for line in fh:
            if line.startswith('#') or not line.strip():
                continue
            f = line.split()
            if len(f) <= C_STATUS:
                continue
            rows.append([float(x) for x in f])
    return rows


def trace_has_restart(path):
    """Does this trace span a restart?

    Both writers reopen the file in append mode, write a RESTART line and reset cum_book[] and
    E0_abs at the next sync (gku system/energy_step_trace.cc:294,318,343; sd core/:276,302).
    So the first record's scale belongs to the PREVIOUS segment, and b_fb_sn in the last record
    counts only post-restart bookings while SNinfo.txt is appended across the restart -- C would
    fail a correct run and D would normalise by a stale number. The house checker handles this
    (conservation_trace.py:99-101); this gate refuses the trace instead of guessing.
    """
    try:
        with open(path) as fh:
            return any(line.startswith('RESTART') or ' RESTART ' in line for line in fh)
    except OSError:
        return False


def read_trace_records(path):
    """Every record carrying E_scale, in file order."""
    out = []
    with open(path) as fh:
        for line in fh:
            if line.startswith('#') or '=' not in line:
                continue
            rec = {}
            for key, val in NUM.findall(line):
                try:
                    rec[key] = float(val)
                except ValueError:
                    pass
            if 'E_scale' in rec:
                out.append(rec)
    return out


def erg_factor(path):
    with open(path) as fh:
        for line in fh:
            if 'erg = x' in line:
                try:
                    return float(line.split('erg = x')[1].split(']')[0].strip())
                except (ValueError, IndexError):
                    break
            if not line.startswith('#'):
                break
    return ERG_PER_CODE_UNIT


def check_rule(rows, tol=1.0e-4):
    """A: logged E_SN against the rule, and the status/energy agreement."""
    bad, n_nogas = [], 0
    for r in rows:
        rt, status, e = int(r[C_REMNANT]), r[C_STATUS], r[C_E]
        if status not in (ST_DEPOSITED, ST_FAILED, ST_NOGAS):
            bad.append('id %d: invalid SN status %r' % (int(r[C_ID]), status))
            continue
        if not math.isfinite(e):
            bad.append('id %d: non-finite SN energy %r' % (int(r[C_ID]), e))
            continue
        if status == ST_NOGAS:
            # status 2 = "no gas reached the star, the deposit was retried". Both codes log
            # E = 0 then, even for an exploding type (gku single_star_feedback.cc:560,697; sd
            # resolvedism_fb.cc:1137), and stella_dev logs lifetime 0 as well. Judging such a row
            # on the energy rule turns a legitimate retry into a rule violation, and judging its
            # lifetime turns it into a bogus production-INSTANT_SN report. Count, don't judge.
            n_nogas += 1
            continue
        want = expected_energy_erg(rt)
        if want is None:
            bad.append('id %d: remnant type %d is not a type the code books'
                       % (int(r[C_ID]), rt))
            continue
        if want == 0.0:
            if e != 0.0:
                bad.append('id %d: %s booked %.4e erg, the rule gives 0'
                           % (int(r[C_ID]), NO_ENERGY[rt], e))
            if status == ST_DEPOSITED:
                bad.append('id %d: %s logged as exploded+deposited (status 0)'
                           % (int(r[C_ID]), NO_ENERGY[rt]))
        elif status == ST_FAILED:
            if e != 0.0:
                bad.append('id %d: status 1 (failed SN) carries %.4e erg' % (int(r[C_ID]), e))
        elif abs(e - want) > tol * want:
            bad.append('id %d: %s booked %.4e erg, the rule gives %.4e (%.2e relative)'
                       % (int(r[C_ID]), EXPLODES[rt], e, want, abs(e - want) / want))
    if n_nogas:
        bad.append('NOTE %d row(s) with status 2 (no gas reached, retried) were not judged on '
                   'the energy rule' % n_nogas)
    return bad


# The table states its own explosion energies in the file attributes (tables-9a6847e):
#   E_ECSN 1e50, E_CCSN 1e51, E_PPISN 1e51, E_PISN 1e52, E_FSN 0, E_DBH 0, E_typeIa 1e51
# and notes "FSN and DBH have zero explosion energy. User may override in C code."
# Stella takes that override: 1e51 hardcoded for every explosion, so an ECSN books 10x the
# table's 1e50 and a PISN a tenth of its 1e52. INTENDED -- Uli, 2026-12-04: "we hardcoded 1e51
# so far this is fine". These lines are a record of the override, not a defect report; only
# --strict-table-energy turns them into failures.
TABLE_ENERGY_ATTR = {1: 'E_ECSN_erg', 2: 'E_CCSN_erg', 3: 'E_FSN_erg', 4: 'E_PPISN_erg',
                     5: 'E_PISN_erg', 6: 'E_DBH_erg', 7: 'E_typeIa_erg'}


def table_energy_notes(rows, table_energy, tol=1.0e-4):
    """Rows whose booked energy differs from the energy the TABLE states for that type.

    Not a failure: Stella's hardcoded 1e51 per explosion is a deliberate override (Uli,
    2026-12-04) that the table itself permits. Reported so the override stays visible and a
    future change to it is noticed -- which is what 'b_fb_sn against the table per star' asks.
    """
    notes = []
    for r in rows:
        rt, e = int(r[C_REMNANT]), r[C_E]
        want = table_energy.get(rt)
        if want is None:
            continue
        if want == 0.0:
            if e != 0.0:
                notes.append('id %d: type %d booked %.4e erg, table states 0'
                             % (int(r[C_ID]), rt, e))
        elif abs(e - want) > tol * want:
            notes.append('id %d: %s booked %.4e erg, table states %.4e (x%.3g)'
                         % (int(r[C_ID]), EXPLODES.get(rt, NO_ENERGY.get(rt, '?')),
                            e, want, e / want))
    return notes


def _bracket(x, xs):
    """Indices of the grid points on either side of x (clamped at the ends)."""
    j = bisect.bisect_right(xs, x)
    return max(j - 1, 0), min(j, len(xs) - 1)


def _frac(val, grid):
    """The code's bracket and fraction: stbl_idx_bsearch, stellar_evolution_tables.h:95-101."""
    lo, hi = _bracket(val, grid)
    if lo == hi or grid[hi] == grid[lo]:
        return lo, hi, 0.0
    f = (val - grid[lo]) / (grid[hi] - grid[lo])
    return lo, hi, min(max(f, 0.0), 1.0)


def near_corner_tie(z, z_axis, eps=6.0e-8):
    """True when z puts the Z index fraction within float rounding of the fz = 0.5 corner tie.

    BirthMetallicity is written as MyOutputFloat -- single precision unless the run was built
    with OUTPUT_IN_DOUBLEPRECISION (io.cc:1098) -- so a value within ~1e-7 relative of a tie
    could have fallen the other side in the run, and the nearest-corner rule would then have
    read a different node. Uniform ICs sit far from a tie, so this is a caveat on the report
    rather than a tolerance: a measured-Z mismatch at a tie says so instead of failing silently.
    """
    lo, hi, fz = _frac(math.log(z) if z > 0 else math.log(1.0e-10),
                       [math.log(v) for v in z_axis])
    if lo == hi:
        return False
    span = abs(math.log(z_axis[hi]) - math.log(z_axis[lo]))
    return abs(fz - 0.5) <= eps / max(span, 1.0e-30)


def _corner_z_index(z, z_axis):
    """The z_axis INDEX stbl_remnant_type snaps to at metallicity z (the nearest corner)."""
    lz = math.log(z) if z > 0 else math.log(1.0e-10)
    ilz, ihz, fz = _frac(lz, [math.log(v) for v in z_axis])
    return min(ihz if fz > 0.5 else ilz, len(z_axis) - 1)


def _lower_z_index(z, z_axis):
    """The z_axis INDEX of the lower bracket at metallicity z (what stbl_interp2d reads first)."""
    lz = math.log(z) if z > 0 else math.log(1.0e-10)
    return _frac(lz, [math.log(v) for v in z_axis])[0]


def code_remnant_type(m, z, m_init, z_axis, remnant):
    """The remnant type the CODE would read: stbl_remnant_type, stellar_evolution_tables.h:165-173.

        int iz, im; double fz, fm; stbl_idx_ZM(T, logM, logZ, &iz, &fz, &im, &fm);
        int iz_near = (fz > 0.5) ? iz + 1 : iz;
        int im_near = (fm > 0.5) ? im + 1 : im;

    NEAREST CORNER on the index fractions of log Z and log M, clamped at the top index -- not the
    nearest node in linear Z, and not "either mass bracket". Orion, 2026-12-07: this gate used
    argmin |Z_node - z_run| in LINEAR Z and accepted either mass bracket, which diverges from the
    code and produces false failures. At InitMetallicity 0.5 Zsun (Z = 0.007) the nodes are 0.006
    and 0.008: linear picks 0.006, the code picks 0.008 (fz = 0.535), and with tables
    release2_805dc67 remnant_type differs between those rows at M = 65, 70, 130 and 250. Accepting
    either bracket also let a wrong type through whenever the two brackets disagreed.
    """
    lz = math.log(z) if z > 0 else math.log(1.0e-10)
    ilz, ihz, fz = _frac(lz, [math.log(v) for v in z_axis])
    ilm, ihm, fm = _frac(math.log(m), [math.log(v) for v in m_init])
    iz = ihz if fz > 0.5 else ilz
    im = ihm if fm > 0.5 else ilm
    return int(remnant[min(iz, len(z_axis) - 1)][min(im, len(m_init) - 1)])


def interp2d(m, z, m_init, z_axis, grid):
    """Bilinear on the RAW values in (log M, log Z) -- what the code does.

    `stbl_interp2d`, stellar_evolution_tables.h:109-117:
        (1-fz)(1-fm) v00 + (1-fz) fm v01 + fz(1-fm) v10 + fz fm v11
    with fz, fm computed on log_Z and log_M. This gate interpolated in the LOG of the value
    until 2026-12-05, which is a different scheme: measured up to 7.6e-3 apart for off-grid
    masses, and exactly equal at grid points -- which is why the 12.000 Msun check in rule 15
    agreed to six digits and hid the difference.

    The remnant-type-conditional quantities (M_preSN, remnant mass, per-element ejecta) use
    `stbl_interp2d_rt_aware` (:124-139) instead, which falls back to the NEAREST corner when the
    four corners of the cell do not share a remnant_type. This gate reads remnant_type from the
    log row rather than interpolating it, so the plain form is the right one here; anything added
    later that interpolates an rt-conditional quantity needs the aware form.
    """
    ilz, ihz, fz = _frac(math.log(z) if z > 0 else math.log(z_axis[0]),
                         [math.log(v) for v in z_axis])
    ilm, ihm, fm = _frac(math.log(m), [math.log(v) for v in m_init])
    return ((1 - fz) * (1 - fm) * grid[ilz][ilm] + (1 - fz) * fm * grid[ilz][ihm]
            + fz * (1 - fm) * grid[ihz][ilm] + fz * fm * grid[ihz][ihm])


def table_death_age(m, z, m_init, z_axis, life, pms):
    """The age at which the tables say a star of (m, z) dies: t_PMS + lifetime.

    What SNinfo logs in its lifetime column is the time from birth to death, which includes the
    pre-main-sequence phase -- gku's own test IC builds a dying star the same way,
    test_energy_step_trace_sn.py:61 `tab._i2(tab.t_pms, ...) + tab._i2(tab.life, ...)`.
    Measured 2026-12-05: stella_dev logged 1.802147e+07 yr for 12 Msun at 0.1 Zsun; t_PMS +
    lifetime on the code's own scheme reproduces it exactly. The lifetime alone is 0.36% short.
    """
    return interp2d(m, z, m_init, z_axis, pms) + interp2d(m, z, m_init, z_axis, life)


def is_forced_row(row):
    """Did this row's star have its lifetime bypassed?

    GALSF_RESOLVEDISM_INSTANT_SN sets lifetime_yr = 0 for M >= 8 while the code time is below
    TimeInstantSN (sd resolvedism_fb.cc:267,308), so the logged lifetime column is 0 and neither
    the value nor the death age says anything about the table. Note this does NOT catch
    stella_dev's TestSNTime0 forcing, which still logs the real table lifetime -- that is what
    --forced-sn is for.
    """
    return row[C_LIFE] <= 0.0


# remnant_types, from the tables' own attribute: 0=WD, 1=ECSN(NS), 2=CCSN(NS), 3=FSN(BH),
# 4=PPISN(BH), 5=PISN, 6=DBH(BH).
REM_WD, REM_PISN = 0, 5


def interp2d_rt_aware(m, z, m_init, z_axis, grid, remnant):
    """interp2d_rt_aware, resolvedism_stellar_tables.cc:81-100 (gku: the same rule inline).

    THE CELL'S REMNANT TYPES DECIDE THE SCHEME. If all four corners share a remnant type the
    value is bilinear on the index fractions; if they do not, the value is taken from the single
    nearest corner -- the same corner stbl_remnant_type picks. Plain bilinear across a type
    boundary mixes quantities that belong to different fates, which is how this checker came to
    expect 6.07 Msun of ejecta from a failed SN that correctly ejected nothing: the 88.875 Msun
    cell is [FSN, FSN, PPISN, PPISN] and the code reads the FSN corner alone.
    """
    ilz, ihz, fz = _frac(math.log(z) if z > 0 else math.log(1.0e-10),
                         [math.log(v) for v in z_axis])
    ilm, ihm, fm = _frac(math.log(m), [math.log(v) for v in m_init])
    corners = (remnant[ilz][ilm], remnant[ilz][ihm], remnant[ihz][ilm], remnant[ihz][ihm])
    if corners[0] == corners[1] == corners[2] == corners[3]:
        return ((1 - fz) * (1 - fm) * grid[ilz][ilm] + (1 - fz) * fm * grid[ilz][ihm]
                + fz * (1 - fm) * grid[ihz][ilm] + fz * fm * grid[ihz][ihm])
    return grid[ihz if fz > 0.5 else ilz][ihm if fm > 0.5 else ilm]


def death_ejecta_fraction_nodes(ej_sn, ej_agb, rem, remnant, life=None, wind_total=None,
                                winds_on=True):
    """sum_k of stbl_build_death_fractions, per table node (resolvedism_stellar_tables.cc:985).

        rt = remnant_type[node]
        ej = elem_ej_AGB_mass if rt == WD else elem_ej_SN_mass      (negative entries clipped)
        D  = sum(ej) + (0 if rt == PISN else max(remnant_mass, 0))
        f_k = ej_k / D
        (winds OFF: the node's whole lifetime wind is added to ej before the division)

    Only the SUM is needed, and interpolating the sum is exactly interpolating the elements and
    adding them: the interpolation is linear and every node fraction is non-negative, so the
    code's per-element clip after interpolation is a no-op. That makes the check a scalar one.
    """
    nz, nm = len(remnant), len(remnant[0])
    out = []
    for iz in range(nz):
        row = []
        for im in range(nm):
            rt = int(remnant[iz][im])
            src = ej_agb if rt == REM_WD else ej_sn
            e = [max(float(v), 0.0) for v in src[iz][im]]
            if not winds_on:
                if wind_total is None:
                    return None           # caller reports a SKIP: the wind table is not loaded
                e = [a + max(float(b), 0.0) for a, b in zip(e, wind_total[iz][im])]
            tot = sum(e)
            d = tot + (0.0 if rt == REM_PISN else max(float(rem[iz][im]), 0.0))
            row.append((tot / d) if d > 0 else 0.0)
        out.append(row)
    return out


def table_ejecta_mass(m, z, m_init, z_axis, pre, rem, winds_on=True):
    """What the tables say a star of (m, z) ejects when it dies on its own clock.

    WINDS MATTER, and getting this wrong is a false failure rather than a missed one. With
    GALSF_RESOLVEDISM_WINDS on, the star sheds mass as it lives and arrives at death with
    M_preSN, so the explosion ejects M_preSN - remnant_mass. With winds OFF the star keeps its
    birth mass and the whole lifetime wind budget is released at death, so the ejecta is
    m_star - remnant_mass instead. Measured 2026-12-05 on a 12 Msun star at Z = 0.014: 10.048067
    with winds on, 10.536639 with them off, a 4.9% difference -- larger than any tolerance this
    gate uses, so the flag has to be read rather than assumed. Viper measured 10.5366391 on both
    codes in a winds-off lattice and the tables give 12.000 - 1.4633609 to seven digits.

    M_ej = M_preSN - remnant_mass. Both are remnant-type-conditional in the code, so a caller
    interpolating them off-grid near a type boundary needs the rt-aware form; on-grid, and for
    the whole-cell-shares-a-type case, the plain scheme here is what the code computes.

    Measured against the tables (tables-9a6847e) for 12 Msun: M_preSN falls from 11.99765 at
    Z=1e-4 to 11.51143 at solar and 10.97456 above Z=0.03, while remnant_mass is 1.46336 flat, so
    M_ej runs 10.534 down to 9.511. The metallicity dependence is entirely in the wind loss.
    """
    pre_mass = interp2d(m, z, m_init, z_axis, pre) if winds_on else m
    return pre_mass - interp2d(m, z, m_init, z_axis, rem)


def check_ejecta_mass(rows, z_axis, m_init, pre, rem, z_run, tol=1.0e-3,
                      forced_expected=False, winds_on=True, fnodes=None, remnant=None,
                      slack=1.0e-3, wind_total=None, birth_masses=None,
                      slot4_exists=False, zbirth=None):
    """B'', the ejecta mass against the formula the CODE uses. Returns (findings, n, n_skipped).

    REWRITTEN 2026-12-07. This checked M_preSN - remnant_mass, plain-bilinear. The code computes
    neither term that way, and the result was false failures on live data:

        id 4696108, 88.875 Msun, a failed SN that correctly ejected 0.000000 -- the old check
        expected 6.073432 and called it a 100% error, because plain bilinear averaged an
        [FSN, FSN, PPISN, PPISN] cell instead of reading the FSN corner the code reads.
        id 1969466, 24.668 Msun, reported 24.8% off; it is 2.19% off once the cell's mixed
        [CCSN, FSN, CCSN, FSN] types are respected.

    WHAT THE CODE DOES, identically on both branches (stellar_death_ejecta,
    resolvedism_stellar_tables.cc:1009; stbl_death_ejecta, stellar_evolution_tables.h:408):

        f_k   = rt-aware interpolation of the per-node death fractions
        norm  = 1/sum(f) if the nearest-corner rt is PISN or sum(f) > 1, else 1
        M_ej  = norm * sum(f) * M_death           M_rem = M_death - M_ej (0 for PISN)

    M_death IS THE PARTICLE'S MASS AT THE TRIGGER (P[i].M_at_SN_trigger = Mass * UNIT_MASS_IN_SOLAR,
    resolvedism_fb.cc:383) AND SNinfo DOES NOT LOG IT: column 8 is the SAMPLED BIRTH mass
    (r.mstar = P[i].MstarSampleIMF[0], :37). So the absolute ejecta cannot be predicted from the
    log. What CAN be checked, without assuming anything:

      * sum(f) == 0 must give exactly M_ej == 0. Failed SNe and direct black holes have no
        ejecta table at all, so any mass out of one is a defect, not a tolerance question.
      * otherwise the IMPLIED mass at death, M_ej / (norm * sum f), must lie in the physical
        bracket [M_preSN, m_star]: a star cannot hold more than its birth mass at death, and
        with winds on it has shed down to about the table's pre-SN mass. The bracket is the
        measurement; its width is the unlogged wind-flush residual, not a tolerance anyone chose.

    Logging M_at_SN_trigger would remove the last assumption and make this exact, the same
    one-column fix as Z_birth. Until then this is the strongest honest form.

    M_death IS THE PARTICLE'S BIRTH MASS MINUS ITS OWN WIND, and the birth mass is the
    PARTICLE'S, not the star's drawn mass. resolvedism_birth_mass_solar (resolvedism_fb.cc:157)
    returns MstarSampleIMF[4], set at birth as `P[i].MstarSampleIMF[4] = P[i].Mass` and
    commented "birth mass after IMF accretion [code]: wind closure reference"
    (resolvedism_imf_sampling.cc:158); cum_injected is that minus P[i].Mass (:224, :346). IMF
    accretion stops once the deficit is within 1% of the drawn mass, so a particle can be born
    up to 1% LIGHTER than the star it hosts: 967 of 5230 WLM stars are more than 0.1% short,
    worst 0.989%. SNinfo column 8 is the DRAWN mass and is the TABLE IDENTITY only -- every
    lookup here uses it, the mass budget never does.

    MEASURED on the live WLM run, 2026-12-07, with M_death = slot 4 - the interpolated wind:

        id 4696108  88.875 Msun  FSN, sum f = 0   M_ej = 0 exactly            ok
        id 5562720  13.980 Msun  CCSN   birth 13.944023 (-0.2572%)  rel 2.20e-05   ok
        id 2703352  22.066 Msun  CCSN   birth as drawn              rel 1.32e-05   ok
        id 1969466  24.668 Msun  CCSN   birth 24.667743 (-0.0000%)  rel 1.42e-05   ok
        id 4301924  24.461 Msun  CCSN   birth as drawn              rel 2.06e-06   ok

    THE PRESCRIPTION-SEAM PARAGRAPH THAT STOOD HERE WAS WRONG AND IS DELETED, deliberately
    rather than left as history, so that nobody re-opens it from this comment. It claimed the
    13.980 Msun row straddled the tables' 14 Msun remnant_source seam (Limongi+2025 mass cut
    below, PARSEC v2 VMS at and above). Orion retired it with table arithmetic: 13.980 sits at
    index fraction 0.9907, so the cell is 99% the 14 Msun node; closure holds to <= 8e-9 at
    every node from 10 to 20 Msun; and sum(f) is smooth across 14 (12 -> 0.87763,
    14 -> 0.89821, 16 -> 0.91033). The row's 0.26% was the drawn-vs-birth mass error in THIS
    FUNCTION, nothing to do with the tables. Recorded as rules 29-29e; STL-662 is closed.

        """
    findings, checked, skipped = [], 0, 0
    if fnodes is None or remnant is None:
        return ([('skip', 'ejecta NOT CHECKED: the death-fraction table could not be built '
                          '(winds off needs stellar_wind_cumulative.hdf5 alongside the unified '
                          'table)')], 0, len(rows))
    for r in rows:
        if r[C_STATUS] == ST_NOGAS:
            continue
        m, logged = r[C_MSTAR], r[C_MEJ]
        # PER-ROW METALLICITY, not the run's. The code looks the ejecta up at the star's own
        # BirthMetallicity: get_star_info takes log10(DMAX(P[i].BirthMetallicity, 1e-10)), and
        # the death path (:1285) has NO InitMetallicity fallback and floors at 1e-10, not at the
        # IC floor. Using z_run was right only because BirthMetallicity is uniform in WLM --
        # the same "correct by coincidence" shape as the first-match join bug (Orion, finding 3).
        m_trig_log, m_birth_log, z_log = logged_death_values(r)
        z_ej, z_ej_how = z_run, 'run'
        _zb = (zbirth or {}).get(row_key(r))
        if z_log is not None:
            z_ej, z_ej_how = (z_log if z_log > 0 else 1.0e-10), 'col 29'
        elif _zb is not None:
            z_ej, z_ej_how = (_zb if _zb > 0 else 1.0e-10), 'snapshot join'
        fsum = interp2d_rt_aware(m, z_ej, m_init, z_axis, fnodes, remnant)
        rt_near = code_remnant_type(m, z_ej, m_init, z_axis, remnant)
        norm = ((1.0 / fsum) if fsum > 0 else 0.0) if (rt_near == REM_PISN or fsum > 1) else 1.0
        checked += 1
        if fsum <= 0.0:
            # the table gives this cell no ejecta: a failed SN or a direct collapse
            if logged > 0.0:
                findings.append(('fail', 'id=%d m=%.3f: the death fractions are identically 0 '
                                         'for this cell (rt=%d: no ejecta table) but the run '
                                         'ejected %.6f Msun'
                                 % (r[C_ID], m, rt_near, logged)))
            continue
        if logged <= 0.0:
            findings.append(('fail', 'id=%d m=%.3f: ejected nothing, but the death fractions '
                                     'sum to %.6f (rt=%d), so any mass at death gives ejecta'
                             % (r[C_ID], m, fsum, rt_near)))
            continue
        implied = logged / (norm * fsum)
        m_pre = interp2d_rt_aware(m, z_ej, m_init, z_axis, pre, remnant) if pre else m
        # THE EXPECTED MASS AT DEATH IS M_preSN, not a bracket. With winds on the code
        # force-dumps the whole table wind budget in the step before the death event
        # (resolvedism_fb.cc:331-362, "Refresh dM_pending from the table at age=lifetime"), so
        # the star arrives at the trigger holding M_init - cum_wind(lifetime) = M_preSN whatever
        # its actual age. That is why a star FORCED to explode at 993 yr still logged
        # M_ej = 10.478 against 10.477689 -- 0.003%, with no time to shed anything itself.
        # With winds off nothing is shed and the mass at death is the birth mass.
        # M_DEATH IS THE STAR'S OWN BIRTH MASS MINUS ITS OWN WIND, NOT THE INTERPOLATED M_preSN.
        # The force-dump sets the particle's mass to M_init - cum_wind(its logM, logZ, lifetime)
        # (resolvedism_fb.cc:331-362, dM_pending = cum_now_total - cum_injected), and cum_wind is
        # interpolated at the STAR's coordinates while M_preSN is a separate 2D field
        # interpolated between nodes. For an off-grid star the two differ by the curvature of the
        # mass axis, which is why using M_preSN left residuals of 0.42% and 2.19% on the WLM run.
        # Measured 2026-12-07 on that run: with M_init - wind, id 2703352 agrees to 0.002% and
        # id 1969466 to 0.000%, against 0.42% and 2.19% before. The tables are exactly
        # self-consistent at the nodes (M_init - elem_ej_wind_total == M_preSN to machine
        # precision across the whole grid), so the difference is purely the interpolation path.
        # m (SNinfo column 8) is the star's DRAWN mass and stays the table identity: every
        # lookup above uses it. The MASS BUDGET is the particle's, so the birth mass for the
        # closure is slot 4 when a snapshot supplies it. Using the drawn mass here is what made
        # this check report a 0.26% defect on a correct run.
        key = row_key(r)
        # COLUMN 27 IS THE MASS AT DEATH ITSELF. When it is present nothing is inferred: no
        # birth mass, no wind interpolation, no snapshot join, no physical bracket and no
        # dependence on snapshot cadence. A miss is then a REAL FAILURE, not something the
        # bracket has to forgive, which is the whole point of having asked for the column.
        if m_trig_log is not None:
            want_exact = norm * fsum * m_trig_log
            if want_exact <= 0:
                findings.append(("skip", "id=%d m=%.3f: sum f = 0 at Z = %.4g, nothing to check"
                                 % (r[C_ID], m, z_ej)))
                continue
            rel_exact = abs(logged - want_exact) / want_exact
            kind = "note" if rel_exact <= tol else "fail"
            extra = ""
            if m_birth_log is not None:
                # Column 28 is a free cross-check: the trigger mass cannot exceed the particle
                # birth mass. A violation is the writer or the closure being wrong, not this.
                if m_trig_log > m_birth_log * (1.0 + 1.0e-9):
                    kind = "fail"
                    extra = (" AND M_at_SN_trigger %.9e EXCEEDS the particle birth mass %.9e, "
                             "which no star can do" % (m_trig_log, m_birth_log))
                else:
                    extra = (" [birth %.6f, shed %.6f = %.3f%% of it]"
                             % (m_birth_log, m_birth_log - m_trig_log,
                                100.0 * (m_birth_log - m_trig_log) / m_birth_log))
            findings.append((kind, "id=%d m=%.3f: M_ej=%.6f vs %.6f = sum f %.6f x M_death "
                                   "%.6f FROM COLUMN 27 (exact, not bracketed; Z from %s), "
                                   "rel %.2e%s"
                             % (r[C_ID], m, logged, want_exact, fsum, m_trig_log, z_ej_how,
                                rel_exact, extra)))
            continue
        m_birth = m_birth_log if m_birth_log is not None else (birth_masses or {}).get(key)
        if m_birth is not None and m_birth > 0:
            m_base = m_birth
        elif slot4_exists:
            # NOT gated on winds. With winds OFF the code's M_death is still the particle's
            # birth mass after IMF accretion -- no wind is subtracted, but the same up-to-1%
            # accretion shortfall is there -- so an unmatched row would fall back to the drawn
            # mass and show the identical false 0.26% offset. The drawn-mass fallback is now
            # left ONLY to N_STELLAR_MASS < 5, where slot 4 does not exist. Orion, finding (b).
            # SLOT 4 EXISTS IN THIS BUILD AND WE COULD NOT TRUST IT FOR THIS ROW -- the join
            # found no match, or dropped the row as ambiguous. DO NOT fall back to the drawn
            # mass: that is precisely the reference that produced the false 0.26% overshoot,
            # so the fallback would re-introduce the bug for exactly the rows the join refused
            # to guess at, and silently. "Could not check" is not "is correct": report
            # UNVERIFIED, which blocks unless --allow-unverified is given, so it cannot hide
            # in a long gate output. (Orion's prescription, reviewing 19b48a3af; the earlier
            # quiet fallback was my bug.)
            findings.append(('unverified',
                             'id=%d m=%.3f: NOT CHECKED -- no trustworthy particle birth mass '
                             '(slot 4 exists in this run but the join found no unambiguous '
                             'match for this row). The drawn mass is NOT substituted: it is '
                             'the wrong reference for the mass budget and would read as a '
                             'false %0.2f%%-scale overshoot.' % (r[C_ID], m, 0.26)))
            continue
        else:
            # Slot 4 genuinely absent (N_STELLAR_MASS < 5) or winds off, where nothing uses it
            # for closure. The drawn mass is then the only reference there is.
            m_base = m
        if not winds_on:
            m_death = m_base
        elif wind_total is not None:
            m_death = m_base - interp2d(m, z_ej, m_init, z_axis, wind_total)
        else:
            m_death = m_pre        # no wind table: the node-consistent proxy, less exact
        want = norm * fsum * m_death
        rel = abs(logged - want) / want
        if rel <= tol:
            findings.append(('note', 'id=%d m=%.3f: M_ej=%.6f vs %.6f = sum f %.6f x M_death '
                                     '%.4f (rt=%d), rel %.2e'
                             % (r[C_ID], m, logged, want, fsum, m_death, rt_near, rel)))
            continue
        # The force-dump has one documented escape: after two failed flushes the SN carries the
        # residual (FB_NoDepositCount >= 2), so the mass at death can be anywhere up to the birth
        # mass. SNinfo logs neither M_at_SN_trigger nor the flush count, so a miss INSIDE the
        # physical bracket [M_preSN, m_star] cannot be told from that residual -- it is reported
        # UNVERIFIED, which is not a failure and not a pass. A miss OUTSIDE the bracket implies a
        # mass at death the run could not have had, and that is a failure whatever the cause.
        # The bracket is one-sided in meaning: an UNFLUSHED wind residual leaves the star
        # HEAVIER than the full flush, never lighter, so implied > m_death is explainable and
        # implied < m_death is not. The upper end is the birth mass, which no star can exceed.
        lo, hi = (min(m_death, m_base) * (1.0 - slack),
                  max(m_death, m_base) * (1.0 + slack))
        if winds_on and wind_total is None:
            # M_death came from the node-interpolated M_preSN rather than the star's own wind,
            # and that proxy was itself worth 0.42% and 2.19% on measured rows. A miss against
            # a proxy is not evidence of a defect: report it, do not call it one.
            lo, hi = lo * (1.0 - 0.05), hi * (1.0 + 0.05)
        if implied < lo or implied > hi:
            findings.append(('fail', 'id=%d m=%.3f: M_ej=%.6f is %.2f%% off %.6f (sum f %.6f x '
                                     'M_death %.4f, rt=%d) and implies M_death=%.4f, outside the '
                                     'physical bracket [%.4f, %.4f]'
                             % (r[C_ID], m, logged, 100.0 * rel, want, fsum, m_death, rt_near,
                                implied, lo, hi)))
        else:
            findings.append(('unverified',
                             ('%s' % ('NO WIND TABLE, so M_death is the M_preSN proxy: '
                                      if (winds_on and wind_total is None) else ''))
                             + 'id=%d m=%.3f: M_ej=%.6f is %.2f%% off %.6f (sum f %.6f x M_death '
                             '%.4f, rt=%d). It implies M_death=%.4f, inside [%.4f, %.4f], so an '
                             'unflushed wind residual would explain it -- and SNinfo logs '
                             'neither M_at_SN_trigger nor FB_NoDepositCount, so this cannot be '
                             'settled from the log'
                             % (r[C_ID], m, logged, 100.0 * rel, want, fsum, m_death, rt_near,
                                implied, lo, hi)))
    return findings, checked, skipped


def compare_to_table(rows, z_axis, m_init, remnant, life, z_run, pms=None,
                     tol_life=1.0e-5, step_yr=1.0e4, forced_expected=False, z_floor=None,
                     zbirth=None):
    """B, on plain sequences: remnant[zi][j] and life[zi][j] as the tables hold them.

    A forced row (lifetime bypassed) is still judged on its remnant type -- the type comes from
    the table whatever the timing -- but never on a lifetime it was never given. Bypassing is
    intended ONLY when the flag is set deliberately: Uli, 2026-12-04, "this flag is not to be set
    in production". So without forced_expected a bypassed row is a FAILURE: it means
    GALSF_RESOLVEDISM_INSTANT_SN reached a production run.
    """
    # Z_BIRTH IS NOT THE RUN'S InitMetallicity. The code evaluates lifetime, t_PMS and remnant
    # type at each star's OWN birth metallicity (single_star_logMZ, single_star_feedback.cc:118-122,
    # reading SingleStars.Z_birth[s]), and SNinfo.txt does NOT log it -- the row carries
    # mstar = M_drawn and no Z (single_star_log, :545-570; r.zej is EJECTA metals, not birth Z).
    # So any star born from gas that winds, AGB or earlier SNe have enriched is judged here at the
    # wrong Z. Orion, 2026-12-07; a run whose SNe all come from IC-metallicity stars hides it,
    # which is why the forced-SN row agreed to 2e-7.
    # Rather than emit false failures, a row that disagrees at z_run but AGREES at some other
    # metallicity node is reported as UNVERIFIABLE with that node named. A row that matches no
    # metallicity at all is still a failure.
    # ENRICHMENT ONLY RAISES Z, so the search for an alternative metallicity must not look
    # DOWNWARD. Gas starts at the IC floor and is enriched by winds, AGB and earlier SNe from
    # cells already at or above it, so every star's Z_birth >= that floor. A row that matches
    # only at a LOWER node (the Pop III row, say) is therefore a real failure, not an
    # unverifiable one -- it was being filed as unverifiable until now. Orion, 2026-12-07.
    #
    # z_floor is MEASURED from the IC when a snapshot is available (ic_metallicity_floor), not
    # assumed: a spread IC, or one whose gas sits below InitMetallicity, then widens the search
    # instead of producing false failures. With no snapshot it falls back to z_run and the note
    # says the floor was assumed.
    #
    # The two searches need different index floors because the code reads the table two ways:
    # the remnant type SNAPS to the nearest corner (so a star just above the floor can still
    # land on the node below the floor), while the lifetime INTERPOLATES (so its lower bracket
    # node is reachable).
    if z_floor is None:
        z_floor = z_run
    i_corner = _corner_z_index(z_floor, z_axis)
    i_lower = _lower_z_index(z_floor, z_axis)
    zi = min(range(len(z_axis)), key=lambda i: abs(z_axis[i] - z_run))  # reporting only
    bad, unverifiable, n_forced = [], [], 0
    if pms is None:
        pms = [[0.0] * len(m_init) for _ in z_axis]
    n_measured = 0
    for r in rows:
        m, rt, life_log, age = r[C_MSTAR], int(r[C_REMNANT]), r[C_LIFE], r[C_AGE]
        # EACH ROW AT ITS OWN BIRTH METALLICITY when a snapshot supplies it. This is what the
        # code reads (single_star_logMZ, single_star_feedback.cc:118-122) and it removes the
        # assumption rather than working around it; a row whose particle is in no snapshot falls
        # back to the run metallicity and is still subject to the enrichment argument below.
        # THE DEATH PATH FLOORS AT 1e-10 AND HAS NO InitMetallicity FALLBACK. resolvedism_fb.cc
        # :1285 is logZ = log10(DMAX(P[i].BirthMetallicity, 1e-10)), and that is the lookup the
        # remnant type, the lifetime and stellar_death_ejecta all use. A DIFFERENT path, :868,
        # does fall back to InitMetallicity and floors at 1e-8, but it is the sampled-star retry
        # path, not this one (Orion, 2026-12-07). So a matched row whose BirthMetallicity is zero
        # is judged at 1e-10, exactly as the code would, NOT at the run metallicity.
        z_row, z_is_measured = z_run, False
        if zbirth:
            z_known = zbirth.get(int(r[C_ID]))
            if z_known is not None:
                z_row = z_known if z_known > 0 else 1.0e-10
                z_is_measured, n_measured = True, n_measured + 1
        if rt == 7:        # Type Ia: a remnant detonating, not a star reaching its lifetime
            continue
        if m < m_init[0] or m > m_init[-1]:
            bad.append('id %d: m_star %.3f outside the table axis %.3f-%.3f'
                       % (int(r[C_ID]), m, m_init[0], m_init[-1]))
            continue
        want_rt = code_remnant_type(m, z_row, m_init, z_axis, remnant)
        if rt != want_rt:
            # The unverifiable escape exists ONLY because Z_birth is unknown. When the
            # snapshot gave this row its own birth metallicity there is nothing left to appeal
            # to, and a mismatch is a failure. Caught by
            # test_a_measured_birth_metallicity_can_also_turn_a_pass_into_a_failure, which
            # otherwise passed by filing a known-Z mismatch as unverifiable.
            alt = [] if z_is_measured else [
                zz for k, zz in enumerate(z_axis)
                if k >= i_corner
                and code_remnant_type(m, zz, m_init, z_axis, remnant) == rt]
            if alt:
                unverifiable.append('id %d (m=%.3f): remnant type %d, the code gives %d at the '
                                    'run metallicity %.4g -- but %d at Z = %s, so this is '
                                    'consistent with an enriched birth Z that SNinfo.txt does '
                                    'not log'
                                    % (int(r[C_ID]), m, rt, want_rt, z_run, rt,
                                       ', '.join('%.4g' % zz for zz in alt)))
            else:
                bad.append('id %d (m=%.3f): remnant type %d, the code gives %d at Z = %.4g, '
                           '%s'
                           % (int(r[C_ID]), m, rt, want_rt, z_row,
                              ('and its birth metallicity was MEASURED, so there is no other '
                               'metallicity to appeal to'
                               + (' -- BUT that Z sits on an fz = 0.5 corner tie and the field '
                                  'is single precision, so the run may have read the other node'
                                  if near_corner_tie(z_row, z_axis) else ''))
                              if z_is_measured else
                              ('and no table metallicity an enriched star could reach '
                               '(Z >= the IC floor %.4g) gives %d' % (z_floor, rt))))
        if r[C_STATUS] == ST_NOGAS:
            continue                      # see check_rule: a retry's lifetime column is 0 on sd
        if is_forced_row(r):
            # GALSF_RESOLVEDISM_INSTANT_SN zeroes the lifetime: neither the value nor the age
            # says anything about the table.
            n_forced += 1
            if not forced_expected:
                bad.append('id %d (m=%.3f): lifetime bypassed (logged lifetime 0) -- '
                           'GALSF_RESOLVEDISM_INSTANT_SN must not be set in production'
                           % (int(r[C_ID]), m))
            continue
        want = table_death_age(m, z_row, m_init, z_axis, life, pms)
        if abs(life_log - want) > tol_life * want:
            alt = [] if z_is_measured else [
                zz for k, zz in enumerate(z_axis)
                if k >= i_lower
                and abs(life_log - table_death_age(m, zz, m_init, z_axis, life, pms))
                <= tol_life * table_death_age(m, zz, m_init, z_axis, life, pms)]
            if alt:
                unverifiable.append('id %d (m=%.3f): lifetime %.4e yr disagrees with the table at '
                                    'the run metallicity %.4g (%.4e, %.1f%% off) but agrees at '
                                    'Z = %s -- consistent with an enriched birth Z that '
                                    'SNinfo.txt does not log'
                                    % (int(r[C_ID]), m, life_log, z_run, want,
                                       abs(life_log - want) / want,
                                       ', '.join('%.4g' % zz for zz in alt)))
            else:
                bad.append('id %d (m=%.3f): lifetime %.4e yr, table gives %.4e (rel %.3e) at '
                           'Z = %.4g, and no table metallicity an enriched star could reach '
                           '(Z >= the IC floor %.4g) reproduces it. The search tests table '
                           'NODES only, not Z between them, which errs toward FAIL'
                           % (int(r[C_ID]), m, life_log, want,
                              abs(life_log - want) / want, z_run, z_floor))
        if forced_expected:
            # TestSNTime0 forces the explosion but still logs the table lifetime, so the row is
            # not caught by is_forced_row: stella_dev's 12 Msun died at 9.93e+02 yr with
            # life=1.802e+07 logged. The lifetime VALUE stays checked; the death age cannot be.
            continue
        # One-sided: 0 <= t_fire - t_table <= dt_max. Early is always wrong -- EXCEPT by the
        # print precision of the column itself. SNinfo writes the lifetime as %.6e, so the
        # logged value is the true lifetime rounded to 7 digits and the age can sit a round-off
        # below it in a perfectly correct run. The lower edge therefore carries the log's own
        # precision, which is a property of the file format and not a tolerance anyone chose;
        # caught by test_the_column_is_judged_at_print_precision.
        early_slack = 1.0e-6 * abs(life_log)
        if age < life_log - early_slack or age > life_log + step_yr:
            bad.append('id %d: died at %.4e yr with table lifetime %.4e yr -- %s by %.3e yr, '
                       'and the window is one-sided [0, %.4g yr]'
                       % (int(r[C_ID]), age, life_log,
                          'EARLY (beyond the column\'s 7-digit print precision)'
                          if age < life_log else 'late', abs(age - life_log), step_yr))
    return bad, zi, n_forced, unverifiable, n_measured


def max_step_yr(params_path):
    """MaxSizeTimestep in YEARS, from the run's own params. Returns (dt_yr, how).

    THE DEATH WINDOW IS ONE-SIDED AND ITS WIDTH BELONGS TO THE RUN, NOT TO THIS FILE. The code
    fires at the first step where the star is older than its tabulated lifetime -- sd's
    `if(star_age_yr <= lifetime_yr) continue` (resolvedism_fb.cc:320) -- so the death can only be
    LATE, by at most one step of that star's timebin, which is at most MaxSizeTimestep. An EARLY
    death is a failure by any amount. The retired default was a flat 1.0e4 yr, which is a number
    nobody measured: on the WLM run the real bound is 9.78e5 yr and the observed lags were
    1.07e4 to 1.20e4 yr, so that default failed four correct rows.

    Code time unit = UnitLength_in_cm / UnitVelocity_in_cm_per_s. For a COMOVING run the code
    time is the scale factor and the conversion needs a and H0, so this returns None there
    rather than guessing, and the caller keeps the explicit --step-yr.
    """
    if not params_path or not os.path.exists(params_path):
        return None, 'no params file'
    vals = {}
    with open(params_path) as fh:
        for line in fh:
            parts = line.split('%')[0].split()
            if len(parts) >= 2:
                vals[parts[0]] = parts[1]
    try:
        if int(float(vals.get('ComovingIntegrationOn', '0'))) != 0:
            return None, ('ComovingIntegrationOn: code time is the scale factor, so '
                          'MaxSizeTimestep is not a time -- pass --step-yr explicitly')
        dt = float(vals['MaxSizeTimestep'])
        ul = float(vals['UnitLength_in_cm'])
        uv = float(vals['UnitVelocity_in_cm_per_s'])
    except (KeyError, ValueError):
        return None, 'MaxSizeTimestep / UnitLength_in_cm / UnitVelocity_in_cm_per_s not readable'
    yr = 3.155760e7                      # Julian year in seconds
    dt_yr = dt * (ul / uv) / yr
    return dt_yr, ('MaxSizeTimestep %g x (%g/%g) s = %.4g yr' % (dt, ul, uv, dt_yr))


def find_params(run):
    """The run's parameter file: run.params, else the only *.params in the directory."""
    cand = os.path.join(run, 'run.params')
    if os.path.exists(cand):
        return cand
    try:
        named = sorted(f for f in os.listdir(run) if f.endswith('.params'))
    except OSError:
        return None
    return os.path.join(run, named[0]) if len(named) == 1 else None


def read_tables_tag(params_path):
    """StellarTablesFile as written in the parameter file, or None."""
    try:
        with open(params_path) as fh:
            for line in fh:
                f = line.split('%')[0].split('#')[0].split()
                if len(f) >= 2 and f[0] == 'StellarTablesFile':
                    return f[1]
    except OSError:
        pass
    return None


def resolve_tables(run, explicit=None):
    """Where this run's tables actually are, and how that was decided.

    The test cases do not keep their tables in the run directory: the parameter file names an
    in-tree path (stella_dev stella_sn_merge_energy.params:44 -> gizmo/galaxy_sf/stellar_tables/
    ...) and the test symlinks gizmo -> the repo inside its own temporary run directory, which is
    gone by the time the gate looks. So a relative tag is tried against the run directory first
    and then, with a leading gizmo/ stripped, against each parent and each parent's src/.
    """
    if explicit:
        return (explicit, 'given on the command line') if os.path.exists(explicit) \
            else (None, 'given on the command line but not there: %s' % explicit)
    params = find_params(run)
    tag = read_tables_tag(params) if params else None
    tried = []
    if tag:
        if os.path.isabs(tag):
            tried.append(tag)
        else:
            tried.append(os.path.join(run, tag))
            rest = tag.split('/', 1)[1] if tag.split('/', 1)[0] == 'gizmo' else tag
            here = os.path.abspath(run)
            for _ in range(6):
                here = os.path.dirname(here)
                if here in ('/', ''):
                    break
                tried.append(os.path.join(here, rest))
                tried.append(os.path.join(here, 'src', rest))
    tried.append(os.path.join(run, 'tables', 'stellar_tables_unified.hdf5'))
    for cand in tried:
        if os.path.exists(cand):
            how = 'StellarTablesFile %s' % tag if tag else 'the default run-dir tables/ link'
            return cand, how
    return None, 'not found (%d paths tried, from StellarTablesFile %s)' % (len(tried), tag)


def read_param(params_path, tag):
    """A numeric tag from a parameter file, or None when it is absent or unreadable."""
    try:
        with open(params_path) as fh:
            for line in fh:
                f = line.split('%')[0].split('#')[0].split()
                if len(f) >= 2 and f[0] == tag:
                    return float(f[1])
    except (OSError, ValueError):
        return None
    return None


def read_time_instant_sn(params_path):
    """TimeInstantSN from a run's parameter file; 0.0 (inert) when the tag is absent."""
    if not os.path.exists(params_path or ''):
        return None
    v = read_param(params_path, 'TimeInstantSN')
    return 0.0 if v is None else v


def winds_are_on(run):
    """Is GALSF_RESOLVEDISM_WINDS compiled into the binary this run used?

    Read from the run's Config.sh, walking up the way resolve_tables does. Returns
    (True/False, how). None means no Config.sh was found, and the caller must not guess: the
    winds-on and winds-off ejecta expectations differ by 4.9% for a 12 Msun star, so assuming
    either one silently would turn a correct run into a failure or hide a real one.
    """
    here = os.path.abspath(run)
    for _ in range(6):
        cfg = os.path.join(here, 'Config.sh')
        if os.path.exists(cfg):
            with open(cfg) as fh:
                for line in fh:
                    line = line.split('%')[0].strip()
                    if not line or line.startswith('#'):
                        continue
                    if line.split('=')[0].strip() == 'GALSF_RESOLVEDISM_WINDS':
                        return True, cfg
            return False, cfg
        nxt = os.path.dirname(here)
        if nxt == here:
            break
        here = nxt
    return None, None


def row_key(r):
    """The identity of an SNinfo ROW, not of a particle. Keys every join result.

    An ID alone is not a row identity: children of one base ID share it, and slot 0 is reused
    after a star dies, so one ID can own several rows with different drawn masses and different
    death times. Keying a join result by ID gives every such row the value of whichever match
    was processed last -- the same silent overwrite the join itself was written to remove, one
    level up. Found by Orion reviewing bb0f97f9e/19b48a3af.
    """
    return (int(r[C_ID]), float(r[C_MSTAR]), float(r[C_T]))


def join_rows_to_particles(run, rows):
    """Join each SNinfo row to ITS star particle entry. Returns ({id: (M_birth, Z_birth)}, how).

    PARTICLE IDs ARE NOT UNIQUE IN PartType4, and that is a trap rather than a detail. Splitting
    gives children that share a base ID and differ only in ParticleChildIDsNumber and
    ParticleIDGenerationNumber: in WLM snapshot_004, 133 of 242 distinct IDs appear more than
    once, and id 5562720 appears twice -- once with SampleIMFStellarMasses[0] = 13.979975 (the
    star SNinfo logged) and once with 0.098699 (a different child). Taking the first match, or
    the last, picks the wrong one about as often as the right one. An earlier version of this
    join built a dict keyed on ID alone, kept whichever entry came last, and produced an
    M_death of 0.0117 Msun for a 13.98 Msun star.

    THE DISAMBIGUATOR IS THE DRAWN MASS. SNinfo column 8 is MstarSampleIMF[0], so the row and
    the particle entry agree on it to print precision; nothing else in the row identifies which
    child fired. The entry is also required to come from a snapshot at or before the row's death
    time, because slot 0 is reused afterwards: WLM id 2703352 reads 1.011 Msun in a later
    snapshot, long after its 22.066 Msun star exploded.

    Returns, per row id, the particle's birth mass in Msun (slot 4, the wind closure reference,
    resolvedism_imf_sampling.cc:158) and its birth metallicity (io.cc:5235). Both come from the
    SAME entry, so they cannot disagree about which child they describe.
    """
    try:
        import h5py
    except ImportError:
        return {}, 'h5py not importable', False
    import glob
    want = {}
    for r in rows:
        want.setdefault(int(r[C_ID]), []).append((float(r[C_MSTAR]), float(r[C_T])))
    out, used, seen, collide = {}, [], {}, set()
    slot4_exists = False       # did ANY snapshot carry a 5-slot array? distinguishes
                               # "N_STELLAR_MASS < 5, no slot 4 in this build" from
                               # "slot 4 exists and we could not match this row"
    for path in sorted(glob.glob(os.path.join(run, 'output', 'snapshot_*.hdf5'))):
        try:
            fh = h5py.File(path, 'r')
        except Exception:                              # noqa: BLE001 - skip an unreadable one
            continue
        try:
            if 'PartType4' not in fh:
                continue
            grp = fh['PartType4']
            if 'SampleIMFStellarMasses' not in grp or 'ParticleIDs' not in grp:
                continue
            sm = grp['SampleIMFStellarMasses']
            if getattr(sm, 'ndim', 1) < 2 or sm.shape[1] < 5:
                continue                               # N_STELLAR_MASS < 5: no slot 4 to read
            slot4_exists = True
            t = float(fh['Header'].attrs['Time']) if 'Time' in fh['Header'].attrs else None
            # Code mass unit -> Msun from the FILE, not a constant: the four Stella params all
            # use UnitMass_in_g 1.989e43, so 1e10 is right today, but a different unit system
            # would otherwise rescale every birth mass silently. io.cc:6065 writes this.
            umass = 1.0e10
            if 'UnitMass_In_CGS' in fh['Header'].attrs:
                umass = float(fh['Header'].attrs['UnitMass_In_CGS']) / 1.989e33
            ids = grp['ParticleIDs'][:]
            arr = sm[:, :]
            zb = grp['BirthMetallicity'] if 'BirthMetallicity' in grp else None
            zcol = None
            if zb is not None:
                zcol = zb[:, 0] if getattr(zb, 'ndim', 1) > 1 else zb[:]
            hit = False
            for k in range(len(ids)):
                pid = int(ids[k])
                if pid not in want:
                    continue
                for m_star, t_death in want[pid]:
                    if t is not None and t > t_death:
                        continue                       # after this row's death: slot 0 reused
                    drawn = float(arr[k][0])
                    # ABSOLUTE window, not relative. SNinfo prints the drawn mass as %8.3f, so
                    # the match error is at most 5e-4 Msun whatever the mass. A relative 1e-3
                    # was 0.02 Msun at 20 Msun and 0.09 at 88, widening the collision chance
                    # for no gain (Orion, reviewing the pushed tips).
                    if drawn <= 0 or abs(drawn - m_star) > 1.0e-3:
                        continue                       # a different child of the same ID
                    birth = float(arr[k][4]) * umass   # code mass unit -> Msun
                    cand = (birth if birth > 0 else None,
                            float(zcol[k]) if zcol is not None else None)
                    key = (pid, m_star, t_death)       # the ROW, not the particle
                    prev = seen.get((key, t))
                    if prev is not None and prev != cand:
                        # TWO entries in ONE snapshot match this ID and drawn mass and disagree.
                        # The bug this join replaced was a SILENT overwrite, so refuse loudly
                        # rather than pick one: nothing in the row says which child fired.
                        collide.add(key)
                    seen[(key, t)] = cand
                    out[key] = cand
                    hit = True
            if hit and os.path.basename(path) not in used:
                used.append(os.path.basename(path))
        finally:
            fh.close()
    if not out:
        return {}, ('no snapshot at or before the death times carries a matching '
                    'PartType4 entry (ID + drawn mass)'), slot4_exists
    if collide:
        for key in collide:
            out.pop(key, None)                         # no value is better than the wrong one
        return out, ('AMBIGUOUS for %d row(s) (id, m_drawn) %s: two PartType4 entries in one '
                     'snapshot share the ID AND the drawn mass and disagree, so which child '
                     'fired is not determinable from the row -- those rows are dropped, NOT '
                     'guessed and NOT judged against the drawn mass; matched on ID + drawn '
                     'mass from %s, at or before each death time'
                     % (len(collide), sorted((k[0], k[1]) for k in collide),
                        ', '.join(used[-3:]))), slot4_exists
    return out, ('matched on ID + drawn mass from %s, at or before each death time'
                 % ', '.join(used[-3:])), slot4_exists


def ic_metallicity_floor(run):
    """The lowest gas metallicity the run STARTED from, read from snapshot 0.

    A star's birth metallicity cannot be below the minimum gas metallicity of the IC: enrichment
    adds metals, and mixing is between cells that are already at or above it. So this is the
    floor below which an "enriched birth Z" explanation is not available, and it is the input
    compare_to_table needs in order not to excuse a row by a metallicity the run could never
    have produced.

    Measured rather than assumed because a uniform IC is a property of these four setups, not of
    the code: on 2026-12-07 all four acceptance ICs read exactly uniform (cloud and tallbox
    1.400000e-02, WLM 1.400000e-03, zoom 1.400000e-07 -- InitMetallicity x Z_sun to every digit),
    but a zoom IC with a metallicity spread, or one whose gas sits below InitMetallicity, would
    make the assumption produce false FAILs.

    Returns (floor, how). floor is None when no snapshot can be read, and the caller then falls
    back to the run metallicity and says in the note that the floor was assumed.
    """
    try:
        import h5py
    except ImportError:
        return None, 'h5py not importable'
    import glob
    snaps = sorted(glob.glob(os.path.join(run, 'output', 'snapshot_*.hdf5')))
    if not snaps:
        return None, 'no snapshot in %s' % os.path.join(run, 'output')
    try:
        fh = h5py.File(snaps[0], 'r')
    except Exception as exc:                                  # noqa: BLE001 - report, not raise
        return None, 'could not open %s: %s' % (snaps[0], exc)
    try:
        if 'PartType0' not in fh or 'Metallicity' not in fh['PartType0']:
            return None, '%s has no PartType0/Metallicity' % os.path.basename(snaps[0])
        z = fh['PartType0']['Metallicity']
        col = z[:, 0] if getattr(z, 'ndim', 1) > 1 else z[:]   # column 0 is total metal mass frac
        lo = min(float(v) for v in col)
    finally:
        fh.close()
    return lo, 'measured from %s (%d gas cells)' % (os.path.basename(snaps[0]), len(col))


def table_verdict(bad, n_unverified, allow_unverified=False):
    """The B-line verdict and whether it blocks the gate. Returns (label, blocks).

    Pure, and separated from main() for one reason: "an unverified check is not a pass" is a
    claim that deserves a test, and until 2026-12-07 it was only a claim. The printed line read
    ok whenever the failure list was empty, so a run whose every row was unverifiable was
    indistinguishable from a run whose every row was checked (Orion).
    """
    if bad:
        return 'FAIL', True
    if n_unverified and not allow_unverified:
        return 'UNVERIFIED', True
    if n_unverified:
        return 'ok?  ', False          # --allow-unverified: declared, so it passes, with a mark
    return 'ok  ', False


def check_against_table(rows, tables_path, z_solar, tol_life=1.0e-5, step_yr=1.0e4,
                        forced_expected=False, winds_on=True, z_floor=None, floor_how=None,
                        zbirth=None, zbirth_how=None, birth_masses=None,
                        slot4_exists=False):
    """B: load the run's own tables, then compare. Only the load needs h5py."""
    try:
        import h5py
    except ImportError:
        return None, 'h5py not importable -- run with the anaconda python'
    if not tables_path or not os.path.exists(tables_path):
        return None, 'tables not readable: %s' % (tables_path or 'no path resolved')
    try:
        fh = h5py.File(tables_path, 'r')
    except (OSError, KeyError) as exc:
        return None, 'tables not readable: %s (%s)' % (tables_path, exc.__class__.__name__)
    with fh as f:
        table_energy = {rt: float(f.attrs[a]) for rt, a in TABLE_ENERGY_ATTR.items()
                        if a in f.attrs}
        z_axis = [float(v) for v in f['Z'][:]]
        m_init = [float(v) for v in f['M_init'][:]]
        remnant = [[int(v) for v in rowz] for rowz in f['remnant_type'][:]]
        life = [[float(v) for v in rowz] for rowz in f['lifetime_yr'][:]]
        pms = [[float(v) for v in rowz] for rowz in f['t_PMS'][:]] if 't_PMS' in f else None
        pre = ([[float(v) for v in rowz] for rowz in f['M_preSN'][:]]
               if 'M_preSN' in f else None)
        rem = ([[float(v) for v in rowz] for rowz in f['remnant_mass'][:]]
               if 'remnant_mass' in f else None)
        # the death-fraction inputs: per (Z, M) node, per element
        ej_sn = ([[[float(v) for v in cell] for cell in rowz] for rowz in f['elem_ej_SN_mass'][:]]
                 if 'elem_ej_SN_mass' in f else None)
        ej_agb = ([[[float(v) for v in cell] for cell in rowz]
                   for rowz in f['elem_ej_AGB_mass'][:]]
                  if 'elem_ej_AGB_mass' in f else None)
        z_sun = float(f.attrs['Z_sun']) if 'Z_sun' in f.attrs else 0.014
    z_run = z_solar * z_sun          # InitMetallicity is in solar units; the table states Z_sun
    bad, zi, n_forced, unverifiable, n_zmeas = compare_to_table(
        rows, z_axis, m_init, remnant, life, z_run, pms, tol_life, step_yr,
        forced_expected, z_floor=z_floor, zbirth=zbirth)
    notes = table_energy_notes(rows, table_energy)
    # The Z_birth assumption is stated on EVERY run, pass or fail: it is the one input this
    # checker cannot read from the log (Orion, 2026-12-07).
    if n_zmeas:
        zcap = ('Z_birth MEASURED for %d of %d rows (%s); the rest are judged at '
                'InitMetallicity = %.4g.' % (n_zmeas, len(rows), zbirth_how or 'snapshot', z_run))
    else:
        zcap = ('ASSUMES Z_birth = InitMetallicity = %.4g for every star: no snapshot supplied '
                'PartType4/BirthMetallicity (%s). The code uses each star\'s own '
                'SingleStars.Z_birth[s], so rows from enriched gas are judged at the wrong '
                'metallicity.' % (z_run, zbirth_how or 'not attempted'))
    notes = list(notes) + [
        zcap,
        'Metallicity floor for the enrichment argument: %.4g (%s). Enrichment only RAISES Z, so '
        'a row that agrees only BELOW this floor is a failure, not an unverifiable row.'
        % (z_run if z_floor is None else z_floor,
           floor_how or 'ASSUMED equal to the run metallicity: no snapshot was read')]
    if unverifiable:
        notes.append('%d row(s) UNVERIFIABLE: they disagree at the run metallicity but agree at '
                     'a REACHABLE higher table metallicity, which is what an enriched birth Z '
                     'looks like. They are NOT failures and NOT passes: the verdict line reads '
                     'UNVERIFIED, which does not pass the gate without --allow-unverified.'
                     % len(unverifiable))
        notes.extend('  ' + u for u in unverifiable)
    if pre is not None and rem is not None and ej_sn is not None and ej_agb is not None:
        # WINDS OFF needs each node's whole lifetime wind added to the ejecta before the
        # division, and that lives in the companion stellar_wind_cumulative.hdf5 rather than in
        # the unified table. Without it the fractions cannot be built, and the check SKIPs
        # loudly instead of quietly using the winds-on fractions.
        # elem_ej_wind_total lives in the companion file, and BOTH branches of the check need
        # it: winds on to get the star's mass at death, winds off to add the lifetime wind to
        # the death fractions.
        wind_total, wind_sum = None, None
        wpath = os.path.join(os.path.dirname(tables_path), 'stellar_wind_cumulative.hdf5')
        if os.path.exists(wpath):
            try:
                with h5py.File(wpath, 'r') as wf:
                    for key in ('elem_ej_wind_total', 'elem_ej_wind_cumulative_total'):
                        if key in wf:
                            wind_total = [[[float(v) for v in cell] for cell in rowz]
                                          for rowz in wf[key][:]]
                            break
                    if wind_total is None and 'elem_ej_wind_cumulative' in wf:
                        # Table sets before 9a6847e carry only the cumulative array
                        # [NZ][NM][NAGE][NELEM]; its last age slice IS the lifetime total, which
                        # is what elem_ej_wind_total was later split out as. Without this
                        # fallback those runs silently drop to the M_preSN proxy -- measured on
                        # tables-e3a707a, where it left 71 Msun PPISN rows 4.3-4.7% off.
                        cum = wf['elem_ej_wind_cumulative']
                        wind_total = [[[float(v) for v in cum[iz, im, -1, :]]
                                       for im in range(cum.shape[1])]
                                      for iz in range(cum.shape[0])]
            except Exception:                          # noqa: BLE001 - a SKIP, not a crash
                wind_total = None
        if wind_total is not None:
            wind_sum = [[sum(cell) for cell in rowz] for rowz in wind_total]
        fnodes = death_ejecta_fraction_nodes(ej_sn, ej_agb, rem, remnant,
                                             wind_total=wind_total, winds_on=bool(winds_on))
        ej_find, ej_n, ej_skip = check_ejecta_mass(rows, z_axis, m_init, pre, rem, z_run,
                                                   slot4_exists=slot4_exists, zbirth=zbirth,
                                                   forced_expected=forced_expected,
                                                   winds_on=bool(winds_on),
                                                   fnodes=fnodes, remnant=remnant,
                                                   wind_total=wind_sum,
                                                   birth_masses=birth_masses)
        ej_fail = [m for kind, m in ej_find if kind == 'fail']
        ej_unver = [m for kind, m in ej_find if kind == 'unverified']
        ejecta = ('%d of %d rows against norm * sum(f) * M_death, the code\'s own form '
                  '(%s); M_death is NOT logged, so each row is judged by whether the mass at '
                  'death it implies lies in [M_preSN, m_star]'
                  % (ej_n, len(rows),
                     ('winds on, M_death = m_star - its own interpolated wind'
                      if wind_sum is not None
                      else 'winds on, M_death = M_preSN: NO WIND TABLE, less exact') if winds_on
                     else 'winds OFF: the lifetime wind budget is part of the death ejecta'),
                  [m for _, m in ej_find], ej_fail, ej_unver)
        bad = bad + ej_fail
    else:
        missing = [n for n, v in (('M_preSN', pre), ('remnant_mass', rem),
                                  ('elem_ej_SN_mass', ej_sn), ('elem_ej_AGB_mass', ej_agb))
                   if v is None]
        ejecta = ('SKIPPED: this table has no %s' % ', '.join(missing), [], [], [])
    note = 'Z = %g Zsun = %g, bilinear in log M and log Z as the code does ' \
           '(nearest row %d, Z=%g) of %s' \
           % (z_solar, z_run, zi, z_axis[zi], os.path.basename(tables_path))
    if pms is None:
        note += '; no t_PMS in this table'
    if n_forced:
        note += '; %d of %d rows had the lifetime bypassed (type checked, lifetime not)' \
                % (n_forced, len(rows))
        if not forced_expected:
            note += ' -- NOT DECLARED'
    return bad, (note, notes, ejecta, len(unverifiable))


def check_ledger(rows, records, erg, tol=1.0e-4):
    """C: the deposited supernova energy against b_fb_sn."""
    booked = sum(r[C_E] for r in rows if r[C_STATUS] == ST_DEPOSITED)
    ledger = records[-1].get('b_fb_sn') if records else None
    if ledger is None:
        return ['energy_step_trace has no b_fb_sn key'], booked, None
    ledger_erg = ledger * erg
    if not (math.isfinite(booked) and math.isfinite(ledger_erg)):
        return (['non-finite energy: SNinfo %r erg, ledger %r erg' % (booked, ledger_erg)],
                booked, ledger_erg)
    if booked == 0.0 and ledger_erg == 0.0:
        return [], booked, ledger_erg
    denom = max(abs(booked), abs(ledger_erg))
    if abs(booked - ledger_erg) > tol * denom:
        return (['SNinfo sums %.6e erg, the ledger books %.6e erg (%.3e relative)'
                 % (booked, ledger_erg, abs(booked - ledger_erg) / denom)], booked, ledger_erg)
    return [], booked, ledger_erg


def first_sync_scale(records):
    """The first-sync energy scale to normalise criterion 7 with, and where it came from.

    Orion's ruling, 2026-12-05: read the new E0_scale key for criterion 7 between codes; E_scale
    stays the GROWING scale that the 1% conservation bar uses. E0_scale is not on either branch
    yet (absent from gku 89a3d6b3f and stella_dev 797d65f70 and from every trace written so far),
    so until it lands the interim equivalent is the first record's E_scale -- the two agree by
    construction, because the growing scale starts at the first-sync value.
    """
    for rec in records:
        if rec.get('E0_scale'):
            return rec['E0_scale'], 'E0_scale'
    for rec in records:
        if rec.get('E_scale'):
            return rec['E_scale'], "first record's E_scale (E0_scale not in this trace)"
    return None, 'none'


def house_scale(records, upto=None):
    """The scale the house bar is defined against, at the sync `upto` (default: the last).

    gku's own checker states it, and it is the authority this gate lacked:
    test/harness/gizmo/conservation_trace.py:13-17 -- "scale at a sync = max(E_scale of the first
    SYNC (|E| + |E_pot| at the start, fixed), SN + Ia energy booked up to this sync): nothing that
    grows with cooling or other bookings, and no SN scale before the SN", with the bar fixed at
    INTEGRATION_BAR = 1.0e-2 (:35, "fixed; do not loosen per test").

    Three things follow. The first-sync term is E0_scale where the trace has it, else the first
    record's E_scale. The supernova term is b_fb_sn + b_fb_ia AS BOOKED SO FAR, so it is zero
    before the first explosion -- a run with no supernova is normalised by the first-sync value
    alone, which is why the 9.8 Myr clouds (b_fb_sn = 0) are judged on 1.3449e-04 and fail at
    2.73 and 1.59, while the forced supernova is judged on 5.0277e-03 and reads 3.14e-03, inside
    the bar. Normalising the forced run by the first-sync value instead inflates it 26x to
    8.23e-02; no invented bar is needed once the scale is right.
    """
    scale0, how = first_sync_scale(records)
    sn = 0.0
    for i, rec in enumerate(records):
        if upto is not None and i > upto:
            break
        sn = max(sn, abs(rec.get('b_fb_sn') or 0.0) + abs(rec.get('b_fb_ia') or 0.0))
    if scale0 is None:
        return (sn if sn > 0 else None), how
    return max(scale0, sn), how


def criterion7(records, scale='house'):
    """D: |int_res - b_info_mhd_num| / scale, final and worst, against the house bar of 1e-2.

    scale='house'    max(first-sync scale, SN+Ia booked up to that sync) -- conservation_trace.py.
    scale='first'    the first-sync scale alone, for every sync. What this gate did until
                     2026-12-05, which is the house scale only for a run with no supernova.
    scale='written'  each record's own E_scale, the as-written number. On stella_dev that grows
                     with EVERY booking (energy_step_trace.cc:313, DMAX(E0_abs, cum_book_abs,
                     li_abs)) and on gku it never grows at all (:354, E0_abs), so it is not one
                     quantity across the branches -- see rule 14a.

    Returns (final, worst, n) -- n is how many syncs were judged, so a vacuous pass is visible.
    """
    scale0, _ = first_sync_scale(records)
    vals = []
    for i, rec in enumerate(records):
        if 'int_res' not in rec or 'b_info_mhd_num' not in rec:
            continue
        if scale == 'house':
            denom, _ = house_scale(records, upto=i)
        elif scale == 'first':
            denom = scale0
        else:
            denom = rec.get('E_scale')
        if denom:
            vals.append(abs(rec['int_res'] - rec['b_info_mhd_num']) / denom)
    if not vals:
        return None, None, 0
    return vals[-1], max(vals), len(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True, help='run directory (holds output/)')
    ap.add_argument('--tables', help='stellar_tables_unified.hdf5 (default: <run>/tables/...)')
    ap.add_argument('--z-solar', type=float, default=None,
                    help='stellar metallicity in SOLAR units, as InitMetallicity is written '
                         '(default: read InitMetallicity from the run, else 1.0)')
    ap.add_argument('--crit7-max', type=float, default=1.0e-2,
                    help='the house integration bar: INTEGRATION_BAR in '
                         'test/harness/gizmo/conservation_trace.py:35, "fixed; do not loosen '
                         'per test". Not a number this gate invents.')
    ap.add_argument('--tol-lifetime', type=float, default=1.0e-5,
                    help='the lifetime column prints 7 digits (~5e-7) and the code scheme '
                         'reproduces it to 2.5e-8, so 1e-5 is 20x the floor. It was 2e-2 until '
                         '2026-12-05, which swallowed a 1 per cent error.')
    ap.add_argument('--forced-sn', action='store_true',
                    help='declare a forced-SN test run (GALSF_RESOLVEDISM_INSTANT_SN / '
                         'TestSNTime0): lifetimes are bypassed on purpose, so they are not judged')
    ap.add_argument('--allow-table-skip', action='store_true',
                    help='let a missing h5py or unreadable table print SKIP and still pass. '
                         'Off by default: a check that did not run is not a check that passed.')
    ap.add_argument('--step-yr', type=float, default=None,
                    help='the one-sided death window in years. Read from the run'
                         "'s MaxSizeTimestep by default; pass it for a comoving run, where "
                         'code time is the scale factor and MaxSizeTimestep is not a time.')
    ap.add_argument('--allow-unverified', action='store_true',
                    help='let rows that can only be explained by an unlogged enriched birth Z '
                         'pass the table check instead of reading UNVERIFIED. Off by default: '
                         'an unverified check is not a check that passed. Set it only for a run '
                         'DECLARED to have no enrichment before its first SN -- and note that '
                         'for such a run the rows are really failures, which is stricter still.')
    ap.add_argument('--strict-table-energy', action='store_true',
                    help="fail when a booked energy differs from the table's own E_*_erg")
    args = ap.parse_args()

    out = os.path.join(args.run, 'output')
    sn_path = os.path.join(out, 'SNinfo.txt')
    trace_path = os.path.join(out, 'energy_step_trace.txt')
    tables, tables_how = resolve_tables(args.run, args.tables)
    print('run     %s' % args.run)
    params = find_params(args.run)
    print('        params %s; tables %s (%s)'
          % (os.path.basename(params) if params else 'none found',
             tables or 'unresolved', tables_how))
    z_solar = args.z_solar
    if z_solar is None:
        z_solar = read_param(params, 'InitMetallicity') if params else None
        z_solar = 1.0 if z_solar is None else z_solar
        print('        InitMetallicity %g (solar units)' % z_solar)
    t_inst = read_time_instant_sn(params) if params else None
    if t_inst:
        print('        TimeInstantSN = %g: stars of 8 Msun and up explode at once below that '
              'time%s' % (t_inst, '' if args.forced_sn else ' -- NOT DECLARED as a forced run'))

    extra_fail = 0
    rows = read_sn_rows(sn_path) if os.path.exists(sn_path) else []
    records = read_trace_records(trace_path) if os.path.exists(trace_path) else []
    erg = erg_factor(trace_path) if os.path.exists(trace_path) else ERG_PER_CODE_UNIT

    if records and trace_has_restart(trace_path):
        print('        NOTE the trace spans a RESTART: the writer resets its accumulators '
              'there, so C and D below are not comparable across it')
        extra_fail += 1
    final, worst, n_judged = criterion7(records)
    as_written = criterion7(records, scale='written')
    if final is None:
        # A run whose trace carries no judgeable sync has NOT passed criterion 7: saying so and
        # setting bal_fail = False is how a gate passes vacuously (int_res written as `nan` when
        # the potential is invalid is the real way in -- gku energy_step_trace.cc:353).
        print('D  balance  FAIL      criterion 7 NOT MEASURED: no sync carries a finite '
              'int_res, b_info_mhd_num and scale (%d records read)' % len(records))
        bal_fail = True
    else:
        verdict = 'FAIL' if max(final, worst) > args.crit7_max else 'ok  '
        bal_fail = verdict.strip() == 'FAIL'
        print('D  balance  %s      criterion 7 final %.5f, worst %.5f (bar %.3f, %d of %d syncs '
              'judged)' % (verdict, final, worst, args.crit7_max, n_judged, len(records)))
        sc, how = house_scale(records)
        s0, _ = first_sync_scale(records)
        sn_term = sc - s0 if (sc is not None and s0 is not None and sc > s0) else 0.0
        print('        house scale max(%s, SN+Ia booked) = %.6e%s'
              % (how, sc, '' if sn_term <= 0 else
                 ' -- the SN term dominates (first sync %.6e)' % s0))
        if n_judged < len(records):
            print('        %d of %d records carried no judgeable residual'
                  % (len(records) - n_judged, len(records)))
        if as_written[0] is not None and abs(as_written[0] - final) > 1.0e-6 * max(final, 1.0e-30):
            print('        against each record\'s own E_scale instead: final %.5f, worst %.5f '
                  '-- not one quantity across the branches (rule 14a), reported not judged'
                  % as_written[:2])

    if not rows:
        print('A  rule     NO DATA   SNinfo.txt holds no supernova row')
        print('B  table    NO DATA')
        print('C  ledger   NO DATA   b_fb_sn = %s'
              % (records[-1].get('b_fb_sn') if records else 'n/a'))
        print('\nNO SUPERNOVA IN THE WINDOW -- the supernova rule is untested by this run.')
        sys.exit(1 if (bal_fail or extra_fail) else 2)

    failures = 0
    bad = check_rule(rows)
    print('A  rule     %s      %d rows, %d deposited'
          % ('FAIL' if bad else 'ok  ', len(rows),
             sum(1 for r in rows if r[C_STATUS] == ST_DEPOSITED)))
    for line in bad:
        print('     %s' % line)
    failures += len(bad)

    if params is None and args.z_solar is None:
        # judging at a guessed solar Z is how rule 15's 2.2% trap gets reproduced on a WLM
        # (0.1 Zsun) or zoom (1e-5) run. Refuse rather than guess.
        print('B  table    FAIL      no parameter file in the run directory, so the stellar '
              'metallicity is unknown -- pass --z-solar to judge anyway')
        extra_fail += 1
    winds, winds_src = winds_are_on(args.run)
    if winds is None:
        print("B'' ejecta  FAIL      no Config.sh found above %s, so GALSF_RESOLVEDISM_WINDS is "
              'unknown; the winds-on and winds-off ejecta expectations differ by 4.9%% for a '
              '12 Msun star, so this gate will not guess' % args.run)
        extra_fail += 1
    else:
        print('        winds %s (GALSF_RESOLVEDISM_WINDS in %s)'
              % ('on' if winds else 'OFF', winds_src))
    step_yr, step_how = max_step_yr(params)
    if args.step_yr is not None:
        step_yr, step_how = args.step_yr, '--step-yr %g (explicit)' % args.step_yr
    elif step_yr is None:
        step_yr, step_how = 1.0e4, 'FALLBACK 1e4 yr -- NOT measured (%s)' % step_how
    print('        dt bound %.4g yr  (%s)' % (step_yr, step_how))
    joined, join_how, slot4_exists = join_rows_to_particles(args.run, rows)
    # `if v[0]` is deliberate for the MASS: a birth mass of 0 is not a measurement, it means
    # the slot was never written, so dropping it is right.
    birth_masses = {k: v[0] for k, v in joined.items() if v[0]}
    # `is not None` is REQUIRED for the METALLICITY: Z = 0.0 is a legitimate measured value and
    # it is FALSY. `if v[1]` silently dropped every zero-metallicity star, which then fell back
    # to the run metallicity instead of the code's 1e-10 floor -- and a Z = 0 birth is exactly
    # the case the spawn fix and its test exist for (stella_dev beec85b30). Orion, finding (a).
    zbirth = {k: v[1] for k, v in joined.items() if v[1] is not None}
    print('        particle join  %d of %d rows; %s' % (len(joined), len(rows), join_how))
    print('        M_birth %d rows, Z_birth %d rows (same entry, so they cannot disagree)'
          % (len(birth_masses), len(zbirth)))
    zbirth_how = join_how
    z_floor, floor_how = ic_metallicity_floor(args.run)
    print('        Z floor  %s'
          % ('%.6g  (%s)' % (z_floor, floor_how) if z_floor is not None
             else 'not measured (%s) -- assuming the run metallicity' % floor_how))
    tbl = check_against_table(rows, tables, z_solar, args.tol_lifetime, step_yr=step_yr,
                              forced_expected=args.forced_sn,
                              winds_on=True if winds is None else winds,
                              z_floor=z_floor, floor_how=floor_how,
                              zbirth=zbirth, zbirth_how=zbirth_how,
                              birth_masses=birth_masses, slot4_exists=slot4_exists)
    if tbl[0] is None:
        print('B  table    %s      %s'
              % ('SKIP' if args.allow_table_skip else 'FAIL', tbl[1]))
        if not args.allow_table_skip:
            # until 2026-12-05 a SKIP contributed nothing to the verdict, so running the gate
            # with an interpreter that has no h5py silently dropped the table check and still
            # exited 0 -- the check rule 15 calls the strongest evidence the table path is right.
            extra_fail += 1
    else:
        note, overrides, ejecta, n_unver = tbl[1]
        # AN UNVERIFIED CHECK IS NOT A PASS. Until 2026-12-07 this line printed "ok" whenever the
        # failure list was empty, so a run in which EVERY row was unverifiable read exactly like a
        # run in which every row was checked -- a bar resting on the unproven premise that the
        # mismatch came from an enriched birth Z (Orion). The state is now its own verdict and,
        # by default, does not pass: --allow-unverified downgrades it to a note for a run that is
        # DECLARED to have no enrichment before its first SN.
        tbl_verdict, tbl_blocks = table_verdict(tbl[0], n_unver, args.allow_unverified)
        if n_unver:
            note = '%s [%d of %d rows UNVERIFIED]' % (note, n_unver, len(rows))
        print('B  table    %s      %s' % (tbl_verdict, note))
        if tbl_blocks and not tbl[0]:
            # UNVERIFIED: blocks the gate without claiming the rows are wrong. The FAIL case is
            # already counted through failures += len(tbl[0]) below.
            extra_fail += 1
        for line in tbl[0]:
            print('     %s' % line)
        failures += len(tbl[0])
        tag = 'FAIL' if (overrides and args.strict_table_energy) else 'note'
        if overrides:
            print("B' energy   %s      %d of %d rows differ from the table's own E_*_erg"
                  ' (the hardcoded 1e51 override, intended)' % (tag, len(overrides), len(rows)))
            for line in overrides[:10]:
                print('     %s' % line)
            if args.strict_table_energy:
                failures += len(overrides)
        else:
            print("B' energy   ok        every row matches the table's own E_*_erg")
        ej_note, ej_lines, ej_fail, ej_unver = ejecta
        if ej_note.startswith('SKIPPED'):
            ej_verdict, ej_blocks = 'SKIP', not args.allow_table_skip
        elif ej_note.startswith('0 of ') and rows:
            # NOT A PASS. The old line printed ok here, which is the same hole Orion found in the
            # B line: zero rows checked is a check that did not run.
            ej_verdict, ej_blocks = 'NOT RUN', not args.allow_table_skip
            ej_note = ('%s -- nothing was checked: the death fractions could not be built '
                       '(winds off needs stellar_wind_cumulative.hdf5 beside the unified table)'
                       % ej_note)
        else:
            ej_verdict, ej_blocks = table_verdict(ej_fail, len(ej_unver), args.allow_unverified)
        # BREAK THE COUNTS OUT. The note's leading "N of N rows" is the number CHECKED, so a
        # single unverified row used to print as "UNVERIFIED  26 of 26 rows", reading as though
        # all 26 were unverified when 14 closed at rel ~1e-5 and ONE was unchecked. Same failure
        # of reporting as the lifetime message that rendered a real 1.348e-05 as "0.0% off":
        # print at the precision of the thing being judged.
        if ej_unver:
            n_unmatched = sum(1 for e in ej_unver if 'NOT CHECKED' in str(e))
            ej_note = ('%s; %d UNVERIFIED of which %d NOT CHECKED (no trustworthy particle '
                       'birth mass) and %d inside the wind-residual bracket; %d closed'
                       % (ej_note, len(ej_unver), n_unmatched, len(ej_unver) - n_unmatched,
                          sum(1 for l in ej_lines if ' rel ' in str(l))))
        print("B'' ejecta  %s      %s" % (ej_verdict, ej_note))
        if ej_blocks and not ej_fail:
            extra_fail += 1
        for line in ej_lines[:10]:
            print('     %s' % line)

    bad, booked, ledger_erg = check_ledger(rows, records, erg)
    print('C  ledger   %s      SNinfo %.6e erg, b_fb_sn %s'
          % ('FAIL' if bad else 'ok  ', booked,
             '%.6e erg' % ledger_erg if ledger_erg is not None else 'absent'))
    for line in bad:
        print('     %s' % line)
    failures += len(bad)

    sys.exit(1 if (failures or bal_fail or extra_fail) else 0)


if __name__ == '__main__':
    main()
