#!/usr/bin/env python3
"""Cross-code energy-ledger gate for the Stella port.

Criterion 7 (|int_res - b_info_mhd_num|/E_scale) is a SELF-consistency measure: it asks whether
one code's own energy book balances. On 2026-12-04 it read 0.0495 (gku 89a3d6b3f) against 0.0437
(stella_dev 797d65f70) -- apparent agreement -- while the two codes' deposited wind energy
differed by 142x. A residual normalised by each code's own E_scale cannot see that, which is why
this gate compares the LEDGERS and fails on both a value divergence and a one-sided key.

CORRECTED 2026-12-04: that 142x was NOT a physics gap. It compared two different IMF draws (gku's
heaviest star 66.47 Msun against stella_dev's 31.91, 582 stars against 838), and gku does convert
leftover wind energy to heat -- mechanical_fb_functions.h:706-722, its own closure in the star's
frame rather than stella_dev's reduced-mass inelastic residual. Uli's ruling (2026-12-04): the two
branches need not draw the same stars; cross-code physics is judged only on fixed populations
(isolated tests or forced stars), never on cloud totals, and each cloud run answers only for its
own book. So this gate belongs on paired fixed-population runs, not on two clouds.
"""
import argparse, re, sys

LEDGER_KEYS = ('b_fb_wind', 'b_fb_sn', 'b_fb_agb', 'b_fb_ia', 'E_th', 'E_kin', 'E_mag')
NUM = re.compile(r'(\S+?)=(-?[\dEe.+-]+)')


def read_trace(path):
    """Final record of a GIZMO energy_step_trace.txt as {key: float}."""
    last = {}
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
                last = rec
    if not last:
        raise ValueError('%s: no records with E_scale' % path)
    return last


def signs_differ(a, b):
    """Do the two codes book this entry with opposite signs?

    `ratio` takes absolute values, so until 2026-12-05 a booking of +2.447e-04 on one branch
    against -2.447e-04 on the other came back as 1.0 and was reported `ok` -- a sign error, the
    most likely defect in a ported energy ledger, read as perfect agreement. Checked separately
    now, because a magnitude ratio cannot see it.
    """
    return (a > 0.0 and b < 0.0) or (a < 0.0 and b > 0.0)


def ratio(a, b):
    """Magnitude ratio of two ledger entries, orientation-free, 1.0 when both are zero.

    This is a MAGNITUDE comparison: pair every use with signs_differ(). See its docstring.
    """
    if a == 0.0 and b == 0.0:
        return 1.0
    if b == 0.0 or a == 0.0:
        return float('inf')
    big, small = (a, b) if abs(a) > abs(b) else (b, a)
    return abs(big) / abs(small)


def compare(left, right, keys=LEDGER_KEYS):
    """Per-key report as (key, lval, rval, ratio, flag).

    No threshold, by Uli's ruling of 2026-12-05: "report ratios, no verdict". A single factor
    between two codes is the wrong instrument -- cross-code numbers are only judged on fixed
    populations with per-code ledgers (rule 11), and the `--tol 1.5` this tool used until today
    had no authority anywhere in the tree. What IS reportable without a population argument:

      SIGN        the two codes book the entry with opposite signs. A sign error is the most
                  likely defect in a ported ledger and a magnitude ratio cannot see it: +2.447e-04
                  against -2.447e-04 came back as 1.0 and read `ok` until today.
      ONE_SIDED   the key exists on one branch only -- either a port gap or a naming difference,
                  and both want a human.
      -           reported, not judged.
    """
    out = []
    for key in keys:
        in_l, in_r = key in left, key in right
        if not in_l and not in_r:
            continue
        if in_l != in_r:
            out.append((key, left.get(key), right.get(key), float('inf'), 'ONE_SIDED'))
            continue
        rat = ratio(left[key], right[key])
        flag = 'SIGN' if signs_differ(left[key], right[key]) else '-'
        out.append((key, left[key], right[key], rat, flag))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('left'); ap.add_argument('right')
    ap.add_argument('--label', default='gku|sd')
    args = ap.parse_args()
    lname, rname = (args.label.split('|') + ['left', 'right'])[:2]
    findings = compare(read_trace(args.left), read_trace(args.right))
    print('%-16s %14s %14s %10s  %s' % ('key', lname, rname, 'ratio', 'flag'))
    flagged = 0
    for key, lval, rval, rat, flag in findings:
        if flag != '-':
            flagged += 1
        print('%-16s %14s %14s %10s  %s'
              % (key,
                 'absent' if lval is None else '%.6e' % lval,
                 'absent' if rval is None else '%.6e' % rval,
                 'inf' if rat == float('inf') else '%.3f' % rat,
                 flag))
    print('\n%d keys compared, %d flagged (sign or one-sided).' % (len(findings), flagged))
    print('Ratios are REPORTED, NOT JUDGED: there is no cross-code threshold. Judge these on a '
          'fixed population with per-code ledgers (rule 11); a differing wind or SN population '
          'moves b_fb_* by any factor without either code being wrong.')
    # exit 1 only for the two things that need no population argument
    return 1 if flagged else 0


if __name__ == '__main__':
    sys.exit(main())
