#ifndef HBT_SO_CORE_H
#define HBT_SO_CORE_H
/* Spherical-overdensity masses (GADGET-4's Group_M_Crit200 and relatives): mass of ALL particles inside a sphere about
   the group position, and the radius at which the mean enclosed density equals a threshold.
   hbt_so_mass_within: mass inside a sphere from the flat tree of hbt_tree_potential.h built with box = 0 (coordinates as
   they are, inside [0, box)); nodes wholly inside add their mass, nodes wholly outside are skipped, leaves that are cut
   are summed particle by particle, so the result is the exact sum (up to the summation order). Periodic boxes: the
   images of the sphere that reach into the box are added (radius below half the box).
   hbt_so_bracket_step: one step of the bracketing and bisection of the radius, the same on every task once the masses
   of all tasks are added, so a distributed caller iterates: masses (all tasks) -> sum -> step.
   Device-callable (no recursion, flat arrays). No MPI, no GIZMO globals. */
#include <math.h>
#include "hbt_tree_potential.h"

/* mass of the tree's sources within distance R of c (one image) */
KOKKOS_INLINE_FUNCTION double hbt_so_mass_within_image(const hbt_tree_view &t, const double *c, double R)
{
    double sum = 0; long i = 0;
    while(i < t.nnodes)
    {
        const double dx = c[0] - t.com[3 * i], dy = c[1] - t.com[3 * i + 1], dz = c[2] - t.com[3 * i + 2], d = sqrt(dx * dx + dy * dy + dz * dz), r = t.rmax[i];
        if(d - r > R) {i = t.skip[i];}                       /* wholly outside */
        else if(d + r <= R) {sum += t.mass[i]; i = t.skip[i];} /* wholly inside */
        else if(t.count[i] >= 0)
        {
            for(long j = t.first[i]; j < t.first[i] + t.count[i]; j++)
            {
                const double ex = c[0] - t.x[3 * j], ey = c[1] - t.x[3 * j + 1], ez = c[2] - t.x[3 * j + 2];
                if(ex * ex + ey * ey + ez * ez <= R * R) {sum += t.m[j];}
            }
            i = t.skip[i];
        }
        else {i++;}
    }
    return sum;
}

/* the same with the periodic images of the sphere (box = 0: none); R must be below half the box */
KOKKOS_INLINE_FUNCTION double hbt_so_mass_within(const hbt_tree_view &t, const double *c_abs, double R, double box)
{
    const double c[3] = {c_abs[0], c_abs[1], c_abs[2]};
    if(!(box > 0)) {const double s[3] = {c[0] - t.ref[0], c[1] - t.ref[1], c[2] - t.ref[2]}; return hbt_so_mass_within_image(t, s, R);}
    int lo[3], hi[3];
    for(int k = 0; k < 3; k++) {lo[k] = (c[k] + R >= box) ? -1 : 0; hi[k] = (c[k] - R < 0) ? 1 : 0;}
    double sum = 0;
    for(int a = lo[0]; a <= hi[0]; a++) {for(int b = lo[1]; b <= hi[1]; b++) {for(int d = lo[2]; d <= hi[2]; d++)
    {
        const double s[3] = {c[0] + a * box - t.ref[0], c[1] + b * box - t.ref[1], c[2] + d * box - t.ref[2]};   /* the tree's frame (built with box 0: x - ref) */
        sum += hbt_so_mass_within_image(t, s, R);
    }}}
    return sum;
}

/* Radius search for one sphere: state = {lo, hi, r, phase}. lo: a radius with mean density >= rho (0: none yet), hi: one
   below rho (0: none yet), r: the radius to evaluate next. Start: hbt_so_start(r0) with a first guess r0 > 0.
   hbt_so_bracket_step(state, m, rho, rmax): m = mass inside state.r. Returns 1 while more evaluations are needed.
   Result when done: radius state.lo (0: the density is below rho at every radius tried, down to r0 / 2^30), the
   mass inside it is the caller's last evaluation at that radius (hbt_so_state.mlo). */
typedef struct {double lo, hi, r, mlo; int phase, iter;} hbt_so_state;

KOKKOS_INLINE_FUNCTION hbt_so_state hbt_so_start(double r0) {hbt_so_state s; s.lo = 0; s.hi = 0; s.r = r0; s.mlo = 0; s.phase = 0; s.iter = 0; return s;}

KOKKOS_INLINE_FUNCTION int hbt_so_bracket_step(hbt_so_state *s, double m, double rho, double rmax)
{
    if(s->phase == 2) {return 0;}
    const double pi = 3.14159265358979323846, dens = (s->r > 0) ? m / (4. * pi / 3. * s->r * s->r * s->r) : 0;
    const int above = (dens >= rho);
    s->iter++;
    if(above) {s->lo = s->r; s->mlo = m;} else {s->hi = s->r;}
    if(s->phase == 0)   /* bracketing: grow while above, shrink while below */
    {
        if(s->lo > 0 && s->hi > 0) {s->phase = 1;}
        else if(above) {s->r *= 1.25; if(s->r > rmax) {if(s->lo >= rmax) {s->phase = 2; return 0;} s->r = rmax;}}
        else {s->r *= 0.5; if(s->iter > 30) {s->phase = 2; return 0;}}
        if(s->phase == 0) {return 1;}
    }
    /* bisection of [lo, hi] */
    if(s->hi - s->lo <= 1e-10 * s->hi || s->iter > 120) {s->phase = 2; return 0;}
    s->r = 0.5 * (s->lo + s->hi);
    return 1;
}

#endif
