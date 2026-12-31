#ifndef GIZMO_PEANO_COINCIDENT_H
#define GIZMO_PEANO_COINCIDENT_H

#include <cmath>
#include <cfloat>
/* Expects allvars.h and proto.h (which has no include guard) to be included by the caller. */

#define COINCIDENT_RUN_MAX 64
#define COINCIDENT_NEIGHBOUR_WINDOW 32
/*! Fraction of a repair displacement below which a separation is treated as coincidence. */
#define COINCIDENT_DETECT_FRACTION 1.0e-2

/*! Conservative minimum repair displacement scaled by the coordinate magnitude.
 *  Use it also to exclude very close particles when estimating the local separation scale. */
GIZMO_GPU_FUNCTION inline double peano_coordinate_resolution_floor(const struct particle_data *pp, int i)
{
    double xmax = fabs((double) pp[i].Pos[0]);
    const double ay = fabs((double) pp[i].Pos[1]);
    const double az = fabs((double) pp[i].Pos[2]);
    if(ay > xmax) {xmax = ay;}
    if(az > xmax) {xmax = az;}
    if(xmax < 1.0) {xmax = 1.0;}
    return 65536.0 * DBL_EPSILON * xmax;
}

/*! Local length scale for a coincident group: the distance to the nearest particle that is NOT at
 *  the same position, searched over a bounded window of the ordering. */
GIZMO_GPU_FUNCTION inline double peano_local_separation_scale(const struct particle_data *pp, int i, int blk_lo, int blk_hi)
{
    double best = 0.0;
    int nsampled = 0;
    double floor2 = peano_coordinate_resolution_floor(pp, i);
    floor2 *= floor2;
    for(int step = 1; step < blk_hi - blk_lo && nsampled < COINCIDENT_NEIGHBOUR_WINDOW; step++)
    {
        for(int side = 0; side < 2; side++)
        {
            const int j = (side == 0) ? (i - step) : (i + step);
            if(j < blk_lo || j >= blk_hi) {continue;}
            const double dx = (double) pp[j].Pos[0] - (double) pp[i].Pos[0];
            const double dy = (double) pp[j].Pos[1] - (double) pp[i].Pos[1];
            const double dz = (double) pp[j].Pos[2] - (double) pp[i].Pos[2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            if(r2 <= floor2) {continue;}
            nsampled++;
            if(best == 0.0 || r2 < best) {best = r2;}
        }
    }
    return (best > 0.0) ? sqrt(best) : 0.0;
}

/*! Single source of truth for the length scale setting coincidence tolerance on host and device. */
GIZMO_GPU_FUNCTION inline double peano_coincident_local_scale(const struct particle_data *pp, int i, int blk_lo, int blk_hi,
                                                              const double *type_soft, const char **src_out)
{
    double s = peano_local_separation_scale(pp, i, blk_lo, blk_hi);
    if(src_out) {*src_out = "local separation";}
    const double h_kernel = ForceSoftening_KernelRadius_P(i, pp);
    if(h_kernel > 0.0 && (s == 0.0 || h_kernel < s)) {s = h_kernel; if(src_out) {*src_out = "softening";}}
    if(s == 0.0)
    {
        const int t = pp[i].Type;
        s = (t >= 0 && t < 6) ? type_soft[t] : 0.0;
        if(src_out) {*src_out = "type softening";}
    }
    return s;
}

/*! Bitwise-identical positions are the invariant the rest of the code actually depends on, but a
 *  pair that merely starts a few ulp apart converges to bitwise-identical on its own: with equal
 *  mass and velocity the two co-move, and roundoff in the force sum erases an offset that small
 *  within a few hundred steps. Validating the input therefore has to use a tolerance, not equality.
 *  The threshold is a small fraction of the displacement a repair would apply, and the code never
 *  places anything closer than EPSILON_FOR_TREERND_SUBNODE_SPLITTING times the local scale, so this
 *  cannot flag a pair the code itself would regard as separated. With no usable scale it degrades
 *  to the exact test. Single source of truth shared across host and device first-ordering checks. */
GIZMO_GPU_FUNCTION inline int peano_positions_are_coincident(const struct particle_data *pp, int iu, int iv,
                                                             int blk_lo, int blk_hi, const double *type_soft)
{
    if(pp[iu].Pos[0] == pp[iv].Pos[0] && pp[iu].Pos[1] == pp[iv].Pos[1] && pp[iu].Pos[2] == pp[iv].Pos[2]) {return 1;}
    const double s = peano_coincident_local_scale(pp, iu, blk_lo, blk_hi, type_soft, NULL);
    if(!(s > 0.0) || !isfinite(s)) {return 0;}
    const double tol = COINCIDENT_DETECT_FRACTION * (double) EPSILON_FOR_TREERND_SUBNODE_SPLITTING * s;
    const double dx = (double) pp[iu].Pos[0] - (double) pp[iv].Pos[0];
    const double dy = (double) pp[iu].Pos[1] - (double) pp[iv].Pos[1];
    const double dz = (double) pp[iu].Pos[2] - (double) pp[iv].Pos[2];
    return (dx * dx + dy * dy + dz * dz) < tol * tol;
}

#endif /* GIZMO_PEANO_COINCIDENT_H */
