#ifndef SUBCLUSTER_PROPS_H
#define SUBCLUSTER_PROPS_H
/* Structure and kinematics of one cluster from its member stars (the quantities cluster studies measure, e.g. Lahen et
   al. 2020, 2023, 2024 for star clusters in dwarf-galaxy simulations). Plain functions over flat arrays, no GIZMO
   globals, no MPI. All results physical (lengths = comoving x fac_comov_to_phys, velocities = code x fac_vel_to_phys
   plus the Hubble term), masses in the units of the input, about the given centre (the member at the potential minimum).
   Definitions:
   - half-mass radius (3D; projected along x, y, z): distance of the first member, in order of distance, at which the
     cumulative mass reaches half the mass; reff = mean of the three projected radii; sigma_eff = (M / 2) / (pi reff^2);
     rho_half = (M / 2) / (4 pi / 3 rhalf^3).
   - velocity dispersion about the mass-weighted mean velocity of the member stars: sigma3d^2 = sum of the three
     mass-weighted variances, sigma1d^2 = a third of it. (ClusterVelDisp of the catalogue is over the bound nodes, with
     binaries as their centres of mass; here every star counts, so hard binaries raise it.)
   - tcross = rhalf / sigma3d; trelax = 0.138 N^(1/2) rhalf^(3/2) / ((G mbar)^(1/2) ln(0.11 N)) (Spitzer 1987 with the
     Coulomb factor of Giersz and Heggie 1994), 0 if 0.11 N <= 1.
   - ekin = sum m |v - vcom|^2 / 2; epot = G / 2 sum_i m_i sum_j m_j phi(r_ij) over the member stars with the pair
     kernel of the run (softened; unsoftened within a KETJU chain); virial = ekin / |epot|.
   - L = sum m (x - xcom) x (v - vcom); jspec = |L| / M; axis = L / |L|; vrot = mass-weighted mean of the velocity
     component along axis x R (R: cylindrical radius vector); vrot_over_sigma = vrot / sigma1d.
   - shape: eigenvalues l1 >= l2 >= l3 of the mass-weighted second-moment tensor about the centre of mass;
     axis_b = sqrt(l2 / l1), axis_c = sqrt(l3 / l1); ellipticity = 1 - axis_c.
   - core (Casertano and Hut 1985, as used in NBODY6): local density of star i from its 6th nearest member,
     rho_i = (mass of the 5 nearest) / (4 pi / 3 r_6^3); density centre = sum rho_i x_i / sum rho_i;
     rcore = sqrt(sum rho_i^2 |x_i - x_d|^2 / sum rho_i^2); rho_core = sum rho_i^2 / sum rho_i. Direct sum over pairs:
     only for clusters of 7 to core_max members (core_done = 1).
   - age_p10, age_p50, age_p90: the member at position f (n - 1) + 0.5 of the sorted ages. */
#include <math.h>
#include <vector>
#include <algorithm>
#include "../hbt/hbt_tree_potential.h"

struct subcluster_props
{
    double mass, xcom[3], vcom[3];   /* xcom: physical offset of the centre of mass from the centre */
    double rhalf, rhalf_proj[3], reff, sigma_eff, rho_half;
    double sigma1d, sigma3d, tcross, trelax;
    double ekin, epot, virial;
    double L[3], jspec, axis[3], vrot, vrot_over_sigma;
    double axis_b, axis_c, ellipticity;
    double rcore, rho_core, xdens[3]; int core_done;
    double age_p10, age_p50, age_p90;
};

/* eigenvalues of the symmetric 3x3 matrix m (row major), descending, by Jacobi rotations */
static inline void subcluster_sym_eigen(const double *m, double *ev)
{
    double a[3][3]; for(int i = 0; i < 3; i++) {for(int j = 0; j < 3; j++) {a[i][j] = m[3 * i + j];}}
    for(int sweep = 0; sweep < 60; sweep++)
    {
        const double off = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2], diag = a[0][0] * a[0][0] + a[1][1] * a[1][1] + a[2][2] * a[2][2];
        if(off <= 1e-30 * diag || off == 0) {break;}
        for(int p = 0; p < 2; p++) {for(int q = p + 1; q < 3; q++)
        {
            if(a[p][q] == 0) {continue;}
            const double th = (a[q][q] - a[p][p]) / (2 * a[p][q]), t = ((th >= 0) ? 1. : -1.) / (fabs(th) + sqrt(th * th + 1)), c = 1 / sqrt(t * t + 1), s = t * c;
            for(int k = 0; k < 3; k++) {const double akp = a[k][p], akq = a[k][q]; a[k][p] = c * akp - s * akq; a[k][q] = s * akp + c * akq;}
            for(int k = 0; k < 3; k++) {const double apk = a[p][k], aqk = a[q][k]; a[p][k] = c * apk - s * aqk; a[q][k] = s * apk + c * aqk;}
        }}
    }
    ev[0] = a[0][0]; ev[1] = a[1][1]; ev[2] = a[2][2];
    std::sort(ev, ev + 3); std::swap(ev[0], ev[2]);
}

/* radius at which the cumulative mass of the members, in order of r, reaches half of mtot */
static inline double subcluster_half_radius(std::vector<std::pair<double, double> > &rm, double mtot)
{
    std::sort(rm.begin(), rm.end());
    double c = 0;
    for(size_t i = 0; i < rm.size(); i++) {c += rm[i].second; if(c >= 0.5 * mtot) {return rm[i].first;}}
    return rm.empty() ? 0. : rm.back().first;
}

/* mem[0..n): member stars (particle indices); centre: comoving; age: per particle, or NULL */
template <typename Kernel>
static inline void subcluster_properties(const hbt_unbind_params &up, const hbt_tree_params &tp, const hbt_particles &q, const long *mem, long n, const double *centre,
                                         const double *age, long core_max, const Kernel &phi, subcluster_props &P)
{
    P = subcluster_props();
    if(n <= 0) {return;}
    const double a = up.fac_comov_to_phys, pi = 3.14159265358979323846;
    std::vector<double> x(3 * n), v(3 * n), m(n), h(n), zero(n, 0.); std::vector<long long> ch(n, 0);
    double M = 0, xc[3] = {0, 0, 0}, vc[3] = {0, 0, 0};
    for(long i = 0; i < n; i++)
    {
        const long p = mem[i]; m[i] = q.mass[p]; h[i] = a * q.h[p]; if(q.chain) {ch[i] = q.chain[p];}
        for(int k = 0; k < 3; k++) {x[3 * i + k] = a * hbt_nearest(q.pos[3 * p + k] - centre[k], up.box); v[3 * i + k] = up.fac_vel_to_phys * q.vel[3 * p + k] + up.fac_hubbleflow * x[3 * i + k];}
        M += m[i]; for(int k = 0; k < 3; k++) {xc[k] += m[i] * x[3 * i + k]; vc[k] += m[i] * v[3 * i + k];}
    }
    for(int k = 0; k < 3; k++) {xc[k] /= M; vc[k] /= M; P.xcom[k] = xc[k]; P.vcom[k] = vc[k];}
    P.mass = M;
    /* radii about the centre */
    std::vector<std::pair<double, double> > rm(n);
    for(long i = 0; i < n; i++) {rm[i] = std::make_pair(sqrt(x[3 * i] * x[3 * i] + x[3 * i + 1] * x[3 * i + 1] + x[3 * i + 2] * x[3 * i + 2]), m[i]);}
    P.rhalf = subcluster_half_radius(rm, M);
    for(int k = 0; k < 3; k++)
    {
        const int k1 = (k + 1) % 3, k2 = (k + 2) % 3;
        for(long i = 0; i < n; i++) {rm[i] = std::make_pair(sqrt(x[3 * i + k1] * x[3 * i + k1] + x[3 * i + k2] * x[3 * i + k2]), m[i]);}
        P.rhalf_proj[k] = subcluster_half_radius(rm, M);
    }
    P.reff = (P.rhalf_proj[0] + P.rhalf_proj[1] + P.rhalf_proj[2]) / 3.;
    P.sigma_eff = (P.reff > 0) ? 0.5 * M / (pi * P.reff * P.reff) : 0; P.rho_half = (P.rhalf > 0) ? 0.5 * M / (4. * pi / 3. * P.rhalf * P.rhalf * P.rhalf) : 0;
    /* kinematics, angular momentum, shape */
    double var = 0, I[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    for(long i = 0; i < n; i++)
    {
        double dx[3], dv[3]; for(int k = 0; k < 3; k++) {dx[k] = x[3 * i + k] - xc[k]; dv[k] = v[3 * i + k] - vc[k];}
        var += m[i] * (dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]);
        P.L[0] += m[i] * (dx[1] * dv[2] - dx[2] * dv[1]); P.L[1] += m[i] * (dx[2] * dv[0] - dx[0] * dv[2]); P.L[2] += m[i] * (dx[0] * dv[1] - dx[1] * dv[0]);
        for(int k = 0; k < 3; k++) {for(int l = 0; l < 3; l++) {I[3 * k + l] += m[i] * dx[k] * dx[l] / M;}}
    }
    P.ekin = 0.5 * var; P.sigma3d = sqrt(var / M); P.sigma1d = sqrt(var / (3. * M));
    P.tcross = (P.sigma3d > 0) ? P.rhalf / P.sigma3d : 0;
    P.trelax = (0.11 * n > 1. && up.G > 0) ? 0.138 * sqrt((double)n) * pow(P.rhalf, 1.5) / (sqrt(up.G * M / n) * log(0.11 * n)) : 0;
    const double Lm = sqrt(P.L[0] * P.L[0] + P.L[1] * P.L[1] + P.L[2] * P.L[2]);
    P.jspec = Lm / M;
    if(Lm > 0)
    {
        for(int k = 0; k < 3; k++) {P.axis[k] = P.L[k] / Lm;}
        double s = 0;
        for(long i = 0; i < n; i++)
        {
            double dx[3], dv[3]; for(int k = 0; k < 3; k++) {dx[k] = x[3 * i + k] - xc[k]; dv[k] = v[3 * i + k] - vc[k];}
            const double z = dx[0] * P.axis[0] + dx[1] * P.axis[1] + dx[2] * P.axis[2]; double R[3]; for(int k = 0; k < 3; k++) {R[k] = dx[k] - z * P.axis[k];}
            const double Rn = sqrt(R[0] * R[0] + R[1] * R[1] + R[2] * R[2]);
            if(!(Rn > 0)) {continue;}
            const double t[3] = {P.axis[1] * R[2] - P.axis[2] * R[1], P.axis[2] * R[0] - P.axis[0] * R[2], P.axis[0] * R[1] - P.axis[1] * R[0]};
            s += m[i] * (dv[0] * t[0] + dv[1] * t[1] + dv[2] * t[2]) / Rn;
        }
        P.vrot = s / M; P.vrot_over_sigma = (P.sigma1d > 0) ? P.vrot / P.sigma1d : 0;
    }
    double ev[3]; subcluster_sym_eigen(I, ev);
    P.axis_b = (ev[0] > 0 && ev[1] > 0) ? sqrt(ev[1] / ev[0]) : 0; P.axis_c = (ev[0] > 0 && ev[2] > 0) ? sqrt(ev[2] / ev[0]) : 0; P.ellipticity = 1. - P.axis_c;
    /* potential energy with the pair kernel of the run */
    {
        hbt_particles lq; lq.pos = x.data(); lq.vel = v.data(); lq.mass = m.data(); lq.h = h.data(); lq.utherm = zero.data(); if(q.chain) {lq.chain = ch.data();}
        std::vector<long> all(n); for(long i = 0; i < n; i++) {all[i] = i;}
        std::vector<double> pot(n, 0.);
        hbt_tree_potential<Kernel> prov; prov.q = lq; prov.box = 0; prov.phi = phi; prov.par = tp;
        prov.sum(all.data(), n, all.data(), n, pot.data());
        double w = 0; for(long i = 0; i < n; i++) {w += m[i] * pot[i];}
        P.epot = 0.5 * up.G * w; P.virial = (P.epot < 0) ? P.ekin / (-P.epot) : 0;
    }
    /* core */
    if(n >= 7 && n <= core_max)
    {
        double srho = 0, srho2 = 0, xd[3] = {0, 0, 0}; std::vector<double> rho(n);
        for(long i = 0; i < n; i++)
        {
            double d2[6], mm[6]; int k6 = 0;   /* the 6 nearest so far, ascending */
            for(long j = 0; j < n; j++)
            {
                if(j == i) {continue;}
                const double ex = x[3 * i] - x[3 * j], ey = x[3 * i + 1] - x[3 * j + 1], ez = x[3 * i + 2] - x[3 * j + 2], r2 = ex * ex + ey * ey + ez * ez;
                if(k6 == 6 && r2 >= d2[5]) {continue;}
                int pos = (k6 < 6) ? k6 : 5; if(k6 < 6) {k6++;}
                while(pos > 0 && d2[pos - 1] > r2) {d2[pos] = d2[pos - 1]; mm[pos] = mm[pos - 1]; pos--;}
                d2[pos] = r2; mm[pos] = m[j];
            }
            const double r6 = sqrt(d2[5]);
            rho[i] = (r6 > 0) ? (mm[0] + mm[1] + mm[2] + mm[3] + mm[4]) / (4. * pi / 3. * r6 * r6 * r6) : 0;
            srho += rho[i]; srho2 += rho[i] * rho[i]; for(int k = 0; k < 3; k++) {xd[k] += rho[i] * x[3 * i + k];}
        }
        if(srho > 0)
        {
            double s = 0; for(int k = 0; k < 3; k++) {xd[k] /= srho; P.xdens[k] = xd[k];}
            for(long i = 0; i < n; i++) {const double ex = x[3 * i] - xd[0], ey = x[3 * i + 1] - xd[1], ez = x[3 * i + 2] - xd[2]; s += rho[i] * rho[i] * (ex * ex + ey * ey + ez * ez);}
            P.rcore = sqrt(s / srho2); P.rho_core = srho2 / srho; P.core_done = 1;
        }
    }
    if(age)
    {
        std::vector<double> ag(n); for(long i = 0; i < n; i++) {ag[i] = age[mem[i]];}
        std::sort(ag.begin(), ag.end());
        P.age_p10 = ag[(size_t)(0.1 * (n - 1) + 0.5)]; P.age_p50 = ag[(size_t)(0.5 * (n - 1) + 0.5)]; P.age_p90 = ag[(size_t)(0.9 * (n - 1) + 0.5)];
    }
}

#endif
