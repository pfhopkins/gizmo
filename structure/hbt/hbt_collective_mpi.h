#ifndef HBT_COLLECTIVE_MPI_H
#define HBT_COLLECTIVE_MPI_H
/* Collective processing of one large FOF group by all ranks of a communicator (STL-548), bitwise the one-rank result of
   hbt_process_group. The owner holds the group and runs hbt_process_group with the runner of hbt_coll_owner; every other rank
   calls hbt_coll_serve with the same parameters. The group is never replicated:
   - candidates (except the background) up to coll_min members: each sent to one rank (candidate t to rank t mod size) with its
     members (position, velocity, mass, kernel radius, thermal energy) and unbound there on its own copy (hbt_unbind_compact);
   - larger candidates, one after the other, and the background set: unbound by all ranks together (hbt_unbind_dist): positions,
     masses and kernel radii broadcast (40 B per member, plus the tree every rank builds from them), velocities and thermal energies
     scattered in whole blocks; the outcome (potential and energy of the bound members) gathered on the owner.
   Requires the group's particle index to be the list position (idx[i] = i) and no chains (stops otherwise). MPI counts are int:
   a group above 2^31 / 9 members stops (MPI_Abort). The bitwise claim assumes IEEE arithmetic without reassociation: with
   -ffast-math the separate sum loops may be vectorised differently from the one-task loop (equal at round-off only). */
#include <mpi.h>
#include <stdio.h>
#include <limits.h>
#include "hbt_group_core.h"
#include "hbt_unbind_dist.h"

/* hbt_dist_comm over an MPI communicator */
static inline hbt_dist_comm hbt_coll_comm(MPI_Comm comm)
{
    hbt_dist_comm c; MPI_Comm_rank(comm, &c.rank); MPI_Comm_size(comm, &c.size);
    c.sum = [comm](std::vector<long long> &v) {MPI_Allreduce(MPI_IN_PLACE, v.data(), (int)v.size(), MPI_LONG_LONG, MPI_SUM, comm);};
    c.gather_d = [comm](const std::vector<double> &mine, std::vector<double> &all)
    {
        int size; MPI_Comm_size(comm, &size); int nm = (int)mine.size(); std::vector<int> cn(size), ds(size);
        MPI_Allgather(&nm, 1, MPI_INT, cn.data(), 1, MPI_INT, comm);
        long long tot = 0; for(int t = 0; t < size; t++) {ds[t] = (int)tot; tot += cn[t];}
        all.resize((size_t)tot + 1); MPI_Allgatherv(mine.data(), nm, MPI_DOUBLE, all.data(), cn.data(), ds.data(), MPI_DOUBLE, comm); all.resize((size_t)tot);
    };
    c.gather_ll = [comm](const std::vector<long long> &mine, std::vector<long long> &all)
    {
        int size; MPI_Comm_size(comm, &size); int nm = (int)mine.size(); std::vector<int> cn(size), ds(size);
        MPI_Allgather(&nm, 1, MPI_INT, cn.data(), 1, MPI_INT, comm);
        long long tot = 0; for(int t = 0; t < size; t++) {ds[t] = (int)tot; tot += cn[t];}
        all.resize((size_t)tot + 1); MPI_Allgatherv(mine.data(), nm, MPI_LONG_LONG, all.data(), cn.data(), ds.data(), MPI_LONG_LONG, comm); all.resize((size_t)tot);
    };
    return c;
}

struct hbt_coll_params
{
    hbt_unbind_params up;   /* as for hbt_process_group (progress lines only where wanted); min_len is set from gp */
    hbt_group_params gp; hbt_tree_params tp;
    long coll_min;          /* candidates with more members are unbound by all ranks together */
};

static inline void hbt_coll_check(long long n, MPI_Comm comm)
{
    if(n > INT_MAX / 9) {printf("SUBFIND_HBT: a set of %lld members is too large for the collective unbinding (int MPI counts)\n", n); fflush(stdout); MPI_Abort(comm, 1);}
}

/* one set by all ranks: the owner passes the group (q, list positions set); every rank returns the same status; the owner gets the outcome */
template <typename Kernel>
static inline void hbt_coll_set(MPI_Comm comm, int owner, const hbt_coll_params &cp, const Kernel &phi, const hbt_particles *q, const std::vector<long> *set, hbt_set_outcome *o)
{
    const hbt_dist_comm c = hbt_coll_comm(comm); const bool me = (c.rank == owner);
    if(me && q->chain) {printf("SUBFIND_HBT: chains are not supported by the collective unbinding\n"); fflush(stdout); MPI_Abort(comm, 1);}
    long long n = me ? (long long)set->size() : 0;
    MPI_Bcast(&n, 1, MPI_LONG_LONG, owner, comm); hbt_coll_check(n, comm);
    if(me) {*o = hbt_set_outcome();}
    hbt_unbind_params par = cp.up; par.min_len = cp.gp.min_len;
    if(!me) {par.progress_seconds = 0;}
    if(n < par.min_len) {return;}
    std::vector<double> rp(3 * (size_t)n), rm((size_t)n), rh((size_t)n);
    if(me) {for(long long k = 0; k < n; k++) {const long p = (*set)[k]; for(int j = 0; j < 3; j++) {rp[3 * k + j] = q->pos[3 * p + j];} rm[k] = q->mass[p]; rh[k] = q->h[p];}}
    MPI_Bcast(rp.data(), (int)(3 * n), MPI_DOUBLE, owner, comm); MPI_Bcast(rm.data(), (int)n, MPI_DOUBLE, owner, comm); MPI_Bcast(rh.data(), (int)n, MPI_DOUBLE, owner, comm);
    long o0, o1; hbt_dist_own_range((long)n, c.rank, c.size, &o0, &o1);
    std::vector<double> own(4 * (size_t)(o1 - o0) + 4), sendbuf; std::vector<int> cnt(c.size), dsp(c.size);
    for(int r = 0; r < c.size; r++) {long a, b; hbt_dist_own_range((long)n, r, c.size, &a, &b); cnt[r] = (int)(4 * (b - a)); dsp[r] = (int)(4 * a);}
    if(me)
    {
        sendbuf.resize(4 * (size_t)n);
        for(long long k = 0; k < n; k++) {const long p = (*set)[k]; for(int j = 0; j < 3; j++) {sendbuf[4 * k + j] = q->vel[3 * p + j];} sendbuf[4 * k + 3] = q->utherm[p];}
    }
    MPI_Scatterv(sendbuf.data(), cnt.data(), dsp.data(), MPI_DOUBLE, own.data(), cnt[c.rank], MPI_DOUBLE, owner, comm);
    std::vector<double>().swap(sendbuf);
    const long no = o1 - o0; std::vector<double> vel(3 * (size_t)no + 3), uth((size_t)no + 1), pot((size_t)no + 1), en((size_t)no + 1);
    for(long k = 0; k < no; k++) {for(int j = 0; j < 3; j++) {vel[3 * k + j] = own[4 * k + j];} uth[k] = own[4 * k + 3];}
    std::vector<double>().swap(own);
    hbt_particles rq; rq.pos = rp.data(); rq.vel = nullptr; rq.mass = rm.data(); rq.h = rh.data(); rq.utherm = nullptr;
    hbt_tree_potential<Kernel> prov; prov.q = rq; prov.box = par.box; prov.phi = phi; prov.par = cp.tp;
    std::vector<long> d; hbt_unbind_info info;
    const long nb = hbt_unbind_dist(par, rq, (long)n, o0, o1, vel.data(), uth.data(), prov, c, d, pot.data(), en.data(), &info);
    if(info.status != 0) {if(me) {o->st = 2;} return;}
    if(nb < par.min_len) {return;}
    /* potential and energy of the own bound members, in list order, to the owner */
    std::vector<double> mine;
    for(long k = 0; k < nb; k++) {if(d[k] >= o0 && d[k] < o1) {mine.push_back(pot[d[k] - o0]); mine.push_back(en[d[k] - o0]);}}
    int nm = (int)mine.size(); std::vector<int> gc(c.size), gd(c.size);
    MPI_Gather(&nm, 1, MPI_INT, gc.data(), 1, MPI_INT, owner, comm);
    std::vector<double> all;
    if(me) {long long t = 0; for(int r = 0; r < c.size; r++) {gd[r] = (int)t; t += gc[r];} all.resize((size_t)t + 1);}
    MPI_Gatherv(mine.data(), nm, MPI_DOUBLE, all.data(), gc.data(), gd.data(), MPI_DOUBLE, owner, comm);
    if(me)
    {
        o->st = 1; o->mem.resize(nb); o->pot.resize(nb); o->en.resize(nb);
        for(long k = 0; k < nb; k++) {o->mem[k] = (*set)[d[k]]; o->pot[k] = all[2 * k]; o->en[k] = all[2 * k + 1];}
    }
}

/* candidates: plan (per candidate: -2 too short, -1 all ranks, else the rank), the all-rank ones in order, then the others where planned */
template <typename Kernel>
static inline void hbt_coll_cands(MPI_Comm comm, int owner, const hbt_coll_params &cp, const Kernel &phi, const hbt_particles *q, const std::vector<std::vector<long> > *sets, std::vector<hbt_set_outcome> *out)
{
    int rank, size; MPI_Comm_rank(comm, &rank); MPI_Comm_size(comm, &size); const bool me = (rank == owner);
    long long nc = me ? (long long)sets->size() : 0;
    MPI_Bcast(&nc, 1, MPI_LONG_LONG, owner, comm);
    std::vector<long long> plan(2 * (size_t)nc + 2);   /* destination, length */
    if(me)
    {
        for(long long t = 0; t < nc; t++)
        {
            const long len = (long)(*sets)[t].size(); plan[2 * t + 1] = len;
            plan[2 * t] = (len < cp.gp.min_len) ? -2 : (len > cp.coll_min) ? -1 : (long long)(t % size);
        }
    }
    MPI_Bcast(plan.data(), (int)(2 * nc), MPI_LONG_LONG, owner, comm);
    for(long long t = 0; t < nc; t++) {if(plan[2 * t] == -1) {hbt_coll_set(comm, owner, cp, phi, q, me ? &(*sets)[t] : nullptr, me ? &(*out)[t] : nullptr);}}
    /* the others: members (9 doubles each) to their rank */
    std::vector<int> cnt(size, 0), dsp(size, 0); long long mylen = 0;
    for(long long t = 0; t < nc; t++) {if(plan[2 * t] >= 0) {hbt_coll_check((long long)cnt[plan[2 * t]] / 9 + plan[2 * t + 1], comm); cnt[plan[2 * t]] += (int)(9 * plan[2 * t + 1]); if(plan[2 * t] == rank) {mylen += plan[2 * t + 1];}}}
    for(int r = 1; r < size; r++) {hbt_coll_check(((long long)dsp[r - 1] + cnt[r - 1]) / 9, comm); dsp[r] = dsp[r - 1] + cnt[r - 1];}
    std::vector<double> sendbuf, mine(9 * (size_t)mylen + 9);
    if(me)
    {
        sendbuf.resize((size_t)dsp[size - 1] + cnt[size - 1] + 1); std::vector<long long> cur(dsp.begin(), dsp.end());
        for(long long t = 0; t < nc; t++)
        {
            if(plan[2 * t] < 0) {continue;}
            long long &c = cur[plan[2 * t]];
            for(long p : (*sets)[t]) {for(int j = 0; j < 3; j++) {sendbuf[c + j] = q->pos[3 * p + j]; sendbuf[c + 3 + j] = q->vel[3 * p + j];} sendbuf[c + 6] = q->mass[p]; sendbuf[c + 7] = q->h[p]; sendbuf[c + 8] = q->utherm[p]; c += 9;}
        }
    }
    MPI_Scatterv(sendbuf.data(), cnt.data(), dsp.data(), MPI_DOUBLE, mine.data(), cnt[rank], MPI_DOUBLE, owner, comm);
    std::vector<double>().swap(sendbuf);
    /* unbinding of the own ones; outcome [t, st, nb, nb x (position in the set, pot, energy)] */
    std::vector<double> res;
    {
        hbt_unbind_params par = cp.up; par.min_len = cp.gp.min_len;
        if(!me) {par.progress_seconds = 0;}
        long long off = 0;
        for(long long t = 0; t < nc; t++)
        {
            if(plan[2 * t] != rank) {continue;}
            const long m = (long)plan[2 * t + 1]; std::vector<double> pp(3 * (size_t)m), pv(3 * (size_t)m), pm(m), ph(m), pu(m);
            for(long k = 0; k < m; k++) {const double *x = &mine[9 * (off + k)]; for(int j = 0; j < 3; j++) {pp[3 * k + j] = x[j]; pv[3 * k + j] = x[3 + j];} pm[k] = x[6]; ph[k] = x[7]; pu[k] = x[8];}
            off += m;
            hbt_particles lq; lq.pos = pp.data(); lq.vel = pv.data(); lq.mass = pm.data(); lq.h = ph.data(); lq.utherm = pu.data();
            hbt_set_outcome o; hbt_unbind_compact(par, cp.tp, lq, m, phi, o);
            res.push_back((double)t); res.push_back((double)o.st); res.push_back((double)o.mem.size());
            for(size_t k = 0; k < o.mem.size(); k++) {res.push_back((double)o.mem[k]); res.push_back(o.pot[k]); res.push_back(o.en[k]);}
        }
    }
    std::vector<double>().swap(mine);
    int nr = (int)res.size(); std::vector<int> gc(size), gd(size);
    MPI_Gather(&nr, 1, MPI_INT, gc.data(), 1, MPI_INT, owner, comm);
    std::vector<double> all;
    if(me) {long long s = 0; for(int r = 0; r < size; r++) {gd[r] = (int)s; s += gc[r];} hbt_coll_check(s / 9, comm); all.resize((size_t)s + 1);}
    MPI_Gatherv(res.data(), nr, MPI_DOUBLE, all.data(), gc.data(), gd.data(), MPI_DOUBLE, owner, comm);
    if(!me) {return;}
    for(size_t j = 0; j + 2 < all.size();)
    {
        const size_t t = (size_t)all[j]; hbt_set_outcome &o = (*out)[t]; o.st = (int)all[j + 1]; const long nb = (long)all[j + 2]; j += 3;
        o.mem.resize(nb); o.pot.resize(nb); o.en.resize(nb);
        for(long k = 0; k < nb; k++, j += 3) {o.mem[k] = (*sets)[t][(size_t)all[j]]; o.pot[k] = all[j + 1]; o.en[k] = all[j + 2];}
    }
}

/* the owner's runner for hbt_process_group (q: the group's arrays, indexed by list position) */
template <typename Kernel>
static inline hbt_group_runner hbt_coll_owner(MPI_Comm comm, const hbt_coll_params &cp, const Kernel &phi, const hbt_particles &q)
{
    int rank; MPI_Comm_rank(comm, &rank);
    hbt_group_runner r;
    r.cands = [comm, rank, cp, phi, q](const std::vector<std::vector<long> > &sets, std::vector<hbt_set_outcome> &out) {hbt_coll_cands(comm, rank, cp, phi, &q, &sets, &out);};
    r.pool = [comm, rank, cp, phi, q](const std::vector<long> &set, hbt_set_outcome &o) {hbt_coll_set(comm, rank, cp, phi, &q, &set, &o);};
    return r;
}

/* every other rank, while the owner processes the group */
template <typename Kernel>
static inline void hbt_coll_serve(MPI_Comm comm, int owner, const hbt_coll_params &cp, const Kernel &phi)
{
    hbt_coll_cands(comm, owner, cp, phi, (const hbt_particles *)nullptr, (const std::vector<std::vector<long> > *)nullptr, (std::vector<hbt_set_outcome> *)nullptr);
    hbt_coll_set(comm, owner, cp, phi, (const hbt_particles *)nullptr, (const std::vector<long> *)nullptr, (hbt_set_outcome *)nullptr);
}

#endif
