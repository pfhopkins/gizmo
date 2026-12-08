/* Copyright (c) 2026 Ulrich Steinwandel
   Author: Ulrich Steinwandel (uli@mpa-garching.mpg.de) */
#include <stdlib.h>
#include <string.h>
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "single_star_record.h"

/* compact per-star record of IMF-sampled single stars; see single_star_record.h */
#ifdef GALSF_RESOLVEDISM
/* no stellar feedback or radiation is driven by single stars yet: the stellar-population models would treat them as populations */
#if defined(GALSF_FB_MECHANICAL) || defined(GALSF_FB_THERMAL) || defined(GALSF_FB_FIRE_STELLAREVOLUTION) || defined(GALSF_FB_FIRE_RT_LOCALRP) || defined(GALSF_FB_FIRE_RT_HIIHEATING) || defined(GALSF_FB_FIRE_RT_LONGRANGE) || defined(RADTRANSFER) || defined(RT_USE_GRAVTREE)
#error "GALSF_RESOLVEDISM: single stars do not yet drive feedback or radiation; the stellar-population models would give them population rates"
#endif
#if defined(GALSF_SFR_IMF_SAMPLING) || defined(GALSF_SFR_IMF_VARIATION) || defined(SINGLE_STAR_SINK_DYNAMICS) || defined(SINGLE_STAR_SINK_FORMATION) || defined(GALSF_MERGER_STARCLUSTER_PARTICLES)
#error "GALSF_RESOLVEDISM: another stellar-mass model is switched on (GALSF_SFR_IMF_SAMPLING, GALSF_SFR_IMF_VARIATION, STARFORGE sinks or GALSF_MERGER_STARCLUSTER_PARTICLES)"
#endif
#endif
#ifdef GALSF_RESOLVEDISM_RECORDS

struct single_star_records SingleStars;
static int *single_star_free_slots = NULL, single_star_n_free = 0; /* stack of unused slots */

/* bytes per slot: every field, the used flag and the free-list entry */
static size_t ssr_slot_bytes(void)
{
    size_t b = sizeof(uint8_t) + sizeof(int);
#define SSR_SIZE(type, name, comment) b += sizeof(type);
    GALSF_RESOLVEDISM_RECORD_FIELDS(SSR_SIZE)
#undef SSR_SIZE
    return b;
}

/* the slots live in Kokkos shared space, where device kernels can read them as they read the particles */
static void *ssr_grow(void *p, size_t elem, int n_old, int n_new)
{
    void *q = gizmo_gpu_alloc_shared((size_t)n_new * elem, "single_star_records");
    if(!q) {printf("GALSF_RESOLVEDISM_RECORDS: rank %d cannot grow the star records to %d slots\n", ThisTask, n_new); fflush(stdout); endrun(7821);}
    if(p && n_old > 0) {memcpy(q, p, (size_t)n_old * elem);}
    memset((char *)q + (size_t)n_old * elem, 0, (size_t)(n_new - n_old) * elem);
    gizmo_gpu_free_shared(p);
    return q;
}

void single_star_record_resize(int capacity)
{
    int n_old = SingleStars.capacity;
    if(capacity <= n_old) {return;}
#define SSR_GROW(type, name, comment) SingleStars.name = (type *) ssr_grow(SingleStars.name, sizeof(type), n_old, capacity);
    GALSF_RESOLVEDISM_RECORD_FIELDS(SSR_GROW)
#undef SSR_GROW
    SingleStars.used = (uint8_t *) ssr_grow(SingleStars.used, sizeof(uint8_t), n_old, capacity);
    single_star_free_slots = (int *) ssr_grow(single_star_free_slots, sizeof(int), n_old, capacity);
    for(int s = capacity - 1; s >= n_old; s--) {if(!SingleStars.used[s]) {single_star_free_slots[single_star_n_free++] = s;}}
    SingleStars.capacity = capacity;
    gizmo_mem_account_add(GIZMO_MEM_SINGLE_STARS, (long long)(capacity - n_old) * (long long)ssr_slot_bytes());
}

void single_star_record_reset(int capacity)
{
#define SSR_FREE(type, name, comment) gizmo_gpu_free_shared(SingleStars.name);
    GALSF_RESOLVEDISM_RECORD_FIELDS(SSR_FREE)
#undef SSR_FREE
    gizmo_gpu_free_shared(SingleStars.used); gizmo_gpu_free_shared(single_star_free_slots);
    gizmo_mem_account_add(GIZMO_MEM_SINGLE_STARS, -(long long)SingleStars.capacity * (long long)ssr_slot_bytes());
    memset(&SingleStars, 0, sizeof(SingleStars)); single_star_free_slots = NULL; single_star_n_free = 0;
    single_star_record_resize(capacity);
}

void single_star_record_rebuild_free_list(void)
{
    single_star_n_free = 0; SingleStars.n_used = 0;
    for(int s = SingleStars.capacity - 1; s >= 0; s--) {if(SingleStars.used[s]) {SingleStars.n_used++;} else {single_star_free_slots[single_star_n_free++] = s;}}
}

int single_star_record_new(const struct single_star_record *r)
{
    if(single_star_n_free == 0) {single_star_record_resize((SingleStars.capacity > 0) ? 2 * SingleStars.capacity : 64);}
    int s = single_star_free_slots[--single_star_n_free];
    SingleStars.used[s] = 1; SingleStars.n_used++;
#define SSR_SET(type, name, comment) SingleStars.name[s] = r->name;
    GALSF_RESOLVEDISM_RECORD_FIELDS(SSR_SET)
#undef SSR_SET
    return s + 1;
}

void single_star_record_free(int star_idx)
{
    int s = single_star_slot(star_idx);
    if(star_idx <= 0 || s >= SingleStars.capacity || !SingleStars.used[s]) {return;}
    SingleStars.used[s] = 0; SingleStars.n_used--;
    single_star_free_slots[single_star_n_free++] = s;
}

void single_star_record_get(int star_idx, struct single_star_record *r)
{
    int s = single_star_slot(star_idx);
    memset(r, 0, sizeof(*r));
    if(star_idx <= 0 || s >= SingleStars.capacity || !SingleStars.used[s]) {return;}
#define SSR_GET(type, name, comment) r->name = SingleStars.name[s];
    GALSF_RESOLVEDISM_RECORD_FIELDS(SSR_GET)
#undef SSR_GET
}

void single_star_xfer_init(struct single_star_xfer &x, int ntask) {x.send.assign(ntask, std::vector<struct single_star_record>()); x.recv.assign(ntask, std::vector<struct single_star_record>());}

void single_star_xfer_detach(struct single_star_xfer &x, const struct particle_data &p, int target)
{
    if(p.StarIdx <= 0) {return;}
    struct single_star_record r; single_star_record_get(p.StarIdx, &r); single_star_record_free(p.StarIdx);
    x.send[target].push_back(r);
}

void single_star_xfer_swap(struct single_star_xfer &x, int target, const struct particle_data *recv_first, int count_recv)
{
    int n_send = (int) x.send[target].size(), n_recv = 0; /* the receiver counts the stars with records it just received */
    for(int q = 0; q < count_recv; q++) {if(recv_first[q].StarIdx > 0) {n_recv++;}}
    x.recv[target].resize(n_recv);
    if(n_send == 0 && n_recv == 0) {return;}
    MPI_Sizelimited_Sendrecv(x.send[target].data(), n_send * sizeof(struct single_star_record), MPI_BYTE, target, TAG_SINGLESTAR_DATA,
                             x.recv[target].data(), n_recv * sizeof(struct single_star_record), MPI_BYTE, target, TAG_SINGLESTAR_DATA, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
}

void single_star_xfer_attach(struct single_star_xfer &x, int target, struct particle_data *recv_first, int count_recv)
{
    size_t k = 0;
    for(int i = 0; i < count_recv; i++)
        {if(recv_first[i].StarIdx > 0) {recv_first[i].StarIdx = (k < x.recv[target].size()) ? single_star_record_new(&x.recv[target][k]) : 0; k++;}}
    if(k != x.recv[target].size()) {endrun(7822);} /* records and stars out of step */
}

#endif
