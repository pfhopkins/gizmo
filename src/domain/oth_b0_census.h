#ifndef GIZMO_OTH_B0_CENSUS_H
#define GIZMO_OTH_B0_CENSUS_H

#if defined(OTH_P0_SCOREBOARD) && defined(OTH_B0_CENSUS)

/* Bounded whole-leaf sampling. Oversized leaves and incomplete captures have
 * no certificate. These records are diagnostic and never feed the partition. */
constexpr int oth_b0_member_limit = 16384;
constexpr int oth_b0_hash_size = 2 * oth_b0_member_limit;
constexpr int oth_b0_leaf_stride = 64;

enum OthB0Counter {
    OTH_B0_BUILDS, OTH_B0_LIGHT_BUILDS, OTH_B0_LEAVES_OBS, OTH_B0_CERT_SURVIVE,
    OTH_B0_DIRTY_UNION, OTH_B0_DIRTY_CROSS, OTH_B0_DIRTY_MIG, OTH_B0_DIRTY_INSDEL,
    OTH_B0_DIRTY_TYPE, OTH_B0_DIRTY_SUPP, OTH_B0_DIRTY_CERT, OTH_B0_DIRTY_GEOM,
    OTH_B0_LET_WIRE_TOTAL, OTH_B0_LET_WIRE_SAMPLED, OTH_B0_LET_REUSABLE, OTH_B0_LET_NET, OTH_B0_COLL_SAVED,
    OTH_B0_CERT_ELIGIBLE, OTH_B0_UNCOVERED, OTH_B0_AMBIGUOUS, OTH_B0_TIES,
    OTH_B0_PERIODIC, OTH_B0_COUNTERS
};
extern uint64_t oth_b0_counts[OTH_B0_COUNTERS];
extern uint64_t oth_b0_domain_epoch;

struct OthB0Member {
    MyIDType id, child;
    int leaf, type;
    double pos[3], kernel, soft, ags_kernel, ags_zeta;
};

GIZMO_GPU_FUNCTION inline bool oth_b0_sample_leaf(int leaf)
{
    return leaf >= 0 && leaf % oth_b0_leaf_stride == 0;
}

GIZMO_GPU_FUNCTION inline unsigned oth_b0_member_bucket(MyIDType id, MyIDType child)
{
    uint64_t key = (uint64_t) id ^ ((uint64_t) child * 0x9e3779b97f4a7c15ULL);
    key ^= key >> 33;
    key *= 0xff51afd7ed558ccdULL;
    key ^= key >> 33;
    return (unsigned) key & (oth_b0_hash_size - 1);
}

struct OthB0Identity {
    MyIDType id, child;
    int old_index;    /* 0 empty, -1 ambiguous, -2 split birth, otherwise index + 1 */
};

GIZMO_GPU_FUNCTION inline int oth_b0_find_member(const OthB0Identity *table, MyIDType id, MyIDType child)
{
    unsigned bucket = oth_b0_member_bucket(id, child);
    while(table[bucket].old_index)
    {
        if(table[bucket].id == id && table[bucket].child == child)
        {
            return table[bucket].old_index - 1;
        }
        bucket = (bucket + 1) & (oth_b0_hash_size - 1);
    }
    return -1;
}

GIZMO_GPU_FUNCTION inline OthB0Member oth_b0_read_member(const particle_data &p, int leaf)
{
    OthB0Member member = {p.ID, p.ID_child_number, leaf, p.Type & 15,
                          {p.Pos[0], p.Pos[1], p.Pos[2]}, p.KernelRadius, p.ForceSoftening, 0, 0};
#ifdef AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE
    member.ags_kernel = p.AGS_KernelRadius;
#endif
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || defined(AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE)
    member.ags_zeta = p.AGS_zeta;
#endif
    return member;
}

void oth_b0_tree_snapshot(bool whole_tree);
bool oth_b0_let_leaf_eligible(int leaf);
void oth_b0_let_commit();
const OthB0Identity *oth_b0_light_index();
void oth_b0_light_host_member(int p, int leaf);
void oth_b0_light_gpu_members(const OthB0Member *members, int count);
void oth_b0_print(const uint64_t *counts);

#define OTH_B0_SAVED(n) do {if(ThisTask == 0) {oth_b0_counts[OTH_B0_COLL_SAVED] += (n);}} while(0)
#else
#define OTH_B0_SAVED(n) do {} while(0)
#endif
#endif
