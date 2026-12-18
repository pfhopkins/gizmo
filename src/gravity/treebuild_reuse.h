#ifndef GIZMO_TREEBUILD_REUSE_H
#define GIZMO_TREEBUILD_REUSE_H

#include <cstddef>
#include <cstdint>
#include <vector>

struct PseudoScheduleKey {
    uint64_t ownership, skeleton;
    int ranks, rank, segments, leaves, base;

    bool operator==(const PseudoScheduleKey &other) const
    {
        return ownership == other.ownership && skeleton == other.skeleton &&
               ranks == other.ranks && rank == other.rank && segments == other.segments &&
               leaves == other.leaves && base == other.base;
    }
};

template<typename ForeignSlot>
struct PseudoSchedule {
    PseudoScheduleKey key{};
    std::vector<int> offsets, leaves, owned_slots;

    std::vector<ForeignSlot> foreign_slots;

    bool matches(const PseudoScheduleKey &current) const {return key == current;}

    void build(const PseudoScheduleKey &current, const int *start, const int *end, const int *nodes)
    {
        key = {};
        offsets.resize(current.ranks + 1);
        leaves.clear();
        leaves.reserve(current.leaves);
        for(int rank = 0; rank < current.ranks; ++rank) {
            offsets[rank] = (int)leaves.size();
            for(int m = 0; m < current.segments; ++m) {
                const int segment = rank * current.segments + m;
                for(int leaf = start[segment]; leaf <= end[segment]; ++leaf) {leaves.push_back(leaf);}
            }
        }
        offsets[current.ranks] = (int)leaves.size();
        const int first = offsets[current.rank], last = offsets[current.rank + 1];
        owned_slots.resize(last - first);
        for(int i = first; i < last; ++i) {owned_slots[i - first] = nodes[leaves[i]] - current.base;}
        foreign_slots.resize(leaves.size() - owned_slots.size());
        key = current;
        for(int i = 0; i < (int)foreign_slots.size(); ++i) {
            foreign_slots[i].node_slot = nodes[leaves[foreign_position(i)]] - current.base;
        }
    }

    int foreign_position(int i) const
    {
        const int first = offsets[key.rank];
        return i < first ? i : i + (offsets[key.rank + 1] - first);
    }
};

#ifdef KOKKOS_INLINE_FUNCTION
KOKKOS_INLINE_FUNCTION
#else
inline
#endif
int treebuild_seed_sun(int relative, int child, int leaf, const int *owners, int rank, int base, int pseudo_base)
{
    if(child == 0 && leaf >= 0 && owners[leaf] != rank) {return pseudo_base + leaf;}
    return relative >= 0 ? base + relative : -1;
}

// Sun slots are relative to the arena; the stamp belongs to the current build.
template<typename Seed, typename Tree, typename Time>
#ifdef KOKKOS_INLINE_FUNCTION
KOKKOS_INLINE_FUNCTION
#else
inline
#endif
void treebuild_apply_seed(const Seed &row, const Tree &tree, int k, Time ti, const int *owners,
                          int rank, int base, int pseudo_base)
{
    tree.center[k] = {row.center[0], row.center[1], row.center[2]};
    tree.len[k] = row.len;
    tree.node_ti[k] = ti;
    for(int j = 0; j < 8; ++j) {
        tree.suns_backup[std::size_t(k) * 8 + j] =
            treebuild_seed_sun(row.suns_rel[j], j, row.leaf, owners, rank, base, pseudo_base);
    }
}

template<typename Result>
#ifdef KOKKOS_INLINE_FUNCTION
KOKKOS_INLINE_FUNCTION
#else
inline
#endif
void treebuild_capture_root_count(Result &result, int relative_slot, long count)
{
    if(relative_slot == 0) {result.Npart = count;}
}

#endif
