#ifndef GIZMO_WAKEUP_SIDECAR_H
#define GIZMO_WAKEUP_SIDECAR_H

/* Wakeup dirty sidecar — 2-level O(N_dirty_blocks) index for process_wake_ups().
 *
 * WakeupDirty[i] is a SUPERSET index over the authoritative P[i].wakeup: when
 * WakeupDirtyValid, it is set for every i<NumPart with P[i].wakeup!=0.
 * WakeupDirtyBlock[i >> WAKEUP_DIRTY_BLOCK_SHIFT] is a coarse 4096-particle
 * superset bitmap; on each block's atomic 0->1 transition, its block ID is
 * appended to the bounded WakeupDirtyBlockQueue ([0]=count, [1]=overflow,
 * [2..]=block IDs). Tiny-N steps check WakeupDirtyBlockQueue[0..1] in O(1)
 * (idle ranks do zero memory scans) and visit only enqueued dirty blocks in
 * O(N_dirty_blocks); overflow falls back cleanly to the coarse bitmap scan.
 *
 * False positives are allowed at all levels (the scan self-clears them); a
 * missed SET is the only correctness hazard. P[i].wakeup stays authoritative.
 * Index remaps (domain decomp / subfind) call wakeup_sidecar_invalidate(); the
 * next process_wake_ups rebuilds all levels in parallel from P[]. */

#include "../declarations/allvars.h"   /* WakeupDirty, WakeupDirtyBlock, WakeupDirtyBlockQueue, WakeupDirtyBlockQueueCap, WakeupDirtyValid */

static constexpr int WAKEUP_DIRTY_BLOCK_SHIFT = 12;
static constexpr int WAKEUP_DIRTY_BLOCK_SIZE  = (1 << WAKEUP_DIRTY_BLOCK_SHIFT);

struct WakeupDirtyDeviceView {
    unsigned char *dirty;
    unsigned int  *blk;
    int           *queue;
    int            queue_cap;
};

static inline int wakeup_sidecar_block_count(int n)
{
    return (n > 0) ? ((n + WAKEUP_DIRTY_BLOCK_SIZE - 1) >> WAKEUP_DIRTY_BLOCK_SHIFT) : 0;
}

static inline WakeupDirtyDeviceView wakeup_sidecar_device_view(void)
{
    WakeupDirtyDeviceView v{WakeupDirty, WakeupDirtyBlock, WakeupDirtyBlockQueue, WakeupDirtyBlockQueueCap};
    return v;
}

/* Full authoritative rebuild from P[] over [0,NumPart); sets WakeupDirtyValid.
 * Defined in core/timestep.cc. */
void wakeup_sidecar_rebuild(void);

static inline void wakeup_sidecar_mark_block_host(int blk)
{
    if(!WakeupDirtyBlock || blk < 0) {return;}
    if(__atomic_load_n(&WakeupDirtyBlock[blk], __ATOMIC_RELAXED) == 0u) {
        if(__atomic_fetch_or(&WakeupDirtyBlock[blk], 1u, __ATOMIC_RELAXED) == 0u && WakeupDirtyBlockQueue) {
            const int qpos = __atomic_fetch_add(&WakeupDirtyBlockQueue[0], 1, __ATOMIC_RELAXED);
            if(qpos < WakeupDirtyBlockQueueCap) {
                WakeupDirtyBlockQueue[2 + qpos] = blk;
            } else {
                __atomic_store_n(&WakeupDirtyBlockQueue[1], 1, __ATOMIC_RELAXED);
            }
        }
    }
}

static inline void wakeup_sidecar_mark(int i)
{
    if(WakeupDirty) { WakeupDirty[i] = 1; }
    wakeup_sidecar_mark_block_host(i >> WAKEUP_DIRTY_BLOCK_SHIFT);
}

/* Called when NumPart shrinks in place (rearrange_particle_sequence): clears
 * retired coarse bitmap blocks [new_n_blk, old_n_blk) and compacts the dirty
 * block queue so subsequent particle growth into a retired block triggers a
 * fresh 0->1 bitmap transition and is never missed on the O(1) queue path. */
static inline void wakeup_sidecar_shrink_numpart_host(int old_numpart, int new_numpart)
{
    if(!WakeupDirtyValid || !WakeupDirtyBlock) {return;}
    const int old_n_blk = wakeup_sidecar_block_count(old_numpart);
    const int new_n_blk = wakeup_sidecar_block_count(new_numpart);
    if(new_n_blk >= old_n_blk) {return;}
    const int n_blk_cap = wakeup_sidecar_block_count(All.MaxPart);
    const int hi_blk = (old_n_blk > n_blk_cap) ? n_blk_cap : old_n_blk;
    for(int b = new_n_blk; b < hi_blk; b++) {
        WakeupDirtyBlock[b] = 0u;
    }
    if(WakeupDirtyBlockQueue && !WakeupDirtyBlockQueue[1]) {
        const int cap = WakeupDirtyBlockQueueCap;
        const int q_raw = WakeupDirtyBlockQueue[0];
        const int q_n = (q_raw < cap) ? q_raw : cap;
        int dst = 0;
        for(int k = 0; k < q_n; k++) {
            const int b = WakeupDirtyBlockQueue[2 + k];
            if(b >= 0 && b < new_n_blk) {
                WakeupDirtyBlockQueue[2 + dst++] = b;
            } else if(b >= new_n_blk && b < n_blk_cap) {
                WakeupDirtyBlock[b] = 0u;
            }
        }
        WakeupDirtyBlockQueue[0] = dst;
    }
}
static inline void wakeup_sidecar_invalidate(void) { WakeupDirtyValid = 0; }

#ifdef KOKKOS_VERSION
KOKKOS_INLINE_FUNCTION
void wakeup_sidecar_mark_device(const WakeupDirtyDeviceView &v, int idx)
{
    if(v.dirty) { v.dirty[idx] = 1; }
    if(v.blk) {
        const int blk = idx >> WAKEUP_DIRTY_BLOCK_SHIFT;
        if(Kokkos::atomic_load(&v.blk[blk]) == 0u) {
            if(Kokkos::atomic_fetch_or(&v.blk[blk], 1u) == 0u && v.queue) {
                const int qpos = Kokkos::atomic_fetch_add(&v.queue[0], 1);
                if(qpos < v.queue_cap) {
                    v.queue[2 + qpos] = blk;
                } else {
                    Kokkos::atomic_store(&v.queue[1], 1);
                }
            }
        }
    }
}
#endif

#endif /* GIZMO_WAKEUP_SIDECAR_H */
