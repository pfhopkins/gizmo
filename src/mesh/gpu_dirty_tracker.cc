/* gpu_dirty_tracker.cc — see gpu_dirty_tracker.h for design. */

#include "gpu_dirty_tracker.h"

#include <cstddef>

extern "C" void *gizmo_gpu_alloc_shared(size_t, const char *);
extern "C" void gizmo_gpu_free_shared(void *);

#include <cstring>
#include <cstdint>

/* Default promote-to-all count for a cache that names none. Above this many
 * unique dirty indices, a narrow refresh costs about as much as a full one,
 * plus the staging of the index list. */
static const int G_DIRTY_PROMOTE_THRESHOLD = 1 << 20; /* 1M */

/* Bitset word type. uint64_t lets us iterate set bits via __builtin_ctzll. */
typedef uint64_t bword_t;
static const int BWORD_BITS = 64;

struct dirty_cache_t {
    int valid;          /* 0 = slot free */
    int base;           /* particle index base */
    int count;          /* particle index count (bitset size = count bits) */
    bword_t *bits;      /* (count + 63) / 64 words */
    int all_dirty;      /* if set, refresh all [base, base+count) */
    int *popcount_hint;  /* number of unique dirty slots */
    int *used, *touched_words;
    unsigned fields;    /* the GPU_DIRTY_FIELD_* this cache depends on: a mark reaches it only if they intersect */
    int promote_threshold;  /* this cache's promote-to-all count */
};

/* Small fixed registry. Today: gas + alltypes => 2 caches; future home/ghost
 * split => up to 4. 8 is comfortable headroom. */
static struct dirty_cache_t g_caches[GPU_DIRTY_MAX_CACHES];

static inline int n_words_(int count)
{
    return (count + BWORD_BITS - 1) / BWORD_BITS;
}

static inline void clear_cache_state_(struct dirty_cache_t *c)
{
    for(int k = 0; k < *c->used; ++k) {c->bits[c->touched_words[k]] = 0;}
    *c->used = 0;
    c->all_dirty = 0;
    (*c->popcount_hint) = 0;
}

gpu_dirty_handle_t gpu_dirty_tracker_register(int base, int count, int start_clean, unsigned fields, int promote_threshold)
{
    if(count <= 0) return -1;
    for(int h = 0; h < GPU_DIRTY_MAX_CACHES; h++) {
        if(!g_caches[h].valid) {
            g_caches[h].base = base;
            g_caches[h].count = count;
            const size_t bytes = size_t(n_words_(count)) * sizeof(bword_t);
            g_caches[h].bits = static_cast<bword_t *>(gizmo_gpu_alloc_shared(bytes + (size_t(n_words_(count)) + 2) * sizeof(int), "particle_dirty_tracker"));
            if(!g_caches[h].bits) {return -1;}
            memset(g_caches[h].bits, 0, bytes);
            g_caches[h].popcount_hint = reinterpret_cast<int *>(g_caches[h].bits + n_words_(count));
            g_caches[h].used = g_caches[h].popcount_hint + 1;
            g_caches[h].touched_words = g_caches[h].used + 1;
            *g_caches[h].used = 0;
            /* A caller that has just written every row from the live P[] passes
             * start_clean=1, so the first consume refreshes nothing. Anyone else
             * starts all-dirty, which refreshes the whole range once. */
            g_caches[h].all_dirty = start_clean ? 0 : 1;
            *g_caches[h].popcount_hint = 0;
            g_caches[h].fields = fields;
            g_caches[h].promote_threshold = (promote_threshold > 0) ? promote_threshold : G_DIRTY_PROMOTE_THRESHOLD;
            g_caches[h].valid = 1;
            return h;
        }
    }
    return -1; /* registry full */
}

void gpu_dirty_tracker_unregister(gpu_dirty_handle_t handle)
{
    if(handle < 0 || handle >= GPU_DIRTY_MAX_CACHES) return;
    if(!g_caches[handle].valid) return;
    if(g_caches[handle].bits) { gizmo_gpu_free_shared(g_caches[handle].bits); g_caches[handle].bits = NULL; }
    g_caches[handle].valid = 0;
    g_caches[handle].count = 0;
    g_caches[handle].base = 0;
    g_caches[handle].all_dirty = 0;
    g_caches[handle].popcount_hint = nullptr;
    g_caches[handle].used = g_caches[handle].touched_words = nullptr;
}

static inline void cache_set_bit_(struct dirty_cache_t *c, int local_idx)
{
    bword_t *w = &c->bits[local_idx / BWORD_BITS];
    bword_t mask = ((bword_t)1) << (local_idx % BWORD_BITS);
    if((*w & mask) == 0) {
        if(!*w) {c->touched_words[(*c->used)++] = local_idx / BWORD_BITS;}
        *w |= mask;
        (*c->popcount_hint)++;
        if((*c->popcount_hint) > c->promote_threshold) {
            c->all_dirty = 1;
            /* leave bits set; consume() ignores them when all_dirty */
        }
    }
}

void gpu_dirty_tracker_mark_indices(const int *indices, int n, unsigned fields)
{
    if(!indices || n <= 0) return;
    for(int h = 0; h < GPU_DIRTY_MAX_CACHES; h++) {
        struct dirty_cache_t *c = &g_caches[h];
        if(!c->valid) continue;
        if(!(c->fields & fields)) continue;
        if(c->all_dirty) continue; /* already covered */
        int base = c->base, count = c->count;
        for(int k = 0; k < n; k++) {
            int j = indices[k];
            int local = j - base;
            if(local < 0 || local >= count) continue;
            cache_set_bit_(c, local);
            if(c->all_dirty) break; /* promoted mid-loop */
        }
    }
}

void gpu_dirty_tracker_mark_range(int start, int end, unsigned fields)
{
    if(end <= start) return;
    for(int h = 0; h < GPU_DIRTY_MAX_CACHES; h++) {
        struct dirty_cache_t *c = &g_caches[h];
        if(!c->valid) continue;
        if(!(c->fields & fields)) continue;
        if(c->all_dirty) continue;
        int base = c->base, count = c->count;
        int lo = start - base; if(lo < 0) lo = 0;
        int hi = end   - base; if(hi > count) hi = count;
        if(hi <= lo) continue;
        int n = hi - lo;
        if((*c->popcount_hint) + n > c->promote_threshold) {
            c->all_dirty = 1;
            continue;
        }
        /* Whole-word write where possible, edge bits handled per-bit. */
        int word_lo = lo / BWORD_BITS;
        int word_hi = (hi - 1) / BWORD_BITS;
        if(word_lo == word_hi) {
            for(int b = lo; b < hi; b++) cache_set_bit_(c, b);
        } else {
            for(int b = lo; b < (word_lo + 1) * BWORD_BITS && b < hi; b++) cache_set_bit_(c, b);
            for(int w = word_lo + 1; w < word_hi; w++) {
                bword_t prev = c->bits[w];
                if(!prev) {c->touched_words[(*c->used)++] = w;}
                c->bits[w] = (bword_t)~(bword_t)0;
                /* popcount_hint update: only the bits that flipped 0->1 */
                int delta = BWORD_BITS - __builtin_popcountll(prev);
                (*c->popcount_hint) += delta;
                if((*c->popcount_hint) > c->promote_threshold) {
                    c->all_dirty = 1;
                    break;
                }
            }
            if(!c->all_dirty) {
                for(int b = word_hi * BWORD_BITS; b < hi; b++) cache_set_bit_(c, b);
            }
        }
    }
}

void gpu_dirty_tracker_consume(gpu_dirty_handle_t handle,
                               void (*callback)(int j, void *userdata),
                               void *userdata)
{
    if(handle < 0 || handle >= GPU_DIRTY_MAX_CACHES) return;
    struct dirty_cache_t *c = &g_caches[handle];
    if(!c->valid || !callback) return;
    if(*c->popcount_hint > c->promote_threshold) {c->all_dirty = 1;}

    if(c->all_dirty) {
        int end = c->base + c->count;
        for(int j = c->base; j < end; j++) callback(j, userdata);
    } else {
        for(int k = 0; k < *c->used; ++k) {
            const int w = c->touched_words[k];
            bword_t bits = c->bits[w];
            while(bits) {
                int bit = __builtin_ctzll(bits);
                bits &= bits - 1;
                int local = w * BWORD_BITS + bit;
                if(local < c->count) callback(c->base + local, userdata);
            }
        }
    }
    clear_cache_state_(c);
}

void gpu_dirty_tracker_clear(gpu_dirty_handle_t handle)
{
    if(handle < 0 || handle >= GPU_DIRTY_MAX_CACHES || !g_caches[handle].valid) return;
    clear_cache_state_(&g_caches[handle]);
}

int gpu_dirty_tracker_popcount(gpu_dirty_handle_t handle)
{
    if(handle < 0 || handle >= GPU_DIRTY_MAX_CACHES) return 0;
    struct dirty_cache_t *c = &g_caches[handle];
    if(!c->valid) return 0;
    if(*c->popcount_hint > c->promote_threshold) {c->all_dirty = 1;}
    if(c->all_dirty) return c->count;
    return (*c->popcount_hint);
}

int gpu_dirty_tracker_is_all_dirty(gpu_dirty_handle_t handle)
{
    if(handle < 0 || handle >= GPU_DIRTY_MAX_CACHES) return 0;
    if(!g_caches[handle].valid) return 0;
    const auto &c = g_caches[handle];
    return c.valid && (c.all_dirty || *c.popcount_hint > c.promote_threshold);
}


GpuDirtyDeviceTargets gpu_dirty_tracker_device_targets(unsigned fields)
{
    GpuDirtyDeviceTargets out{};
    for(auto &cache : g_caches) {
        if(!cache.valid || !(cache.fields & fields) || cache.all_dirty) {continue;}
        out.targets[out.size++] = {cache.bits, cache.popcount_hint, cache.used, cache.touched_words, cache.base, cache.count};
    }
    return out;
}
